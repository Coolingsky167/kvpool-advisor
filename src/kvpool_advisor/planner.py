"""Normalize scenarios and assemble static and replay reports."""

from __future__ import annotations

from copy import deepcopy

from . import __version__
from .advisor import DEFAULT_CAPACITY, max_requests, recommend
from .ceiling import finalize_replay
from .deployment import A5_DEPLOYMENT, LOCAL_SERVICE_MODES, parse_deployment
from .pool_topology import attach_recommendation, resolve_capacity
from .layout import build_layout, import_layout
from .model import A5_MODEL, parse_model
from .policy import plan_objects, plan_trace_objects
from .storage import allocate
from .workload import PC90_WORKLOAD, parse_aisbench, parse_workload

MODES = {"fixed": "固定切分", "junction": "分叉补存",
         "bounded": "限制状态数", "dense": "全部公开块保存状态"}
REVERSE_LIMIT = 1_000_000


def a5_scenario(prefix_num: int = 1) -> dict:
    """Fresh, editable assumptions for a single independent A5 cold run."""
    return deepcopy({
        "model": A5_MODEL,
        "deployment": A5_DEPLOYMENT,
        "workload": {**PC90_WORKLOAD, "prefix_num": prefix_num},
        "policy": {"mode": "fixed", "max_states": 3},
        "alignment_bytes": 4096,
        "capacity": DEFAULT_CAPACITY,
    })


def _fields(data, allowed, label):
    if not isinstance(data, dict):
        raise ValueError(f"{label}必须是 JSON 对象")
    unknown = data.keys() - set(allowed)
    if unknown:
        raise ValueError(f"{label}包含未支持的字段 " + ", ".join(sorted(unknown)))


def _placement_cases(allocation, capacity):
    variants = {"selected": capacity["busy_pct"], "concentrated": 100}
    return {
        name: recommend(allocation, {**capacity, "busy_pct": pct}, explain=name == "selected")
        for name, pct in variants.items()
    }


def _reverse(raw, layout, policy, alignment, capacity, placements):
    """Only the fixed endpoints, append-only workload is inverted in v1.0."""
    if policy["mode"] != "fixed":
        if not layout["state_group_bytes"]:
            return {"reason": "此输入仅估算本批容量，未反查可保留的请求数。"}
        return {"reason": "仅对固定切分、按顺序追加且放置条件不变的负载反查。"}
    if not placements["selected"]["current_valid"]:
        return {"reason": "当前注册量不满足已知资源限制，无法作为反查基准。"}

    def fits(n, pct):
        load = parse_workload({**raw, "data_num": n})
        demand = plan_objects(layout, load, policy)
        allocation = allocate(demand["objects"], alignment, layout=layout)
        check = recommend(allocation, {**capacity, "busy_pct": pct})
        return check["fits_current"]

    result = {"limit": REVERSE_LIMIT}
    for name in placements:
        pct = 100 if name == "concentrated" else capacity["busy_pct"]
        result[name] = max_requests(lambda n: fits(n, pct), limit=REVERSE_LIMIT)
    return result


def plan(scenario: dict, *, replay_cache=None, cache_only=False) -> dict:
    """Return an independent, JSON-serializable report in bytes and GiB.

    A caller may bypass model rules by supplying a verified histogram of
    distinct new keys as 'objects' instead of model/deployment/workload.
    Optional replay_cache retains measurements for changing goals. With
    cache_only=True a missing replay raises CacheMiss without simulating.
    """
    base = {"capacity", "alignment_bytes", "replay"}
    manual = isinstance(scenario, dict) and "objects" in scenario
    imported = isinstance(scenario, dict) and "layout" in scenario
    catalog = isinstance(scenario, dict) and "catalog" in scenario
    allowed = {"objects"} if manual else {
        "layout" if imported else "catalog" if catalog else "model", "deployment", "workload", "dataset_trace", "policy"
    }
    _fields(scenario, base | allowed, "场景")
    capacity = scenario.get("capacity", {})
    _fields(capacity, {*DEFAULT_CAPACITY, "current_total_gib"}, "容量参数")
    deployment = {} if manual else parse_deployment(scenario.get("deployment"))
    capacity, display_capacity, topology = resolve_capacity(capacity, deployment)
    alignment = scenario.get("alignment_bytes", 4096)
    replaying = "replay" in scenario
    report = {
        "version": __version__, "scope": "sequential_replay" if replaying else "static_full_retention",
        "capacity": display_capacity, "source": "histogram" if manual else "model",
        "assumptions": [
            "顺序回放共享 DRAM 池，静态容量仅供整批留存对照。规划预留和规划水线不参与回放。",
            "按生成顺序逐条执行，包含冷启动，原始并发与速率仅记录。未模拟抢占及异步提交。",
            "按切分步分组申请空间，步末提交并执行已排队的驱逐。已有与暂存量作为不可驱逐的固定占用。",
        ] if replaying else [
            "整批目标键同时保留，共享 DRAM 池，单副本。仅统计提供 DRAM 的实例。",
            "按目标键全部提交计费，未计入未声明的暂存、副本或私有键。",
            "静态去重估算，未回放请求、HBM 命中、外池写入和驱逐。并发数不改变本次容量。",
            "额外预留为可选假设。规划水线限制每个实例的占用比例，未读取运行中的 MemCache 配置。",
        ],
    }
    if manual:
        if "replay" in scenario:
            raise ValueError("顺序回放需要可确定前缀顺序的工作负载，不能仅使用对象清单")
        allocation = allocate(scenario["objects"], alignment)
        report.update(allocation=allocation, placements=_placement_cases(allocation, capacity),
                      reverse={"reason": "仅有去重对象清单，缺少逐请求增量。"})
        report["assumptions"].append("导入清单已按完整物理键去重，各桶互不重叠。")
        report["pool_deployment"] = topology.description("memcache", capacity)
        attach_recommendation(report, topology)
        return report

    parallel = deployment["tp"] > 1 or deployment["pp"] > 1
    if parallel and imported:
        raise ValueError("导入布局缺少逐层分片信息，不能再按 TP / PP 拆分")
    dataset = None
    if "dataset_trace" in scenario:
        from .dataset_planner import resolve_dataset

        dataset = resolve_dataset(scenario, deployment)
    if replaying:
        from .replay_advisor import settings

        replay_raw = scenario["replay"]
        if dataset is not None and isinstance(replay_raw, dict) and "trace_source" in replay_raw:
            if replay_raw["trace_source"] != dataset["dataset_trace"]:
                raise ValueError("dataset_trace 与 replay.trace_source 指向不同负载")
            replay_raw = {k: v for k, v in replay_raw.items() if k != "trace_source"}
        replay_opts = settings(replay_raw)
        if replay_opts.get("scheduler") == "concurrent":
            report["scope"] = "concurrent_replay"
            report["assumptions"] = [
                "单 P、先到先服务。按输入顺序入队，先调度运行中请求，完成后按并发窗口补位。",
                "按整条请求峰值保守预留 HBM，关闭本地复用仍受可用槽限制。只模拟预填充，不模拟抢占、跨 P 路由或真实耗时。",
                "分配时占空间，下一轮查询前发布并执行已排队的驱逐。已有与暂存量作为不可驱逐的固定占用。",
            ]
        if replay_opts["accounting"] == "pool":
            from .backends import get_backend
            report["assumptions"].append(get_backend(replay_opts["backend"]).assumption)
        if replay_opts["accounting"] == "reference":
            if parallel:
                raise ValueError("参考口径不支持 TP / PP，请使用池化口径")
            from .single_planner import plan_single

            result = plan_single(scenario, deployment, capacity, replay_opts, dataset=dataset,
                                 replay_cache=replay_cache, cache_only=cache_only)
            if "accounting" not in replay_raw:
                result["replay"]["warnings"].insert(0, (
                    "兼容旧版单层 JSON，已根据预热、参考块长或轨迹来源选择参考口径。"
                    '请显式设置 accounting="reference"，仅关闭 HBM 默认保留池化口径。'
                ))
            return finalize_replay(result)
    service_mode = deployment.get("local_service_mode", "standalone")
    report["assumptions"].append(
        f'{LOCAL_SERVICE_MODES[service_mode]}，提供 DRAM 的实例数为 {capacity["services"]}。'
    )
    info = topology.description(replay_opts["backend"] if replaying else "memcache", capacity)
    report["pool_deployment"] = info
    report["assumptions"].extend(info["notes"])
    if capacity["services"] != 1:
        report["assumptions"].append(
            "共享池按等容量贡献进程估算。仅 P 写入，未模拟跨机路由、实际分片偏载或 D 侧回写。"
            "每节点净预算按贡献进程最多的节点核对。"
        )
    if dataset is not None:
        load = dataset["workload"]
        if dataset["context_warning"]:
            report["assumptions"].append(dataset["context_warning"])
    else:
        raw = scenario.get("workload")
        if isinstance(raw, str):
            raw = parse_aisbench(raw)
        _fields(raw, {*PC90_WORKLOAD, "shared_tokens", "seed", "dp"}, "工作负载")
        load = parse_workload(raw)
        if load["data_num"] == 0:
            raise ValueError("计算场景至少需要 1 条请求")
        context = load["input_len"] + load["output_len"]
        if context > deployment["max_model_len"]:
            raise ValueError(f'输入与输出的总长度超过 max_model_len。当前共 {context:,} 个 token，'
                             f'上下文上限为 {deployment["max_model_len"]:,}，请调整长度。')
    if catalog:
        from .catalog_layout import resolve_layout

        model, layout, notes = resolve_layout(scenario, deployment, load, replaying)
        report["source"] = "catalog"
        report["assumptions"].extend(notes)
    elif imported:
        layout = import_layout(scenario["layout"], deployment)
        model = {"name": layout["name"]}
        report["source"] = "layout"
        report["assumptions"].append("直接使用导入的统一块长及每键申请字节，未独立验证模型结构。")
    else:
        model = parse_model(scenario.get("model"))
        layout = build_layout(model, deployment)
    # A single rank can still have distinct physical state groups and keys.
    if parallel or layout.get("state_layer_ids"):
        from .backends import project_pool_layout
        parallel_notes = project_pool_layout(layout, model, deployment, scenario)
        report["assumptions"].extend(parallel_notes)
    opts = scenario.get("policy", {})
    _fields(opts, {"mode", "max_states"}, "保存策略")
    policy = {"mode": "fixed", "max_states": 3, **opts,
              "chunk_budget": deployment["max_batched_tokens"]}
    if not isinstance(policy["mode"], str) or policy["mode"] not in MODES:
        raise ValueError("未知的保存策略")
    if type(policy["max_states"]) is not int or policy["max_states"] < 1:
        raise ValueError("每条请求的状态上限必须为正整数")
    # No extra static keys are needed if a branch coincides with a fixed
    # checkpoint. The dynamic policy still governs retention on recovery.
    trace = None
    if dataset is not None:
        from .dataset_planner import check_catalog_rows, recorded_requests

        trace = recorded_requests(dataset, layout["block_size"], layout["hash_lookahead"], include_tail=False)
        selected = plan_trace_objects(layout, load, policy, trace)
        if catalog:
            check_catalog_rows(scenario, deployment, layout, trace, replaying)
    else:
        selected = plan_objects(layout, load, {**policy, "allow_no_branch": True})
    allocation = allocate(selected["objects"], alignment, layout=layout)
    placements = _placement_cases(allocation, capacity)
    report.update(
        model=model, deployment=deployment, layout=layout, workload=load,
        policy=policy, demand=selected, allocation=allocation, placements=placements,
        reverse=({"reason": "真实轨迹仅评估已记录的请求，不外推可留请求数。"} if dataset is not None
                 else _reverse(raw, layout, policy, alignment, capacity, placements)),
    )
    report["assumptions"].extend([
        "仅 Prefill 写入完整输入块，使用统一公开键域。Decode 不回写。",
        ("按记录顺序和实际前缀键去重，每个场景单独冷起。" if dataset is not None
         else "各前缀组轮转、组间无额外共享、后缀独立。每个场景单独冷起。"),
        "哈希前瞻和前缀等价性均需在实际部署验证。",
    ])
    if load.get("prefix_test"):
        report["assumptions"].append(
            f'先按组额外发送 {load["prefix_num"] * load.get("dp", 1):,} 条共享前缀，每条 {load["shared_tokens"]:,} token。'
            '预热会占用缓存，命中率仅统计后续正式请求。')
    if layout["state_group_bytes"] and not catalog:
        report["assumptions"].append("线性注意力的检查点位置及各组实际保存情况需在目标部署验证。")
    if dataset is None:
        _synthetic_sensitivity(report, raw, layout, load, policy, selected, alignment, capacity)
    if replaying:
        from .replay_planner import replay_plan

        report["replay"] = replay_plan(
            layout=layout, deployment=deployment, load=load, mode=policy["mode"],
            alignment=alignment, capacity=capacity, raw=replay_raw, trace=trace,
            replay_cache=replay_cache, cache_only=cache_only,
        )
        if catalog:
            report["replay"]["warnings"].extend(notes)
        if "parallel" in layout:
            report["replay"]["warnings"].extend(parallel_notes)
        if dataset is not None and dataset["context_warning"]:
            report["replay"]["warnings"].append(dataset["context_warning"])
        from .replay_advisor import capacity_overview

        finalize_replay(report)
        report["replay"]["capacity_overview"] = capacity_overview(report["replay"], layout)
    attach_recommendation(report, topology)
    return report


def _synthetic_sensitivity(report, raw, layout, load, policy, selected, alignment, capacity):
    # The selected policy is mandatory. A counterfactual may not apply to
    # this input, for instance when there is no shared checkpoint to extend.
    sensitivity = {}
    for mode in (MODES if layout["state_group_bytes"] else ["fixed"]):
        try:
            demand = selected if mode == policy["mode"] else plan_objects(layout, load, {**policy, "mode": mode})
        except ValueError as exc:
            sensitivity[mode] = {"unavailable": str(exc)}
            continue
        alloc = allocate(demand["objects"], alignment, layout=layout)
        variants = _placement_cases(alloc, capacity)
        sensitivity[mode] = {
            "checkpoints": demand["checkpoints"], "allocated_bytes": alloc["allocated_bytes"],
            "required_gib": variants["selected"]["required_gib"],
            "total_gib": variants["selected"]["total_gib"],
            "concentrated_gib": variants["concentrated"]["required_gib"],
            "concentrated_total_gib": variants["concentrated"]["total_gib"],
            "feasible": variants["selected"]["feasible"],
        }
    report["sensitivity"] = sensitivity
    # Include the independent short requests in the unshared upper bound.
    stress = [{**bucket, "count": selected["no_sharing_full_keys"]} for bucket in selected["objects"]]
    report["unshared_dense_bytes"] = allocate(stress, alignment, layout=layout)["allocated_bytes"]
