"""Command line adapter. All calculations belong to the planner."""

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .backends import get_backend
from .capacity_config import number as capacity_number, public
from .deployment import LOCAL_SERVICE_MODES
from .parallel_view import parallel_text, pp_lookup_note
from .decision_view import sizing_note
from .topology_view import topology_text
from .catalog import DIRECTORY, get_profile
from .catalog_layout import infer_qsa_block
from .ceiling import pct
from .planner import MODES, a5_scenario, plan
from .presets import new_catalog_scenario
from .replay_advisor import NEW_RUN_SCHEDULER
from .workload import PC90_WORKLOAD, parse_aisbench

_REPLAY_ARGS = ("accounting", "scheduler", "backend", "mooncake_eviction_pct", "hbm_enabled",
                "hbm_gib", "hbm_blocks", "local_states", "high_pct", "low_pct",
                "target_pct", "external_target_pct", "max_gib", "min_gib", "grid_mode")
_RETIRED = ("warmup_pct", "trace_source", "single_block_size")
_CAPACITY_ARGS = ("services", "busy_pct", "current_gib", "current_total_gib", "host_gib", "step_gib",
                  "limit_gib", "occupied_gib", "temporary_gib")
_RETIRED_HINT = "此回放模式已停用。请使用 MemCache 部署估算，真实轨迹请用 --dataset-trace。"


def _arguments():
    parser = argparse.ArgumentParser(
        prog="kvpool", description="KV Pool · 整批完整保留和 MemCache / Mooncake 部署估算。默认分别计算 A5 的两组 PC90。")
    parser.add_argument("action", choices=["plan", "replay", "web", "template", "models"], default="plan", nargs="?")
    parser.add_argument("--model", help="模型目录 ID，运行 models 查看。可与 --aisbench 或 --prefix-num 组合")
    parser.add_argument("--tp", "--tensor-parallel-size", type=int, help="张量并行度，影响每卡头数和分片")
    parser.add_argument("--pp", "--pipeline-parallel-size", type=int, help="流水线并行度，按默认层分配估算")
    parser.add_argument("--version", action="version", version=__version__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, help="一个 JSON 场景或场景数组")
    source.add_argument("--aisbench", help="所选模型的 AISBench 命令文本，仅解析不执行，默认使用 A5 示例")
    source.add_argument("--prefix-num", type=int, help="选定一个前缀组数，默认使用 A5 示例")
    warm = parser.add_mutually_exclusive_group()
    warm.add_argument("--prefix-test", "--prefix_test", dest="prefix_test", action="store_true", default=None,
                      help="额外发送共享前缀预热请求，正式请求全部计分")
    warm.add_argument("--no-prefix-test", dest="prefix_test", action="store_false", default=None,
                      help="关闭 AISBench 前缀预热")
    source.add_argument("--dataset-trace", help="固定轨迹，如 r1_chat_1、r1_chat_32 或本机导入编号")
    source.add_argument("--dataset", type=Path, help="读取本机 JSONL 的 question、token_ids 或 hash_ids")
    parser.add_argument("--dataset-mode", choices=("chat", "raw"), help="question 使用 R1 聊天模板或原始正文")
    parser.add_argument("--dataset-block-size", type=int, help="导入文件的块长，默认 512")
    parser.add_argument("--kv-dtype", help="模型目录的 KV 精度，如 fp8_int8 或 bf16_fp16")
    parser.add_argument("--mamba-ssm-cache-dtype", choices=("auto", "bfloat16", "float16", "float32"),
                        help="目录模型的递归状态精度，auto 采用模型目录值")
    parser.add_argument("--block-size", help="合成负载的实际块长。Flash-Next 普通 KV 设置 SSM 精度后默认 auto，按 TP 和状态精度推算")
    parser.add_argument("--max-num-batched-tokens", type=int, help="覆盖目录模型的单步调度预算")
    parser.add_argument("--mode", choices=MODES, help="覆盖混合模型的状态或滑窗保存策略")
    parser.add_argument("--local-service-mode", choices=LOCAL_SERVICE_MODES, help="独立提供或进程内提供 DRAM")
    parser.add_argument("--nodes", type=int, help="同一外池的物理节点数，默认 1，按均衡放置估算")
    parser.add_argument("--services", type=lambda v: v if v == "auto" else int(v),
                        help="手动指定贡献进程总数，auto 采用每节点一个独立进程或每个 P 侧 Worker 一份")
    parser.add_argument("--limit-gib", type=float, help="单实例最大注册容量（GiB）")
    parser.add_argument("--occupied-gib", type=float, help="每实例固定已有占用（GiB）")
    parser.add_argument("--temporary-gib", type=float, help="每实例暂存量（GiB）")
    parser.add_argument("--busy-pct", type=float, help="最忙实例承担的新增字节百分比，单实例为 100")
    current = parser.add_mutually_exclusive_group()
    current.add_argument("--current-total-gib", "--total-gib", type=float,
                         help="所有物理节点共享的外池 DRAM 总量（GiB），切换部署方式时保持不变")
    current.add_argument("--current-gib", type=float, help="兼容旧输入，每个贡献进程当前注册量（GiB）")
    parser.add_argument("--host-gib", type=float, help="每台节点的可注册净预算（GiB），按进程最多的节点检查")
    parser.add_argument("--step-gib", type=float, help="注册步长（GiB）")
    # Keep old commands diagnosable without offering a second estimator.
    parser.add_argument("--accounting", help=argparse.SUPPRESS)
    parser.add_argument("--backend", help="外池回放后端 memcache（默认）或 mooncake")
    for key in _RETIRED:
        parser.add_argument("--" + key.replace("_", "-"), help=argparse.SUPPRESS)
    parser.add_argument("--scheduler", choices=["serial", "concurrent"],
                        help="新回放默认 concurrent，单 P 跟随请求并发数。serial 仅作串行对照")
    hbm = parser.add_mutually_exclusive_group()
    hbm.add_argument("--no-hbm", dest="hbm_enabled", action="store_false", default=None,
                     help="关闭本地跨请求复用，仍模拟外池写入和驱逐")
    hbm.add_argument("--hbm", dest="hbm_enabled", action="store_true", default=None,
                     help="开启本地跨请求复用")
    memory = parser.add_mutually_exclusive_group()
    memory.add_argument("--hbm-gib", type=float, help="回放所用单卡 KV 预算（GiB）")
    memory.add_argument("--hbm-blocks", type=int, help="HBM 总槽数，含永久空槽")
    parser.add_argument("--local-states", choices=["boundaries", "all"], help="混合模型的 HBM 状态保留范围")
    parser.add_argument("--high-pct", type=float, help="驱逐高水线百分比")
    parser.add_argument("--low-pct", type=float, help="MemCache 驱逐低水线百分比")
    parser.add_argument("--mooncake-eviction-pct", type=float, help="Mooncake 基础驱逐比例百分比，默认 5")
    parser.add_argument("--target-pct", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--external-target-pct", type=float, help="外池命中目标百分比，关闭 HBM 跨请求复用时按计分段全部输入计算")
    parser.add_argument("--max-gib", type=float, help="限制候选扫描上限（GiB），当前配置另行评估")
    parser.add_argument("--min-gib", type=float, help="限制候选扫描下限（GiB）")
    parser.add_argument("--grid-mode", choices=["auto", "exact"], help="超限时抽样，或指定区间内逐档回放")
    parser.add_argument("--format", choices=["text", "json", "html", "jsonl"],
                        help="文本、JSON、HTML 报告，或导出单组请求轨迹 JSONL")
    parser.add_argument("--output", "-o", type=Path, help="写到指定结果文件，默认标准输出")
    parser.add_argument("--port", type=int, help="web 监听端口，不指定则自动选择")
    parser.add_argument("--open", action="store_true", help="web 启动后打开浏览器")
    return parser


def _dataset_scenario(item, args):
    from .dataset_import import import_jsonl
    from .dataset_trace import dataset_info

    ref = args.dataset_trace
    if args.dataset is not None:
        with args.dataset.open("rb") as stream:
            ref = import_jsonl(stream, args.dataset.stat().st_size, mode=args.dataset_mode or "chat",
                               block_size=512 if args.dataset_block_size is None else args.dataset_block_size)
    del item["workload"]
    item["dataset_trace"] = ref
    size = dataset_info(ref)["block_size"]
    item["deployment"].update(block_alignment=size, max_batched_tokens=max(size, 4096))


def _capacity_inputs(row, args):
    """新输入优先使用全池总量。旧文件显式切回自动进程数时保留原总量。"""
    manual_count = args.services not in (None, "auto")
    # 只有旧容量参数的命令须保留原来的每进程语义，即使同时传了部署模式。
    old_cli = ((manual_count or args.current_gib is not None) and args.nodes is None
               and args.current_total_gib is None and args.services != "auto")
    new_input = not args.config and not old_cli
    if new_input or args.services == "auto":
        cap = row.setdefault("capacity", {})
        if not isinstance(cap, dict):
            raise ValueError("capacity 需要 JSON 对象")
        if "current_gib" in cap and "current_total_gib" in cap:
            raise ValueError("全池 current_total_gib 与每进程 current_gib 只能填写一个")
        old_n = cap.get("services", 1)
        if type(old_n) is not int or old_n < 1:
            raise ValueError("贡献进程数 services 必须是正整数")
        if args.current_gib is None and "current_gib" in cap:
            cap["current_total_gib"] = public(capacity_number("current_gib", cap.pop("current_gib")) * old_n)
        cap.pop("services", None)
        if new_input or (old_n == 1 and cap.get("busy_pct") == 100):
            cap.pop("busy_pct", None)
        if isinstance(row.get("deployment"), dict):
            row["deployment"].setdefault("nodes", 1)
    for name in _CAPACITY_ARGS:
        value = getattr(args, name)
        if value is None or (name == "services" and value == "auto"):
            continue
        cap = row.setdefault("capacity", {})
        if not isinstance(cap, dict):
            raise ValueError("capacity 需要 JSON 对象")
        if name == "current_total_gib":
            cap.pop("current_gib", None)
        elif name == "current_gib":
            cap.pop("current_total_gib", None)
        cap[name] = value
    if manual_count and args.busy_pct is None and not args.config:
        row["capacity"].pop("busy_pct", None)


def _scenarios(args):
    if args.backend is not None:
        get_backend(args.backend)
    if args.accounting not in (None, "pool") or any(getattr(args, k) is not None for k in _RETIRED):
        raise ValueError(_RETIRED_HINT)
    if args.dataset is None and (args.dataset_mode or args.dataset_block_size is not None):
        raise ValueError("导入模式和块长选项仅适用于 --dataset")
    use_dataset = args.dataset is not None or args.dataset_trace is not None
    if args.kv_dtype and not (args.model or use_dataset):
        raise ValueError("--kv-dtype 需要指定目录模型或真实数据集")
    if (args.mamba_ssm_cache_dtype is not None or args.max_num_batched_tokens is not None
            or args.block_size is not None) and not (args.model or use_dataset):
        raise ValueError("引擎参数需要通过 --model 指定目录模型")
    if args.block_size is not None and use_dataset:
        raise ValueError("真实数据集使用轨迹的块长，导入请用 --dataset-block-size")
    if args.hbm_enabled is False and args.local_states:
        raise ValueError("已关闭 HBM 跨请求复用，请移除 --local-states")
    if args.model is not None or use_dataset:
        if args.config:
            raise ValueError("模型 ID 和已有 JSON 配置不能同时传入")
        profile = get_profile(args.model or "deepseek-r1")
        item = profile.scenario() if use_dataset else new_catalog_scenario(profile)
        item["workload"] = dict(PC90_WORKLOAD)
        if args.kv_dtype:
            item["catalog"]["kv"] = args.kv_dtype
        if args.mamba_ssm_cache_dtype is not None:
            if "recurrent" not in item["catalog"]:
                raise ValueError("当前模型不支持设置递归状态精度")
            if args.mamba_ssm_cache_dtype != "auto":
                item["catalog"]["recurrent"] = ("fp32" if args.mamba_ssm_cache_dtype == "float32"
                                                else "bf16_fp16")
        if use_dataset:
            _dataset_scenario(item, args)
        elif args.block_size == "auto" or (
                args.block_size is None and args.mamba_ssm_cache_dtype is not None
                and profile.id == "qwen3.8-flash-next" and item["catalog"]["kv"] == "bf16_fp16"):
            item["deployment"]["block_alignment"] = infer_qsa_block(
                profile, item["catalog"], args.tp if args.tp is not None else 1)
        elif args.block_size is not None:
            try:
                item["deployment"]["block_alignment"] = int(args.block_size)
            except ValueError:
                raise ValueError("--block-size 需要整数或 auto") from None
        if args.max_num_batched_tokens is not None:
            item["deployment"]["max_batched_tokens"] = args.max_num_batched_tokens
        if args.aisbench is not None:
            item["workload"] = parse_aisbench(args.aisbench)
        if args.prefix_num is not None:
            item["workload"]["prefix_num"] = args.prefix_num
        items = [item]
    elif args.config:
        value = json.loads(args.config.read_text(encoding="utf-8-sig"))
        items = value if isinstance(value, list) else [value]
    elif args.aisbench is not None:
        items = [{**a5_scenario(), "workload": parse_aisbench(args.aisbench)}]
    elif args.prefix_num is not None:
        items = [a5_scenario(args.prefix_num)]
    else:
        items = [a5_scenario(1), a5_scenario(32)]
    if not items or not all(isinstance(row, dict) for row in items):
        raise ValueError("请输入一个 JSON 场景或非空的场景数组")
    for row in items:
        # Never reinterpret an exported comparison as a deployment report.
        replay = row.get("replay", {})
        if isinstance(replay, dict) and (replay.get("accounting", "pool") != "pool" or
                                        any(k in replay for k in _RETIRED)):
            raise ValueError(_RETIRED_HINT)
        if args.prefix_test is not None:
            if "workload" not in row or "dataset_trace" in row:
                raise ValueError("--prefix-test 只适用于 AISBench 合成请求")
            if isinstance(row["workload"], str):
                row["workload"] = parse_aisbench(row["workload"])
            if not isinstance(row["workload"], dict):
                raise ValueError("工作负载必须为 JSON 对象或 AISBench 参数")
            row["workload"]["prefix_test"] = args.prefix_test
        if args.mode:
            if "objects" in row or not isinstance(row.get("policy", {}), dict):
                raise ValueError("保存策略需要完整的模型与工作负载场景")
            row.setdefault("policy", {})["mode"] = args.mode
        changes = {k: getattr(args, k) for k in _REPLAY_ARGS if getattr(args, k) is not None}
        if args.action == "replay":
            # Existing replay files may predate the single-P scheduler.
            # Only create a default when starting a fresh replay.
            row.setdefault("replay", {"scheduler": NEW_RUN_SCHEDULER})
        if changes:
            if not isinstance(row.get("replay"), dict):
                raise ValueError("回放参数需使用 replay 命令或提供包含 replay 参数的场景")
            if args.hbm_gib is not None:
                row["replay"].pop("hbm_blocks", None)
            if args.hbm_gib is not None or args.hbm_blocks is not None:
                if changes.get("scheduler", row["replay"].get("scheduler")) != "concurrent":
                    if args.hbm_enabled is False:
                        raise ValueError("仅单 P 并发回放可以关闭本地复用并指定 HBM 工作空间")
                    changes["hbm_enabled"] = True
            if changes.get("backend") == "memcache":
                row["replay"].pop("mooncake_eviction_pct", None)
            row["replay"].update(changes)
        for key in ("local_service_mode", "tp", "pp", "nodes"):
            value = getattr(args, key)
            if value is not None:
                if "objects" in row or not isinstance(row.get("deployment"), dict):
                    raise ValueError("部署模式需要完整的模型与部署配置")
                row["deployment"][key] = value
        _capacity_inputs(row, args)
    return items


def _capacity_lines(report):
    c, r = report["capacity"], report["placements"]["selected"]
    multiple = c["services"] > 1
    compare = multiple and r["busy_pct"] < 100
    status = "条件试配" if r["feasible"] else "超出资源约束"
    lines = [f'外池 DRAM 总需求 {r["total_gib"]} GiB（{c["services"]} 个实例，{status}）']
    lines.extend(topology_text(report))
    if multiple:
        lines.append(f'每个实例注册 {r["required_gib"]} GiB，最忙实例承担 {r["busy_pct"]}% 新增分配')
    current = "当前每个实例" if multiple else "当前"
    pressure = "最忙实例压力" if multiple else "规划压力"
    lines += [
        f'{current}注册 {c["current_gib"]} GiB，{pressure} {r["pressure_gib"]:.5f} GiB，'
        f'规划余量 {r["headroom_gib"]:+.5f} GiB',
        f'规划水线 {c["waterline_pct"]}% · 额外预留 {c["overhead_pct"]}%（可选假设）',
    ]
    if c["overhead_pct"]:
        lines.append(f'同一规划水线下，额外预留为 0% 时共需 {r["calculation"]["without_reserve_gib"]} GiB')
    if compare:
        stress = report["placements"]["concentrated"]
        lines.append(
            f'全部集中在一个实例时，共需 {stress["total_gib"]} GiB，'
            f'每个实例 {stress["required_gib"]} GiB'
            + ("（超出资源约束）" if not stress["feasible"] else "")
        )
    reverse = report["reverse"]
    if "reason" in reverse:
        lines.append(reverse["reason"])
    else:
        def count(key):
            return ("≥" if reverse[key] == reverse["limit"] else "") + str(reverse[key])
        retained = f'当前容量可保留 {count("selected")} 条'
        if compare:
            retained += f'，全部集中时 {count("concentrated")} 条'
        lines.append(retained)
    return lines


def _replay_text(title, report):
    r, load = report["replay"], report["workload"]
    opts = r["settings"]
    ref, selected = r["reference"], r["selected_gib"]
    points = r["points"]
    one = r.get("single")
    if one:
        lines = [
            title + (" · 前缀 LRU 扩展 · HBM + DRAM" if opts["hbm_enabled"] else " · 关闭 HBM 回放 · 单层前缀 LRU"),
            f'{load.get("trace_label", one["trace_source"])} · 共 {one["total_requests"]:,} 条，预热 {one["warmup_requests"]:,} 条，'
            f'计分 {one["measured_requests"]:,} 条。块长 {one["block_size"]}，每块 {one["block_bytes"]:,.3f} B。',
            f'无限容量外池命中 {ref["external_tokens"]:,} / {ref["tokens"] - ref["hbm_tokens"]:,} token，'
            f'命中率 {format(ref["external_rate"], ".4%") if ref["external_rate"] is not None else "不适用"}。候选容量共 {r["candidate_count"]:,} 档。',
            f'整批去重净容量 {ref["peak_bytes"]/2**30:.3f} GiB（含尾块）。',
        ]
    else:
        lines = _tier_lines(title, load, r, opts, points, ref)
        lines.extend(parallel_text(report))
        dist, config = r["distribution"], report["pool_deployment"]
        summary = r["capacity_overview"]
        lines.append(f'{config["mode"]} · {config["owner"]}，当前 {dist["services"]} × '
                     f'{report["capacity"]["current_gib"]} GiB = {dist["current_total_gib"]} GiB。')
        lines.extend(topology_text(report))
        if opts["backend"] == "mooncake":
            lines.append("Mooncake Store 读租约按调度轮次近似，未模拟真实时延。")
        if summary.get("pp_lookup"):
            lines.append(pp_lookup_note(summary["pp_lookup"]))
        if summary["layout_ok"] and summary["verdict"] in ("met", "explore") and summary["focus_gib"] is not None:
            label = "达标配置" if selected is not None else "最高命中档"
            rec = summary.get("recommendation")
            if note := sizing_note(rec, r["sampled"], selected is None):
                lines.append(note)
            if rec and rec["gib"] != rec["first_gib"]:
                label = "建议配置" if selected is not None else "建议试配"
            amount = rec["gib"] if rec else summary["focus_gib"]
            each = rec["each_gib"] if rec else summary["focus_each_gib"]
            rate = rec["external_rate"] if rec else summary["focus_rate"]
            extra = rec or dist
            lines.append(f'{label} {dist["services"]} × {each} GiB = {amount} GiB，'
                         f'外池命中 {pct(rate)}。每实例配置项 {config["parameter"]}。')
            if extra["extra_total_gib"] is not None:
                lines.append(f'全池需增加 {extra["extra_total_gib"]} GiB，每实例增加 {extra["extra_each_gib"]} GiB。')
        points = [p for p in points if p["aligned"]]
    lines.extend(f'{step["title"]}　{step["text"]}' for step in r["ceiling"]["steps"])
    if "schedule" in r:
        c = r["ceiling"]
        if c.get("first_reference_gib") is not None:
            lines.append(f'已测可用档中，首次命中 {c["first_positive_gib"]} GiB，'
                         f'首次达到无限容量参考命中率 {c["first_reference_gib"]} GiB。')
        current = r["current"]
        if current and "serial" in current:
            lines.append(f'当前 {current["gib"]} GiB · 串行对照 {pct(current["serial"]["external_rate"])}，'
                         f'单 P 并发 {pct(current["external_rate"])}。')
    if opts["external_target_pct"] is not None:
        lines.append(f'外池命中率目标 ≥ {opts["external_target_pct"]}%')
    label = "样本内最小达标" if r.get("sampled") else "最小达标"
    if r.get("capacity_overview", {}).get("pp_lookup"):
        label = "模拟" + label
    lines.append((f"{label}外池 DRAM 总容量 {selected} GiB。" if selected is not None else "") + r["reason"])

    def describe(key, point):
        if one:
            local = f'HBM {pct(point["hbm_rate"])}，外池' if opts["hbm_enabled"] else ""
            return (f'{key} {point["gib"]} GiB　{local}命中 {pct(point["external_rate"])}，'
                    f'驱逐 {point["evictions"]:,} 块'
                    + ("（预热未满，仅供参考）" if point["underfilled"] else ""))
        local = f'HBM {pct(point["hbm_rate"])}，' if opts["hbm_enabled"] else ""
        return (f'{key} {point["gib"]} GiB　{local}'
                f'外池 {pct(point["external_rate"])}，综合 {pct(point["reuse_rate"])}，'
                f'驱逐 {point["evictions"]:,} 键，'
                f'写入失败 {point["failures"]:,} 键')

    if r["current"]:
        lines.append(describe("当前", r["current"]))
    if selected is not None:
        idx = next(i for i, p in enumerate(points) if p["meets"])
        labels = ("较低测点", "入选", "较高测点") if r.get("sampled") else ("低一档", "入选", "高一档")
        for i in range(max(idx - 1, 0), min(idx + 2, len(points))):
            lines.append(describe(labels[i - idx + 1], points[i]))
    else:
        lines.extend(describe("候选", p) for p in points)
    if not one:
        lines.append(f'整批留存的静态对照为 {report["placements"]["selected"]["total_gib"]} GiB。')
    lines.extend("注意　" + note for note in r["warnings"])
    return "\n".join(lines)


def _tier_lines(title, load, r, opts, points, ref):
    pressure = (f'高水位 {opts["high_pct"]}%、基础驱逐比例 {opts["mooncake_eviction_pct"]}%'
                if opts["backend"] == "mooncake" else f'高/低水位 {opts["high_pct"]}% / {opts["low_pct"]}%')
    requests = (f'轨迹原序 · {load["tokens"]:,} token' if load.get("trace_label")
                else f'原始并发 {load["concurrency"]}，按生成顺序')
    mode = "逐条回放"
    if "schedule" in r:
        mode = f'单 P 并发回放，窗口 {r["schedule"]["concurrency"]}，预算 {r["schedule"]["budget"]:,} token'
    return [
        title + " · 池化估算" + ("" if opts["hbm_enabled"] else " · 关闭 HBM 跨请求复用"),
        f'{requests} · {mode}，正式计分共 {load["data_num"]} 条。',
        f'HBM 可用槽 {r["hbm_slots"]:,}，{r["backend"]["name"]} {pressure}（按键数驱逐），'
        f'扫描 {points[0]["gib"]} 至 {points[-1]["gib"]} GiB 共 {len(points)} 档。',
        f'外池无限容量参照额外恢复 {ref["external_tokens"]:,} token。',
    ]


def _text(report):
    if report.get("replay", {}).get("single"):
        return _replay_text(report["model"]["name"], report)
    a = report["allocation"]
    title = "已去重对象清单"
    detail = parallel_text(report)
    if report["source"] != "histogram":
        w, d, layout = report["workload"], report["demand"], report["layout"]
        name = w.get("trace_label") or f'prefix_num={w["prefix_num"]}'
        if w.get("prefix_test"):
            name += f' · 额外预热 {w["prefix_num"] * w.get("dp", 1):,} 条'
        title = f'{report["model"]["name"]} / {name}'
        state_groups = len(layout["state_group_bytes"])
        if state_groups:
            title += f' / {MODES[report["policy"]["mode"]]}'
        if w.get("trace_label"):
            detail += [f'输入 {w["tokens"]:,} token，共 {w["data_num"]} 条，块长 {layout["block_size"]}，'
                       f'去重完整块 {d["full_keys"]:,}']
        else:
            detail += [
                f'输入 {w["input_len"]:,} × {w["data_num"]} 条，并发 {w["concurrency"]}，共享 {w["shared_tokens"]:,} token',
                f'块长 {layout["block_size"]}，公开整块 {d["full_blocks"]}，组内公共块 {d["shared_blocks"]}',
                f'{"前缀块" if report["source"] == "catalog" else "Full Attention"} {d["full_keys"]:,} 个{"逻辑块" if "parallel" in layout else "键"}',
            ]
        if state_groups:
            detail.append(
                f'{"检查点" if report["source"] == "catalog" else "线性注意力（GDN）"}{d["checkpoints"]:,} 份完整状态，'
                f'每份包含同一检查点的 {state_groups} 个状态组' + ('' if "parallel" in layout else '，每组 1 个键')
            )
    if report["source"] == "catalog":
        m = report["model"]
        title += f' / {m["description"]} / KV {m["precision_labels"]["kv"]} / 目录条件估算'
        detail.append(f'单序列逻辑缓存 {sum(m["decoder_bytes"].values()):,} B，主干解码器，未校准连接器。')
        detail.extend(report["assumptions"])
    if "replay" in report:
        return _replay_text(title, report)
    payload = f'有效载荷 {a["payload_bytes"] / 2**30:.6f} GiB'
    if a["allocated_bytes"] != a["payload_bytes"]:
        payload += f'，对齐后分配 {a["allocated_bytes"] / 2**30:.6f} GiB'
    lines = [title, *_capacity_lines(report), *detail, payload]
    for warning in report.get("demand", {}).get("warnings", []) + report["placements"]["selected"]["warnings"]:
        lines.append("注意　" + warning)
    return "\n".join(lines)


def main(argv=None):
    parser = _arguments()
    args = parser.parse_args(argv)
    try:
        if args.action == "models":
            if any(v for k, v in vars(args).items() if k != "action" and v is not None):
                raise ValueError("models 只列出目录，请用 plan 或 replay 指定参数")
            print("\n".join(f"{p.id}\t{p.label}\t{p.description}" for p in DIRECTORY.values()))
            return 0
        if args.action == "web":
            if args.model is not None:
                raise ValueError("web 模式请在页面选择模型")
            if any(getattr(args, k) is not None for k in (
                "config", "aisbench", "prefix_num", "prefix_test", "mode", "local_service_mode", "tp", "pp", "nodes", *_CAPACITY_ARGS,
                "format", "output", "dataset", "dataset_trace", "dataset_mode",
                "dataset_block_size", "kv_dtype", "block_size", "mamba_ssm_cache_dtype",
                "max_num_batched_tokens", *_REPLAY_ARGS, *_RETIRED
            )):
                raise ValueError("web 模式仅接受 --port 和 --open")
            from .web import serve
            serve(args.port or 0, args.open)
            return 0
        if args.open or args.port is not None:
            raise ValueError("--port 和 --open 仅适用于 web 模式")
        if args.config and args.output and args.output.resolve() == args.config.resolve():
            raise ValueError("输出路径不能覆盖输入场景")
        if args.dataset and args.output and args.output.resolve() == args.dataset.resolve():
            raise ValueError("输出路径不能覆盖输入数据集")
        if args.action == "template" and (args.config or args.format not in (None, "json")):
            raise ValueError("template 仅用于生成 JSON 输入模板")
        items = _scenarios(args)
        reports = [] if args.format == "jsonl" else [plan(item) for item in items]
        if args.format == "jsonl":
            from .site_trace import export_jsonl
            if len(items) != 1:
                raise ValueError("一次只能导出一条轨迹，请指定 --prefix-num 或单个场景")
            text = export_jsonl(items[0]).rstrip("\n")
        elif args.action == "template":
            text = json.dumps(items, ensure_ascii=False, indent=2)
        elif args.format == "json":
            text = json.dumps(reports, ensure_ascii=False, indent=2, allow_nan=False)
        elif args.format == "html":
            from .view import page
            text = page(reports)
        else:
            text = f"KV Pool  /  V{__version__}  /  纯 DRAM · 各场景独立冷起\n\n" + "\n\n".join(map(_text, reports))
            if any("schedule" in report.get("replay", {}) for report in reports):
                text += "\n\n单 P 采用离散调度轮次和延后驱逐，未模拟真实耗时、抢占或多 P 路由。"
            elif any("replay" in report for report in reports):
                text += "\n\n离线串行回放，按切分步提交，未模拟并发调度。"
            else:
                text += "\n\n单写入者、单副本。静态去重估算，未回放请求、缓存命中与驱逐。"
        if args.output:
            args.output.write_text(text + "\n", encoding="utf-8", newline="\n")
        else:
            print(text)
        return 0
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        print(f"无法完成规划　{exc}", file=sys.stderr)
        return 2
