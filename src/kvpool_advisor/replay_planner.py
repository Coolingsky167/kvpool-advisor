"""Assemble a replay from normalized layout, workload and allocation metadata."""

from __future__ import annotations

from fractions import Fraction

from .backends import create_pool, get_backend
from .capacity_config import capacity_defaults
from .policy import prefix_geometry
from .replay import run_trace
from .replay_advisor import GIB, scan, settings, validate_range
from .replay_cache import CacheMiss, ReplayCache
from .replay_policy import FullPolicy, CheckpointPolicy
from .sharded_pool import ShardedPool, placeholder_shards, shard_sizes
from .storage import aligned_bytes
from .trace import Request, prefix_warmup, prefix_warmup_count, synthetic_trace


def _policy(layout, dep, mode, alignment, opts):
    size = layout["block_size"]
    chunks = dep["max_batched_tokens"] // size
    if not chunks:
        raise ValueError("池化回放的单步预算至少需要覆盖一个完整块")
    # 07 supplies aligned bytes per group. 04 supplies physical slot bytes.
    if "parallel" in layout:
        groups = layout["parallel"]["groups"]
        full = groups[0]["allocated_bytes"]
        states = tuple(g["allocated_bytes"] for g in groups[1:])
    else:
        full = aligned_bytes(layout["full_key_bytes"], alignment)
        states = tuple(aligned_bytes(size, alignment) for size in layout["state_group_bytes"])
    tail_extra = layout.get("tail_extra_slots", 0)
    if not states:
        return FullPolicy(size, full, chunks, tail_extra=tail_extra)
    if mode == "bounded":
        raise ValueError("限制状态数只提供上界，回放需要明确保存位置，请改为固定切分或分叉补存")
    return CheckpointPolicy(size, full, chunks, state_bytes=states,
                            tail_extra=tail_extra,
                            workspace=len(states) * dep["mtp_steps"],
                            state_widths=tuple(layout.get("state_slot_widths", ())),
                            tail_widths=tuple(layout.get("tail_slot_widths", ())),
                            mode=mode, keep_intermediate=opts.get("local_states") == "all")


def _serial_trace_slots(policy, trace):
    """A short recorded prompt can seed a checkpoint inside a later chunk."""
    endpoints = set()
    required = 0
    for req in trace:
        # Requests spanning multiple chunks already budget two live states.
        overlap = bool(policy.state_bytes and endpoints and len(req.keys) <= policy.chunk_blocks
                       and any(key in endpoints for key in req.keys[:-1]))
        required = max(required, policy.required_slots(req, warm_start=overlap))
        if policy.state_bytes and req.keys:
            endpoints.add(req.keys[-1])
    return required


def replay_plan(*, layout, deployment, load, mode, alignment, capacity, raw,
                replay_cache: ReplayCache | None = None, cache_only=False,
                trace: tuple[Request, ...] | None = None) -> dict:
    opts = settings(raw)
    if opts["accounting"] != "pool":
        raise ValueError("池化回放要求 accounting=pool")
    capacity = capacity_defaults(capacity)
    backend = get_backend(opts["backend"])
    enabled = opts["hbm_enabled"]
    concurrent = opts["scheduler"] == "concurrent"
    budget = deployment["max_batched_tokens"]
    concurrency = min(load["data_num"], load["concurrency"])
    dp = load.get("dp", 1)
    warm_concurrency = load.get("prefix_num", 1) if dp == 1 else dp
    recorded = trace is not None
    if "state_slot_widths" in layout or recorded:
        opts.setdefault("grid_mode", "auto")
    policy = _policy(layout, deployment, mode, alignment, opts)
    groups = layout.get("parallel", {}).get("groups")
    if concurrent:
        from .concurrent import required_slots, run_concurrent
    warm_count = 0
    if recorded:
        if load.get("prefix_test"):
            raise ValueError("真实轨迹不能追加 AISBench 合成预热请求")
        if not trace or len(trace) != load["data_num"] or not load.get("sha256"):
            raise ValueError("真实回放需要与负载摘要一致的请求和轨迹指纹")
        work = sum((len(req.keys) + 1) * (len(policy.state_bytes) + 1) + policy.workspace for req in trace)
        if concurrent:
            required = max(required_slots(policy, req) for req in trace)
        else:
            required = _serial_trace_slots(policy, trace)
    else:
        if load.get("trace_source"):
            raise ValueError("真实轨迹缺少前缀键，无法回放")
        full, shared = prefix_geometry(load["input_len"], load["shared_tokens"],
                                       layout["block_size"], layout["hash_lookahead"])
        warm_count = prefix_warmup_count(load)
        work = load["data_num"] * ((full + 1) * (len(policy.state_bytes) + 1) + policy.workspace)
        work += warm_count * ((shared + 1) * (len(policy.state_bytes) + 1) + policy.workspace)
        required = policy.required_slots(
            Request(1, load["input_len"], ()), full_count=full,
            may_branch=bool(shared and (load["repeated_groups"] or warm_count)),
            warm_start=bool(warm_count and 0 < shared < full),
        )
        if warm_count:
            # The short prompt may carry an unpublished tail even if the
            # scored prompt is exactly aligned to a block boundary.
            required = max(required, policy.required_slots(
                Request(1, load["shared_tokens"], ()), full_count=shared,
                may_branch=load.get("dp", 1) > 1,
            ))
        if concurrent:
            required = required_slots(policy, Request(1, load["input_len"], ()), full_count=full)
            if warm_count:
                required = max(required, required_slots(
                    policy, Request(1, load["shared_tokens"], ()), full_count=shared))
    too_many_requests = not recorded and load["data_num"] + warm_count > 10_000
    # 区分逻辑候选与物理分片。前者约束轨迹大小，后者还包含逐键查询；
    # 分片按每个请求展开，不会一次性构造整批的物理候选列表。
    logical_work = work
    if groups:
        work = work * sum(g["key_count"] for g in groups) // len(groups)
    if too_many_requests or logical_work > 1_000_000 or work > 1_500_000 or policy.workspace > 100_000:
        if warm_count:
            raise ValueError(f"含 {warm_count:,} 条预热请求的回放规模过大，请减少前缀组数、dp、正式条数或块数")
        raise ValueError("单次回放规模过大，请减少请求条数、块数或临时槽数")
    if concurrent:
        # A waiting head can be probed after every running chunk. Charge
        # additional work to the sweep even though these are not new keys.
        blocks = max((len(req.keys) for req in trace), default=0) if recorded else full
        if concurrency > 1:
            # ShardedPool.promote 复用队首请求展开后的候选列表。首次计完整
            # 分片开销，重探仍要检查驻留并更新顺序，至少按逻辑候选量计。
            repeats = min(63, blocks // (policy.chunk_blocks * 4))
            work += repeats * max(logical_work, (work + 7) // 8)
        opts.setdefault("grid_mode", "auto")
    validate_range(capacity, opts, work)
    equivalent = "state_slot_widths" in layout
    slots = required
    if enabled or concurrent:
        total = opts["hbm_blocks"]
        if total is None:
            if "slot_bytes" not in layout:
                raise ValueError("导入的布局缺少 HBM 物理槽大小，请指定 hbm_blocks 物理总块数")
            total = Fraction(str(opts["hbm_gib"])) * GIB // layout["slot_bytes"]
        slots = total - 1
    if slots < required:
        unit = "等效总块数" if equivalent else "物理总块数"
        raise ValueError(f"HBM 扣除 1 个空槽后仅有 {max(slots, 0):,} 个可用槽，"
                         f"单条请求按当前策略预留 {required:,} 个，请增大 KV 预算或{unit}")

    warmup = None
    current_bytes = int(capacity["services"] * Fraction(str(capacity["current_gib"])) * GIB)
    has_keys = any(req.keys for req in trace) if recorded else bool(full)
    sizes = shard_sizes(groups) if groups else ((policy.full_bytes,), *((n,) for n in policy.state_bytes))
    placeholders = placeholder_shards(groups) if groups else ()
    largest_key = max(max(group) for group in sizes) if has_keys else 0

    def fresh_pool(capacity, occupied):
        store = create_pool(backend, opts, capacity, occupied)
        if groups and any(len(g) > 1 for g in sizes):
            return ShardedPool(store, sizes, placeholders=placeholders if capacity is None else ())
        return store

    def evaluate(capacity, occupied, detail):
        nonlocal trace, warmup
        if trace is None:
            trace = synthetic_trace(load, full, shared)
            if load.get("prefix_test"):
                warmup = prefix_warmup(load, layout["block_size"], layout["hash_lookahead"])
        pool = fresh_pool(capacity, occupied)
        if concurrent:
            metrics, rows = run_concurrent(
                trace, policy, slots, pool, detail=detail, hbm_enabled=enabled,
                warmup=warmup, budget=budget, concurrency=concurrency, warm_concurrency=warm_concurrency,
            )
            if capacity == current_bytes:
                # Keep the same-load, same-capacity comparison inside the
                # measurement cache. Changing a goal must not launch a run.
                serial_pool = fresh_pool(capacity, occupied)
                serial, _ = run_trace(trace, policy, slots, serial_pool, hbm_enabled=enabled, warmup=warmup)
                metrics["serial"] = {k: serial[k] for k in (
                    "hbm_tokens", "external_tokens", "external_rate", "writes", "evictions", "failures")}
        else:
            metrics, rows = run_trace(trace, policy, slots, pool, detail=detail, hbm_enabled=enabled, warmup=warmup)
        # 只有无限容量才无驱逐、无重复分配，可累计去重后的占位净量。
        if capacity is None and placeholders:
            metrics.update(placeholder_keys=pool.placeholder_keys, placeholder_bytes=pool.placeholder_bytes)
        return metrics, rows

    if replay_cache is None:
        if cache_only:
            raise CacheMiss("当前配置暂无回放结果，请先点击计算")
        result = scan(evaluate, capacity, opts, work_per_run=work, largest_key_bytes=largest_key,
                      refine=bool(groups), empty_stage=bool(placeholders))
    else:
        # Capacity limits and goals are assessed on each request. The
        # simulated traces depend on the grid, occupancy and engine inputs.
        grid = {k: capacity[k] for k in ("services", "step_gib", "current_gib", "occupied_gib", "temporary_gib")}
        if opts.get("grid_mode") == "auto":
            grid.update({k: capacity[k] for k in ("host_gib", "limit_gib")})
        simulation = {k: v for k, v in opts.items() if k not in ("target_pct", "external_target_pct")}
        # Ownership labels change the deployment instructions, never the
        # simulated access stream of a shared pool with the same suppliers.
        inference = {k: v for k, v in deployment.items() if k not in ("local_service_mode", "nodes")}
        # 共享池的等价上限和每进程容量可能为分数。缓存键保留其精确表示。
        grid = {k: str(Fraction(str(v))) if v is not None else None for k, v in grid.items()}
        inputs = (backend.revision, layout, inference, load, mode, alignment, grid, simulation)
        with replay_cache.measurements(inputs, evaluate, cache_only=cache_only) as reuse:
            result = scan(reuse, capacity, opts, work_per_run=work, largest_key_bytes=largest_key,
                          refine=bool(groups), empty_stage=bool(placeholders))
    result.update(backend={"name": backend.name, "revision": backend.revision},
                  hbm_slots=slots if enabled or concurrent else 0, min_slots=required, workspace_slots=policy.workspace)
    if concurrent:
        schedule = result["trace"][0].pop("schedule")
        schedule.update(budget=budget, concurrency=concurrency, warm_concurrency=warm_concurrency if warm_count else 0)
        result["schedule"] = schedule
        if load.get("request_rate"):
            result["warnings"].append("单 P 按并发窗口连续补位，不模拟按秒限速。当前 request_rate 只作记录。")
        if recorded and not load.get("concurrency_known"):
            result["warnings"].append("轨迹未记录客户端并发，单 P 按窗口 1 逐轮调度。")
        if schedule.get("truncated"):
            result["warnings"].append("调度图仅展示前段轮次，指标按完整回放统计。")
    if load["output_len"] != 1:
        result["warnings"].append("本次仅模拟输入预填充，未计 Decode 占用和回写。")
    if not enabled:
        if not concurrent:
            result["warnings"].append("每条请求独立使用工作空间，结束后不保留本地缓存。外池仍按原保存和驱逐规则回放。")
        if policy.state_bytes and policy.mode == "junction":
            result["warnings"].append("分叉补存依赖本地前缀匹配。关闭跨请求复用后无法触发本地分叉补存。")
    elif equivalent:
        result["warnings"].append(
            f'每个等效槽按 {layout["slot_bytes"]:,} 字节计。只有分组与槽大小一致时，才可直接使用日志中的物理块数。'
        )
    elif opts["hbm_blocks"] is None:
        result["warnings"].append("物理槽数按单卡 KV 预算估算，可用实际启动日志中的总块数覆盖。")
        if policy.state_bytes:
            result["warnings"].append("混合模型按共享物理槽或已折算的单卡预算估算。逐层独立分配时请使用实际物理总块数。")
    if enabled and policy.state_bytes:
        mismatch = next((t for t in result["trace"]
                         if t["hbm_full_blocks"] * policy.block_size > t["hbm_tokens"]), None)
        if mismatch:
            result["warnings"].insert(0, (
                f'R{mismatch["request"]} 在 HBM 连续匹配 {mismatch["hbm_full_blocks"]} 个前缀块，'
                f'受完整状态位置限制，本地可复用 {mismatch["hbm_tokens"]:,} token，'
                f'外池补足 {mismatch["external_tokens"]:,} token。'
            ))
        local = ("全部保存点" if policy.keep_intermediate else "末尾与已识别分叉")
        result["warnings"].append(f"HBM 的状态保留范围为{local}，与外池的保存范围分开判定。")
        if policy.mode == "junction":
            result["warnings"].append("仅依据本地 Full 匹配判断分叉。静态对照假设每组均可补存，实际回放可能不同。")
    return result
