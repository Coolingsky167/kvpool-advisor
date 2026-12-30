"""Sequential replay. Only policy interprets the contents of a prefix."""

from __future__ import annotations

from collections import Counter

from .pool_backend import ReplayPool
from .hbm import HBM
from .replay_policy import FullPolicy
from .trace import Request


_CAUSES = {
    "evicted": "所需键已驱逐", "failed": "此前写入失败", "pending": "尚未提交",
    "missing_state": "缺少可恢复状态", "load_failed": "读取失败，已回退",
    "cold": "首次访问", "private": "无可复用整块", "unknown": "未找到可用前缀",
    "local": "HBM 复用", "external": "外池恢复", "both": "HBM 与外池共同恢复",
}


def _divide(a, b):
    return a / b if b else None


def _run_one(req: Request, policy: FullPolicy, hbm: HBM, pool: ReplayPool, seen: set) -> dict:
    local = policy.match(req, hbm)
    h = local.boundary.end
    pool.promote(policy.candidates(req, h))
    remote = policy.match(req, pool, h, local_full=local.full)
    gap = policy.partial_gap(req, pool, remote)
    recovered = remote.boundary.end
    cause = remote.reason
    if recovered > h:
        # Resolve the complete boundary before any read changes the LRU.
        required = req.keys[h:recovered] + remote.boundary.states
        if not all(pool.read(key) for key in required):
            recovered = h
            cause = "load_failed"
    if recovered > h:
        cause = "both" if h else "external"
    elif h and cause != "load_failed":
        cause = "local"
    elif not cause:
        if not req.keys or req.tokens <= policy.block_size:
            cause = "private"
        else:
            cause = pool.reason(req.keys[0])
            if cause == "cold" and req.keys[0] in seen:
                cause = "unknown"
    if req.keys:
        seen.add(req.keys[0])

    # Protect every reused slot before allocating any new ones. A raw Full
    # match beyond the coordinated point is not an independent recovery.
    full_ids = [hbm.pin(key) for key in req.keys[:h]]
    state_ids = [hbm.pin(key) for key in local.boundary.states]
    workspace = [hbm.allocate() for _ in range(policy.workspace)]
    if recovered > h:
        full_ids.extend(hbm.allocate(key) for key in req.keys[h:recovered])
        hbm.release_many(state_ids)
        state_ids = [hbm.allocate(key if remote.boundary.retain else None, policy.state_widths[g])
                     for g, key in enumerate(remote.boundary.states)]

    start = recovered
    saved_at = []
    for step in policy.steps(req, start, local.full):
        # Store only the new interval of this chunk. Recomputed copies
        # consume physical slots even when a public key already exists.
        keys = req.keys[start:step.end]
        for key in keys:
            full_ids.append(hbm.allocate(key))
        pool.reserve_batch(keys, policy.full_bytes)
        if step.states:
            new_ids = [hbm.allocate(key if step.retain else None, policy.state_widths[g])
                       for g, key in enumerate(step.states)]
            for key, size in zip(step.states, policy.state_bytes):
                pool.reserve_batch((key,), size)
            hbm.release_many(state_ids)
            state_ids = new_ids
            saved_at.append(step.end)
        pool.publish()
        pool.advance()
        start = step.end

    # A partial page is live but has no public key. Hold a working state
    # while processing the tail of a hybrid prompt.
    tail = policy.live_blocks(req) - len(req.keys)
    temp = [hbm.allocate() for _ in range(tail)]
    if tail and policy.state_bytes:
        temp.extend(hbm.allocate(width=width) for width in policy.tail_widths)
    hbm.release_many(temp)
    hbm.release_many(workspace)
    hbm.release_many(reversed(full_ids))
    hbm.release_many(state_ids)
    return {
        "group": req.group, "hbm_full_blocks": local.full,
        "pool_full_blocks": remote.full - h, "restored_blocks": recovered,
        "hbm_tokens": h * policy.block_size, "external_tokens": (recovered - h) * policy.block_size,
        "computed_tokens": req.tokens - recovered * policy.block_size,
        "cause": cause, "reason": _CAUSES.get(cause, _CAUSES["unknown"]),
        **({"partial_shards": gap} if gap else {}),
        "save_points": saved_at,
    }


def run_trace(requests: tuple[Request, ...], policy: FullPolicy, slots: int, pool: ReplayPool,
              *, detail=False, hbm_enabled=True,
              warmup: tuple[Request, ...] | None = None) -> tuple[dict, list[dict]]:
    """Replay unscored and scored requests against one physical memory hierarchy."""
    persistent = HBM(slots) if hbm_enabled else None
    peak_slots = 0
    causes = Counter()
    distribution = Counter() if pool.capacity_bytes is None else None
    seen = set()
    rows = []
    total = local = external = 0
    counters = ("reads", "writes", "evictions", "failures", "read_bytes", "write_bytes")
    measured = (*counters, "evicted_bytes", "failed_bytes",
                "eviction_rounds", "eviction_target", "eviction_shortfall")
    initial = {key: getattr(pool, key) for key in measured}
    if warmup is not None:
        for req in warmup:
            hbm = persistent if persistent is not None else HBM(slots)
            _run_one(req, policy, hbm, pool, seen)
            peak_slots = max(peak_slots, hbm.peak_active)
        pool.advance(finish=True)
        warm = {
            "requests": len(warmup), "tokens": sum(req.tokens for req in warmup),
            **{key: getattr(pool, key) - initial[key] for key in measured},
            "used_bytes": pool.used_bytes,
            "blocked": pool.blocked,
        }
        # Keep resident objects, LRU ordering, failure causes and physical
        # high-water marks. Only the scoring counters start again at R1.
        initial = {key: getattr(pool, key) for key in measured}
    prior_evictions = persistent.evictions if persistent is not None else 0
    for i, req in enumerate(requests, 1):
        if detail:
            before = {key: getattr(pool, key) for key in counters}
        # The model still needs a live working set while processing this
        # request. Dropping it afterwards changes only inter-request reuse.
        hbm = persistent if persistent is not None else HBM(slots)
        row = _run_one(req, policy, hbm, pool, seen)
        if i == len(requests):
            pool.advance(finish=True)
        peak_slots = max(peak_slots, hbm.peak_active)
        total += req.tokens
        local += row["hbm_tokens"]
        external += row["external_tokens"]
        causes[row["cause"]] += 1
        if distribution is not None:
            distribution[row["hbm_tokens"], row["external_tokens"]] += 1
        if detail:
            changes = {key: getattr(pool, key) - before[key] for key in counters}
            rows.append(dict(row, **changes, request=i, used_bytes=pool.used_bytes))
    metrics = {
        "tokens": total, "hbm_tokens": local, "external_tokens": external,
        "computed_tokens": total - local - external,
        "hbm_rate": _divide(local, total), "external_rate": _divide(external, total - local),
        "external_share": _divide(external, total), "reuse_rate": _divide(local + external, total),
        "causes": dict(causes),
        "hbm_evictions": persistent.evictions - prior_evictions if persistent is not None else 0,
        "peak_slots": peak_slots,
        "peak_bytes": pool.peak_bytes, "used_bytes": pool.used_bytes,
        "blocked": pool.blocked, **{key: getattr(pool, key) - initial[key] for key in measured},
    }
    if warmup is not None:
        metrics["warmup"] = warm
        metrics["blocked"] |= warm["blocked"]
    if distribution is not None:
        metrics["hit_distribution"] = [
            {"hbm_tokens": h, "external_tokens": e, "requests": count}
            for (h, e), count in sorted(distribution.items())
        ]
    return metrics, rows
