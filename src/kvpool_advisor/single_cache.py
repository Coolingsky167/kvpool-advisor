"""Single-tier prefix LRU for comparison with the website's upload simulator."""

from __future__ import annotations

from collections import Counter, OrderedDict
from fractions import Fraction

from .trace import Request


_REASONS = {
    "cold": "首次访问", "external": "外池恢复", "evicted": "所需键已驱逐",
    "no_capacity": "外池容量不足一个缓存块",
}


def run_single(requests: tuple[Request, ...], block_size: int, block_bytes: int | Fraction,
               capacity_bytes: int | None, warmup_requests: int, *,
               detail: bool = False, detail_limit: int | None = None,
               matches: list[int] | None = None) -> tuple[dict, list[dict]]:
    """Score a single cold cache, retaining all warm-up state.

    Each key identifies its entire path, including the final partial block.
    A hit on that block saves only its input tokens, but transfers a whole block.
    Capacity is floored once using exact rational arithmetic. No HBM, watermarks,
    snapshots, or final-token recomputation apply in this comparison mode.
    When detail is enabled, detail_limit bounds output rows, never the score.
    """
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("块大小应为正整数")
    if type(block_bytes) not in (int, Fraction) or block_bytes <= 0:
        raise ValueError("每块字节数应为正整数或正分数")
    if capacity_bytes is not None and (type(capacity_bytes) is not int or capacity_bytes < 0):
        raise ValueError("外池容量应为非负整数字节或 None")
    if type(warmup_requests) is not int or not 0 <= warmup_requests <= len(requests):
        raise ValueError("预热请求数应在 0 和总请求数之间")
    if detail_limit is not None and (type(detail_limit) is not int or detail_limit < 0):
        raise ValueError("明细条数上限应为非负整数或 None")

    capacity = None if capacity_bytes is None else capacity_bytes // block_bytes
    numerator, denominator = block_bytes.numerator, block_bytes.denominator

    def size(count):
        value = count * numerator
        return value // denominator if value % denominator == 0 else value / denominator

    # Oldest first. An ancestor is visited at least as recently as any child.
    # Break same-request ties by putting deeper nodes first. This keeps the
    # oldest entry a leaf, even after the last child of a parent is evicted.
    cache = OrderedDict()
    seen_roots = set()
    peak = warm_peak = tokens = external = reads = writes = evictions = 0
    causes = Counter()
    rows = []
    for i, req in enumerate(requests, 1):
        keys = req.keys
        if (type(req.tokens) is not int or req.tokens <= 0
                or len(keys) != (req.tokens + block_size - 1) // block_size):
            raise ValueError(f"第 {i} 条请求的前缀键应覆盖全部输入（含尾块）")

        # Take the matched prefix out of the eviction queue for this request.
        matched = 0
        for key in keys:
            if key not in cache:
                break
            del cache[key]
            matched += 1
        admitted = len(keys) if capacity is None else min(capacity, len(keys))
        added = admitted - matched
        removed = 0 if capacity is None else max(0, len(cache) + admitted - capacity)
        for _ in range(removed):
            cache.popitem(last=False)
        peak = max(peak, len(cache) + admitted)

        # A longer-than-capacity prompt runs out of old leaves. Previously
        # matched nodes are protected, newly written nodes are not. If the
        # last new leaf is evicted, its child has no parent and insertion ends.
        kept = admitted
        if admitted < len(keys) and added:
            kept -= 1
            removed += 1
        for key in reversed(keys[:kept]):
            cache[key] = None

        if matched:
            cause = "external"
        elif not admitted:
            cause = "no_capacity"
        else:
            cause = "evicted" if keys[0] in seen_roots else "cold"
            seen_roots.add(keys[0])
        if i <= warmup_requests:
            warm_peak = peak
            continue

        hit = min(req.tokens, matched * block_size)
        if matches is not None:
            matches.append(matched)
        tokens += req.tokens
        external += hit
        reads += matched
        writes += added
        evictions += removed
        causes[cause] += 1
        if detail and (detail_limit is None or len(rows) < detail_limit):
            rows.append(dict(
                request=i, group=req.group, hbm_full_blocks=0,
                pool_full_blocks=matched, restored_blocks=matched, hbm_tokens=0,
                external_tokens=hit, computed_tokens=req.tokens - hit,
                cause=cause, reason=_REASONS[cause], save_points=[],
                reads=matched, writes=added, evictions=removed, failures=0,
                read_bytes=size(matched), write_bytes=size(added), evicted_bytes=size(removed),
                used_blocks=len(cache), used_bytes=size(len(cache)),
            ))

    rate = external / tokens if tokens else None
    return {
        "tokens": tokens, "hbm_tokens": 0, "external_tokens": external,
        "computed_tokens": tokens - external, "hbm_rate": 0 if tokens else None,
        "external_rate": rate, "external_share": rate, "reuse_rate": rate,
        "causes": dict(causes), "hbm_evictions": 0, "peak_slots": 0,
        "peak_bytes": size(peak), "used_bytes": size(len(cache)),
        "peak_blocks": peak, "used_blocks": len(cache), "capacity_blocks": capacity,
        "reads": reads, "writes": writes, "evictions": evictions,
        "read_bytes": size(reads), "write_bytes": size(writes), "evicted_bytes": size(evictions),
        "failed_bytes": 0, "failures": 0, "blocked": False,
        "warmup_requests": warmup_requests,
        "underfilled": warmup_requests > 0 and capacity is not None and warm_peak < capacity,
    }, rows
