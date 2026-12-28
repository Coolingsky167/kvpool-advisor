"""Reusable prefix LRU measurements for one trace and many cache capacities."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from fractions import Fraction
from itertools import accumulate

from .single_cache import _REASONS
from .trace import Request


def build_curve(requests: tuple[Request, ...], block_size: int, warmup_requests: int,
                *, detail_limit: int | None = 200, local_matches: list[int] | None = None) -> dict:
    """Build a JSON-compatible index of hit ranks, including partial tail blocks.

    Rank paths by newest request first, then shallower node first. An ancestor
    always precedes its descendants. When the current path fits, the last
    resident outside the path is the oldest unprotected leaf. Moving the path
    to the front therefore leaves exactly the first C nodes for capacity C.
    Read every rank before updating any node of the current request.
    """
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("块大小应为正整数")
    if type(warmup_requests) is not int or not 0 <= warmup_requests <= len(requests):
        raise ValueError("预热请求数应在 0 和总请求数之间")
    if detail_limit is not None and (type(detail_limit) is not int or detail_limit < 0):
        raise ValueError("明细条数上限应为非负整数或 None")

    total = sum(len(req.keys) for req in requests)
    longest = max((len(req.keys) for req in requests), default=0)
    # Reserve positions from right to left. New occurrences need no tree
    # updates: a Fenwick tree tracks only the holes left by superseded ones.
    holes = [0] * (total + 1)
    cursor = total
    last = {}
    reads, roots, padding = Counter(), Counter(), Counter()
    both, distribution = Counter(), Counter()
    warm_blocks = tokens = events = 0
    preview = []
    for i, req in enumerate(requests, 1):
        length = len(req.keys)
        if (type(req.tokens) is not int or req.tokens <= 0
                or length != (req.tokens + block_size - 1) // block_size):
            raise ValueError(f"第 {i} 条请求的前缀键应覆盖全部输入（含尾块）")

        previous = []
        for key in req.keys:
            old = last.get(key)
            if old is None:
                break  # Full prefix identities rule out a previously seen child.
            previous.append(old)
        if i > warmup_requests:
            tokens += req.tokens
            events += length
            ranks = []
            for old in previous:
                rank = old - cursor
                # An immediately repeated path already occupies ranks 1..k.
                if rank != len(ranks) + 1:
                    while old:
                        rank -= holes[old]
                        old &= old - 1
                ranks.append(rank)
            # Include cold requests and requests beyond the detail preview.
            # An unbounded pool can supply every previously seen prefix
            # block after the part already served by the local tree.
            local = local_matches[i - warmup_requests - 1] if local_matches is not None else 0
            local_tokens = min(req.tokens, local * block_size)
            reused = min(req.tokens, len(ranks) * block_size)
            distribution[local_tokens, reused - local_tokens] += 1
            if ranks:
                reads.update(ranks)
                roots[ranks[0]] += 1
                if 0 < local < len(ranks):
                    # The first rank beyond the local prefix marks the
                    # capacity at which this request uses both sources.
                    both[ranks[local]] += 1
                if len(ranks) == length:
                    padding[ranks[-1]] += length * block_size - req.tokens
            if detail_limit is None or len(preview) < detail_limit:
                preview.append(dict(request=i, group=req.group, tokens=req.tokens, ranks=ranks,
                                    unique_blocks=len(last) + length - len(previous)))

        for old in previous:
            while old <= total:
                holes[old] += 1
                old += old & -old
        cursor -= length
        for pos, key in enumerate(req.keys, cursor + 1):
            last[key] = pos
        if i == warmup_requests:
            warm_blocks = len(last)

    # Only store ranks where some request actually reused a block. Rank zero
    # is a sentinel, so a cold trace or an empty scoring window still works.
    ranks = [0, *sorted(reads)]
    curve = dict(
        block_size=block_size, warmup_requests=warmup_requests,
        scored_requests=len(requests) - warmup_requests, tokens=tokens, events=events,
        unique_blocks=len(last), warm_blocks=warm_blocks, max_length=longest,
        equal_length=total == longest * len(requests), preview=preview, ranks=ranks,
        hit_distribution=[dict(hbm_tokens=h, external_tokens=e, requests=n)
                          for (h, e), n in sorted(distribution.items())],
        reads=list(accumulate(reads[r] for r in ranks)),
        hits=list(accumulate(reads[r] * block_size - padding[r] for r in ranks)),
        roots=list(accumulate(roots[r] for r in ranks)),
    )
    if local_matches is not None:
        curve["both"] = list(accumulate(both[r] for r in ranks))
    return curve


def measure_curve(curve: dict, block_bytes: int | Fraction, blocks: int | None, *,
                  detail: bool = False) -> tuple[dict, list[dict]]:
    """Score a block capacity without replay. For short mixed paths use run_single."""
    if type(block_bytes) not in (int, Fraction) or block_bytes <= 0:
        raise ValueError("每块字节数应为正整数或正分数")
    if blocks is not None and (type(blocks) is not int or blocks < 0):
        raise ValueError("缓存块数应为非负整数或 None")
    numerator, denominator = block_bytes.numerator, block_bytes.denominator

    def size(count):
        value = count * numerator
        return value // denominator if value % denominator == 0 else value / denominator

    capacity = curve["unique_blocks"] if blocks is None else blocks
    short = capacity < curve["max_length"]
    if short and capacity and not curve["equal_length"]:
        raise ValueError("变长请求的容量不足最长请求时，请使用 run_single 逐条回放")
    # For equal paths longer than C, the last newly written leaf is evicted.
    # Starting cold, only the previous request's first C-1 nodes survive. Its
    # whole path occupies the top ranks, so this also fits the same index.
    keep = max(0, capacity - 1) if short else capacity
    index = bisect_right(curve["ranks"], keep) - 1
    reads, external = curve["reads"][index], curve["hits"][index]
    count, tokens = curve["scored_requests"], curve["tokens"]
    writes = (capacity * count if short else curve["events"]) - reads
    start = min(keep, curve["warm_blocks"])
    used = min(keep, curve["unique_blocks"])
    peak = min(capacity, curve["unique_blocks"])
    evictions = start + writes - used
    repeated, restored = curve["roots"][-1], curve["roots"][index]
    causes = ({"cold": count - repeated, "evicted": repeated - restored, "external": restored}
              if capacity else {"no_capacity": count})
    rate = external / tokens if tokens else None
    metrics = dict(
        tokens=tokens, hbm_tokens=0, external_tokens=external, computed_tokens=tokens - external,
        hbm_rate=0 if tokens else None, external_rate=rate, external_share=rate, reuse_rate=rate,
        causes={k: v for k, v in causes.items() if v}, hbm_evictions=0, peak_slots=0,
        peak_bytes=size(peak), used_bytes=size(used), peak_blocks=peak, used_blocks=used,
        capacity_blocks=blocks, reads=reads, writes=writes, evictions=evictions,
        read_bytes=size(reads), write_bytes=size(writes), evicted_bytes=size(evictions),
        failed_bytes=0, failures=0, blocked=False, warmup_requests=curve["warmup_requests"],
        underfilled=(curve["warmup_requests"] > 0 and blocks is not None
                     and curve["warm_blocks"] < blocks),
    )
    rows = []
    if "both" in curve:
        metrics["both"] = curve["both"][index]
    if detail:
        before = start
        width = curve["block_size"]
        for item in curve["preview"]:
            ranks, length = item["ranks"], item["tokens"]
            matched = bisect_right(ranks, keep)
            added = min(capacity, (length + width - 1) // width) - matched
            after = min(keep, item["unique_blocks"])
            removed = before + added - after
            hit = min(length, matched * width)
            cause = ("no_capacity" if not capacity else "external" if matched
                     else "evicted" if ranks else "cold")
            rows.append(dict(
                request=item["request"], group=item["group"], hbm_full_blocks=0,
                pool_full_blocks=matched, restored_blocks=matched, hbm_tokens=0,
                external_tokens=hit, computed_tokens=length - hit,
                cause=cause, reason=_REASONS[cause], save_points=[],
                reads=matched, writes=added, evictions=removed, failures=0,
                read_bytes=size(matched), write_bytes=size(added), evicted_bytes=size(removed),
                used_blocks=after, used_bytes=size(after),
            ))
            before = after
    return metrics, rows
