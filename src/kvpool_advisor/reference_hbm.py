"""Attribute a website-style prefix LRU to two inclusive caches.

Both caches see the same ordered requests, regardless of who served them.
After a touch, each resident list is the requested path followed by the old
list minus this path, truncated at its capacity. An oversize insertion can
also discard its last new leaf, leaving C-1 nodes. Either way, for C < D the
smaller list stays a prefix of the larger one. Each request therefore gets
max(H, D) tokens, of which max(0, D-H) are supplied by the external pool.
This property lets us subtract aggregate hits without a replay per capacity.
"""

from __future__ import annotations

from .capacity_config import public


def attribute(point, rows, local, cost):
    """Reattribute reads while preserving the external tree's writes and LRU."""
    hbm, local_rows = local
    total = point["tokens"]
    local_hits = hbm["external_tokens"]
    extra = max(0, point["external_tokens"] - local_hits)
    remaining = total - local_hits
    reads = max(0, point["reads"] - hbm["reads"])
    both = point.pop("both")
    local_count = hbm["causes"].get("external", 0)
    pool_count = point["causes"].get("external", 0)
    # Misses are exactly those of the larger tree.
    larger = (hbm if point["capacity_blocks"] is not None
              and point["capacity_blocks"] < hbm["capacity_blocks"] else point)
    causes = {**larger["causes"], "local": local_count - both, "both": both,
              "external": max(0, pool_count - local_count)}
    point.update(hbm_tokens=local_hits, external_tokens=extra, computed_tokens=remaining-extra,
                 hbm_rate=local_hits / total, external_rate=extra / remaining if remaining else None,
                 external_share=extra / total, reuse_rate=(local_hits + extra) / total,
                 reads=reads, read_bytes=public(cost * reads), hbm_evictions=hbm["evictions"],
                 peak_slots=hbm["peak_blocks"], causes={k: n for k, n in causes.items() if n})
    attributed = []
    for row, h in zip(rows, local_rows):
        local_tokens = h["external_tokens"]
        external = max(0, row["external_tokens"] - local_tokens)
        count = max(0, row["reads"] - h["reads"])
        cause, reason = row["cause"], row["reason"]
        if local_tokens:
            cause, reason = ("both", "HBM 与外池共同恢复") if external else ("local", "HBM 复用")
        elif larger is hbm:
            cause, reason = h["cause"], h["reason"]
        attributed.append(dict(row, hbm_tokens=local_tokens, external_tokens=external,
                               computed_tokens=min(row["computed_tokens"], h["computed_tokens"]),
                               hbm_full_blocks=h["reads"], pool_full_blocks=count,
                               restored_blocks=h["reads"] + count, reads=count,
                               read_bytes=public(cost * count), cause=cause, reason=reason))
    return point, attributed
