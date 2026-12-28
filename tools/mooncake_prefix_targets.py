"""Exact single-tier Mooncake prefix LRU targets on the reference trace.

Run with python -B tools/mooncake_prefix_targets.py --data-dir <pinned-inputs>.
No downloads or changes to the application. Capacities here are for one ideal
cache at the website's projected bytes/token, not MemCache DRAM recommendations.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import OrderedDict
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate
from pathlib import Path

from crosscheck_mooncake import (
    B, IDS, ROOT, decoder_bytes, model_config, read_inputs, score_prefix,
    verify_inputs, write_csv,
)

TARGETS = (90, 95, 99)
GIB = 1 << 30


def stack_curve(paths, warm, nodes):
    """Independent hit count for every capacity fitting the longest request.

    List all previously seen nodes in descending last-request order, breaking
    ties by increasing depth. Every ancestor precedes its descendants. A
    request moves its entire path to the front, preserving other nodes' order.
    The last resident outside the protected path is a leaf and it is the
    oldest such leaf (two leaves cannot share a last request). Thus LRU evicts
    from the end, retaining exactly the first C entries for capacity C.
    Inclusion implies monotone hits. This does not cover the two-tier engine.

    A Fenwick tree counts occupied positions in that ordering. Score all
    depths at their ranks *before* moving the path. A partial last block
    contributes only its actual tokens. Cumulative counts give the curve.
    """
    pos = sum(len(path) for _, path in paths)
    tree = [0] * (pos + 1)
    last = [0] * nodes
    weights = [0] * nodes

    def add(i, delta):
        while i < len(tree):
            tree[i] += delta
            i += i & -i

    for request, (size, path) in enumerate(paths):
        if request >= warm:
            for depth, node in enumerate(path):
                i = last[node]
                if not i:
                    break
                rank = 0
                while i:
                    rank += tree[i]
                    i -= i & -i
                weights[rank] += min(B, size - depth * B)
        for node in reversed(path):
            if last[node]:
                add(last[node], -1)
            last[node] = pos
            add(pos, 1)
            pos -= 1
    return list(accumulate(weights))


def small_cache_hits(paths, warm, capacity):
    """Check website rows where a request can exceed the entire cache.

    The reference JS protects only nodes already present on entry. During
    overflow it evicts the just-inserted leaf once older off-path leaves are
    exhausted, then stops because the next node's parent is missing. A fully
    protected cache stays full. In either case this is a prefix of the same
    ordering, dominated by a cache fitting the longest path.
    """
    cache = OrderedDict()
    hits = 0
    for i, (size, path) in enumerate(paths):
        matched = 0
        for node in path:
            if node not in cache:
                break
            matched += 1
        if i >= warm:
            hits += min(size, matched * B)
        if len(path) > capacity:
            keep = capacity if matched == capacity else capacity - 1
            cache = OrderedDict.fromkeys(reversed(path[:keep]))
        else:
            for node in reversed(path):
                cache.pop(node, None)
                cache[node] = None
            while len(cache) > capacity:
                cache.popitem(last=False)
    return hits


def first_pass(score, lo, hi, goal):
    assert score(lo) < goal <= score(hi)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if score(mid) >= goal:
            hi = mid
        else:
            lo = mid
    assert score(hi - 1) < goal <= score(hi)
    return hi


def check_exports(points, rows):
    """Compare independently computed values with the website JS export."""
    def compare(filename, expected):
        with (ROOT / "examples" / filename).open(encoding="utf-8-sig", newline="") as stream:
            for row, sample in zip(csv.DictReader(stream), expected, strict=True):
                for field, value in sample.items():
                    if isinstance(value, float):
                        assert abs(float(row[field]) - value) < 1e-8
                    else:
                        text = "" if value is None else str(value)
                        assert row[field] == text, (filename, row["model"], field, row[field], value)

    compare("mooncake-site-points.csv", points)
    fields = {
        "model": "model", "target_pct": "target_pct", "site_grid_gib": "site_gib",
        "site_grid_hits": "site_hits", "site_prev_grid_gib": "site_prev_gib",
        "site_prev_grid_hits": "site_prev_hits", "js_mapped_grid_gib": "mapped_grid_gib",
        "js_exact_grid_gib": "exact_grid_gib", "js_gib": "prefix_gib", "js_hits": "prefix_hits",
        "js_prev_gib": "prev_gib", "js_prev_hits": "prev_hits", "js_blocks": "prefix_blocks",
        "js_prev_blocks": "prev_blocks", "js_min_blocks": "min_blocks",
        "js_min_hits": "min_block_hits", "js_min_prev_hits": "prev_block_hits",
        "required_hits": "required_hits", "ceiling_hits": "ceiling_hits",
        "measured_tokens": "measured_tokens", "site_B_per_token": "projected_B_per_token",
    }
    compare("mooncake-site-targets.csv", ({k: row[v] for k, v in fields.items()} for row in rows))
    print(f"Both website exports verified: {len(points)} table points and {len(rows)} target pairs.")


def audit(folder, check_site=False):
    verify_inputs(folder, download=False)
    ref, idx, warm, total, longest, avg, parents, paths, _ = read_inputs(folder)
    largest = max(len(path) for _, path in paths)
    filled = len({k for _, path in paths[:warm] for k in path})
    curve = stack_curve(paths, warm, len(parents))
    assert curve[-1] == ref["summary"]["infiniteHitTokens"] == 57_630_302
    assert ref["nativeBlockSize"] == B

    @lru_cache(maxsize=None)
    def score(blocks):
        assert largest <= blocks <= filled
        _, hits = score_prefix((folder, blocks))
        assert hits == curve[blocks], (blocks, hits, curve[blocks])
        return hits

    @lru_cache(maxsize=None)
    def table_score(blocks):
        if blocks > filled:
            return None  # Website's upload JS leaves underfilled points blank.
        assert blocks > 0
        return curve[blocks] if blocks >= largest else small_cache_hits(paths, warm, blocks)

    targets = {}
    for pct in TARGETS:
        goal = (curve[-1] * pct + 99) // 100
        blocks = first_pass(score, largest, filled, goal)
        targets[pct] = goal, blocks
        print(f"{pct}%: {blocks:,} blocks, hits {score(blocks-1):,} < {goal:,} <= {score(blocks):,}")

    rows, points = [], []
    for model in IDS:
        profile, cat, _, _, _, bpt, key = model_config(model, avg, longest)
        parts = decoder_bytes(profile, cat, avg)
        cost = Fraction((parts["kv"] + parts["index"] + parts["window"]) * B, avg)
        site_bpt, pairs = ref["settings"][key]
        assert float(cost / B) == bpt == site_bpt
        site = []
        for gib, capacity in sorted(zip(pairs[::2], pairs[1::2], strict=True)):
            hits = ref["capacityResults"][str(capacity)][idx]
            exact = gib * GIB // cost
            mapped_hits, exact_hits = table_score(capacity), table_score(exact)
            valid = mapped_hits is not None and exact_hits is not None
            points.append(dict(model=model, gib=gib, site_B_per_token=bpt, site_blocks=capacity,
                               exact_blocks=exact, site_hits=hits, js_mapped_hits=mapped_hits,
                               js_exact_hits=exact_hits, status="ok" if valid else "underfilled_or_null_js"))
            if valid:
                site.append((gib, capacity, hits))

        for pct, (goal, blocks) in targets.items():
            gib = math.ceil(blocks * cost / GIB)
            cap, prev = gib * GIB // cost, (gib - 1) * GIB // cost
            assert prev < blocks <= cap and score(prev) < goal <= score(cap)
            i = next(i for i, (_, _, hits) in enumerate(site) if hits >= goal)
            assert i > 0 and site[i-1][2] < goal
            sg, sc, sh = site[i]
            pg, pc, ph = site[i-1]
            mapped_grid = next(g for g, c, _ in site if table_score(c) >= goal)
            exact_grid = next(g for g, _, _ in site if table_score(g * GIB // cost) >= goal)
            rows.append(dict(
                model=model, target_pct=pct, prefix_gib=gib,
                prefix_blocks=cap, prefix_hits=score(cap), prefix_hit_pct=100*score(cap)/total,
                prev_gib=gib-1, prev_blocks=prev, prev_hits=score(prev),
                min_blocks=blocks, min_block_hits=score(blocks), prev_block_hits=score(blocks-1),
                required_hits=goal, ceiling_hits=curve[-1], measured_tokens=total,
                projected_B_per_token=bpt, min_capacity_gib=float(blocks * cost / GIB),
                site_gib=sg, site_blocks=sc, site_hits=sh,
                site_prev_gib=pg, site_prev_blocks=pc, site_prev_hits=ph,
                site_exact_blocks=sg * GIB // cost, site_minus_prefix_gib=sg-gib,
                mapped_grid_gib=mapped_grid, exact_grid_gib=exact_grid,
            ))
    valid = [p for p in points if p["status"] == "ok"]
    for key in ("js_mapped_hits", "js_exact_hits"):
        matches = sum(p["site_hits"] == p[key] for p in valid)
        print(f"{key}: {matches}/{len(valid)} matched the precomputed table.")
    print(f"{len(points)-len(valid)} underfilled, {score.cache_info().currsize} heap replays.")
    if check_site:
        check_exports(points, rows)
    return rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable validation.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--check-site", action="store_true", help="Verify both website CSV exports")
    args = parser.parse_args()
    write_csv(ROOT / "examples/mooncake-prefix-targets.csv", audit(args.data_dir.resolve(), args.check_site))
