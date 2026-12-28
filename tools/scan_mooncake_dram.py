"""Exhaustive integer GiB scan of the DRAM tier, using the original HBM replay.

For the fixed trace and the 20 verified layouts only. Run alongside the
crosscheck_mooncake.py audit. Requires Python 3.11+ and Node.js.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from crosscheck_mooncake import (B, STEP, ROOT, IDS, HBM, Dram, model_config,
                                read_inputs, run_trace, verify_inputs, write_csv)
from kvpool_advisor.replay_policy import FullPolicy
from dataclasses import replace

PCTS = (90, 95, 99)
GIB = 1 << 30
LOOKAHEAD = 128
SITE = 57630302


def ceil_div(x, y):
    return (x + y - 1) // y


def target(base, pct):
    return ceil_div(base*pct, 100)


def evaluate(task):
    folder, name, mode = task
    ref, _, warm, total, longest, avg, parents, paths, requests = read_inputs(folder)
    _, _, layout, policy, slots, _, _ = model_config(name, avg, longest)
    high, low = 900, 800
    if mode == "main_only":
        policy = FullPolicy(B, policy.full_bytes, STEP // B)
    elif mode == "tiny_snapshot":
        policy = replace(policy, state_bytes=(4096,))
    elif mode == "near_full":
        high, low = 999, 998
    else:
        assert mode == "base"
    assert ref["summary"]["infiniteHitTokens"] == SITE
    assert not policy.tail_extra and not policy.workspace and policy.chunk_blocks == 8
    assert len(policy.state_bytes) <= 1 and B == 512
    assert all(x % 4096 == 0 for x in (policy.full_bytes, *policy.state_bytes))
    unbounded, rows = run_trace(requests, policy, slots, Dram(None), detail=True)
    local = [r["hbm_tokens"]//B for r in rows]
    h = sum(local[warm:])*B
    e = sum(r["external_tokens"] for r in rows[warm:])
    # With "boundaries", only the final snapshot of each request survives in
    # HBM. All full pages are installed in order whether fetched or computed.
    # Every partial tail overlaps the final state with a working state (2 widths).
    # For an aligned prompt, >=2 steps or a local hit enforces the same peak
    # regardless of the number of remote hits. Check the only short exceptions.
    if policy.state_bytes:
        assert not policy.keep_intermediate and policy.mode == "fixed"
        assert policy.tail_widths == policy.state_widths
        assert all(q.tokens % B or len(q.keys) > 8 or lh > 0
                   for q, lh in zip(requests, local, strict=True))
        assert max(len(q.keys) for q in requests) + 1 + 3*sum(policy.state_widths) < slots
        _, cold = run_trace(requests, policy, slots, Dram(0), detail=True)
        assert [r["hbm_tokens"]//B for r in cold] == local
        del cold
    assert unbounded["failures"] == unbounded["evictions"] == 0
    assert h+e == (57095680 if policy.state_bytes else 57593344)
    del rows
    starts, ids, limit = [0], [], []
    for q in requests:
        limit.append(starts[-1]+(q.tokens-1)//B)
        ids.extend(q.keys)
        starts.append(len(ids))
    stop = max(target(e, 99), target(SITE, 99) - h, target(h+e, 99) - h)
    checkpoints = [20, 84, 212]
    upper = ceil_div(unbounded["used_bytes"]*1000, high*GIB)
    arg = dict(full=policy.full_bytes//4096, state=sum(policy.state_bytes)//4096,
               warm=warm, high=high, low=low, upper=upper, goal=stop,
               window=upper if mode == "base" else LOOKAHEAD,
               targets=checkpoints, offsets=starts, ids=ids, split=len(parents),
               limit=limit, local=local)
    result = json.loads(subprocess.check_output(
        ["node", str(Path(__file__).with_name("scan_mooncake_dram.cjs"))],
        input=json.dumps(arg).encode(), timeout=900))
    curve = result["rows"]
    seen = {g: (hits, failures) for g, hits, failures in curve + result["extra"]}
    if mode == "base":
        with (ROOT/"examples"/"mooncake-20.csv").open(encoding="utf-8-sig") as f:
            check = [r for r in csv.DictReader(f) if r["model"] == name]
        assert len(check) == 4
        for r in check:
            assert h == int(r["hbm_hits"])
            if r["dram_gib"] != "inf":
                assert seen[int(r["dram_gib"])] == (int(r["dram_hits"]), 0)
    assert any(not bad and hits >= stop for g, hits, bad in curve)
    assert all(g == i for i, (g, hits, bad) in enumerate(curve, 1))
    if mode == "base":
        # Beyond this point even the entire deduplicated unbounded footprint
        # fits below the high watermark, so the curve is constant.
        assert curve[-1] == [upper, e, 0]

    def permanent(needed):
        if mode != "base":
            return None
        return 1 + max((g for g, x, bad in curve if bad or x < needed), default=0)

    def select(needed):
        # The reduced main-only control can already meet 90% from HBM alone.
        if needed <= 0:
            return 0, 0, 0, 0, 0
        g = next(g for g, x, bad in curve if not bad and x >= needed)
        x, bad = seen[g]
        before = seen[g-1][0] if g > 1 else 0
        assert before < needed <= x and not bad
        following = curve[g:g+LOOKAHEAD]
        later_misses = sum(x2 < needed or bad2 > 0 for _, x2, bad2 in following)
        consecutive = next((k for k, _, _ in curve[g-1:] if k+15 <= len(curve) and
                            all(x2 >= needed and not bad2 for _, x2, bad2 in curve[k-1:k+15])), None)
        return g, x, before, later_misses, consecutive
    out = []
    for pct in PCTS:
        g, x, before, dips, steady = select(target(h+e, pct) - h)
        eg, ex, eb, edips, esteady = select(target(e, pct))
        sg, sx, sb, sdips, ssteady = select(target(SITE, pct) - h)
        out.append(dict(model=name, target_pct=pct, variant=mode, hbm_gib=HBM,
                        hbm_hits=h, max_external_hits=e, max_engine_hits=h+e,
                        dram_gib=g, total_gib=g+HBM, engine_hits=h+x, prev_hits=h+before,
                        engine_reuse_pct=100*(h+x)/total, engine_retention_pct=100*(h+x)/(h+e),
                        dips_next_128=dips, first_16_gib=steady,
                        stable_dram_gib=permanent(target(h+e, pct)-h),
                        external_dram_gib=eg, external_hits=ex, external_prev_hits=eb,
                        external_retention_pct=100*ex/e, external_dips_next_128=edips,
                        external_first_16_gib=esteady,
                        external_stable_dram_gib=permanent(target(e,pct)),
                        common_dram_gib=sg, common_total_gib=sg+HBM, common_hits=h+sx,
                        common_prev_hits=h+sb, common_dips_next_128=sdips,
                        common_first_16_gib=ssteady,
                        common_stable_dram_gib=permanent(target(SITE,pct)-h),
                        full_B=policy.full_bytes, snapshot_B=sum(policy.state_bytes),
                        high_pct=high/10, low_pct=low/10, scan_end_gib=len(curve),
                        invalid_gib=sum(bad > 0 for _, _, bad in curve)))
    return out, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT/"examples")
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    assert args.jobs > 0
    if not __debug__:
        raise RuntimeError("Checks require Python without -O")
    folder = args.data_dir.resolve()
    verify_inputs(folder, False)
    args.out.mkdir(parents=True, exist_ok=True)
    # Identical reference geometry is shared only after checking the full layout.
    ref, _, _, _, longest, avg, _, _, _ = read_inputs(folder)
    geometry = {}
    for model in IDS:
        _, _, _, pol, slots, _, _ = model_config(model, avg, longest)
        geometry.setdefault((pol, slots), []).append(model)
    todo = []
    for (pol, slots), models in geometry.items():
        if not args.controls:
            todo.append((folder, models[0], "base"))
        elif pol.state_bytes:
            todo.extend((folder, models[0], m) for m in ("main_only", "tiny_snapshot"))
        elif models[0] in ("deepseek-r1", "llama-3.1-70b"):
            todo.append((folder, models[0], "near_full"))
    weights = {v[0]: pol.full_bytes*5+sum(pol.state_bytes)
               for (pol, _), v in geometry.items()}
    todo.sort(key=lambda t: -weights[t[1]])
    stem = "mooncake-tier-controls" if args.controls else "mooncake-tier-targets"
    groups = {v[0]: v for v in geometry.values()}
    results = []
    with ProcessPoolExecutor(args.jobs) as executor, (args.out / (stem+"-curves.csv")).open(
            "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model_or_group", "variant", "dram_gib", "dram_hits", "all_write_failures"])
        for job, (out, curve) in zip(todo, executor.map(evaluate, todo), strict=True):
            _, model, mode = job
            family = [model] if args.controls else groups[model]
            results.extend(dict(r, model=k) for k in family for r in out)
            identity = "|".join(family)
            writer.writerows((identity, mode, *p) for p in curve)
            print(model, mode, "DRAM", [r["dram_gib"] for r in out],
                  "external", [r["external_dram_gib"] for r in out], "scanned", len(curve), flush=True)
    results.sort(key=lambda r: (IDS.index(r["model"]), r["variant"], r["target_pct"]))
    write_csv(args.out / (stem+".csv"), results)


if __name__ == "__main__":
    main()
