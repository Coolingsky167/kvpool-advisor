"""Compare Mooncake's site presets with the pinned website upload JS, LRU only.

Run: python tools/mooncake_site_targets.py --data-dir PATH [--download]
Uses the four hash-checked files from crosscheck_mooncake.py --verify-js.
Requires Python 3.11+ and Node.js. No actual HBM or DRAM split is simulated here.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

from crosscheck_mooncake import B, IDS, ROOT, verify_inputs, write_csv

TARGETS = (90, 95, 99)
GIB = 1 << 30

# A single Node process shares the prefix plan and scores across all models.
# simulatePlanPolicy reports underfill explicitly. Do not replace those points
# with the no-pressure ceiling as a rendered upload curve can do.
PROGRAM = r"""
const fs = require('node:fs'), vm = require('node:vm'), assert = require('node:assert/strict');
const ctx = vm.createContext({}, {codeGeneration: {strings:false, wasm:false}});
for (const file of ['kv-cache-calculator.js', 'kv-cache-lab.js']) {
    vm.runInContext(fs.readFileSync(file, 'utf8'), ctx, {timeout:10000});
}
const {summary, points, targets, blockSize} = JSON.parse(fs.readFileSync(0, 'utf8'));
const lab = ctx.KVCacheLab;
const trace = lab.parseUploadedTrace(fs.readFileSync('r1mc.jsonl', 'utf8'), {blockSize});
const opts = {warmupFraction:0.5};
const plan = lab.buildExecutionPlan(trace, opts);
assert.equal(plan.cacheSemantics, 'prefix');
for (const key of ['warmupRequests', 'uniqueBlocks', 'totalMeasuredTokens'])
    assert.equal(plan[key], summary[key]);
assert.equal(plan.requestCount, summary.requests);
assert.equal(lab.analyzeTrace(trace, opts).ceiling.hitTokens, summary.infiniteHitTokens);
const scores = new Map();
function hits(n) {
    if (!scores.has(n)) {
        const r = lab.simulatePlanPolicy(plan, n, 'lru');
        const valid = r && r.measurementMode !== 'underfilled_at_window' && r.hitTokens != null;
        if (valid) {
            assert.equal(r.measurementMode, 'fixed_window');
            assert.equal(r.totalTokens, summary.totalMeasuredTokens);
            assert.equal(r.measurementStartRequest, summary.warmupRequests);
        }
        scores.set(n, valid ? r.hitTokens : null);
    }
    return scores.get(n);
}
const exact = (gib, bpt) => lab.cacheBlocksForGiB(gib, bpt * blockSize);
const rates = new Set();
for (const p of points) {
    rates.add(p.site_B_per_token);
    assert.equal(p.exact_blocks, exact(p.gib, p.site_B_per_token));
    hits(p.site_blocks);
    hits(p.exact_blocks);
}
// The highest capacity filled before scoring is the distinct warm prefix count.
const warm = new Set(plan.prefixNodeForEvent.subarray(0, plan.requestStarts[plan.warmupRequests])).size;
assert.notEqual(hits(warm), null);
assert.equal(hits(warm + 1), null);
// A capacity shorter than a request can interrupt insertion along that path.
// Exhaust these small capacities before applying the prefix LRU stack property.
let longest = 0, smallMax = 0, smallAt = 0;
for (let i = 0; i < plan.requestCount; i++)
    longest = Math.max(longest, plan.requestStarts[i + 1] - plan.requestStarts[i]);
for (let n = 1; n < longest; n++) {
    assert.notEqual(hits(n), null);
    if (hits(n) > smallMax) { smallMax = hits(n); smallAt = n; }
}
assert.ok(smallMax < Math.min(...Object.values(targets)));
console.error(`1..${longest - 1} blocks: maximum ${smallMax} hits at ${smallAt} blocks`);
const minima = {};
for (const [pct, needed] of Object.entries(targets)) {
    let lo = longest - 1, hi = warm;
    assert.ok(hits(hi) >= needed);
    while (hi - lo > 1) {
        const mid = Math.floor((hi + lo) / 2);
        assert.notEqual(hits(mid), null);
        if (hits(mid) >= needed) hi = mid;
        else lo = mid;
    }
    assert.ok(hits(lo) < needed && hits(hi) >= needed);
    minima[pct] = hi;
    for (const bpt of rates) {
        const gib = Math.ceil(hi * (bpt * blockSize) / (2**30));
        hits(exact(gib, bpt));
        hits(exact(gib - 1, bpt));
    }
}
console.log(JSON.stringify({scores: Object.fromEntries(scores), minima, warm}));
"""


def preset_points(data):
    meta = data["metadata"]
    ref = data["traces"]["mooncake_fast25"]
    assert ref["nativeBlockSize"] == B and meta["warmup_fraction"] == 0.5
    lru = meta["policies"].index("lru")
    official = meta["capacity_gib_values"]
    assert official == [1 << n for n in range(len(official))]
    for model in IDS:
        keys = [f"{model}|precision=bf16_fp16|indexer={index}|draft=0"
                for index in ("bf16_fp16", "")]
        key = next(k for k in keys if k in ref["settings"])
        bpt, encoded = ref["settings"][key]
        assert encoded[::2] == sorted(set(encoded[::2])) and bpt > 0
        for gib, blocks in zip(encoded[::2], encoded[1::2], strict=True):
            assert gib in official
            raw = ref["capacityResults"].get(str(blocks))
            yield dict(model=model, gib=gib, site_B_per_token=bpt, site_blocks=blocks,
                       exact_blocks=int((gib * GIB) / (bpt * B)),
                       site_hits=raw[lru] if raw else None)


def replay(folder, summary, points, targets):
    payload = dict(summary=summary, points=points, targets=targets, blockSize=B)
    raw = subprocess.check_output(
        ["node", "--v8-pool-size=1", "--max-old-space-size=384", "-e", PROGRAM],
        input=json.dumps(payload), text=True, cwd=folder, timeout=600)
    result = json.loads(raw)
    scores = {int(k): v for k, v in result["scores"].items()}
    for p in points:
        mapped, exact = scores[p["site_blocks"]], scores[p["exact_blocks"]]
        status = "ok"
        if p["site_hits"] is None:
            status = "null_site"
        elif mapped is None or exact is None:
            status = "underfilled_or_null_js"
        p.update(js_mapped_hits=mapped, js_exact_hits=exact, status=status)
    return scores, {int(k): v for k, v in result["minima"].items()}, result["warm"]


def boundaries(model, group, targets, summary, scores, minima):
    """Compare all three curves on identical usable preset points, then refine."""
    bpt = group[0]["site_B_per_token"]
    for pct, needed in targets.items():
        def first(field):
            return next(i for i, p in enumerate(group) if p[field] >= needed)

        i = first("site_hits")
        assert i > 0
        current, prev = group[i], group[i-1]
        n = minima[pct]
        gib = math.ceil(n * (bpt * B) / GIB)
        blocks, previous = [int(g * GIB / (bpt * B)) for g in (gib, gib - 1)]
        assert previous < n <= blocks
        assert scores[previous] < needed <= scores[blocks]
        assert scores[n-1] < needed <= scores[n]
        yield dict(model=model, target_pct=pct,
                   site_grid_gib=current["gib"], site_grid_hits=current["site_hits"],
                   site_prev_grid_gib=prev["gib"], site_prev_grid_hits=prev["site_hits"],
                   js_mapped_grid_gib=group[first("js_mapped_hits")]["gib"],
                   js_exact_grid_gib=group[first("js_exact_hits")]["gib"],
                   js_gib=gib, js_hits=scores[blocks], js_prev_gib=gib-1, js_prev_hits=scores[previous],
                   js_blocks=blocks, js_prev_blocks=previous, js_min_blocks=n,
                   js_min_hits=scores[n], js_min_prev_hits=scores[n-1], required_hits=needed,
                   ceiling_hits=summary["infiniteHitTokens"], measured_tokens=summary["totalMeasuredTokens"],
                   site_B_per_token=bpt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned inputs")
    parser.add_argument("--out", type=Path, default=ROOT / "examples")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Checks require a Python interpreter without -O")
    folder = args.data_dir.resolve()
    verify_inputs(folder, args.download, verify_js=True)
    data = json.loads((folder / "pre-live.json").read_bytes())
    summary = data["traces"]["mooncake_fast25"]["summary"]
    targets = {pct: (summary["infiniteHitTokens"] * pct + 99) // 100 for pct in TARGETS}
    points = list(preset_points(data))
    scores, minima, warm = replay(folder, summary, points, targets)
    finite = [p for p in points if p["status"] == "ok"]
    rows = []
    for model in IDS:
        group = [p for p in finite if p["model"] == model]
        rows.extend(boundaries(model, group, targets, summary, scores, minima))
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "mooncake-site-targets.csv", rows)
    write_csv(args.out / "mooncake-site-points.csv", points)
    print(f"{len(finite)}/{len(points)} usable preset points, {warm} distinct warm blocks")
    print("Minimum blocks by target:", minima)
    for mode in ("mapped", "exact"):
        matches = sum(p[f"js_{mode}_hits"] == p["site_hits"] for p in finite)
        same = sum(r[f"js_{mode}_grid_gib"] == r["site_grid_gib"] for r in rows)
        print(f"{mode}: {matches}/{len(finite)} identical hits, {same}/{len(rows)} same grid crossing")


if __name__ == "__main__":
    main()
