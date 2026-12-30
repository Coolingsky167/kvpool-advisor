"""Offline BF16 GDN and automatically aligned QSA block sweep for the PC90 report."""
from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/qwen38-pc90"
BASELINE = DATA / "v1.6.2"
sys.path.insert(0, str(ROOT / "src"))

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.catalog_layout import infer_qsa_block
from kvpool_advisor.planner import plan
from kvpool_advisor.recommendation import deployment_size
from kvpool_advisor.trace import synthetic_trace

TOKENS = 128 * 131072


def scenario_for(source, tp, pp):
    scenario = deepcopy(source)
    selection = scenario["catalog"]
    selection["recurrent"] = "bf16_fp16"
    block = infer_qsa_block(get_profile(selection["id"]), selection, tp)
    assert block == (512 if tp == 4 else 896)
    scenario["deployment"].update(tp=tp, pp=pp, block_alignment=block, local_service_mode="standalone")
    scenario["capacity"].update(current_gib=200)
    scenario["replay"].update(external_target_pct=88, grid_mode="exact", backend="memcache")
    return scenario


def run_case(case):
    source, tp, pp, check = case
    scenario = scenario_for(source, tp, pp)
    load = scenario["workload"]
    g, warm = load["prefix_num"], load["prefix_test"]
    block = scenario["deployment"]["block_alignment"]
    stop = 224 if g == 32 else 12
    batch = 12 if (tp, pp) == (4, 2) else 22 if tp == 4 else 32
    points = {}
    for i in range(1, stop + 1, batch):
        scenario["replay"].update(min_gib=i, max_gib=min(i + batch - 1, stop))
        result = plan(scenario)
        replay = result["replay"]
        assert not replay["sampled"]
        assert result["layout"]["qsa_alignment_ok"]
        points.update((p["gib"], p) for p in replay["points"])
    assert sorted(points) == list(range(1, stop + 1))
    reference = replay["reference"]
    assert reference["tokens"] == TOKENS and not reference["hbm_tokens"]
    if warm:
        assert reference["external_tokens"] == 128 * (117964 // block) * block
    first = next((gib for gib, p in points.items() if p["meets"]), None)
    recommended = None
    if first is not None:
        size = deployment_size(list(points.values()), points[first], replay["distribution"], empty_stage=pp == 2)
        recommended = size["gib"]
        assert points[recommended]["meets"] and recommended >= first
    current = replay["current"]
    assert current["gib"] == 200
    if g == 32 and warm and (tp, pp) == (4, 1):
        assert current["external_tokens"] == 15073280 and not current["evictions"]
        assert not current["warmup"]["evictions"] and not current["failures"]
        assert reference["peak_bytes"] * 10 <= 9 * 200 * 2**30
    if check:
        scenario["replay"].update(grid_mode="auto", min_gib=None, max_gib=None)
        auto = plan(scenario)["replay"]
        assert auto["current"]["external_tokens"] == current["external_tokens"]
        assert auto["reference"]["peak_bytes"] == reference["peak_bytes"]
        rec = auto["capacity_overview"]["recommendation"]
        assert (auto["selected_gib"], rec and rec["gib"]) == (first, recommended), (
            g, warm, tp, pp, auto["selected_gib"], rec, first, recommended)
    key = f"{g}-{int(warm)}-{pp}-{tp}"
    if g == 1:
        points[200] = current
    summary = dict(groups=g, warm=warm, tp=tp, pp=pp, block=block, reference_hits=reference["external_tokens"],
                   reference_bytes=reference["peak_bytes"], placeholder_bytes=reference.get("placeholder_bytes", 0),
                   first_gib=first, recommended_gib=recommended, hits_200=current["external_tokens"],
                   evictions_200=current["evictions"], failures_200=current["failures"])
    details = []
    for gib, p in points.items():
        w = p.get("warmup", {})
        failures = p["failures"] + w.get("failures", 0)
        assert p["tokens"] == TOKENS and p["hbm_tokens"] == 0
        assert p["meets"] == (100 * p["external_tokens"] >= 88 * TOKENS and failures == 0 and p["feasible"])
        details.append(dict(case=key, gib=gib, external_tokens=p["external_tokens"], writes=p["writes"],
                            evictions=p["evictions"], failures=failures, warmup_writes=w.get("writes", 0),
                            warmup_evictions=w.get("evictions", 0), peak_bytes=p["peak_bytes"]))
    curve = dict(first=first, recommended=recommended, block=block, extra=summary["placeholder_bytes"],
                 reference=summary["reference_hits"], peak=summary["reference_bytes"],
                 hits=[p["external_tokens"] for p in details],
                 failed=[i for i, p in enumerate(details) if p["failures"]])
    return key, curve, summary, details


def csv_text(rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def run_order(case):
    """只改变每批 32 条正式请求的次序，预热、组别分布和请求本身不变。"""
    source, seed = case
    scenario = scenario_for(source, tp=4, pp=1)

    def reordered(*args):
        requests = synthetic_trace(*args)
        rng = Random(seed)
        return tuple(r for i in range(0, len(requests), 32) for r in rng.sample(requests[i:i+32], 32))

    counts = {"seed": seed}
    with patch("kvpool_advisor.replay_planner.synthetic_trace", reordered):
        for gib in (165, 168, 176, 184, 192, 198):
            scenario["replay"].update(min_gib=gib, max_gib=gib)
            replay = plan(scenario)["replay"]
            point, = replay["points"]
            assert point["tokens"] == TOKENS and not point["failures"] and not point["warmup"]["failures"]
            counts[f"hits_{gib}"] = point["external_tokens"]
        assert replay["current"]["external_tokens"] == 15073280
        counts["hits_200"] = replay["current"]["external_tokens"]
    return counts


def main():
    if not __debug__:
        raise SystemExit("Validation requires assertions. Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    parser.add_argument("--order", action="store_true", help="Only test within-wave order sensitivity")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--check", action="store_true")
    destination.add_argument("--output", type=Path)
    args = parser.parse_args()
    examples = json.loads((DATA / "concurrent.json").read_text(encoding="utf-8"))
    if args.order:
        source, = [s for s in examples if s["workload"]["prefix_num"] == 32 and s["workload"]["prefix_test"]]
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            rows = list(executor.map(run_order, product([source], range(1024, 1056))))
        name = "bf16-order.csv"
        if args.check:
            assert (BASELINE / name).read_text("utf-8") == csv_text(rows)
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / name).write_text(csv_text(rows), encoding="utf-8", newline="\n")
        for key in list(rows[0])[1:]:
            rates = [row[key] * 100 / TOKENS for row in rows]
            print(key, f"{min(rates):.4f}–{max(rates):.4f}%", sum(r >= 88 for r in rates), "/", len(rates))
        return
    cases = product(examples, [4, 2, 1], [2, 1], [args.check])
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(run_case, cases))
    chart = {key: curve for key, curve, _, _ in results}
    details = [row for _, _, _, rows in results for row in rows]
    assert len(chart) == 24 and len(details) == 2844
    files = {"bf16.js": "const BF16 = " + json.dumps(chart, separators=(",", ":")) + ";\n",
             "bf16-summary.csv": csv_text([row for _, _, row, _ in results]),
             "bf16-curve.csv": csv_text(details)}
    for filename, data in files.items():
        if args.check:
            assert (BASELINE / filename).read_text(encoding="utf-8") == data, filename
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / filename).write_text(data, encoding="utf-8", newline="\n")
    print(f"{'Verified' if args.check else 'Generated'} {len(chart)} BF16 cases and {len(details)} points.")


if __name__ == "__main__":
    main()
