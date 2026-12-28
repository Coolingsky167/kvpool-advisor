"""Verify shared-pool deployment recommendations via the public Python planner.

Run from the repository with python -B tools/check_pc90_deployment.py --workers 4.
Each backend starts with a complete 1-GiB sweep for each original PC90 input.
Deployment variants then rerun the region spanning all predicted first hits,
plus their current capacities. All goals after the first use cache_only=True.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import ReplayCache

DATA = ROOT / "examples" / "qwen38-pc90"
OUT = DATA / "v1.5"
TOKENS = 128 * 131072
COUNTERS = ("external_tokens", "reads", "writes", "evictions", "failures", "steps", "probes")


def check(actual, expected, context):
    if actual != expected:
        raise AssertionError(f"{context} expected {expected!r}, got {actual!r}")


def counters(point):
    result = {key: point[key] for key in COUNTERS}
    for key in ("writes", "evictions", "failures"):
        result[f"warmup_{key}"] = point.get("warmup", {}).get(key, 0)
    return result


def check_legacy(groups, warm, points):
    with (DATA / "concurrent.csv").open(encoding="utf-8-sig", newline="") as stream:
        baseline = {int(row["dram_gib"]): row for row in csv.DictReader(stream)
                    if row["scheduler"] == "concurrent" and int(row["prefix_num"]) == groups
                    and row["prefix_test"] == str(warm)}
    check(list(points), list(baseline), ("V1.3 grid", groups, warm))
    for gib, point in points.items():
        actual = counters(point)
        check(actual, {key: int(baseline[gib][key]) for key in actual}, ("V1.3", groups, warm, gib))
        check(str(point["feasible"]), baseline[gib]["feasible"], ("V1.3 feasible", groups, warm, gib))


def first(points, n, goal):
    # Recount using only raw measurements, not the recommendation or its rounded percentage.
    for gib, p in points.items():
        if gib % n or p["blocked"] or p.get("underfilled") or p["failures"] or p.get("warmup", {}).get("failures"):
            continue
        if 100 * p["external_tokens"] >= Fraction(str(goal)) * TOKENS:
            return gib
    return None


def pct(point):
    return round(point["external_tokens"] * 100 / TOKENS, 8)


def verify_case(task):
    backend, scenario = task
    scenario = deepcopy(scenario)
    load = scenario["workload"]
    groups, warm = load["prefix_num"], load["prefix_test"]
    key = (backend, groups, warm)
    check((load["concurrency"], load["input_len"], load["data_num"], load["repeat_rate"]),
          (32, 131072, 128, 0.9), key)
    check((scenario["catalog"]["id"], scenario["deployment"]["block_alignment"],
           scenario["deployment"]["max_batched_tokens"]), ("qwen3.8-flash-next", 1792, 8192), key)
    opts = scenario["replay"]
    check((opts["scheduler"], opts["hbm_enabled"], opts["grid_mode"]), ("concurrent", False, "exact"), key)
    check((opts["hbm_gib"], opts["high_pct"], opts["low_pct"], scenario["capacity"]["step_gib"]),
          (44, 90, 80, 1), key)
    opts.update(backend=backend, external_target_pct=88)
    if backend == "mooncake":
        opts.pop("low_pct")
    initial = plan(scenario)["replay"]
    check(initial["sampled"], False, key)
    points = {p["gib"]: p for p in initial["points"]}
    check(list(points), list(range(1, len(points) + 1)), key)
    if backend == "memcache":
        check_legacy(groups, warm, points)
    for gib, point in points.items():
        check((point["tokens"], point["hbm_tokens"], point["computed_tokens"] + point["external_tokens"]),
              (TOKENS, 0, TOKENS), (key, gib))
    check(initial["selected_gib"], first(points, 1, 88), key)
    goals = (88, 90) if groups == 1 else (88, 81.82, 85, 88.87, 90) if warm else (88, 65)
    expected = {(n, goal): first(points, n, goal) for n in range(1, 5) for goal in goals}
    hits = [gib for gib in expected.values() if gib is not None]
    if not hits:
        raise AssertionError(f"No reachable positive test target in {key}")
    low, high = max(1, min(hits) - 4), max(hits) + 4
    opts.update(min_gib=low, max_gib=high)
    metadata = dict(backend=backend, revision=initial["backend"]["revision"], prefix_num=groups, prefix_test=warm)
    curve = [dict(**metadata, total_gib=gib, **counters(p), external_pct=pct(p), feasible=p["feasible"])
             for gib, p in points.items()]
    results, by_total = [], {gib: counters(p) for gib, p in points.items()}

    for mode in ("standalone", "in_process"):
        scenario["deployment"]["local_service_mode"] = mode
        for n in range(1, 5):
            # 192 is a common multiple of all service counts. Include the historical
            # 128-GiB comparison wherever deployable and the fixed 64-GiB/instance series.
            totals = {192, 64 * n}
            if 128 % n == 0:
                totals.add(128)
            for total in sorted(totals):
                scenario["capacity"].update(services=n, current_gib=total // n)
                cache = ReplayCache()
                for i, goal in enumerate(goals):
                    opts["external_target_pct"] = goal
                    context = (*key, mode, n, total, goal)
                    report = plan(scenario, replay_cache=cache, cache_only=bool(i))
                    check(report["deployment"]["local_service_mode"], mode, context)
                    r = report["replay"]
                    check(r["backend"], initial["backend"], context)
                    current, dist = r["current"], r["distribution"]
                    check((current["gib"], dist["current_total_gib"], dist["step_total_gib"]),
                          (total, total, n), context)
                    check(counters(current), by_total.setdefault(total, counters(current)), context)
                    window = {p["gib"]: p for p in r["points"]}
                    if not i:
                        check(list(window), list(range(low, high + 1)), context)
                        for gib, p in window.items():
                            check(counters(p), by_total.setdefault(gib, counters(p)), (context, gib))
                            check(p["aligned"], gib % n == 0, (context, gib))
                    selected = expected[n, goal]
                    each = None if selected is None else selected // n
                    extra = None if selected is None else max(0, selected - total)
                    check(r["capacity_overview"]["verdict"], "met" if selected else "unreachable", context)
                    check((r["selected_gib"], dist["selected_each_gib"], dist["extra_total_gib"]),
                          (selected, each, extra), context)
                    check(dist["reference_first_gib"], expected[1, goal], context)
                    check(dist["extra_each_gib"], None if extra is None else extra // n, context)
                    check(r["trace_gib"], selected or total, context)
                    focus = window[selected] if selected else current
                    check(sum(row["external_tokens"] for row in r["trace"]), focus["external_tokens"], context)
                    results.append(dict(
                        **metadata, mode=mode, services=n, current_each_gib=total // n, current_total_gib=total,
                        current_pct=pct(current), current_evictions=current["evictions"],
                        target_pct=goal, verdict=r["capacity_overview"]["verdict"],
                        reference_first_gib=dist["reference_first_gib"], selected_total_gib=r["selected_gib"],
                        selected_each_gib=dist["selected_each_gib"], extra_total_gib=dist["extra_total_gib"],
                        selected_pct=pct(focus) if selected else None, infinite_pct=pct(r["reference"]),
                        sweep_max_gib=len(points), window_low_gib=low, window_high_gib=high))
    print(key, f"{len(points)} single-instance points, {low}..{high} GiB checks, {len(results)} rows", flush=True)
    return curve, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    samples = json.loads((DATA / "concurrent.json").read_text(encoding="utf-8-sig"))
    check(sorted((s["workload"]["prefix_num"], s["workload"]["prefix_test"]) for s in samples),
          [(1, False), (1, True), (32, False), (32, True)], "PC90 coverage")
    tasks = [(backend, s) for backend in ("memcache", "mooncake") for s in samples]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        verified = list(pool.map(verify_case, tasks))
    OUT.mkdir(exist_ok=True)
    for i, name in enumerate(("curves.csv", "deployments.csv")):
        rows = [row for task in verified for row in task[i]]
        with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(OUT / name, len(rows))


if __name__ == "__main__":
    main()
