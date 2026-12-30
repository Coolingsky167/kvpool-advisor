"""Reproduce TP / PP and physical cache-group sensitivity with fixed PC90 inputs."""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvpool_advisor.planner import plan
from kvpool_advisor.recommendation import deployment_size

DATA = ROOT / "examples/qwen38-pc90"
BASELINE = DATA / "v1.6.2"


@lru_cache(maxsize=2)
def paired_results(pp):
    filename = "memcache-before-after.csv" if pp == 1 else "memcache-before-after-pp2.csv"
    with (DATA / "v1.6.1" / filename).open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    keyed = {(int(r["groups"]), r["warm"] == "True", int(r["tp"]), int(r["gib"])): r for r in rows}
    assert len(rows) == len(keyed) == 1590
    return keyed


def comparison_data(rows, pairs):
    """Portable numeric data for the offline chart. PP1 was verified unchanged."""
    cases = {}
    previous = paired_results(1)
    after = {(int(p["groups"]), str(p["warm"]) == "True", int(p["tp"]), int(p["gib"])): p for p in pairs}
    for row in rows:
        if row["backend"] != "memcache":
            continue
        g, tp, pp = (int(row[k]) for k in ("groups", "tp", "pp"))
        warm = str(row["warm"]) == "True"
        caps = list(range(1, int(row["scanned"]) + 1))
        if g == 1:
            caps.append(128)
        points = [(previous if pp == 1 else after)[g, warm, tp, gib] for gib in caps]
        assert all(int(p["tokens"]) == 128 * 131072 for p in points)
        cases[f"{g}-{int(warm)}-{pp}-{tp}"] = dict(
            first=int(row["first_gib"]) if row["first_gib"] else None,
            oldFirst=int(row["before_first_gib"]) if row["before_first_gib"] else None,
            recommended=int(row["recommended_gib"]) if row["recommended_gib"] else None,
            extra=int(row["placeholder_bytes"]), hits=[int(p["new_hits"]) for p in points],
            failed=[i for i, p in enumerate(points) if int(p["new_failures"])],
            old=[int(p["before_hits"]) for p in points] if pp == 2 else None)
    assert len(cases) == 24
    return "const PC90 = " + json.dumps(cases, separators=(",", ":")) + ";\n"


def compare_paired(load, tp, pp, points, current, reference):
    # 1.6.1 columns are frozen. PP1 must still match each counter exactly.
    rows = []
    for gib, p in {**points, 128: current}.items():
        key = (load["prefix_num"], load["prefix_test"], tp, gib)
        row = paired_results(pp)[key]
        w = p.get("warmup", {})
        measured = dict(tokens=p["tokens"], new_reference_bytes=reference["peak_bytes"],
                        new_hits=p["external_tokens"], new_warmup_writes=w.get("writes", 0),
                        new_writes=p["writes"], new_evictions=p["evictions"],
                        new_failures=p["failures"] + w.get("failures", 0), new_meets_88=int(p["meets"]))
        if pp == 1:
            for name, value in measured.items():
                assert int(row[name]) == value, (key, name, row[name], value)
        else:
            assert int(row["new_reference_bytes"]) + reference["placeholder_bytes"] == reference["peak_bytes"]
            rows.append(dict(groups=key[0], warm=key[1], tp=tp, pp=pp, gib=gib,
                             before_hits=row["new_hits"], before_pct=row["new_pct"],
                             before_evictions=row["new_evictions"],
                             new_pct=f'{100*p["external_tokens"]/p["tokens"]:.8f}', **measured))
    return rows


def evaluate(case):
    scenario, backend, (tp, pp), check = case
    load = scenario["workload"]
    scenario["deployment"].update(tp=tp, pp=pp)
    scenario["replay"].update(backend=backend, external_target_pct=88, grid_mode="exact")
    # Split only to cap working set per report. Every point is simulated
    # from a clean store, with the exact same warmup and scheduler settings.
    last = 252 if load["prefix_num"] == 32 else 12
    points = {}
    # TP4 x PP2 has up to 32 state keys per checkpoint, TP2 x PP2 up to 16.
    batch = 16 if (tp, pp) == (4, 2) else 28 if (tp, pp) == (2, 2) else 32
    for start in range(1, last + 1, batch):
        scenario["replay"].update(min_gib=start, max_gib=min(start + batch - 1, last))
        report = plan(scenario)
        r = report["replay"]
        assert not r["sampled"]
        points.update((p["gib"], p) for p in r["points"])
    assert sorted(points) == list(range(1, last + 1))
    assert r["reference"]["tokens"] == 128 * 131072 and not r["reference"]["hbm_tokens"]
    current = r["current"]
    assert current["gib"] == 128
    pairs = compare_paired(load, tp, pp, points, current, r["reference"]) if backend == "memcache" else []
    groups = report["layout"]["parallel"]["groups"]
    full, *states = groups
    assert [g["kind"] for g in states] == ["gdn_1", "gdn_2", "gdn_3", "ple"]
    assert full["index_copies"] == min(tp, 2) and full["key_count"] == pp * min(tp, 2)
    empty = pp > 1 and backend == "memcache"
    assert [g["key_count"] for g in states] == [pp * tp] * 3 + [pp * tp if empty else tp]
    assert bool(r["capacity_overview"]["pp_lookup"]) == empty
    for p in points.values():
        assert p["tokens"] == 128 * 131072 == p["computed_tokens"] + p["external_tokens"]
        assert p["peak_bytes"] <= p["gib"] * 2**30
        if p["meets"]:
            assert not p["failures"] and not p.get("warmup", {}).get("failures")
            assert 100 * p["external_tokens"] >= 88 * p["tokens"]
    good = [p for p in points.values() if p["meets"]]
    first = good[0]["gib"] if good else None
    sustained = None
    for p in reversed(points.values()):
        if not p["meets"]:
            break
        sustained = p["gib"]
    recommended = first
    if first and backend == "memcache":
        rec = deployment_size(list(points.values()), points[first], r["distribution"], empty_stage=empty)
        recommended = rec["gib"]
        assert points[recommended]["meets"] and recommended >= first
    if check and backend == "memcache":
        # The UI has a smaller sample budget. Check the actual chosen point
        # against the exhaustive sweep, including the no-target cold cases.
        scenario["replay"].update(min_gib=None, max_gib=None, grid_mode="auto")
        auto = plan(scenario)["replay"]
        assert auto["current"]["external_tokens"] == current["external_tokens"]
        assert auto["reference"]["peak_bytes"] == r["reference"]["peak_bytes"]
        assert auto["selected_gib"] == first, (load, tp, pp, auto["selected_gib"], first)
        suggestion = auto["capacity_overview"]["recommendation"]
        assert (suggestion["gib"] if suggestion else None) == recommended, (load, tp, pp, suggestion, recommended)
        if suggestion:
            assert suggestion["external_rate"] == points[recommended]["external_rate"]
    row = dict(backend=backend, groups=load["prefix_num"], warm=load["prefix_test"], tp=tp, pp=pp,
                hbm_slots=r["hbm_slots"], slot_bytes=report["layout"]["slot_bytes"],
                static_bytes=report["allocation"]["allocated_bytes"], reference_hits=r["reference"]["external_tokens"],
                hits_128=current["external_tokens"], evictions_128=current["evictions"],
                hits_196=points[196]["external_tokens"] if 196 in points else None,
                scanned=last, first_gib=first, sustained_gib=sustained,
                recommended_gib=recommended, recommended_pct=(f'{points[recommended]["external_rate"]*100:.8f}'
                                                             if recommended else None),
                placeholder_keys=r["reference"].get("placeholder_keys", 0),
                placeholder_bytes=r["reference"].get("placeholder_bytes", 0),
                previous_hits=points[first - 1]["external_tokens"] if first and first > 1 else None,
                first_hits=points[first]["external_tokens"] if first else None,
                reference_bytes=r["reference"]["peak_bytes"],
                main_keys=full["key_count"], index_copies=full["index_copies"],
                state_keys=sum(g["key_count"] for g in states),
                **{f"hits_{i}": points[i]["external_tokens"] if i in points else None
                   for i in (5, 6, 7, 8, 10, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214, 216, 224)})
    return row, pairs


def main():
    if not __debug__:
        raise SystemExit("Validation requires assertions. Run without -O.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2, choices=range(1, 9))
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--output", type=Path, help="Directory for the summary and paired PP2 sweep")
    destination.add_argument("--check", action="store_true", help="Compare with the existing CSV without rewriting it")
    destination.add_argument("--chart", action="store_true", help="Rebuild chart data from existing CSV files")
    args = parser.parse_args()
    if args.chart:
        def read(name):
            with (BASELINE / name).open(encoding="utf-8-sig", newline="") as source:
                return list(csv.DictReader(source))
        data = comparison_data(read("parallel.csv"), read("memcache-pp2.csv"))
        (BASELINE / "measurements.js").write_text(data, encoding="utf-8", newline="\n")
        return
    scenarios = json.loads((DATA / "concurrent.json").read_text(encoding="utf-8"))
    cases = product(scenarios, ["memcache", "mooncake"], [(1, 1), (2, 1), (4, 1), (1, 2), (2, 2), (4, 2)], [args.check])
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(evaluate, cases))
    rows = [row for row, _ in results]
    pairs = [pair for _, batch in results for pair in batch]
    assert len(pairs) == 1590
    with (DATA / "v1.6.1-parallel.csv").open(encoding="utf-8-sig", newline="") as source:
        for row, old in zip(rows, csv.DictReader(source), strict=True):
            for k, v in old.items():
                if row["placeholder_keys"] and k not in ("backend", "groups", "warm", "tp", "pp", "hbm_slots",
                                                         "slot_bytes", "reference_hits", "main_keys", "index_copies"):
                    continue
                assert ("" if row[k] is None else str(row[k])) == v, (k, row, v)
            row["before_first_gib"] = old["first_gib"]
            row["before_reference_bytes"] = old["reference_bytes"]
            row["before_hits_6"] = old["hits_6"]
            row["before_hits_196"] = old["hits_196"]
            row["before_hits_208"] = old["hits_208"]
    files = {"parallel.csv": rows, "memcache-pp2.csv": pairs}
    if args.check:
        assert (BASELINE / "measurements.js").read_text("utf-8") == comparison_data(rows, pairs)
        for filename, measurements in files.items():
            with (BASELINE / filename).open(encoding="utf-8-sig", newline="") as source:
                for i, (before, after) in enumerate(zip(csv.DictReader(source), measurements, strict=True), 2):
                    actual = {k: "" if v is None else str(v) for k, v in after.items()}
                    if before != actual:
                        raise SystemExit(f"Mismatch in {filename} row {i}: {before} vs {actual}")
        print(f"Verified {len(rows)} scenarios, {sum(row['scanned'] for row in rows)} capacity points "
              f"and {sum(len(paired_results(pp)) for pp in (1, 2))} paired MemCache measurements, "
              "including 24 MemCache automatic sweeps.")
    elif args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "measurements.js").write_text(comparison_data(rows, pairs), encoding="utf-8", newline="\n")
        for name, measurements in files.items():
            with (args.output / name).open("w", newline="", encoding="utf-8") as out:
                write(out, measurements)
    else:
        write(sys.stdout, rows)


def write(out, rows):
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
