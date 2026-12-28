"""Check all three Mooncake tier targets using the original Python replay engine.

Run with Python 3.11+ from the checkout:
    python tools/verify_mooncake_targets.py --data-dir PATH --jobs 5

The directory must contain the pinned r1mc.jsonl and pre-live.json used by
crosscheck_mooncake.py. The two adjacent capacities establish a local crossing,
not a global minimum if the hit curve is nonmonotone. This checker does not
reuse the searcher's measurements or infer hits from the reference website.
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crosscheck_mooncake as experiment
from kvpool_advisor.dram import Dram
from kvpool_advisor.replay import run_trace


TARGETS = (90, 95, 99)
# The same target percentage applies separately to total reuse and to the
# additional tokens supplied by DRAM. Each has its own infinite reference.
COLUMNS = {
    "combined": ("dram_gib", "engine_hits", "prev_hits"),
    "external": ("external_dram_gib", "external_hits", "external_prev_hits"),
    "common": ("common_dram_gib", "common_hits", "common_prev_hits"),
}


def load_cases(path: Path, skip_external: bool, stable=False):
    metrics = ("combined",) if skip_external else tuple(COLUMNS)
    required = {"model", "target_pct"}
    for metric in metrics:
        required.update(COLUMNS[metric])
    groups = {name: [] for name in experiment.IDS}
    seen = set()
    curves = {}
    if stable:
        curve_path = path.with_name(path.stem + "-curves.csv")
        with curve_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                assert row["variant"] == "base"
                for name in row["model_or_group"].split("|"):
                    curves[name, int(row["dram_gib"])] = int(row["dram_hits"])
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError(f"Missing or duplicate CSV columns. Required: {sorted(required)}")
        for line, row in enumerate(reader, 2):
            name = row["model"]
            target = int(row["target_pct"])
            if name not in groups or target not in TARGETS or (name, target) in seen:
                raise ValueError(f"Unexpected or duplicate model/target at line {line}: {name}, {target}%")
            if "hbm_gib" in row and int(row["hbm_gib"]) != experiment.HBM:
                raise ValueError(f"Expected {experiment.HBM} GiB HBM at line {line}")
            seen.add((name, target))
            for metric in metrics:
                gib, hits, previous = (int(row[k]) for k in COLUMNS[metric])
                if stable:
                    prefix = "" if metric == "combined" else metric + "_"
                    gib = int(row[prefix + "stable_dram_gib"])
                    extra = 0 if metric == "external" else int(row["hbm_hits"])
                    hits = curves[name, gib] + extra
                    previous = curves[name, gib-1] + extra
                if gib < 1 or min(hits, previous) < 0 or hits % experiment.B or previous % experiment.B:
                    raise ValueError(f"Expected whole GiB and complete block hit counts at line {line}")
                groups[name].append((target, metric, gib, hits, previous))
    missing = [(name, target) for name in groups for target in TARGETS if (name, target) not in seen]
    if missing:
        raise ValueError(f"Missing model/target combinations: {missing}")
    return groups


def verify_model(task):
    folder, name, cases = task
    ref, _, warm, total, longest, avg, _, _, requests = experiment.read_inputs(folder)
    _, _, _, policy, slots, _, _ = experiment.model_config(name, avg, longest)
    measured = {}

    def replay(gib):
        # Reuse identical points only within this model. Every distinct point
        # starts with a fresh HBM and DRAM, including the warm-up requests.
        if gib not in measured:
            pool = Dram(None if gib is None else gib << 30, 90, 80)
            info, rows = run_trace(requests, policy, slots, pool, detail=True)
            if info["failures"] or info["blocked"] or info["peak_slots"] > slots:
                raise ValueError(f"{name} {gib} GiB: write failure, blocked reclamation or HBM overrun")
            scored = rows[warm:]
            h = sum(row["hbm_tokens"] for row in scored)
            e = sum(row["external_tokens"] for row in scored)
            if h + e + sum(row["computed_tokens"] for row in scored) != total:
                raise ValueError(f"{name} {gib} GiB: inconsistent measured token total")
            measured[gib] = {"combined": h + e, "external": e,
                             "common": ref["summary"]["infiniteHitTokens"] if gib is None else h + e}
        return measured[gib]

    baseline = replay(None)
    expected_total = 57_095_680 if policy.state_bytes else 57_593_344
    if baseline["combined"] != expected_total or baseline["external"] <= 0:
        raise ValueError(f"{name}: unexpected infinite-DRAM baseline {baseline}")
    for target, metric, gib, expected, expected_prev in cases:
        hits = replay(gib)[metric]
        prev = replay(gib - 1)[metric]
        label = f"{name} {target}% {metric} {gib} GiB"
        if (hits, prev) != (expected, expected_prev):
            raise ValueError(f"{label}: computed {(hits, prev)}, CSV {(expected, expected_prev)}")
        if not prev * 100 < baseline[metric] * target <= hits * 100:
            raise ValueError(f"{label}: adjacent points {prev}, {hits} do not cross target "
                             f"for baseline {baseline[metric]}")
    return name, len(cases), len(measured) - 1, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--csv", type=Path, default=experiment.ROOT / "examples/mooncake-tier-targets.csv")
    parser.add_argument("--jobs", type=int, choices=range(1, 13), default=5)
    parser.add_argument("--skip-external", action="store_true", help="Check only combined HBM + DRAM targets")
    parser.add_argument("--stable", action="store_true", help="Check last crossing instead of first")
    args = parser.parse_args()
    if not __debug__:
        parser.error("The pinned input checks require Python without -O")
    folder = args.data_dir.resolve(strict=True)
    experiment.verify_inputs(folder, download=False)
    groups = load_cases(args.csv, args.skip_external, args.stable)
    tasks = [(folder, name, cases) for name, cases in groups.items()]
    decisions = replays = 0
    with ProcessPoolExecutor(max_workers=args.jobs) as executor:
        for name, count, points, baseline in executor.map(verify_model, tasks):
            decisions += count
            replays += points
            print(f"{name} · {count} adjacent pairs matched · reference tokens {baseline}", flush=True)
    print(f"Verified {decisions} target crossings for {len(groups)} models at "
          f"{replays} distinct finite points plus {len(groups)} unlimited references.")


if __name__ == "__main__":
    main()
