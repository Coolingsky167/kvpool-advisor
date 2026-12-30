"""Exhaustive serial PC90 sweep. Use --output FILE to save a new CSV."""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.planner import plan
from kvpool_advisor.site_trace import export_jsonl
from kvpool_advisor.workload import PC90_WORKLOAD


def evaluate(job):
    group, accounting, hbm, block, budget, low, high = job
    s = get_profile("qwen3.8-flash-next").scenario()
    s["workload"] = dict(PC90_WORKLOAD, prefix_num=group, seed=1024)
    s["deployment"].update(block_alignment=block, max_batched_tokens=budget)
    options = dict(accounting=accounting, hbm_enabled=hbm, min_gib=low,
                   max_gib=high, target_pct=95, grid_mode="exact")
    if accounting == "reference":
        options["warmup_pct"] = 0
    else:
        options.update(backend="memcache", scheduler="serial")
    if hbm:
        options["hbm_gib"] = 44
    s["replay"] = options
    if block == 128:
        trace = ROOT / "examples" / "qwen38-pc90" / f"pc90-{group}.jsonl"
        assert export_jsonl(s) == trace.read_text(encoding="utf8")
    x = plan(s)
    r = x["replay"]
    assert not r.get("sampled") and len(r["points"]) == high - low + 1
    ref = r["reference"]
    assert ref["tokens"] == 16777216
    if accounting == "pool":
        assert x["layout"]["state_group_bytes"] == [38_486_016] * 3 + [184_320]
        assert ref["peak_bytes"] == x["allocation"]["allocated_bytes"]
        assert r["backend"]["revision"] == "key-quota-v1"
    rows = []
    for p in r["points"]:
        assert p["tokens"] == p["hbm_tokens"] + p["external_tokens"] + p["computed_tokens"]
        if accounting == "pool":
            assert p["eviction_target"] == p["evictions"] + p["eviction_shortfall"]
            assert p["meets"] == (p["feasible"] and 100 * p["external_tokens"] >= 95 * ref["external_tokens"])
        rows.append(dict(groups=group, accounting=accounting, hbm_gib=44 if hbm else 0,
                         block=block, budget=budget if accounting == "pool" else "",
                         dram_gib=p["gib"], hbm_tokens=p["hbm_tokens"], external_tokens=p["external_tokens"],
                         computed=p["computed_tokens"], external_ceiling=ref["external_tokens"],
                         all_keys_gib=round(ref["peak_bytes"]/2**30, 6), external_rate=p["external_rate"],
                         reads=p["reads"], writes=p["writes"], evictions=p["evictions"],
                         meets=p["meets"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="新 CSV 路径，默认只验证，保留历史结果")
    args = parser.parse_args()
    jobs = []
    for g in (1, 32):
        # 32 groups require up to 312 / 254 GiB to fit the unbounded peak
        # below 90%. A truncated curve can miss a valid target above 240 GiB.
        for name, b, budget, high in (("pool", 128, 4096, 312), ("pool", 1792, 8192, 254),
                                      ("reference", 128, 4096, 132)):
            for h in (False, True):
                top = high if g == 32 else 16
                for lo in range(1, top + 1, 48):
                    jobs.append((g, name, h, b, budget, lo, min(lo + 47, top)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(evaluate, jobs) for row in batch]
    by_case = {}
    for row in rows:
        key = tuple(row[k] for k in ("groups", "accounting", "block", "hbm_gib"))
        by_case.setdefault(key, []).append(row)
    for key, case in by_case.items():
        assert [p["dram_gib"] for p in case] == list(range(1, len(case)+1))
        selected = next((p for p in case if p["meets"]), None)
        if selected:
            n = selected["dram_gib"]
            assert n == 1 or not case[n-2]["meets"]
            if key[:2] == (32, "pool"):
                assert n == {128: 254, 1792: 198}[key[2]], (key, n)
            print(key, n, selected["external_tokens"], selected["external_ceiling"], selected["external_rate"])
        else:
            assert not case[0]["external_ceiling"], (key, "no qualifying point within range", len(case))
            print(key, "local only", case[0]["hbm_tokens"])
    for (group, name, block, hbm), case in by_case.items():
        if not hbm and group == 32:
            assert all({k:v for k,v in p.items() if k != "hbm_gib"} ==
                       {k:v for k,v in q.items() if k != "hbm_gib"}
                       for p,q in zip(case, by_case[group, name, block, 44], strict=True))
    if args.output:
        with args.output.open("x", encoding="utf-8-sig", newline="") as dest:
            writer = csv.DictWriter(dest, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(len(rows), "points checked")


if __name__ == "__main__":
    main()
