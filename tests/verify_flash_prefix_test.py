"""Rebuild the four PC90 examples and independently check each measured capacity."""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import ReplayCache
from kvpool_advisor.view import page
from kvpool_advisor.web import example_fields, scenario_from_form


def check_case(groups, warm, expected_count):
    fields = example_fields(f"/replay/q38-{groups}")
    fields["scheduler"] = "serial"  # Same MemCache backend, sequential scheduling.
    assert fields["prefix_test"] == "false"
    fields["command"] = (
        "--input_len 131072 --output_len 1 --data_num 128 --concurrency 32 --request_rate 0 "
        "--dataset_type prefix_cache --dataset xx --repeat_rate 0.9 --seed 1024 "
        f"--prefix_num {groups}" + (" --prefix_test" if warm else ""))
    scenario = scenario_from_form(fields)
    assert scenario["workload"]["prefix_test"] == warm
    assert scenario["deployment"]["max_batched_tokens"] == 8192
    assert scenario["deployment"]["block_alignment"] == 1792
    assert scenario["replay"]["accounting"] == "pool" and not scenario["replay"]["hbm_enabled"]
    cache = ReplayCache()
    report = plan(scenario, replay_cache=cache)
    r = report["replay"]
    assert r["backend"]["revision"] == "key-quota-v1"
    assert not r["sampled"] and len(r["points"]) == expected_count
    assert r["selected_gib"] is None
    assert all("retention" not in p for p in r["points"])
    assert "target_pct" not in r["settings"]
    # Hand calculation independent of the simulator's checkpoint schedule.
    hits, common = (128, 65) if warm else (128 - groups, 64)
    expected = hits * common * 1792
    denominator = 128 * 131072
    c, ref = r["ceiling"], r["reference"]
    assert c["query_tokens"] == denominator and c["measured_requests"] == 128
    assert c["hit_tokens"] == expected and c["rate"] == expected / denominator
    assert c["warmup_requests"] == (groups if warm else 0)
    first = next(p["gib"] for p in r["points"] if p["feasible"] and p["external_tokens"] == expected)
    assert first == (6 if groups == 1 else 203 if warm else 204)
    assert c["first_match_gib"] == first
    assert r["points"][first-2]["external_tokens"] < expected
    assert ref["peak_bytes"] == report["allocation"]["allocated_bytes"]
    assert report["demand"]["full_keys"] == groups * 65 + 128 * 8
    assert report["demand"]["checkpoints"] == (groups*17 + 128*2 if warm else groups*16 + 128*3)
    assert r["current"]["external_tokens"] == (expected if groups == 1 else 0)
    if warm:
        assert ref["warmup"]["tokens"] == groups * 117964
        assert ref["warmup"]["writes"] == groups * (65 + 17 * 4)
    for i, point in enumerate(r["points"], 1):
        assert point["gib"] == i
        assert point["hbm_tokens"] == 0
        assert point["external_tokens"] + point["computed_tokens"] == denominator
        assert 0 <= point["external_tokens"] <= expected
        assert point["eviction_target"] == point["evictions"] + point["eviction_shortfall"]
        assert point["peak_bytes"] <= i * 2**30
    for target in (90, 88.87 if warm else 89, 100*expected/denominator):
        test = {**scenario, "replay": dict(scenario["replay"], external_target_pct=target)}
        result = plan(test, replay_cache=cache, cache_only=True)["replay"]
        if target*denominator > 100*expected:
            assert result["selected_gib"] is None and "超过" in result["reason"]
        else:
            assert result["selected_gib"] == first
            assert sum(p["external_tokens"] for p in result["trace"]) == expected
    print(groups, warm, expected, expected / denominator, "first", first, "GiB",
          "previous", r["points"][first-2]["external_rate"], "current", r["current"]["external_rate"],
          "net", ref["peak_bytes"] / 2**30, "warm", r["current"].get("warmup"))
    return scenario, report


def main():
    scenarios, reports, rows = [], [], []
    for args in ((1, False, 100), (1, True, 84), (32, False, 254), (32, True, 242)):
        scenario, report = check_case(*args)
        scenarios.append(scenario)
        reports.append(report)
        r = report["replay"]
        for p in r["points"]:
            w = p.get("warmup", {})
            rows.append(dict(prefix_num=args[0], prefix_test=args[1], dram_gib=p["gib"],
                             warmup_requests=w.get("requests", 0), warmup_tokens=w.get("tokens", 0),
                             warmup_writes=w.get("writes", 0), warmup_evictions=w.get("evictions", 0),
                             measured_tokens=p["tokens"], external_tokens=p["external_tokens"],
                             external_rate=p["external_rate"], ceiling_rate=r["ceiling"]["rate"],
                             reads=p["reads"], writes=p["writes"], evictions=p["evictions"],
                             failures=p["failures"], feasible=p["feasible"]))
    dest = ROOT / "outputs" / "v1.6.1" / "diagnostics"
    dest.mkdir(parents=True, exist_ok=True)
    html = page(reports)
    assert "收益保留" not in html and html.count("理论最高命中率怎么算") == 4
    (dest / "prefix-test.html").write_text(html, encoding="utf8")
    (dest / "prefix-test.json").write_text(json.dumps(scenarios, ensure_ascii=False, indent=2), encoding="utf8")
    with (dest / "prefix-test.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        output = csv.DictWriter(stream, list(rows[0]))
        output.writeheader()
        output.writerows(rows)
    print(len(rows), "capacities verified")


if __name__ == "__main__":
    main()
