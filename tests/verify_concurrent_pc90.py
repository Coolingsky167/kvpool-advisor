"""Rebuild the matched Qwen3.8 sweeps, inspect the trace and isolate lookup promotion."""

import csv
import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import ReplayCache
from kvpool_advisor.scheduled_dram import MemCache
from kvpool_advisor.view import page
from kvpool_advisor.web import example_fields, scenario_from_form

OUT = ROOT / "examples" / "qwen38-pc90"
GIB = 1 << 30
N = 128 * 131072


def scenario(groups, warm, mode):
    form = example_fields(f"/replay/q38-{groups}-warm")
    form.update(scheduler=mode, prefix_test=str(warm).lower(), grid_mode="exact")
    item = scenario_from_form(form)
    assert item["deployment"]["block_alignment"] == 1792
    assert item["deployment"]["max_batched_tokens"] == 8192
    assert item["capacity"]["current_gib"] == 128
    assert not item["replay"]["hbm_enabled"]
    return item


def export_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as stream:
        table = csv.DictWriter(stream, list(rows[0]))
        table.writeheader()
        table.writerows(rows)


def check_evictions(replay):
    """Check each 128 GiB pass against the key quota, then reconcile phases."""
    sched, current = replay["schedule"], replay["current"]
    events = sched["eviction_events"]
    assert len(events) == sched["eviction_event_count"]
    for phase, point in (("W", current.get("warmup", {})), ("R", current)):
        rows = [e for e in events if e["phase"] == phase]
        assert len(rows) == point.get("eviction_rounds", 0)
        assert sum(e["evicted"] for e in rows) == point.get("evictions", 0)
        assert sum(e["freed_bytes"] for e in rows) == point.get("evicted_bytes", 0)
        for e in rows:
            n, p = e["keys"], e["trigger_pct"]
            assert n > 0 and 90 <= p <= 100
            assert e["target"] == max(1, min(n, n * (p - 80) // 90))
            assert 0 <= e["evicted"] <= e["target"]
            assert e["before_bytes"] - e["after_bytes"] == e["freed_bytes"]


def run(groups, warm, mode, table):
    item = scenario(groups, warm, mode)
    cache = ReplayCache()
    report = plan(item, replay_cache=cache)
    r = report["replay"]
    assert r["backend"]["revision"] == "key-quota-v1"
    assert not r["sampled"] and not r["selected_gib"]
    ref = r["reference"]["external_tokens"]
    if warm:
        assert ref == 128 * 65 * 1792
    else:
        assert ref == (64 * (128 - groups) if mode == "serial" else
                       (8252 if groups == 1 else 6145)) * 1792
    for index, point in enumerate(r["points"], 1):
        assert point["gib"] == index
        assert point["hbm_tokens"] == 0 and point["external_tokens"] + point["computed_tokens"] == N
        assert 0 <= point["external_tokens"] <= (128 if warm else 128 - groups) * 65 * 1792
        assert point["peak_bytes"] <= GIB * index
        assert point["eviction_target"] == point["evictions"] + point["eviction_shortfall"]
        w = point.get("warmup", {})
        if warm:
            assert w["tokens"] == groups * 117964
        if mode == "concurrent":
            assert point["matched_tokens"] == point["external_tokens"]
        table.append(dict(scheduler=mode, prefix_num=groups, prefix_test=warm, dram_gib=index,
                          warmup_writes=w.get("writes", 0), warmup_evictions=w.get("evictions", 0),
                          warmup_failures=w.get("failures", 0), warmup_used_bytes=w.get("used_bytes", 0),
                          measured_tokens=N, external_tokens=point["external_tokens"],
                          external_rate=point["external_rate"], reference_tokens=ref,
                          feasible=point["feasible"], reads=point["reads"], writes=point["writes"],
                          evictions=point["evictions"], failures=point["failures"],
                          steps=point.get("steps"), probes=point.get("probes"),
                          eviction_rounds=point["eviction_rounds"], eviction_target=point["eviction_target"],
                          eviction_shortfall=point["eviction_shortfall"], evicted_bytes=point["evicted_bytes"]))
    first = next(p["gib"] for p in r["points"] if p["feasible"] and p["external_tokens"] >= ref)
    assert first == r["ceiling"]["first_reference_gib"]
    assert r["current"]["external_tokens"] == (ref if groups == 1 else 0)
    if groups == 1:
        assert r["current"]["evictions"] == r["current"].get("warmup", {}).get("evictions", 0) == 0
    if mode == "concurrent":
        check_evictions(r)
        assert first == (6 if groups == 1 else 205 if warm else 206)
        trace, sched = r["trace"], r["schedule"]
        assert sum(row["external_tokens"] for row in trace) == r["current"]["external_tokens"]
        if groups == 32 and warm:
            assert r["current"]["warmup"]["writes"] == 32 * (65 + 17) + 15
            assert r["current"]["warmup"]["evictions"] == 684
            assert r["current"]["evictions"] == 11693
            assert r["current"]["steps"] == 2337 and r["current"]["probes"] == 2445
            assert r["current"]["causes"] == {"evicted": 128}
            assert [trace[9][k] for k in ("lost_step", "probe_step", "admit_step", "finish_step")] == [21,147,165,184]
            assert sched["steps"][529+20][3:5] == [228, [9,10,11,12]]
            assert r["points"][193]["external_tokens"] > r["points"][194]["external_tokens"]
        targets = (194, 200, 205) if groups == 32 and warm else (None,) * 3 if groups == 32 else (6,) * 3
        checks = dict(zip((80, 85, 88), targets))
        if warm:
            checks.update({88.8671875: first, 88.87: None})
        for goal, expected in checks.items():
            retarget = {**item, "replay": dict(item["replay"], external_target_pct=goal)}
            v = plan(retarget, replay_cache=cache, cache_only=True)["replay"]
            assert (v["selected_gib"], v["sustained_gib"]) == (expected, expected)
            assert v["trace_gib"] == (expected or 128)
            point = r["points"][expected-1] if expected else r["current"]
            assert sum(row["external_tokens"] for row in v["trace"]) == point["external_tokens"]
    else:
        assert first == (6 if groups == 1 else 204 if warm else 206)
    print(groups, warm, mode, len(r["points"]), r["ceiling"]["first_positive_gib"], first, ref, flush=True)
    return item, report


def promotion_control():
    """Only change the candidate promotion hook. Actual reads and saves are unchanged."""
    item = scenario(32, True, "concurrent")
    item["replay"]["max_gib"] = 205
    original = MemCache.promote
    def only_full(pool, keys):
        original(pool, (key for key in keys if isinstance(key, int)))

    rows = []
    for label, hook, expected in (("no_probe_refresh", lambda pool, keys: None, 177),
                                  ("full_only", only_full, 175), ("all_candidates", original, 205)):
        with patch.object(MemCache, "promote", hook):
            r = plan(item)["replay"]
        first = r["ceiling"]["first_reference_gib"]
        assert first == expected, (label, first)
        assert len(r["points"]) == 205 and not r["sampled"]
        assert r["reference"]["external_tokens"] == 128 * 65 * 1792
        assert first == next((p["gib"] for p in r["points"] if p["feasible"] and
                              p["external_tokens"] == r["reference"]["external_tokens"]), None)
        print(label, first, flush=True)
        rows.extend(dict(promotion=label, dram_gib=p["gib"], external_tokens=p["external_tokens"],
                         external_rate=p["external_rate"], feasible=p["feasible"]) for p in r["points"])
    export_csv("concurrent-promotion.csv", rows)


def main():
    items, table = [], []
    for groups, warm in [(32, True), (1, True), (32, False), (1, False)]:
        _, base = run(groups, warm, "serial", table)
        item, report = run(groups, warm, "concurrent", table)
        assert base["workload"] == report["workload"]
        assert base["layout"] == report["layout"]
        assert base["capacity"] == report["capacity"]
        serial = base["replay"]["current"]
        assert all(serial[k] == v for k, v in report["replay"]["current"]["serial"].items())
        items.append(item)
        if warm:
            (OUT / f"concurrent-{groups}.html").write_text(page([report]), encoding="utf8")
    export_csv("concurrent.csv", table)
    (OUT / "concurrent.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf8")
    promotion_control()


if __name__ == "__main__":
    main()
