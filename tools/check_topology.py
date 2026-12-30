"""从网页输入重建两组 PC90，交叉核对自动选档、逐档回放和历史物理曲线。"""

import argparse
import csv
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "examples/qwen38-pc90"
DEST = DATA / "v1.7.0/topology.csv"
sys.path.insert(0, str(ROOT / "src"))

from kvpool_advisor.planner import plan
from kvpool_advisor.topology_report import scenario_path
from kvpool_advisor.trace import synthetic_trace
from kvpool_advisor.web import example_fields, scenario_from_form

TOKENS = 128 * 131072
HITS = 128 * (117964 // 512) * 512
SIZES = (168, 176, 184, 192, 200)


def previous_curve(groups, pp):
    key = f"{groups}-1-{pp}-4"
    with (DATA / "v1.6.2/bf16-curve.csv").open(encoding="utf-8-sig", newline="") as f:
        return {int(r["gib"]): r for r in csv.DictReader(f) if r["case"] == key}


def run_case(case):
    groups, pp, nodes, mode = case
    n = nodes if mode == "standalone" else 4 * pp
    base = example_fields(f"/replay/q38-{groups}-bf16")
    fields = example_fields(scenario_path(groups, pp, nodes, mode))
    assert fields == dict(base, nodes=str(nodes), pp=str(pp), local_service_mode=mode)
    scenario = scenario_from_form(fields)
    assert scenario["capacity"]["current_total_gib"] == 200 and "services" not in scenario["capacity"]
    report = plan(scenario)
    json.dumps(report, allow_nan=False)
    topo, replay = report["pool_deployment"], report["replay"]
    assert topo["workers"] == 4 * pp and topo["services"] == n and topo["source"] == "auto"
    assert report["layout"]["block_size"] == 512 and replay["schedule"]["concurrency"] == 32
    assert not replay["settings"]["hbm_enabled"] and replay["settings"]["backend"] == "memcache"
    assert replay["settings"]["external_target_pct"] == 88 and report["workload"]["prefix_test"]
    current = replay["current"]
    assert (current["gib"], current["tokens"], current["external_tokens"]) == (200, TOKENS, HITS)
    assert not current["evictions"] and not current["failures"] and not current["warmup"]["evictions"]
    # 每个组合重新跑推荐档及下一个更小的可部署档。历史曲线覆盖本次窄区间以下的全部整数档。
    lo, hi = (1, 12) if groups == 1 else (160, 171)
    exact_fields = dict(fields, min_gib=str(lo), max_gib=str(hi), grid_mode="exact")
    exact = plan(scenario_from_form(exact_fields))
    scan = exact["replay"]
    assert not scan["sampled"] and len(scan["points"]) == hi - lo + 1
    curve = previous_curve(groups, pp)
    points = {p["gib"]: p for p in scan["points"]}
    for gib, point in [*points.items(), (200, current)]:
        # V1.6.2 的 failures 合并预热与正式阶段，其余计数分开保存。
        failures = point["failures"] + point["warmup"]["failures"]
        assert failures == int(curve[gib]["failures"]), (case, gib, "failures")
        for name in ("external_tokens", "writes", "evictions", "peak_bytes"):
            assert point[name] == int(curve[gib][name]), (case, gib, name)
        for name in ("writes", "evictions"):
            assert point["warmup"][name] == int(curve[gib]["warmup_" + name])
    first = next(g for g in range(1, hi + 1) if not g % n and not int(curve[g]["failures"])
                 and int(curve[g]["external_tokens"]) * 100 >= TOKENS * 88)
    assert replay["selected_gib"] == scan["selected_gib"] == first, case
    rec = topo["recommendation"]
    assert rec == exact["pool_deployment"]["recommendation"], case
    size = rec["total_gib"]
    assert points[size]["meets"] and points[size]["external_tokens"] == HITS
    assert size == (168 if groups == 32 else 8 if pp == 2 or mode == "in_process" else first)
    prev = points.get(first - n)
    assert (first == n and prev is None) or (prev and not prev["meets"])
    for split, total in ((topo["current"], 200), (rec, size)):
        assert split["total_gib"] == total
        assert split["each_gib"] * n == split["per_node_gib"] * nodes == total
        assert split["node_groups"] == [dict(nodes=nodes, services_per_node=n // nodes,
                                              gib_per_node=total // nodes)]
    return dict(groups=groups, tp=4, pp=pp, nodes=nodes, mode=mode, workers=4 * pp,
                contributors=n, contributors_per_node=n // nodes, current_total_gib=200,
                current_node_gib=200 // nodes, current_process_gib=200 // n,
                current_hits=current["external_tokens"], scored_tokens=TOKENS,
                previous_gib=prev["gib"] if prev else "", previous_hits=prev["external_tokens"] if prev else "",
                first_gib=first, first_hits=points[first]["external_tokens"], recommended_gib=size,
                node_gib=rec["per_node_gib"], process_gib=rec["each_gib"],
                recommended_hits=points[size]["external_tokens"], evictions=points[size]["evictions"],
                warmup_evictions=points[size]["warmup"]["evictions"],
                failures=points[size]["failures"] + points[size]["warmup"]["failures"],
                auto_points=len(replay["points"]), exact_points=len(points))


def test_order(seed):
    """双机 PP2，每个 32 请求批次独立重排。额外的预热序列保持原样。"""
    fields = example_fields(scenario_path(32, 2, 2, "in_process"))
    item = scenario_from_form(fields)

    def reordered(*args):
        requests = synthetic_trace(*args)
        rng = Random(seed)
        return tuple(r for i in range(0, len(requests), 32) for r in rng.sample(requests[i:i+32], 32))

    row = dict(seed=seed)
    with patch("kvpool_advisor.replay_planner.synthetic_trace", reordered):
        for gib in SIZES[:-1]:
            item["replay"].update(grid_mode="exact", min_gib=gib, max_gib=gib)
            replay = plan(item)["replay"]
            point, = replay["points"]
            assert point["tokens"] == TOKENS and point["feasible"]
            row[f"hits_{gib}"] = point["external_tokens"]
        assert replay["current"]["external_tokens"] == HITS
        row["hits_200"] = replay["current"]["external_tokens"]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--check", action="store_true", help="只核对已保存的 CSV")
    parser.add_argument("--order", action="store_true", help="另测双机 TP4 × PP2 下的正式请求顺序")
    args = parser.parse_args()
    if not __debug__ or args.workers < 1:
        parser.error("请开启断言且 workers 至少为 1")
    dest = DEST.with_name("pp2-order.csv") if args.order else DEST
    with ProcessPoolExecutor(args.workers) as pool:
        if args.order:
            rows = list(pool.map(test_order, range(1024, 1056)))
        else:
            cases = product((1, 32), (1, 2), (1, 2), ("standalone", "in_process"))
            rows = list(pool.map(run_case, cases))
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    if args.check:
        assert dest.read_text(encoding="utf8") == buf.getvalue(), "拓扑回归数据变化，请检查"
    else:
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(buf.getvalue(), encoding="utf8", newline="\n")
    if args.order:
        for gib in SIZES:
            hits = [row[f"hits_{gib}"] for row in rows]
            passed = sum(v * 100 >= 88 * TOKENS for v in hits)
            print(f"{gib} GiB  {min(hits)/TOKENS:.4%} to {max(hits)/TOKENS:.4%}  {passed}/{len(hits)}")
    else:
        print(f'{len(rows)} cases, {sum(r["auto_points"] for r in rows)} auto + '
              f'{sum(r["exact_points"] for r in rows)} exact points passed')


if __name__ == "__main__":
    main()
