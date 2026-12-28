"""Check a complete long-prefix curve against automatic sampling.

This standalone regression is deliberately slower than the unit suite. The
two exact ranges split CPU work into small sweeps and share no cache state.
"""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kvpool_advisor.catalog import get_profile
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import ReplayCache


def verify():
    item = get_profile("deepseek-v3.2").scenario()
    item["workload"].update(input_len=131072, output_len=1, prefix_num=32, data_num=128, concurrency=32)
    cache = ReplayCache()
    opts = dict(backend="memcache", scheduler="serial")
    automatic = plan({**item, "replay": dict(opts, target_pct=95)}, replay_cache=cache)["replay"]
    complete = plan({**item, "replay": dict(opts, target_pct=100)}, replay_cache=cache, cache_only=True)["replay"]
    if (automatic["sampled"], automatic["candidate_count"], len(automatic["points"])) != (True, 486, 43):
        raise AssertionError("Unexpected long-context scan limits")
    # 32 independent groups, each with three warm visits and 921 shared blocks.
    if automatic["reference"]["external_tokens"] != 32 * 3 * 921 * 128:
        raise AssertionError("Infinite reference does not recover the shared prefixes")
    measured = {}
    for low, high in ((1, 243), (244, 486)):
        options = dict(opts, min_gib=low, max_gib=high, grid_mode="exact", target_pct=95)
        r = plan({**item, "replay": options})["replay"]
        if r["sampled"] or r["reference"] != automatic["reference"]:
            raise AssertionError("Reference changed between ranges")
        measured.update({p["gib"]: p for p in r["points"]})
        print(f"DeepSeek-V3.2 · {low}–{high} GiB · {len(r['points'])} 档", flush=True)
    if sorted(measured) != list(range(1, 487)):
        raise AssertionError("Incomplete exact scan")
    for p in automatic["points"]:
        ref = measured[p["gib"]]
        for key in p.keys() - {"delta_tokens"}:
            if ref[key] != p[key]:
                raise AssertionError((p["gib"], key, p[key], ref[key]))
    for target, scan, expected_sample, expected_min in ((95, automatic, 409, 406), (100, complete, 421, 419)):
        need = automatic["reference"]["external_tokens"] * target
        smallest = min(g for g, p in measured.items() if p["feasible"] and p["external_tokens"] * 100 >= need)
        if (scan["selected_gib"], smallest) != (expected_sample, expected_min):
            raise AssertionError((target, scan["selected_gib"], smallest))
        print(f'{target}% · 抽样 {scan["selected_gib"]} GiB · 逐档 {smallest} GiB · '
              f'前一档 {measured[smallest-1]["external_rate"]:.2%} · 本档 {measured[smallest]["external_rate"]:.2%}')
    stored = Path(__file__).resolve().parents[1] / "examples" / "deepseek-v32-pc90.report.json"
    report, = json.loads(stored.read_text(encoding="utf-8"))
    detail = report["replay"]
    if detail["backend"] != automatic["backend"] or detail["settings"]["scheduler"] != "serial":
        raise AssertionError("Saved interval uses a different replay backend or scheduler")
    if (detail["selected_gib"], len(detail["points"]), detail["reference"]) != (406, 13, automatic["reference"]):
        raise AssertionError("Saved interval does not match full curve")
    for p, amount in zip(detail["points"], range(397, 410), strict=True):
        # Only the first delta resets when the saved interval starts at 397 GiB.
        expected = dict(measured[amount])
        if amount == 397:
            expected["delta_tokens"] = None
        if p != expected:
            raise AssertionError(("saved", amount, {k for k in p.keys() | expected.keys()
                                                   if p.get(k) != expected.get(k)}))


if __name__ == "__main__":
    verify()
