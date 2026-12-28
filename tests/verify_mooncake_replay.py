"""Optional offline end-to-end check against the pinned upload JS observations.

Requires the local FAST25 preset. No HTTP calls or ad hoc reference recomputation.
"""
import csv
from pathlib import Path
from unittest.mock import patch

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import ReplayCache

ROOT = Path(__file__).resolve().parents[1]


def rows(stem):
    with (ROOT / "examples" / stem).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(model):
    cases = [r for r in rows("mooncake-site-targets.csv") if r["model"] == model]
    assert len(cases) == 3
    scenario = get_profile(model).scenario()
    scenario["catalog"]["kv"] = "bf16_fp16"
    if "index" in scenario["catalog"]:
        scenario["catalog"]["index"] = "bf16_fp16"
    replay = scenario["replay"] = dict(accounting="reference", hbm_enabled=False, trace_source="mooncake_fast25")
    cache = ReplayCache()
    result = plan(scenario, replay_cache=cache)["replay"]
    assert result["reference"]["tokens"] == 97486941
    assert result["reference"]["external_tokens"] == 57630302
    with patch("kvpool_advisor.single_planner._index", side_effect=AssertionError("unexpected replay")):
        for expected in cases:
            replay["target_pct"] = int(expected["target_pct"])
            report = plan(scenario, replay_cache=cache, cache_only=True)["replay"]
            gib = report["selected_gib"]
            assert gib == int(expected["js_gib"]), (model, gib, expected)
            points = {p["gib"]: p for p in report["points"]}
            for offset, field in ((0, "js_hits"), (-1, "js_prev_hits")):
                pt = points[gib+offset]
                assert pt["external_tokens"] == int(expected[field])
                assert pt["hbm_tokens"] == 0 and pt["meets"] == (offset == 0)
    return len(cases)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable the checks")
    ids = sorted({r["model"] for r in rows("mooncake-site-targets.csv")})
    assert len(ids) == 20
    print(sum(map(check, ids)), "model/target pairs verified with the application planner")
