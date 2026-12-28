"""Public single-tier API, catalog projection, exact capacity grid and CLI."""
import io
import json
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.cli import main
from kvpool_advisor.planner import a5_scenario, plan
from kvpool_advisor.replay_cache import ReplayCache, CacheMiss
from kvpool_advisor.single_cache import run_single
from kvpool_advisor.single_trace import load_single_trace, trace_info

GIB = 1 << 30


def scenario(**options):
    item = get_profile("deepseek-r1").scenario()
    item["workload"].update(data_num=6, input_len=513, prefix_num=1, shared_tokens=513)
    item["replay"] = dict(accounting="reference", hbm_enabled=False, single_block_size=512,
                          target_pct=100, **options)
    item["capacity"].update(current_gib=1, step_gib=1/1024)
    return item


class SinglePlannerTests(TestCase):
    def test_tail_reused_no_logits_or_hbm(self):
        x = scenario(hbm_gib=0, hbm_blocks=1, high_pct=1, low_pct=100)
        x["capacity"].update(occupied_gib=10, temporary_gib=15)
        with patch("kvpool_advisor.replay.HBM", side_effect=AssertionError):
            r = plan(x)["replay"]
        self.assertEqual(r["hbm_slots"], 0)
        self.assertEqual(r["selected_gib"], 69/1024)
        self.assertEqual(r["reference"]["external_tokens"], 3*513)
        self.assertEqual(r["reference"]["external_rate"], 1)
        self.assertEqual([row["request"] for row in r["trace"]], [4, 5, 6])
        self.assertTrue(all(row["hbm_tokens"] == 0 for row in r["trace"]))
        self.assertTrue(r["current"]["underfilled"])
        self.assertFalse(r["current"]["meets"])

    def test_zero_warmup_reference_and_absolute_denominator(self):
        x = scenario(warmup_pct=0)
        x["replay"].update(external_target_pct=84, target_pct=None)
        r = plan(x)["replay"]
        self.assertEqual(r["reference"]["external_rate"], 5/6)
        self.assertIsNone(r["selected_gib"])
        self.assertFalse(r["current"]["underfilled"])
        x["replay"]["external_target_pct"] = 83
        self.assertEqual(plan(x)["replay"]["selected_gib"], 69/1024)

    def test_reference_projection_does_not_price_a5_draft_or_checkpoints(self):
        x = a5_scenario()
        x["replay"] = dict(accounting="reference", hbm_enabled=False)
        r = plan(x)["replay"]
        self.assertEqual((r["single"]["bytes_per_token"], r["single"]["block_size"]), (20480, 512))
        self.assertEqual(r["reference"]["hbm_tokens"], 0)
        self.assertNotIn("high_pct", r["settings"])

    def test_exact_crossing_on_large_grid_and_cache_isolation(self):
        x = scenario()
        x["capacity"]["step_gib"] = 1/2**20
        cache = ReplayCache()
        r = plan(x, replay_cache=cache)["replay"]
        self.assertTrue(r["display_sampled"])
        self.assertFalse(r["sampled"])
        self.assertEqual(r["selected_gib"], 2*35979264/GIB)
        with patch("kvpool_advisor.single_planner._index", side_effect=AssertionError):
            x["replay"]["target_pct"] = 90
            self.assertEqual(plan(x, replay_cache=cache, cache_only=True)["replay"]["selected_gib"],
                             r["selected_gib"])
            x["replay"]["warmup_pct"] = 0
            with self.assertRaises(CacheMiss):
                plan(x, replay_cache=cache, cache_only=True)
            x["replay"] = {"target_pct": 90}
            with self.assertRaises(CacheMiss):
                plan(x, replay_cache=cache, cache_only=True)

    def test_finite_scan_matches_simulation_and_resource_limits(self):
        item = scenario(warmup_pct=25)
        item["workload"].update(data_num=9, prefix_num=2, shared_tokens=512)
        item["capacity"].update(step_gib=1/128)
        requests = load_single_trace(trace_info("synthetic", item["workload"], item["deployment"]), 512)
        r = plan(item)["replay"]
        self.assertEqual(r["single"]["warmup_requests"], 2)
        for p in r["points"]:
            m, _ = run_single(requests, 512, 35979264, int(p["gib"]*GIB), 2)
            for k in ("external_tokens", "writes", "evictions", "underfilled"):
                self.assertEqual(p[k], m[k])
        self.assertIsNotNone(r["selected_gib"])
        item["capacity"]["host_gib"] = r["selected_gib"]-1/128
        self.assertIsNone(plan(item)["replay"]["selected_gib"])

    def test_reject_bad_inputs(self):
        for override in (dict(hbm_enabled="false"), dict(warmup_pct=100),
                         dict(warmup_pct=-1), dict(single_block_size=0),
                         dict(trace_source="random-file"), dict(accounting="pool", warmup_pct=30)):
            x = scenario()
            x["replay"].update(override)
            with self.subTest(override=override), self.assertRaises(ValueError):
                plan(x)

    def test_retired_cli_cannot_run_or_silently_convert_a_comparison(self):
        with TemporaryDirectory() as folder:
            old = Path(folder) / "saved.json"
            old.write_text(json.dumps(scenario()), encoding="utf8")
            for flags in (["--accounting", "reference"], ["--warmup-pct", "0"],
                          ["--single-block-size", "512"], ["--trace-source", "synthetic"],
                          ["--config", str(old)]):
                out, error = io.StringIO(), io.StringIO()
                with self.subTest(flags=flags), redirect_stdout(out), redirect_stderr(error):
                    self.assertEqual(main(["replay", "--no-hbm", *flags]), 2)
                    self.assertIn("已停用", error.getvalue())
                    self.assertFalse(out.getvalue())
