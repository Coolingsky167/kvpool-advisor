"""End to end checks for the offline model selector, planner and CLI."""
from contextlib import redirect_stdout
from io import StringIO
import json
from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor.catalog import DIRECTORY, PREFIX, get_profile
from kvpool_advisor.cli import main
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import CacheMiss, ReplayCache
from kvpool_advisor.web import defaults, scenario_from_form
from kvpool_advisor.view import page
from tests.test_replay_web import _Form


class DirectoryTests(TestCase):
    def test_large_grid_sampling_is_explicit_and_can_be_narrowed(self):
        item = get_profile("deepseek-v3.2").scenario()
        item["replay"] = {"target_pct": 95, "grid_mode": "auto", "max_gib": 1024, "hbm_gib": 1}
        item["capacity"]["host_gib"] = 173
        cache = ReplayCache()
        res = plan(item, replay_cache=cache)
        r = res["replay"]
        self.assertTrue(r["sampled"])
        self.assertIn("抽样", r["reason"])
        grid = [p["gib"] for p in r["points"]]
        self.assertEqual((grid[0], grid[-1]), (1, 1024))
        self.assertIn(173, grid)
        self.assertIn(128, grid)
        self.assertLessEqual(len(grid), 512)
        self.assertIn("抽样", page([res]))
        item["replay"]["target_pct"] = 100
        with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError):
            self.assertEqual(plan(item, replay_cache=cache, cache_only=True)["replay"]["points"][-1]["meets"], False)
        item["replay"]["grid_mode"] = "exact"
        with self.assertRaisesRegex(ValueError, "扫描规模"):
            plan(item)
        item["replay"].update(min_gib=3, max_gib=7)
        r = plan(item)["replay"]
        self.assertEqual([p["gib"] for p in r["points"]], [3, 4, 5, 6, 7])
        self.assertFalse(r["sampled"])
        self.assertIn("区间", r["reason"])
        item["replay"].update(min_gib=8)
        with self.assertRaises(ValueError):
            plan(item)

    def test_unclosed_index_pool_requires_tail_staging(self):
        item = get_profile("glm-5.3-flash").scenario()
        item["catalog"]["kv"] = "fp8_int8"
        item["deployment"]["block_alignment"] = 16
        item["workload"].update(input_len=15, data_num=1)
        item["replay"] = {"max_gib": 1, "hbm_blocks": 1541}
        with self.assertRaisesRegex(ValueError, "HBM"):
            plan(item)
        for length, required, writes in ((15, 1541, 0), (16, 1540, 2), (31, 3081, 2)):
            item["workload"]["input_len"] = length
            item["replay"]["hbm_blocks"] = required + 1
            result = plan(item)
            ref = result["replay"]["reference"]
            self.assertEqual(ref["writes"], writes)
            self.assertEqual(result["replay"]["min_slots"], required)
            self.assertEqual(ref["peak_slots"], required)
            self.assertGreaterEqual(required * result["layout"]["slot_bytes"],
                                    sum(result["model"]["decoder_bytes"].values()))

    def test_all_presets_roundtrip_the_rendered_controls(self):
        self.assertEqual(len(DIRECTORY), 87)
        self.assertEqual(len({p.record["family"] for p in DIRECTORY.values()}), 11)
        self.assertEqual(sum(p.record["hit_rate_supported"] for p in DIRECTORY.values()), 57)
        for model_id in DIRECTORY:
            with self.subTest(model_id=model_id):
                fields = defaults(PREFIX + model_id)
                self.assertEqual(fields["input_len"], "131072")
                fields.update(analysis="static", input_len="4096", data_num="32", prefix_num="4")
                result = plan(scenario_from_form(fields))
                self.assertEqual(_Form(page([result], fields)).fields, fields)
                self.assertEqual(result["source"], "catalog")
                self.assertEqual(result["model"]["id"], model_id)
                self.assertGreater(result["allocation"]["key_count"], 0)
                html = page([result])
                self.assertNotIn("<script", html)
                self.assertIn("单请求缓存构成", html)
                self.assertIn("查看模型参数", html)

    def test_policy_descriptions_and_context_limits_are_model_specific(self):
        item = get_profile("kimi-k3").scenario()
        for mode in ("dense", "bounded"):
            result = plan({**item, "policy": {"mode": mode}})
            self.assertNotIn("GDN", " ".join(result["demand"]["warnings"]))
        short = get_profile("cohere-command-a-03-2025").scenario()
        short["workload"].update(input_len=131072, output_len=1)
        with self.assertRaisesRegex(ValueError, "131,073.*131,072"):
            plan(short)

    def test_cli_template_and_listing(self):
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["models"]), 0)
        self.assertEqual({s.split("\t")[0] for s in out.getvalue().splitlines()}, DIRECTORY.keys())
        out = StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["template", "--model", "glm-5.4", "--prefix-num", "7"]), 0)
        item, = json.loads(out.getvalue())
        self.assertEqual(item["workload"]["prefix_num"], 7)
        self.assertEqual(plan(item)["model"]["id"], "glm-5.4")

    def test_other_architecture_or_precision_never_reuses_measurements(self):
        cache = ReplayCache()
        item = get_profile("deepseek-v3.2").scenario()
        item["replay"] = {"target_pct": 95, "hbm_gib": 1}
        plan(item, replay_cache=cache)
        other = get_profile("kimi-k3.1-pro").scenario()
        other["replay"] = {"target_pct": 95}
        with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError):
            with self.assertRaises(CacheMiss):
                plan(other, replay_cache=cache, cache_only=True)
            item["catalog"]["index"] = "fp8_int8"
            with self.assertRaises(CacheMiss):
                plan(item, replay_cache=cache, cache_only=True)

    def test_invalid_profile_controls_do_not_fall_back(self):
        item = get_profile("deepseek-v4.1-flash").scenario()
        for edit in ({"id": "not-a-model"}, {"index": "bf16_fp16"}, {"kv": "fp32"},
                     {"recurrent": "fp32"}, {"window_policy": "unknown"}):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                plan({**item, "catalog": {**item["catalog"], **edit}})
        with self.assertRaises(ValueError):
            plan({**item, "deployment": {**item["deployment"], "kv_dtype": "bf16"}})
        with self.assertRaises(ValueError):
            plan({**item, "model": {}})
