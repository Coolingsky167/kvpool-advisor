"""Control-plane, cache identity and recommendation regressions."""

from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor.cli import _arguments, _scenarios, _text
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import ReplayCache, CacheMiss
from kvpool_advisor.view import page
from kvpool_advisor.web import defaults, example_fields, scenario_from_form, _switch_model


def case(groups=32, **changes):
    return scenario_from_form({**example_fields(f"/replay/q38-{groups}-warm"),
                               "min_gib": "128", "max_gib": "128", **changes})


class ConcurrentPlannerTests(TestCase):
    def test_default_window_follows_the_actual_workload_and_command(self):
        for path in ("/replay/8b", "/replay/a5-32", "/replay/r1-32", "/replay/q38-1", "/replay/q38-32-warm"):
            self.assertEqual(example_fields(path)["scheduler"], "concurrent")
        self.assertEqual(defaults()["scheduler"], "concurrent")
        form = dict(example_fields("/replay/q38-32"), min_gib="128", max_gib="128",
                    data_num="8", prefix_num="1", input_len="16384")
        for concurrency, window in ((1, 1), (3, 3), (32, 8)):
            with self.subTest(concurrency=concurrency):
                r = plan(scenario_from_form(dict(form, concurrency=str(concurrency))))["replay"]
                self.assertEqual(r["schedule"]["concurrency"], window)
                self.assertEqual(sum(q["arrive_step"] == 1 for q in r["trace"]), window)
                self.assertLessEqual(r["schedule"]["peak_scheduled"], window)
        form["command"] = ("--input_len 16384 --output_len 1 --data_num 8 --concurrency 5 "
                           "--request_rate 0 --repeat_rate 0.9 --prefix_num 1")
        cache = ReplayCache()
        scenario = scenario_from_form(form)
        r = plan(scenario, replay_cache=cache)["replay"]
        self.assertEqual(r["schedule"]["concurrency"], 5)
        with self.assertRaises(CacheMiss):
            plan(scenario_from_form(dict(form, command="")), replay_cache=cache, cache_only=True)
        manual = scenario_from_form(dict(form, scheduler="serial"))
        self.assertEqual(manual["workload"], scenario["workload"])
        self.assertNotIn("schedule", plan(manual)["replay"])

    def test_cli_new_run_matches_web_and_preserves_old_json(self):
        from pathlib import Path
        args = _arguments()
        base = ["replay", "--model", "qwen3.8-flash-next", "--prefix-num", "32", "--prefix-test",
                "--no-hbm", "--hbm-gib", "44", "--min-gib", "128", "--max-gib", "128"]
        item, = _scenarios(args.parse_args(base))
        self.assertEqual(item["replay"]["scheduler"], "concurrent")
        web = case()["deployment"]
        for key in ("block_alignment", "max_batched_tokens", "max_model_len"):
            self.assertEqual(item["deployment"][key], web[key])
        self.assertEqual(plan(item)["replay"]["current"]["external_tokens"], 0)
        old = Path(__file__).resolve().parents[1] / "examples/qwen38-pc90/pool-1-128.json"
        prior, = _scenarios(args.parse_args(["replay", "--config", str(old)]))
        self.assertNotIn("scheduler", prior["replay"])
        self.assertEqual(prior["deployment"]["block_alignment"], 128)

    def test_step_mode_and_serial_use_same_input_and_different_sweeps(self):
        cache = ReplayCache()
        item = case()
        report = plan(item, replay_cache=cache)
        r = report["replay"]
        self.assertEqual(report["scope"], "concurrent_replay")
        self.assertEqual(r["schedule"]["concurrency"], 32)
        self.assertEqual(r["schedule"]["peak_scheduled"], 2)
        self.assertEqual(sum(row["arrive_step"] == 1 for row in r["trace"]), 32)
        self.assertEqual(r["schedule"]["warm_concurrency"], 32)
        self.assertEqual(r["trace"][9]["lost_step"], 21)
        self.assertEqual(r["trace"][9]["probe_step"], 147)
        self.assertEqual(r["current"]["serial"]["external_tokens"], 0)
        self.assertEqual(r["current"]["external_tokens"], 0)
        self.assertEqual(r["ceiling"]["hit_tokens"], 14909440)
        self.assertTrue(r["ceiling"]["stable"])
        self.assertNotEqual(report["allocation"]["allocated_bytes"], r["reference"]["peak_bytes"])
        self.assertIn("单 P 并发回放", _text(report))
        html = page([report])
        self.assertIn("data-schedule", html)
        self.assertIn("单 P 调度过程", html)
        self.assertNotIn("按输入顺序逐条回放", html)
        serial = case(scheduler="serial")
        self.assertEqual(serial["workload"], item["workload"])
        with self.assertRaises(CacheMiss):
            plan(serial, replay_cache=cache, cache_only=True)
        legacy = plan(serial)
        self.assertNotIn("schedule", legacy["replay"])
        self.assertEqual(legacy["replay"]["current"]["evictions"], r["current"]["serial"]["evictions"])
        self.assertNotIn("<script", page([legacy]))

    def test_nonmonotonic_window_and_read_only_retarget(self):
        cache = ReplayCache()
        item = case(min_gib="180", max_gib="205")
        plan(item, replay_cache=cache)
        with patch("kvpool_advisor.concurrent.run_concurrent", side_effect=AssertionError("new sweep")), \
                patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError("serial")):
            for goal, expected, steady in [(35, 180, 182), (81.82, 195, 195), (85, 198, 198),
                                           (88.8671875, 205, 205), (88.87, None, None)]:
                item["replay"]["external_target_pct"] = goal
                r = plan(item, replay_cache=cache, cache_only=True)["replay"]
                self.assertEqual((r["selected_gib"], r["sustained_gib"]), (expected, steady))
                self.assertEqual(r["trace_gib"], expected or 128)
                self.assertEqual(r["ceiling"]["first_reference_gib"], 205)
                self.assertIn("schedule", r)
                self.assertEqual(sum(row["external_tokens"] for row in r["trace"]),
                                 next(p["external_tokens"] for p in [*r["points"], r["current"]]
                                      if p["gib"] == (expected or 128)))

    def test_working_slots_still_apply_after_disabling_reuse(self):
        standard = case(1)
        r = plan(standard)["replay"]
        self.assertGreater(r["hbm_slots"], 2*r["min_slots"])
        self.assertEqual(r["current"]["hbm_tokens"], 0)
        self.assertEqual(r["current"]["external_rate"], 0.888671875)
        item = case(1, hbm_source="blocks", hbm_blocks=str(r["min_slots"] + 1))
        small = plan(item)["replay"]
        self.assertGreater(small["trace"][1]["admit_step"], r["trace"][1]["admit_step"])
        self.assertEqual(small["current"]["hbm_tokens"], 0)
        item["replay"]["hbm_blocks"] -= 1
        with self.assertRaisesRegex(ValueError, "HBM"):
            plan(item)
        local = plan(case(1, hbm_enabled="true"))["replay"]
        self.assertEqual(local["current"]["hbm_tokens"], r["current"]["external_tokens"])
        self.assertEqual(local["current"]["external_tokens"], 0)
        self.assertFalse(local["ceiling"]["stable"])

    def test_dynamic_checkpoints_are_not_a_claim_about_a_universal_ceiling(self):
        report = plan(case(1, prefix_test="false"))
        ceiling = report["replay"]["ceiling"]
        self.assertEqual(ceiling["hit_tokens"], (3*64 + 124*65)*1792)
        self.assertFalse(ceiling["stable"])
        self.assertEqual(ceiling["label"], "无限容量命中率")
        self.assertNotIn("第 68 块已超出", _text(report))

    def test_chooser_command_line_and_model_switch(self):
        form = example_fields("/replay/q38-32-warm")
        changed = _switch_model(form, "qwen3-8b")
        for key in ("prefix_test", "prefix_num", "scheduler", "concurrency"):
            self.assertEqual(changed[key], form[key])
        item = scenario_from_form({**changed, "step_budget": "512", "input_len": "1024",
                                    "data_num": "4", "prefix_num": "1", "max_gib": "1"})
        r = plan(item)["replay"]
        self.assertEqual(r["schedule"]["budget"], 512)
        self.assertEqual(r["schedule"]["concurrency"], 4)
        with self.assertRaisesRegex(ValueError, "停用"):
            case(1, accounting="reference")
        reference = case(1)
        reference["replay"] = dict(accounting="reference", hbm_enabled=False)
        with self.assertRaisesRegex(ValueError, "网站对照"):
            plan({**reference, "replay": dict(reference["replay"], scheduler="concurrent")})
        args = _arguments().parse_args(["replay", "--scheduler", "concurrent",
                                        "--prefix-num", "1", "--no-hbm", "--hbm-blocks", "512"])
        opts = _scenarios(args)[0]["replay"]
        self.assertEqual((opts["hbm_enabled"], opts["hbm_blocks"], opts["scheduler"]),
                         (False, 512, "concurrent"))
