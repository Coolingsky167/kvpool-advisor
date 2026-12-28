"""A ceiling uses all scored rows and exact counts, independent of the current DRAM."""
from unittest import TestCase

from kvpool_advisor.cli import _arguments, _scenarios, _text
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import ReplayCache
from kvpool_advisor.view import results_html
from kvpool_advisor.web import example_fields, scenario_from_form


def scenario(groups, warm, **options):
    item = scenario_from_form({**example_fields(f"/replay/q38-{groups}"), "scheduler": "serial",
                               "prefix_test": "true" if warm else "false"})
    item["replay"].update(min_gib=128, max_gib=128, **options)
    return item


class CeilingTests(TestCase):
    def test_pc90_explanations_and_no_legacy_metric(self):
        for groups, warm, percent, num in ((1, False, "86.82%", 14565376), (1, True, "88.87%", 14909440),
                                            (32, False, "65.63%", 11010048), (32, True, "88.87%", 14909440)):
            with self.subTest(groups=groups, warm=warm):
                report = plan(scenario(groups, warm))
                r = report["replay"]
                c = r["ceiling"]
                self.assertEqual((c["hit_tokens"], c["query_tokens"]), (num, 16777216))
                self.assertEqual(c["requests_with_external_hits"], 128 if warm else 128 - groups)
                self.assertEqual(c["warmup_requests"], groups if warm else 0)
                self.assertEqual(r["current"]["external_tokens"], num if groups == 1 else 0)
                self.assertNotIn("target_pct", r["settings"])
                for p in [r["reference"], r["current"], *r["points"]]:
                    self.assertNotIn("retention", p)
                self.assertEqual(r["reference"]["peak_bytes"], report["allocation"]["allocated_bytes"])
                for output in (_text(report), results_html([report])):
                    self.assertNotIn("收益保留", output)
                    self.assertIn("理论最高命中率", output)
                    self.assertIn(f"{num:,} ÷ 16,777,216 = {percent}", output)
                    self.assertIn("65 块 × 1,792" if warm else "64 块 × 1,792", output)
                    self.assertIn("第 65 块保存" if warm else "第 68 块已超出", output)

    def test_upper_bound_is_not_rounded_for_retarget(self):
        item = scenario(1, True)
        cache = ReplayCache()
        plan(item, replay_cache=cache)
        for target, selected in ((88.86, 128), (88.8671875, 128), (88.87, None), (90, None)):
            item["replay"]["external_target_pct"] = target
            r = plan(item, replay_cache=cache, cache_only=True)["replay"]
            self.assertEqual(r["selected_gib"], selected)
            if selected is None:
                self.assertIn("88.8671875%", r["reason"])

    def test_hbm_denominator_and_dynamic_reference(self):
        item = scenario(1, True, hbm_enabled=True, hbm_gib=44)
        c = plan(item)["replay"]["ceiling"]
        self.assertEqual((c["hbm_tokens"], c["hit_tokens"], c["query_tokens"]), (14909440, 0, 1867776))
        item["replay"].update(local_states="all", external_target_pct=10)
        r = plan(item)["replay"]
        self.assertFalse(r["ceiling"]["stable"])
        self.assertNotIn("单靠扩容", r["reason"])

    def test_cli_prefix_flag_overrides_only_synthetic(self):
        for arg, enabled in (("--prefix_test", True), ("--prefix-test", True), ("--no-prefix-test", False)):
            opts = _arguments().parse_args(["replay", "--prefix-num", "32", arg])
            self.assertEqual(_scenarios(opts)[0]["workload"]["prefix_test"], enabled)
        bad = _arguments().parse_args(["replay", "--prefix-test", "--dataset-trace", "r1_chat_1"])
        with self.assertRaisesRegex(ValueError, "合成"):
            _scenarios(bad)
