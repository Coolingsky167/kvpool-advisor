"""Shared-pool accounting, deployment grids and target-only re-selection."""

import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.planner import plan
from kvpool_advisor.presets import preset
from kvpool_advisor.replay_advisor import GIB
from kvpool_advisor.replay_cache import CacheMiss, ReplayCache


def flash(services=4, mode="standalone", groups=32, **opts):
    fixture = Path(__file__).resolve().parents[1] / "examples/qwen38-pc90/concurrent.json"
    item = next(s for s in json.loads(fixture.read_text(encoding="utf-8"))
                if s["workload"]["prefix_test"] and s["workload"]["prefix_num"] == groups)
    item["capacity"].update(services=services, current_gib=128 / services)
    item["deployment"]["local_service_mode"] = mode
    item["replay"].update({"external_target_pct": 88, "min_gib": 192, "max_gib": 208, **opts})
    return item


def one_key():
    item = preset("qwen3-8b").scenario("BF16")
    item["workload"].update(input_len=129, data_num=3, prefix_num=1, shared_tokens=128)
    item["capacity"].update(services=4, current_gib=1 / 64, step_gib=1 / 64)
    item["replay"] = {"hbm_enabled": False, "external_target_pct": 50}
    return item


class MultiReplayTests(TestCase):
    def test_aggregate_capacity_and_realizable_points(self):
        for n, expected in ((1, 205), (2, 206), (3, 207), (4, 208)):
            with self.subTest(services=n):
                item = flash(n, min_gib=204)
                if n == 3:
                    item["capacity"]["current_gib"] = 42
                r = plan(item)["replay"]
                dist, current = r["distribution"], r["current"]
                self.assertEqual(dist["services"], n)
                self.assertEqual(dist["step_total_gib"], n)
                self.assertEqual(dist["reference_first_gib"], 205)
                self.assertEqual((r["selected_gib"], r["sustained_gib"]), (expected, expected))
                self.assertEqual(r["trace_gib"], expected)
                self.assertEqual(dist["selected_each_gib"], expected // n)
                self.assertEqual(dist["extra_total_gib"], expected - current["gib"])
                self.assertEqual(dist["extra_each_gib"] * n, dist["extra_total_gib"])
                self.assertEqual(r["capacity_overview"]["focus_rate"], 0.888671875)
                self.assertEqual(r["capacity_overview"]["comparisons"][2]["gib"], expected)
                self.assertEqual(r["ceiling"]["first_reference_gib"], expected)
                if n != 3:
                    self.assertEqual((current["gib"], current["external_tokens"]), (128, 0))
                    self.assertEqual(current["evictions"], 18959)
                    self.assertEqual(current["serial"]["evictions"], 18957)

    def test_only_contributors_count_independent_of_mode(self):
        for scheduler in ("serial", "concurrent"):
            def sweep(mode):
                return plan(flash(4, mode, groups=1, min_gib=5, max_gib=8,
                                  scheduler=scheduler))["replay"]
            a, b = sweep("standalone"), sweep("in_process")
            for key in ("points", "current", "trace", "capacity_overview", "distribution"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(a["selected_gib"], 8)
            self.assertEqual(a["distribution"]["reference_first_gib"], 6)

    def test_rounded_point_must_itself_pass_and_trace_must_follow(self):
        cache, item = ReplayCache(), flash(min_gib=186, max_gib=216)
        # 186 GiB 可达 44%，四实例可注册的 188 GiB 会失达，需实算 192 GiB。
        item["deployment"].update(tp=2, pp=2)
        r = plan(item, replay_cache=cache)["replay"]
        self.assertEqual((r["distribution"]["extra_each_gib"], r["distribution"]["extra_total_gib"]),
                         (21, 84))
        rec = r["capacity_overview"]["recommendation"]
        self.assertEqual((rec["first_gib"], rec["gib"], rec["each_gib"]), (212, 216, 54))
        self.assertEqual((rec["extra_each_gib"], rec["extra_total_gib"]), (22, 88))
        with patch("kvpool_advisor.concurrent.run_concurrent", side_effect=AssertionError("new run")), \
                patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError("serial")):
            for target, reference, selected, focus in ((44, 186, 192, 192), (81.82, 203, 204, 204),
                                                       (85, 204, 204, 204), (88.87, None, None, 212),
                                                       (None, None, None, 212)):
                item["replay"]["external_target_pct"] = target
                r = plan(item, replay_cache=cache, cache_only=True)["replay"]
                self.assertEqual(r["distribution"]["reference_first_gib"], reference)
                self.assertEqual(r["selected_gib"], selected)
                self.assertEqual(r["trace_gib"], selected or 128)
                self.assertEqual(r["capacity_overview"]["focus_each_gib"], focus // 4)
                points = {p["gib"]: p for p in [*r["points"], r["current"]]}
                self.assertFalse(points[186]["aligned"])
                self.assertTrue(points[188]["legal"])
                self.assertFalse(points[188]["meets"])
                if target == 44:
                    self.assertTrue(points[186]["reference_meets"])
                    self.assertGreater(points[186]["external_rate"], points[188]["external_rate"])
                self.assertEqual(sum(row["external_tokens"] for row in r["trace"]),
                                 points[r["trace_gib"]]["external_tokens"])
                if target == 88.87:
                    self.assertEqual(r["capacity_overview"]["verdict"], "unreachable")
            item["capacity"]["services"] = 2
            with self.assertRaises(CacheMiss):
                plan(item, replay_cache=cache, cache_only=True)

    def test_recommended_rate_is_from_registered_total(self):
        r = plan(flash(3, min_gib=199, max_gib=202, external_target_pct=85))["replay"]
        p = {p["gib"]: p for p in r["points"]}
        self.assertEqual(r["distribution"]["reference_first_gib"], 199)
        self.assertEqual((r["selected_gib"], r["distribution"]["selected_each_gib"]), (201, 67))
        self.assertEqual(r["capacity_overview"]["focus_rate"], p[201]["external_rate"])
        self.assertGreater(p[201]["external_rate"], p[200]["external_rate"])

    def test_limits_on_host_and_per_process_are_not_interchangeable(self):
        item, cache = flash(), ReplayCache()
        plan(item, replay_cache=cache)
        for goal, host, limit in ((88, 206, None), (81.82, None, 48)):
            item["replay"]["external_target_pct"] = goal
            item["capacity"].update(host_gib=host, limit_gib=limit)
            r = plan(item, replay_cache=cache, cache_only=True)["replay"]
            self.assertIsNone(r["selected_gib"])
            self.assertIsNone(r["distribution"]["extra_total_gib"])
            self.assertEqual(r["capacity_overview"]["verdict"], "not_found")
            self.assertIn("预算", r["reason"])
        r = plan(flash(min_gib=205, max_gib=207))["replay"]
        self.assertEqual(r["points"][-1]["gib"], 207)
        self.assertIsNone(r["selected_gib"])
        self.assertIn("步长", r["reason"])

    def test_background_counted_once_and_empty_current(self):
        s = one_key()
        s["capacity"].update(current_gib=4, occupied_gib=2, temporary_gib=1, step_gib=1)
        r = plan(s)["replay"]
        self.assertEqual(r["distribution"]["fixed_total_bytes"], 12 * GIB)
        self.assertEqual(r["reference"]["peak_bytes"], 12 * GIB + 18 * 2**20)
        self.assertEqual(r["points"][0]["gib"], 12)
        self.assertEqual(r["selected_gib"], 16)
        self.assertEqual(r["distribution"]["extra_total_gib"], 0)
        s["capacity"]["current_gib"] = 2
        r = plan(s)["replay"]
        self.assertIsNone(r["current"])
        self.assertEqual(r["distribution"]["current_total_gib"], 8)
        self.assertIn("固定占用", "".join(r["warnings"]))

    def test_whole_key_must_fit_one_contributor_and_auto_bound_rounds_up(self):
        # A 64 MiB total pool has plenty of room for one 18 MiB key.
        # Four 16 MiB registrations cannot place that key anywhere.
        r = plan(one_key())["replay"]
        self.assertTrue(r["current"]["reference_meets"])
        self.assertFalse(r["current"]["key_fits"])
        self.assertFalse(r["current"]["legal"])
        self.assertEqual(r["distribution"]["largest_key_bytes"], 18 * 2**20)
        self.assertEqual(r["selected_gib"], 1 / 8)
        self.assertEqual(r["points"][-1]["gib"], 1 / 8)

    def test_auto_sampling_includes_deployable_limits_and_current(self):
        s = one_key()
        s["capacity"].update(current_gib=3, limit_gib=25, host_gib=99.9, step_gib=0.1)
        s["replay"].update(grid_mode="auto", max_gib=1234.5)
        r = plan(s)["replay"]
        points = {p["gib"]: p for p in r["points"]}
        self.assertTrue(r["sampled"])
        self.assertEqual(len(points), len(r["points"]))
        self.assertLessEqual(len(points), 96)
        self.assertIn(12, points)
        self.assertIn(99.6, points)
        self.assertTrue(points[99.6]["legal"])
        self.assertEqual(r["selected_gib"], 0.4)
        self.assertEqual(r["distribution"]["selected_each_gib"], 0.1)

    def test_legacy_site_reference_still_rejects_multiple_services(self):
        s = get_profile("deepseek-r1").scenario()
        s["capacity"]["services"] = 2
        s["replay"] = {"accounting": "reference", "hbm_enabled": False}
        with self.assertRaisesRegex(ValueError, "1 个实例"):
            plan(s)

    def test_mooncake_uses_same_grid_and_ignores_inactive_memcache_low_watermark(self):
        item, cache = flash(min_gib=204, max_gib=208, backend="mooncake", low_pct=100), ReplayCache()
        r = plan(item, replay_cache=cache)["replay"]
        self.assertEqual(r["backend"]["name"], "Mooncake Store")
        self.assertEqual(r["settings"]["low_pct"], 0)
        self.assertEqual(r["selected_gib"], 4 * r["distribution"]["selected_each_gib"])
        self.assertEqual(r["trace_gib"], r["selected_gib"])
        self.assertIn("serial", r["current"])
        item["replay"]["low_pct"] = 80
        self.assertEqual(r, plan(item, replay_cache=cache, cache_only=True)["replay"])
        item["replay"]["backend"] = "memcache"
        with self.assertRaises(CacheMiss):
            plan(item, replay_cache=cache, cache_only=True)
        item["replay"]["backend"] = "mooncake"
        item["deployment"]["local_service_mode"] = "in_process"
        other = plan(item)["replay"]
        for key in ("distribution", "current", "selected_gib", "capacity_overview"):
            self.assertEqual(other[key], r[key])
