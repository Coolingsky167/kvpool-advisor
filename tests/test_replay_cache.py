"""Validate cache isolation, exact re-selection and the explicit compute gate."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from threading import Event
from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor.planner import a5_scenario, plan
from kvpool_advisor.presets import preset
from kvpool_advisor.replay import run_trace
from kvpool_advisor.replay_cache import CacheMiss, ReplayCache

RUN = "kvpool_advisor.replay_planner.run_trace"
STEP = 18 / 1024


def full():
    s = preset("qwen3-8b").scenario("BF16")
    s["workload"].update(input_len=385, data_num=8, prefix_num=2, shared_tokens=256)
    s["capacity"].update(current_gib=1, step_gib=STEP)
    s["replay"] = {"hbm_blocks": 5, "target_pct": 95}
    return s


def hybrid():
    s = a5_scenario()
    s["workload"].update(data_num=3)
    s["capacity"].update(current_gib=2)
    s["replay"] = {"max_gib": 5, "target_pct": 95}
    return s


class ReplayCacheTests(TestCase):
    def setUp(self):
        self.cache = ReplayCache()

    def read_only(self, item):
        with patch(RUN, side_effect=AssertionError("unexpected replay")), patch(
                "kvpool_advisor.replay_planner.synthetic_trace", side_effect=AssertionError):
            return plan(item, replay_cache=self.cache, cache_only=True)

    def test_reselect_different_points_and_no_target_without_replay(self):
        item = full()
        # Two different hit rates survive the no-write-failures filter.
        item["workload"].update(data_num=16, prefix_num=6)
        expected = plan(item)
        with patch(RUN, wraps=run_trace) as simulate:
            result = plan(item, replay_cache=self.cache)
            self.assertEqual(simulate.call_count, len(result["replay"]["points"]) + 2)
        self.assertEqual(expected, result)
        self.assertEqual(result["replay"]["selected_gib"], 21 * STEP)
        for relative, absolute, selected in (
            (50, None, 20 * STEP), (None, 30, 21 * STEP), (50, 95, None),
            (None, None, None), (100, None, 21 * STEP)
        ):
            with self.subTest(relative=relative, absolute=absolute):
                item["replay"].update(target_pct=relative, external_target_pct=absolute)
                cached = self.read_only(item)
                self.assertEqual(cached["replay"]["selected_gib"], selected)
                self.assertEqual(json.dumps(cached), json.dumps(plan(item)))
                with patch(RUN, side_effect=AssertionError):
                    self.assertEqual(plan(item, replay_cache=self.cache), cached)

    def test_hybrid_trace_and_warnings_follow_actual_capacity(self):
        item = hybrid()
        r = plan(item, replay_cache=self.cache)["replay"]
        self.assertEqual(r["trace_gib"], 4)
        self.assertIn("64,512", r["warnings"][0])
        for target in (None, 95):
            item["replay"].update(target_pct=target)
            report = self.read_only(item)
            self.assertEqual(report, plan(item))
            expected = 2 if target is None else 4
            self.assertEqual(report["replay"]["trace_gib"], expected)

    def test_zero_reference_and_no_current_use_fresh_reference_rows(self):
        item = hybrid()
        item["replay"]["local_states"] = "all"
        item["capacity"]["current_gib"] = 0
        report = plan(item, replay_cache=self.cache)
        self.assertIsNone(report["replay"]["trace_gib"])
        self.assertIsNone(report["replay"]["selected_gib"])
        item["replay"]["target_pct"] = 5
        self.assertEqual(self.read_only(item), plan(item))

    def test_results_cannot_poison_future_reads(self):
        item = full()
        expected = plan(item)
        for _ in range(2):
            r = plan(item, replay_cache=self.cache)["replay"]
            r["reference"]["causes"].clear()
            r["points"][0]["causes"].clear()
            r["trace"][1]["save_points"].append(123)
            r["settings"]["target_pct"] = 1
            r["warnings"].append("removed")
            self.assertEqual(self.read_only(item), expected)

    def test_new_resource_limits_are_enforced_on_cache_hit(self):
        item = full()
        plan(item, replay_cache=self.cache)
        item["capacity"].update(host_gib=7 * STEP, overhead_pct=0, waterline_pct=75)
        result = self.read_only(item)
        self.assertIsNone(result["replay"]["selected_gib"])
        self.assertEqual(result, plan(item))
        item["replay"]["target_pct"] = 101
        with self.assertRaisesRegex(ValueError, "100%"):
            self.read_only(item)

    def test_trajectory_changes_do_not_reuse_old_results(self):
        s = hybrid()
        plan(s, replay_cache=self.cache)
        for section, updated in (
            ("deployment", {"max_batched_tokens": 4096}), ("deployment", {"kv_dtype": "fp32"}),
            ("workload", {"prefix_num": 2}), ("workload", {"repeat_rate": .8}),
            ("replay", {"hbm_gib": 30}), ("replay", {"local_states": "all"}),
            ("policy", {"mode": "junction"}), ("replay", {"low_pct": 70}),
            ("replay", {"high_pct": 85}), ("replay", {"max_gib": 6}),
            ("capacity", {"occupied_gib": .25}), ("capacity", {"step_gib": .5}),
        ):
            modified = deepcopy(s)
            modified[section].update(updated)
            with self.subTest(updated=updated), self.assertRaises(CacheMiss):
                self.read_only(modified)
        with patch(RUN, side_effect=AssertionError), self.assertRaises(CacheMiss):
            plan(s, cache_only=True)

    def test_bounded_storage_and_eviction(self):
        first, second, third = full(), full(), full()
        second["replay"]["high_pct"] = 92
        third["replay"]["high_pct"] = 93
        self.cache = ReplayCache(max_entries=2)
        for s in first, second, first, third:
            plan(s, replay_cache=self.cache)
        self.assertEqual(self.read_only(first), plan(first))
        with self.assertRaises(CacheMiss):
            self.read_only(second)
        self.cache = ReplayCache(max_bytes=4096)
        self.assertEqual(plan(first, replay_cache=self.cache), plan(first))
        with self.assertRaises(CacheMiss):
            self.read_only(first)

    def test_failed_sweep_is_never_published(self):
        item = full()
        with patch(RUN, side_effect=RuntimeError), self.assertRaises(RuntimeError):
            plan(item, replay_cache=self.cache)
        with self.assertRaises(CacheMiss):
            self.read_only(item)
        self.assertEqual(plan(item, replay_cache=self.cache), plan(item))

    def test_simultaneous_requests_build_one_sweep(self):
        start, resume = Event(), Event()
        first = full()
        second = full()
        second["replay"]["target_pct"] = 50

        def delayed(*args, **kwargs):
            start.set()
            self.assertTrue(resume.wait(5))
            return run_trace(*args, **kwargs)

        with patch(RUN, side_effect=delayed) as simulate, ThreadPoolExecutor(2) as worker:
            a = worker.submit(plan, first, replay_cache=self.cache)
            self.assertTrue(start.wait(5))
            b = worker.submit(plan, second, replay_cache=self.cache)
            try:
                with self.assertRaises(CacheMiss):
                    plan(second, replay_cache=self.cache, cache_only=True)
            finally:
                resume.set()
            r1, r2 = a.result(timeout=5), b.result(timeout=5)
            self.assertEqual(simulate.call_count, len(r1["replay"]["points"]) + 2)
        self.assertEqual(r1, plan(first))
        self.assertEqual(r2, plan(second))
