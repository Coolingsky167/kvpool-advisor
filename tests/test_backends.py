"""V1.3 backend selection, isolation, measurement caching and event bounds."""

from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor import backends
from kvpool_advisor.cli import _arguments, _scenarios
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import CacheMiss, ReplayCache
from kvpool_advisor.replay_planner import replay_plan
from kvpool_advisor.trace import Request
from kvpool_advisor.web import example_fields, scenario_from_form


def scenario(gib=128):
    return scenario_from_form(dict(example_fields("/replay/q38-32-warm"), min_gib=str(gib),
                                   max_gib=str(gib), current_total_gib=str(gib)))


class BackendTests(TestCase):
    def test_memcache_is_explicit_and_missing_selector_is_backward_compatible(self):
        item = scenario()
        report = plan(item)
        self.assertEqual(item["replay"].pop("backend"), "memcache")
        self.assertEqual(report, plan(item))
        self.assertEqual(report["replay"]["backend"]["name"], "MemCache")
        self.assertEqual(report["replay"]["settings"]["backend"], "memcache")
        self.assertEqual(example_fields("/replay/q38-32-warm")["backend"], "memcache")
        self.assertEqual(_scenarios(_arguments().parse_args(
            ["replay", "--backend", "memcache"]))[0]["replay"]["backend"], "memcache")

    def test_unavailable_backends_never_fall_back_to_memcache(self):
        item = scenario()
        for bad in ("unknown", "other", "", None, []):
            item["replay"]["backend"] = bad
            with self.subTest(backend=bad), self.assertRaisesRegex(ValueError, "未开放"):
                plan(item)
        with self.assertRaisesRegex(ValueError, "未开放"):
            _scenarios(_arguments().parse_args(["replay", "--backend", "unknown"]))
        with self.assertRaisesRegex(ValueError, "未开放"):
            scenario_from_form(dict(example_fields("/replay/q38-32-warm"), backend="unknown"))

    def test_sessions_are_isolated_for_each_capacity_and_serial_comparison(self):
        item, cache = scenario(), ReplayCache()
        original = backends.get_backend()
        sessions = []

        def factory(*args):
            session = original.create(*args)
            sessions.append(session)
            return session

        first = plan(item, replay_cache=cache)
        for key, revision in [("test", original.revision), ("memcache", "test-revision")]:
            item["replay"]["backend"] = key
            profile = replace(original, revision=revision, create=factory)
            with self.subTest(key=key), patch.dict(backends._ENABLED, {key: profile}):
                with self.assertRaises(CacheMiss):
                    plan(item, replay_cache=cache, cache_only=True)
                result = plan(item, replay_cache=cache)["replay"]
                self.assertEqual(result["current"], first["replay"]["current"])
                self.assertEqual(result["backend"]["revision"], revision)
                self.assertEqual([p.capacity_bytes for p in sessions], [None, 128 << 30, 128 << 30])
                self.assertEqual(len(set(sessions)), 3)
                self.assertEqual(plan(item, replay_cache=cache, cache_only=True)["replay"], result)
                sessions.clear()
        self.assertIs(backends.get_backend(), original)

    def test_diagnostic_limit_does_not_change_totals_or_reuse(self):
        item = scenario()
        full = plan(item)["replay"]
        with patch("kvpool_advisor.concurrent._MAX_EVICTIONS_SHOWN", 2):
            limited = plan(item)["replay"]
        self.assertEqual(full["current"], limited["current"])
        schedule = limited["schedule"]
        self.assertEqual(schedule["eviction_events"], full["schedule"]["eviction_events"][:2])
        self.assertEqual(schedule["eviction_event_count"], 54)

    def test_mixed_key_size_regression_at_185_gib(self):
        replay = plan(scenario(185))["replay"]
        first = replay["schedule"]["eviction_events"][0]
        self.assertEqual((first["phase"], first["step"], first["trigger_pct"]), ("R", 68, 90))
        # 2,348 Full keys and 626 checkpoints with four independent state keys each.
        self.assertEqual((first["keys"], first["target"], first["evicted"]), (2348 + 626 * 4, 539, 539))
        self.assertEqual(first["freed_bytes"], 19_976_749_056)
        request = replay["trace"][35]
        self.assertEqual((request["group"], request["lost_step"], request["probe_step"]), (4, 68, 69))
        self.assertEqual(request["external_tokens"], 0)

    def test_recorded_short_checkpoint_and_replacement_coexist_in_serial_mode(self):
        for enabled in (False, True):
            trace = (Request(1, 4, (1,)), Request(1, 8, (1, 2)))
            result = replay_plan(
                layout=dict(block_size=4, full_key_bytes=1, state_group_bytes=[1]),
                deployment=dict(max_batched_tokens=8, mtp_steps=0),
                load=dict(data_num=2, concurrency=1, sha256="short-prefix", output_len=1),
                mode="fixed", alignment=1, capacity=dict(current_gib=1), trace=trace,
                raw=dict(max_gib=1, hbm_blocks=5, hbm_enabled=enabled, scheduler="serial"))
            self.assertEqual(result["min_slots"], 4)
            self.assertEqual(result["current"]["peak_slots"], 4)
            self.assertEqual(result["current"]["computed_tokens"], 8)
