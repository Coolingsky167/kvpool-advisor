"""Mooncake Store DRAM pressure, deadline ordering and scheduler accounting."""

from unittest import TestCase

from kvpool_advisor.backends import MOONCAKE_EVICTION_PCT, create_pool, get_backend
from kvpool_advisor.concurrent import run_concurrent
from kvpool_advisor.mooncake_store import MooncakeStore
from kvpool_advisor.replay import run_trace
from kvpool_advisor.replay_policy import CheckpointPolicy, FullPolicy
from kvpool_advisor.trace import Request


class MooncakeStoreTests(TestCase):
    def test_factory_identity_defaults_and_bounds(self):
        profile = get_backend("mooncake")
        self.assertEqual(profile.name, "Mooncake Store")
        self.assertNotEqual(profile.revision, get_backend().revision)
        self.assertEqual(MOONCAKE_EVICTION_PCT, 5)
        self.assertIsInstance(profile.create(None, 90, 0, 0), MooncakeStore)
        self.assertEqual(profile.no_eviction_bytes(91, dict(high_pct=90)), 102)
        for bad in (0, -1, 101, True, float("nan")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                MooncakeStore(100, high_pct=bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                MooncakeStore(100, mooncake_eviction_pct=bad)
        self.assertTrue(MooncakeStore(100, occupied_bytes=91).blocked)
        self.assertFalse(MooncakeStore(100, occupied_bytes=90).blocked)

    def test_factory_forwards_ascend_example_ratio_only_to_mooncake(self):
        # The Ascend guide sets --eviction_ratio 0.1. The Store source default
        # is 0.05. The tool exposes both ratios in percentage points.
        opts = dict(backend="mooncake", high_pct=90, low_pct=0)
        for override, count in (({}, 2), ({"mooncake_eviction_pct": 5}, 2),
                                ({"mooncake_eviction_pct": 10}, 3),
                                ({"mooncake_eviction_pct": 100}, 20)):
            pool = create_pool(get_backend("mooncake"), {**opts, **override}, 1000, 5)
            for key in range(20):
                pool.put(key, 45)
            self.assertEqual(pool.advance(), list(range(count)))
            self.assertEqual(pool.used_bytes, 905 - 45 * count)
        mem = get_backend("memcache")
        opts.update(backend="memcache", low_pct=80, mooncake_eviction_pct=10)
        self.assertIsInstance(create_pool(mem, opts, 1000, 0), mem.create)

    def test_fractional_pressure_ceil_by_completed_object_count(self):
        # A pending 5-byte write counts in usage but not the lease index.
        # At 90.5%, 5.5% of 20 published keys rounds up to 2, not 1.
        for low_pct in (0, 80):
            pool = MooncakeStore(1_000, low_pct=low_pct)
            for key in range(20):
                self.assertTrue(pool.put(key, 45))
            self.assertEqual(pool.advance(), [])
            self.assertEqual(pool.reserve_batch((20,), 5), (True, [20]))
            self.assertEqual(pool.advance(), [0, 1])
            self.assertEqual(pool.last_eviction["trigger_pct"], 90.5)
            self.assertEqual(pool.last_eviction["keys"], 20)
            self.assertEqual(pool.last_eviction["target"], 2)
            self.assertEqual(pool.used_bytes, 815)
            self.assertNotIn(20, pool)
            pool.publish()
            self.assertIn(20, pool)
            self.assertEqual(pool.advance(finish=True), [])
            self.assertEqual(pool.evicted_bytes, 90)

    def test_query_read_and_duplicate_renew_while_new_publish_is_due(self):
        pool = MooncakeStore(100)
        for key in ("probe", "get", "duplicate"):
            pool.put(key, 30)
        pool.promote(("absent", "probe"))
        self.assertTrue(pool.read("get"))
        self.assertIsNone(pool.reserve_batch(("duplicate",), 30))
        self.assertEqual(pool.reserve_batch(("new",), 10), (True, ["new"]))
        pool.publish()
        self.assertEqual(pool.advance(), ["new"])
        self.assertEqual(pool.last_eviction["skipped"], 3)
        self.assertEqual((pool.reads, pool.writes), (1, 4))
        pool.put("next", 10)
        self.assertEqual(pool.advance(), ["probe"])
        self.assertEqual(pool.reason("probe"), "evicted")
        self.assertEqual(pool.used_bytes, 70)

    def test_allocation_failure_below_high_mark_retries_cleanup_after_lease(self):
        pool = MooncakeStore(100)
        self.assertTrue(pool.put("leased", 60))
        pool.promote(("leased",))
        self.assertFalse(pool.put("failed", 41))
        self.assertEqual(pool.reason("failed"), "failed")
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.eviction_shortfall, 1)
        self.assertEqual(pool.advance(), ["leased"])
        self.assertEqual(pool.advance(), [])
        self.assertEqual((pool.failures, pool.writes, pool.used_bytes), (1, 1, 0))
        self.assertEqual(pool.eviction_rounds, 2)

    def test_read_reference_outlives_one_logical_lease(self):
        pool = MooncakeStore(50)
        pool.put("busy", 50)
        self.assertTrue(pool.pin("busy"))
        pool.read("busy")
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.advance(), [])
        self.assertTrue(pool.unpin("busy"))
        self.assertEqual(pool.advance(), ["busy"])
        self.assertEqual((pool.evictions, pool.eviction_shortfall), (1, 2))

    def test_empty_or_unbounded_pool(self):
        empty = MooncakeStore(0)
        self.assertFalse(empty.put(1, 1))
        self.assertEqual(empty.advance(), [])
        self.assertEqual(empty.failures, 1)
        trace = tuple(Request(1, 9, (1, 2)) for _ in range(3))
        for factory in (MooncakeStore, get_backend("memcache").create):
            result, _ = run_trace(trace, FullPolicy(4, 30, 2), 8, factory(None),
                                  hbm_enabled=False)
            self.assertEqual(result["external_tokens"], 16)
            self.assertEqual((result["writes"], result["evictions"]), (2, 0))

    def test_repeated_sweeps_reconcile_with_per_request_and_phase_totals(self):
        # Uneven sizes can leave a whole-key sweep above the high watermark.
        trace = tuple(Request(1, 41, tuple(range(8)) + (100 + 2*i, 101 + 2*i))
                      for i in range(10))
        policy = CheckpointPolicy(4, 1, 2, state_bytes=(10,))
        for capacity in (12, 40, 80):
            opts = dict(budget=8, concurrency=4, hbm_enabled=False, warmup=trace[:2])
            result, rows = run_concurrent(trace, policy, 500, MooncakeStore(capacity),
                                          detail=True, **opts)
            plain, _ = run_concurrent(trace, policy, 500, MooncakeStore(capacity), **opts)
            self.assertEqual(result, plain)
            schedule = rows[0]["schedule"]
            for phase, requests, metrics in (("W", schedule["warmup_rows"], result["warmup"]),
                                             ("R", rows, result)):
                self.assertEqual(sum(row["evictions"] for row in requests), metrics["evictions"])
                self.assertEqual(sum(step[3] for step in schedule["steps"] if step[0] == phase),
                                 metrics["evictions"])
                self.assertLessEqual(metrics["peak_bytes"], capacity)
