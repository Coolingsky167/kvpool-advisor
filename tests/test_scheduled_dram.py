import unittest

from kvpool_advisor.scheduled_dram import ScheduledDram


class ScheduledDramTests(unittest.TestCase):
    def test_strict_pre_batch_check_then_one_tick_lag(self):
        pool = ScheduledDram(100, 70, 50)
        pool.put("a", 25)
        pool.put("b", 45)
        self.assertFalse(pool.begin_batch())  # Exactly high. Crossing it in this batch is allowed.
        pool.reserve("c", 10)
        self.assertEqual(pool.reason("c"), "pending")
        self.assertNotIn("c", pool)
        self.assertFalse(pool.pin("c"))
        pool.commit("c")
        self.assertEqual(pool.advance(), [])
        self.assertTrue(pool.begin_batch())  # 80 > 70
        pool.reserve("d", 10)
        pool.reserve("e", 5)
        self.assertFalse(pool.begin_batch())  # Subsequent groups share the in-flight job.
        pool.commit("d")
        pool.commit("e")
        self.assertEqual((pool.used_bytes, pool.peak_bytes, pool.evictions), (95, 95, 0))
        # Snapshot 80% at trigger, count five keys at execution. The original
        # three keys would give one victim and the latest 95% would give three.
        self.assertEqual(pool.advance(), ["a", "b"])
        self.assertEqual(pool.last_eviction, dict(
            trigger_pct=80, keys=5, target=2, evicted=2, skipped=0,
            freed_bytes=70, before_bytes=95, after_bytes=25))
        self.assertEqual((pool.used_bytes, pool.evicted_bytes, pool.evictions), (25, 70, 2))
        self.assertEqual(pool.advance(), [])
        self.assertIsNone(pool.last_eviction)

    def test_duplicate_only_batch_does_not_schedule_eviction(self):
        pool = ScheduledDram(100, 80, 50)
        pool.put("a", 40)
        pool.put("b", 40)
        pool.reserve("c", 10)
        self.assertIsNone(pool.reserve_batch(["a", "c"], 10))
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.reserve_batch(["c", "d", "d"], 10), (True, ["d"]))
        self.assertEqual(pool.pending_count, 2)
        pool.publish()
        self.assertEqual(pool.advance(), ["b", "a"])  # Duplicate save promoted "a".
        self.assertEqual((pool.writes, pool.failures), (4, 0))

    def test_compare_bytes_before_flooring_the_percentage(self):
        pool = ScheduledDram(1000, 90, 80)
        for key in range(16):
            pool.put(key, 1)
        pool.put("large", 893)
        # 90.9% triggers. The integer snapshot gives 17 * 10 // 90 = 1,
        # whereas using the full fraction would evict two keys.
        self.assertTrue(pool.begin_batch())
        self.assertEqual(pool.advance(), [0])
        self.assertEqual(pool.used_bytes, 908)
        self.assertFalse(pool.blocked)
        self.assertEqual(pool.advance(), [])
        self.assertTrue(pool.begin_batch())
        self.assertEqual(pool.advance(), [1])
        self.assertEqual((pool.eviction_rounds, pool.eviction_target, pool.eviction_shortfall), (2, 2, 0))

    def test_integer_snapshot_must_exceed_low_before_applying_minimum_one(self):
        pool = ScheduledDram(1000, 80.5, 80.25)
        pool.put("a", 809)
        self.assertTrue(pool.begin_batch())
        self.assertEqual(pool.advance(), [])  # 80 <= 80.25
        pool.put("b", 1)
        self.assertTrue(pool.begin_batch())
        self.assertEqual(pool.advance(), ["a"])  # 81 > 80.25, quota rounds up to one.

    def test_key_quota_survives_both_under_and_overshoot_in_bytes(self):
        # Both orders have 90% pressure and five keys. Evict exactly two
        # even if one large key alone would take usage below the low watermark.
        for sizes, remaining in [((1, 1, 1, 1, 86), 88), ((86, 1, 1, 1, 1), 3)]:
            with self.subTest(sizes=sizes):
                pool = ScheduledDram(100, 80, 50)
                for key, size in enumerate(sizes):
                    pool.put(key, size)
                self.assertEqual(pool.advance(finish=True), [0, 1])
                self.assertEqual((pool.used_bytes, pool.evicted_bytes), (remaining, 90 - remaining))
                self.assertFalse(pool.blocked)
                self.assertEqual(pool.advance(), [])

    def test_cancel_changes_the_census_but_not_the_snapshot(self):
        pool = ScheduledDram(100, 80, 50)
        for key in "abc":
            pool.put(key, 10)
        pool.reserve("cancelled", 60)
        self.assertTrue(pool.begin_batch())
        self.assertTrue(pool.cancel("cancelled"))
        # Only three registered keys remain, but pressure was captured at 90%.
        self.assertEqual(pool.advance(), ["a"])
        self.assertEqual(pool.used_bytes, 20)

    def test_quota_cannot_exceed_all_registered_keys(self):
        pool = ScheduledDram(100, 20, 10)
        for key in "abc":
            pool.put(key, 30)
        self.assertEqual(pool.advance(finish=True), ["a", "b", "c"])
        self.assertEqual(pool.eviction_target, 3)
        self.assertEqual((pool.used_bytes, pool.evictions, pool.evicted_bytes), (0, 3, 90))

    def test_probe_and_save_refresh_without_get(self):
        pool = ScheduledDram(10, 70, 50)
        for key in "abcdefgh":
            pool.put(key, 1)
        pool.begin_batch()
        pool.promote(iter(["a", "gap", "b"]))
        self.assertFalse(pool.reserve("c", 1))
        self.assertIn("d", pool)  # Pure membership still doesn't touch the LRU.
        self.assertEqual(pool.advance(), ["d", "e", "f"])
        self.assertEqual((pool.reads, pool.read_misses, pool.writes, pool.failures), (0, 0, 8, 0))

    def test_pending_and_leased_keys_count_toward_quota_but_are_protected(self):
        pool = ScheduledDram(100, 80, 50)
        pool.put("a", 20)
        pool.pin("a")
        pool.pin("a")
        pool.unpin("a")
        pool.put("b", 10)
        pool.put("c", 10)
        pool.reserve("d", 50)
        pool.begin_batch()
        # Excluding either the lease or the pending key would give only one victim.
        self.assertEqual(pool.advance(), ["b", "c"])
        self.assertIn("a", pool)
        self.assertEqual(pool.reason("d"), "pending")
        self.assertEqual((pool.used_bytes, pool.evicted_bytes), (70, 20))
        self.assertFalse(pool.blocked)

    def test_shortfall_is_not_carried_over_after_unpin_or_commit(self):
        pool = ScheduledDram(100, 80, 50)
        pool.put("a", 50)
        pool.pin("a")
        pool.put("b", 10)
        pool.reserve("c", 20)
        pool.reserve("d", 10)
        pool.begin_batch()  # Two victims requested, only one eligible.
        self.assertEqual(pool.advance(), ["b"])
        self.assertEqual(pool.used_bytes, 80)
        self.assertEqual(pool.last_eviction["skipped"], 3)
        self.assertFalse(pool.blocked)
        pool.unpin("a")
        self.assertTrue(pool.commit("c"))
        self.assertTrue(pool.commit("d"))
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.advance(finish=True), [])
        self.assertIn("a", pool)
        self.assertTrue(pool.read("c"))
        self.assertEqual((pool.used_bytes, pool.evictions), (80, 1))
        self.assertEqual((pool.eviction_rounds, pool.eviction_target, pool.eviction_shortfall), (1, 2, 1))

    def test_phase_boundary_and_hard_limit(self):
        pool = ScheduledDram(20, 90, 35, occupied_bytes=4)
        pool.begin_batch()
        pool.put("a", 8)
        pool.put("b", 7)
        self.assertFalse(pool.reserve("c", 2))  # No synchronous emergency reclaim.
        self.assertEqual((pool.failures, pool.failed_bytes, pool.used_bytes), (1, 2, 19))
        # 95% and two keys give one victim. Counting background occupation
        # or the failed reservation as another key would give two.
        self.assertEqual(pool.advance(finish=True), ["a"])
        self.assertEqual(pool.used_bytes, 11)
        self.assertEqual(pool.advance(finish=True), [])
        self.assertTrue(pool.put("c", 2))
        self.assertEqual(pool.reason("c"), "resident")

    def test_fixed_occupation_increases_pressure_without_adding_keys(self):
        pool = ScheduledDram(100, 80, 50, occupied_bytes=80)
        for key in "abcd":
            pool.put(key, 5)
        self.assertEqual(pool.advance(finish=True), ["a", "b"])
        self.assertEqual(pool.used_bytes, 90)
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.advance(finish=True), ["c"])
        self.assertEqual(pool.used_bytes, 85)
        self.assertFalse(pool.blocked)

    def test_background_cannot_be_reclaimed(self):
        pool = ScheduledDram(100, occupied_bytes=91)
        self.assertEqual(pool.advance(finish=True), [])
        self.assertTrue(pool.blocked)  # Fixed occupation alone exceeds high.
        self.assertEqual((pool.eviction_rounds, pool.eviction_target), (0, 0))
        self.assertEqual(pool.used_bytes, 91)

    def test_unbounded_and_state_keys(self):
        pool = ScheduledDram(None, occupied_bytes=7)
        pool.begin_batch()
        pool.reserve((1, 0), 100)
        pool.promote([(1, 0), 1])
        self.assertEqual(pool.reason((1, 0)), "pending")
        self.assertFalse(pool.reserve((1, 0), 100))
        pool.commit((1, 0))
        self.assertEqual(pool.advance(finish=True), [])
        self.assertEqual((pool.used_bytes, pool.evictions, pool.writes), (107, 0, 1))
