"""HBM slot behavior independent of the replay policy and DRAM size."""

import unittest

from kvpool_advisor.hbm import HBM


class HBMTest(unittest.TestCase):
    def test_weighted_snapshots_release_and_evict_atomically(self):
        pool = HBM(6)
        slots = [pool.allocate("A"), pool.allocate("B"), pool.allocate("state", 4)]
        pool.release_many(slots)
        locked = pool.pin("state")
        with self.assertRaises(ValueError):
            pool.allocate("too large", 3)
        self.assertEqual((pool.active, pool.peak_active, pool.evictions), (4, 6, 0))
        temp = pool.allocate(width=2)
        self.assertEqual(pool.evictions, 2)
        pool.release(temp)
        pool.release(locked)
        pool.allocate("C", 3)
        self.assertNotIn("state", pool)
        self.assertEqual((pool.active, pool.evictions), (3, 3))

    def test_usable_capacity_is_lazy_and_excludes_null(self):
        for invalid in (True, -1, 0, 2.5, None):
            with self.subTest(slots=invalid), self.assertRaises(ValueError):
                HBM(invalid)
        pool = HBM(10**12)
        self.assertEqual(pool.allocate(0), 1)
        self.assertIn(0, pool)
        self.assertEqual(pool.active, 1)

    def test_probe_preserves_release_order_and_pin_refreshes_it(self):
        pool = HBM(3)
        ids = [pool.allocate(key) for key in ("A", "B", "C")]
        pool.release_many(reversed(ids))
        self.assertIn("C", pool)
        self.assertEqual(pool.allocate("D"), ids[2])
        self.assertNotIn("C", pool)
        pool.release(pool.pin("B"))
        self.assertEqual(pool.allocate("E"), ids[0])
        self.assertNotIn("A", pool)
        self.assertIn("B", pool)
        self.assertEqual((pool.active, pool.peak_active, pool.evictions), (2, 3, 2))

    def test_no_eviction_until_all_references_are_released(self):
        pool = HBM(1)
        slot = pool.allocate("K")
        self.assertEqual(pool.pin("K"), slot)
        self.assertEqual((pool.active, pool.peak_active), (1, 1))
        pool.release(slot)
        with self.assertRaisesRegex(ValueError, "HBM"):
            pool.allocate("L")
        self.assertEqual((pool.active, pool.evictions), (1, 0))
        self.assertNotIn("L", pool)
        pool.release(slot)
        self.assertEqual(pool.active, 0)
        self.assertIn("K", pool)
        self.assertEqual(pool.allocate("L"), slot)
        self.assertNotIn("K", pool)

    def test_duplicates_consume_distinct_physical_slots(self):
        pool = HBM(2)
        key = ("full", 56)
        first, second = pool.allocate(key), pool.allocate(key)
        self.assertNotEqual(first, second)
        pool.release_many([first, second])
        self.assertEqual(pool.pin(key), first)
        pool.release(first)
        self.assertEqual(pool.allocate(("state", 56)), second)
        self.assertIn(key, pool)
        self.assertEqual(pool.allocate("tail"), first)
        self.assertNotIn(key, pool)
        self.assertEqual(pool.evictions, 2)

    def test_evicted_first_copy_leaves_another_copy_reusable(self):
        pool = HBM(2)
        first, second = pool.allocate("K"), pool.allocate("K")
        pool.release_many([first, second])
        self.assertEqual(pool.allocate(), first)
        self.assertEqual(pool.pin("K"), second)
        self.assertEqual((pool.active, pool.evictions), (2, 1))

    def test_temporary_slots_are_reused_before_evicting_idle_cache(self):
        pool = HBM(3)
        cached = pool.allocate("A")
        tmp1, tmp2 = pool.allocate(), pool.allocate()
        pool.release_many([cached, tmp1, tmp2])
        self.assertNotIn(None, pool)
        self.assertEqual(pool.allocate("B"), tmp2)
        self.assertEqual(pool.allocate(), tmp1)
        self.assertIn("A", pool)
        self.assertEqual(pool.evictions, 0)

    def test_invalid_references_do_not_change_occupancy(self):
        pool = HBM(2)
        slot = pool.allocate("A")
        with self.assertRaises(ValueError):
            pool.pin("missing")
        for invalid in (-1, 0, 2, 1.0, True):
            with self.subTest(slot=invalid), self.assertRaises(ValueError):
                pool.release(invalid)
        self.assertEqual(pool.active, 1)
        pool.release(slot)
        with self.assertRaises(ValueError):
            pool.release(slot)
        self.assertEqual((pool.active, pool.peak_active, pool.evictions), (0, 1, 0))
