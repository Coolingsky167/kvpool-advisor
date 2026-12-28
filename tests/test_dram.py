import unittest

from kvpool_advisor.dram import Dram


def replay(capacity, sequence):
    """One allocation batch per miss and one idle check for the entire trace."""
    pool = Dram(capacity)
    for key in sequence:
        if not pool.read(key):
            pool.reserve_batch((key,), 1)
            pool.publish()
            pool.advance()
    pool.advance(finish=True)
    return pool


class DramTests(unittest.TestCase):
    def test_ten_request_trace(self):
        for capacity, tokens, failures in [(4, 384, 2), (5, 640, 0), (6, 640, 0), (None, 640, 0)]:
            with self.subTest(capacity=capacity):
                pool = replay(capacity, "ABCDEBCDEA")
                self.assertEqual(pool.reads * 128, tokens)
                self.assertEqual(pool.writes + pool.reads + pool.failures, 10)
                self.assertEqual(pool.read_misses, pool.writes + pool.failures)
                self.assertEqual(pool.failures, failures)
        self.assertEqual(replay(5, "ABCDEABCDE").reads, 5)
        # The same ten accesses in two orders. The early failed write of F
        # evicts A before reuse, leaving B, C and D available.
        self.assertEqual(replay(5, "ABCDEABCDF").reads, 4)
        self.assertEqual(replay(5, "ABCDEFABCD").reads, 3)

    def test_larger_capacity_can_miss_when_smaller_hits(self):
        sequence = [*range(1, 40), 5]
        # The first snapshots are 92%, 92%, 90% with 37, 38, 38 keys
        # respectively at publication. Only capacity 40 loses key 5.
        pools = [replay(c, sequence) for c in (39, 40, 41)]
        self.assertEqual([p.evictions for p in pools], [4, 5, 4])
        self.assertEqual([p.reads for p in pools], [1, 0, 1])
        self.assertTrue(all(p.failures == 0 for p in pools))

    def test_strict_high_water_and_recency(self):
        pool = Dram(10)
        for key in "ABCDEFGHI":
            self.assertTrue(pool.put(key, 1))
        self.assertFalse(pool.begin_batch())  # exactly 90%
        self.assertTrue(pool.read("A"))
        self.assertIn("B", pool)
        self.assertIsNone(pool.reserve_batch(["C"], 1))  # A duplicate refreshes C.
        self.assertEqual((pool.reads, pool.writes), (1, 9))
        self.assertEqual(pool.reserve_batch(["J"], 1), (False, ["J"]))
        pool.publish()
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.peak_bytes, 10)
        self.assertEqual(pool.advance(finish=True), ["B", "D"])
        self.assertEqual(pool.used_bytes, 8)
        self.assertEqual((pool.evictions, pool.evicted_bytes), (2, 2))
        self.assertEqual([k for k in "ABCDEFGHIJ" if k not in pool], ["B", "D"])
        self.assertEqual(pool.reason("B"), "evicted")
        self.assertEqual(pool.reason("Z"), "cold")

    def test_publication_and_cancel(self):
        pool = Dram(None, occupied_bytes=10)
        self.assertTrue(pool.reserve("A", 3))
        self.assertFalse(pool.reserve("A", 3))
        self.assertFalse(pool.put("A", 3))
        self.assertFalse(pool.pin("A"))
        self.assertFalse(pool.read("A"))
        self.assertEqual(pool.reason("A"), "pending")
        self.assertEqual(pool.used_bytes, 13)
        self.assertTrue(pool.cancel("A"))
        self.assertFalse(pool.cancel("A"))
        self.assertFalse(pool.commit("A"))
        self.assertEqual(pool.used_bytes, 10)
        pool.reserve("A", 3)
        self.assertTrue(pool.commit("A"))
        self.assertFalse(pool.commit("A"))
        self.assertFalse(pool.cancel("A"))
        self.assertTrue(pool.read("A"))
        self.assertEqual(pool.reason("A"), "resident")
        self.assertEqual((pool.writes, pool.write_bytes), (1, 3))
        self.assertEqual((pool.reads, pool.read_bytes), (1, 3))
        self.assertEqual((pool.used_bytes, pool.peak_bytes), (13, 13))

    def test_skip_pinned_and_wait_for_new_pressure_after_release(self):
        pool = Dram(10)
        for key in "ABCDEFGHI":
            pool.put(key, 1)
            pool.pin(key)
        pool.pin("B")
        pool.reserve_batch(["J"], 1)
        pool.publish()
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.advance(finish=True), ["J"])
        self.assertEqual(pool.reason("J"), "evicted")
        self.assertEqual(pool.used_bytes, 9)
        self.assertEqual((pool.eviction_target, pool.eviction_shortfall), (2, 1))
        self.assertFalse(pool.blocked)
        self.assertTrue(pool.unpin("B"))
        self.assertIn("B", pool)
        self.assertTrue(pool.unpin("B"))
        self.assertFalse(pool.unpin("B"))
        self.assertEqual(pool.advance(), [])
        self.assertIn("B", pool)
        pool.reserve_batch(["K"], 1)
        pool.publish()
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.advance(finish=True), ["B", "K"])
        self.assertEqual(pool.used_bytes, 8)
        self.assertNotIn("B", pool)

    def test_pins_do_not_change_recency(self):
        pool = replay(10, "ABCDEFGHI")
        pool.pin("A")
        pool.pin("B")
        pool.unpin("A")
        pool.reserve_batch(["J"], 1)
        pool.publish()
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.advance(finish=True), ["A", "C"])
        self.assertEqual([k for k in "ABCDEFGHIJ" if k not in pool], ["A", "C"])

    def test_background_and_variable_sizes(self):
        pool = Dram(100, occupied_bytes=25)
        pool.put("A", 4)
        pool.put("B", 61)
        self.assertEqual(pool.used_bytes, 90)
        self.assertEqual(pool.reserve_batch(["C"], 4), (False, ["C"]))
        self.assertNotIn("C", pool)
        pool.publish()
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.write_bytes, 69)
        # Both passes target one key. Evicting A leaves usage above high,
        # while evicting B on the next allocation takes it well below low.
        self.assertEqual(pool.reserve_batch(["D"], 3), (True, ["D"]))
        pool.publish()
        self.assertEqual(pool.advance(), ["A"])
        self.assertEqual((pool.used_bytes, pool.peak_bytes), (93, 97))
        self.assertEqual((pool.evictions, pool.evicted_bytes), (1, 4))
        self.assertEqual(pool.reserve_batch(["A"], 4), (True, ["A"]))
        pool.publish()
        self.assertEqual(pool.advance(), ["B"])
        self.assertEqual(pool.reason("A"), "resident")
        self.assertEqual(pool.used_bytes, 36)
        self.assertEqual(pool.evicted_bytes, 65)

    def test_only_immutable_background_above_high_blocks_the_pool(self):
        self.assertTrue(Dram(10, occupied_bytes=10).blocked)
        pool = Dram(10, occupied_bytes=9)
        pool.reserve_batch(["A"], 1)
        self.assertTrue(pool.begin_batch())
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.eviction_shortfall, 1)
        self.assertFalse(pool.blocked)
        self.assertEqual(pool.evictions, 0)
        self.assertTrue(pool.commit("A"))
        self.assertEqual(pool.advance(), [])
        self.assertIn("A", pool)
        self.assertEqual(pool.advance(finish=True), ["A"])
        self.assertEqual(pool.reason("A"), "evicted")
        self.assertEqual(pool.used_bytes, 9)
        pool = Dram(10)
        pool.reserve("A", 10)
        self.assertTrue(pool.begin_batch())
        pool.cancel("A")
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.eviction_target, 0)
        self.assertFalse(pool.blocked)

    def test_hard_limit_does_not_evict_to_admit_oversize_writes(self):
        pool = Dram(10)
        pool.put("A", 8)
        self.assertEqual(pool.reserve_batch(["B"], 3), (False, []))
        pool.publish()
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.reason("B"), "failed")
        self.assertIn("A", pool)
        self.assertEqual((pool.used_bytes, pool.peak_bytes), (8, 8))
        self.assertEqual((pool.failures, pool.failed_bytes), (1, 3))
        self.assertEqual(pool.evictions, 0)
        pool.reserve_batch(["C"], 2)
        pool.publish()
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.reserve_batch(["B"], 3), (True, []))
        self.assertEqual((pool.failures, pool.failed_bytes), (2, 6))
        pool.publish()
        self.assertEqual(pool.advance(), ["A"])
        self.assertEqual(pool.reserve_batch(["B"], 3), (False, ["B"]))
        pool.publish()
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.reason("B"), "resident")
        self.assertFalse(Dram(0).put("A", 1))

    def test_exact_decimal_thresholds_and_large_allocations(self):
        unit = 10**16
        pool = Dram(1000 * unit, high_pct=90.1, low_pct=80.1)
        pool.put(None, 100 * unit)
        pool.put("B", 801 * unit)
        self.assertFalse(pool.begin_batch())
        self.assertEqual(pool.evictions, 0)
        pool.reserve_batch([("C", 1)], 1)
        pool.publish()
        self.assertEqual(pool.advance(), [])
        self.assertEqual(pool.advance(finish=True), [None])
        self.assertEqual(pool.last_eviction["trigger_pct"], 90)
        self.assertEqual(pool.used_bytes, 801 * unit + 1)

    def test_validation(self):
        for params in [(-1,), (True,), (0.1,), (1, 50, 50), (1, 101, 80),
                       (2, 90, -1), (2, 90, 80, 3), (2, 90, 80, -1),
                       (2, float("nan")), (2, "90"), (2, 90, False)]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                Dram(*params)
        for invalid_size in (-1, 0, 1.5, True):
            with self.subTest(size=invalid_size), self.assertRaises(ValueError):
                Dram(None).put("A", invalid_size)
