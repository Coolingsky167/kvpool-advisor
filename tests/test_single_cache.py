"""Single-tier comparison mode, including partial pages and oversized paths."""

import json
import random
from fractions import Fraction
from unittest import TestCase

from kvpool_advisor.single_cache import run_single
from kvpool_advisor.trace import Request


def literal_trie(requests, capacity):
    """Slow oracle: enumerate all live leaves for every individual eviction."""
    parents, touched = {}, {}
    clock = 0
    for req in requests:
        protected = set()
        for key in req.keys:
            if key not in parents:
                break
            clock += 1
            touched[key] = clock
            protected.add(key)
        writes = evictions = 0
        for i in range(len(protected), len(req.keys)):
            if len(parents) == capacity:
                victims = set(parents).difference(parents.values(), protected)
                if not victims:
                    break
                oldest = min(victims, key=touched.get)
                del parents[oldest]
                evictions += 1
            parent = req.keys[i-1] if i else None
            if i and parent not in parents:
                break
            clock += 1
            key = req.keys[i]
            parents[key], touched[key] = parent, clock
            writes += 1
        yield len(protected), writes, evictions, len(parents)


class SingleCacheTests(TestCase):
    def test_tail_is_transferred_whole_and_scored_only_for_its_tokens(self):
        trace = (Request(7, 6, (1, 2)),) * 2 + (Request(8, 8, (1, 3)),) * 2
        m, rows = run_single(trace, 4, Fraction(10, 3), 10, 1, detail=True)
        self.assertEqual([r["external_tokens"] for r in rows], [6, 4, 8])
        self.assertEqual([r["request"] for r in rows], [2, 3, 4])
        self.assertEqual([r["group"] for r in rows], [7, 8, 8])
        self.assertEqual((m["tokens"], m["external_tokens"], m["computed_tokens"]), (22, 18, 4))
        self.assertEqual((m["reads"], m["writes"], m["evictions"]), (5, 1, 0))
        self.assertAlmostEqual(m["read_bytes"], 50 / 3)
        self.assertAlmostEqual(m["write_bytes"], 10 / 3)
        self.assertEqual((m["capacity_blocks"], m["used_bytes"], m["peak_bytes"]), (3, 10, 10))
        self.assertTrue(m["underfilled"])  # At the end of warm-up only two blocks were resident.
        self.assertEqual(m["reuse_rate"], 18 / 22)
        self.assertEqual(m["reuse_rate"], m["external_share"])
        self.assertEqual(m["reuse_rate"], m["external_rate"])
        self.assertEqual((m["hbm_rate"], m["hbm_tokens"], m["hbm_evictions"], m["peak_slots"]),
                         (0, 0, 0, 0))
        json.dumps((m, rows), allow_nan=False)

    def test_cache_smaller_than_one_page_and_unlimited(self):
        trace = (Request(1, 3, (1,)),) * 3
        for capacity in (0, 8):
            m, rows = run_single(trace, 4, 9, capacity, 1, detail=True)
            self.assertEqual([r["cause"] for r in rows], ["no_capacity"] * 2)
            self.assertEqual(m["computed_tokens"], 6)
            for k in ("capacity_blocks", "external_tokens", "used_bytes", "peak_bytes",
                      "reads", "writes", "evictions", "failures", "underfilled", "blocked"):
                self.assertFalse(m[k])
        m, rows = run_single(trace, 4, 9, None, 1)
        self.assertEqual(rows, [])
        self.assertEqual((m["external_tokens"], m["computed_tokens"], m["writes"]), (6, 0, 0))
        self.assertIsNone(m["capacity_blocks"])
        self.assertFalse(m["underfilled"])

    def test_previous_hits_are_protected_but_new_leaves_can_be_evicted(self):
        long = Request(1, 12, (1, 2, 3))
        short = Request(1, 8, (1, 2))
        m, rows = run_single((long, long, short, long), 4, 10, 20, 0, detail=True)
        self.assertEqual([r["external_tokens"] for r in rows], [0, 4, 4, 8])
        self.assertEqual([r["writes"] for r in rows], [2, 1, 1, 0])
        self.assertEqual([r["evictions"] for r in rows], [1, 1, 0, 0])
        self.assertEqual([r["used_bytes"] for r in rows], [10, 10, 20, 20])
        self.assertFalse(m["underfilled"])
        self.assertEqual(m["failures"], 0)
        # Warm-up filled the pool transiently before dropping the last new leaf.
        m, _ = run_single((long, long), 4, 10, 20, 1)
        self.assertFalse(m["underfilled"])
        self.assertEqual((m["peak_bytes"], m["used_bytes"], m["evicted_bytes"]), (20, 10, 10))
        self.assertEqual((m["reads"], m["writes"], m["evictions"]), (1, 1, 1))

    def test_original_sequence_numbers_and_limited_detail(self):
        trace = tuple(Request(1, 4, (i % 2 + 1,)) for i in range(205))
        m, rows = run_single(trace, 4, 8, 8, 2, detail=True, detail_limit=200)
        self.assertEqual((len(rows), rows[0]["request"], rows[-1]["request"]), (200, 3, 202))
        self.assertEqual(m["causes"], {"evicted": 203})
        self.assertEqual(m["tokens"], 203 * 4)
        self.assertEqual((m, []), run_single(trace, 4, 8, 8, 2, detail=True, detail_limit=0))
        self.assertEqual((m, []), run_single(trace, 4, 8, 8, 2))

    def test_exact_fractional_capacity_and_empty_window(self):
        # Converting this fractional block size to float first would admit two blocks.
        block_bytes = Fraction(2**60 + 1, 2**60)
        trace = (Request(1, 2, (1,)),)
        m, rows = run_single(trace, 2, block_bytes, 2, 1, detail=True)
        self.assertEqual(m["capacity_blocks"], 1)
        self.assertEqual((m["tokens"], m["reads"], m["writes"], m["evictions"]), (0, 0, 0, 0))
        self.assertEqual(m["used_blocks"], 1)
        self.assertIsNone(m["external_rate"])
        self.assertEqual(rows, [])

    def test_compares_all_events_to_a_literal_branching_trie(self):
        rng = random.Random(932)
        nodes, trace = {}, []
        for i in range(200):
            path = ()
            keys = []
            for _ in range(rng.randint(1, 7)):
                path += (rng.randrange(3),)
                keys.append(nodes.setdefault(path, len(nodes) + 1))
            trace.append(Request(i + 1, 4 * len(keys) - rng.randrange(4), tuple(keys)))
        for cap in (*range(15), 30, None):
            with self.subTest(cap=cap):
                expected = list(literal_trie(trace, cap))
                m, rows = run_single(tuple(trace), 4, 1, cap, 3, detail=True)
                self.assertEqual([(r["reads"], r["writes"], r["evictions"], r["used_bytes"])
                                  for r in rows], expected[3:])
                self.assertEqual([r["external_tokens"] for r in rows],
                                 [min(req.tokens, h * 4) for req, (h, *_) in zip(trace[3:], expected[3:])])
                for k in ("reads", "writes", "evictions", "external_tokens", "computed_tokens"):
                    self.assertEqual(m[k], sum(r[k] for r in rows))

    def test_invalid_parameters_and_missing_tail(self):
        trace = (Request(1, 4, (1,)),)
        for args in ((0, 1, 1, 0), (4, 0, 1, 0), (4, 1.5, 1, 0), (4, 1, -1, 0),
                     (4, 1, True, 0), (4, 1, 1, -1), (4, 1, 1, 2)):
            with self.assertRaises(ValueError):
                run_single(trace, *args)
        with self.assertRaises(ValueError):
            run_single(trace, 4, 1, 1, 0, detail_limit=-1)
        with self.assertRaisesRegex(ValueError, "尾块"):
            run_single((Request(1, 5, (1,)),), 4, 1, 1, 0)
