"""Compare the reusable rank index to the per-request single cache."""

import json
import math
import random
from fractions import Fraction
from unittest import TestCase

from kvpool_advisor.single_cache import run_single
from kvpool_advisor.single_curve import build_curve, measure_curve
from kvpool_advisor.trace import Request


class SingleCurveTests(TestCase):
    def compare(self, requests, width, warm, capacities, limit=None):
        curve = build_curve(requests, width, warm, detail_limit=limit)
        # Exercise the same JSON round trip used by ReplayCache.
        raw = json.dumps(curve, allow_nan=False)
        self.assertEqual(curve, json.loads(raw))
        curve = json.loads(raw)
        cost = Fraction(19, 3)
        for cap in capacities:
            with self.subTest(blocks=cap, warm=warm, width=width):
                budget = None if cap is None else math.ceil(cap * cost)
                expected = run_single(requests, width, cost, budget, warm,
                                      detail=True, detail_limit=limit)
                self.assertEqual(measure_curve(curve, cost, cap, detail=True), expected)
                self.assertEqual(measure_curve(curve, cost, cap), (expected[0], []))
        self.assertEqual(json.dumps(curve), raw)

    def test_branch_ranks_before_touch_and_partial_tail_weight(self):
        trace = (
            Request(1, 9, (0, 2, 3)), Request(1, 5, (0, 5)),
            Request(2, 10, (0, 2, 3)), Request(2, 1, (2**60,)),
        )
        c = build_curve(trace, 4, 1)
        self.assertEqual((c["unique_blocks"], c["warm_blocks"], c["max_length"]), (5, 3, 3))
        self.assertFalse(c["equal_length"])
        self.assertEqual([p["ranks"] for p in c["preview"]], [[1], [1, 3, 4], []])
        self.assertEqual([p["unique_blocks"] for p in c["preview"]], [4, 4, 5])
        self.assertEqual(c["ranks"], [0, 1, 3, 4])
        self.assertEqual(c["hits"], [0, 8, 12, 14])
        self.assertEqual(c["reads"], [0, 2, 3, 4])
        self.assertEqual(c["roots"], [0, 2, 2, 2])
        self.compare(trace, 4, 1, (None, 0, 3, 4, 5, 6))
        with self.assertRaisesRegex(ValueError, "run_single"):
            measure_curve(c, 10, 2)

    def test_fixed_long_prompts_also_work_below_one_request(self):
        head = tuple(range(2047))
        trace = tuple(Request(i, 131072, head + (9000 + i % 2,)) for i in range(10))
        caps = (0, 1, 2, 199, 2047, 2048, 2049, 2050, None)
        for warm in (0, 2):
            self.compare(trace, 64, warm, caps)
        stats, rows = measure_curve(build_curve(trace, 64, 0), 1, 2, detail=True)
        self.assertEqual((stats["peak_blocks"], stats["used_blocks"]), (2, 1))
        self.assertEqual([r["reads"] for r in rows], [0] + [1] * 9)
        self.assertEqual((stats["writes"], stats["evictions"]), (11, 10))

    def test_random_branching_traces_match_all_counters_and_rows(self):
        rng = random.Random(196)
        for fixed in (True, False):
            ids, trace = {}, []
            for i in range(100):
                n = 6 if fixed else rng.randint(1, 9)
                branch, path = (), []
                for _ in range(n):
                    branch += (rng.randrange(3),)
                    path.append(ids.setdefault(branch, len(ids) * 2**40))
                trace.append(Request(i, n * 5 - rng.randrange(5), tuple(path)))
            trace = tuple(trace)
            caps = (0, *range(1 if fixed else 9, 18), 55, 205, 1000, None)
            for warm in (0, 21, 100):
                self.compare(trace, 5, warm, caps)

    def test_preview_is_bounded_and_does_not_truncate_statistics(self):
        trace = (Request(1, 1, (0,)),) * 210
        c = build_curve(trace, 4, 3)
        self.assertEqual(len(c["preview"]), 200)
        m, rows = measure_curve(c, 1, 2, detail=True)
        self.assertEqual((rows[0]["request"], rows[-1]["request"]), (4, 203))
        self.assertEqual((m["tokens"], m["external_tokens"], m["reads"]), (207, 207, 207))
        self.assertTrue(m["underfilled"])
        self.compare(trace, 4, 3, (0, 1, 2, None), limit=0)
        self.compare(trace, 4, 3, (0, 1, 2, None), limit=7)
        self.compare((), 4, 0, (0, 1, None))

    def test_invalid_arguments(self):
        trace = (Request(1, 2, (0,)),)
        for width, warm, limit in ((0, 0, 1), (2, -1, 1), (2, 2, 1), (2, 0, -1), (1, 0, 0)):
            with self.assertRaises(ValueError):
                build_curve(trace, width, warm, detail_limit=limit)
        c = build_curve(trace, 2, 0)
        for cost, blocks in ((0, None), (True, 0), (1.5, 1), (1, -1), (1, False)):
            with self.assertRaises(ValueError):
                measure_curve(c, cost, blocks)
