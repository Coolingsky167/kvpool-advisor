"""Independent acceptance cases for the static storage and capacity contracts."""

import json
import unittest

from kvpool_advisor.advisor import DEFAULT_CAPACITY, max_requests, recommend
from kvpool_advisor.planner import plan
from kvpool_advisor.presets import preset
from kvpool_advisor.storage import allocate


GIB = 1 << 30
DUAL_INSTANCE = {"services": 2, "busy_pct": 80}


def a5(full_keys, checkpoints):
    # Feed an independent histogram to avoid testing 06 with its own formulas.
    return allocate([
        {"kind": "full", "count": full_keys, "key_bytes": 25_952_256},
        {"kind": "GDN", "count": 3 * checkpoints, "key_bytes": 21_954_560},
    ])


class AllocationTests(unittest.TestCase):
    def test_align_before_multiplication(self):
        rows = [
            {"kind": "a", "count": 2, "key_bytes": 4095},
            {"kind": "b", "count": 1, "key_bytes": 4096},
            {"kind": "c", "count": 3, "key_bytes": 4097},
            {"kind": "empty", "count": 0, "key_bytes": 30000},
        ]
        result = allocate(rows)
        self.assertEqual(result["key_count"], 6)
        self.assertEqual(result["payload_bytes"], 6 * 4096 + 1)
        self.assertEqual(result["allocated_bytes"], 9 * 4096)
        self.assertEqual(result["largest_key_bytes"], 8192)
        self.assertEqual(result["objects"][2]["aligned_key_bytes"], 8192)
        self.assertNotIn("aligned_key_bytes", rows[0])
        self.assertEqual(allocate(rows, 1)["allocated_bytes"], result["payload_bytes"])

    def test_invalid_objects(self):
        item = dict(kind="x", count=1, key_bytes=3)
        for change in (dict(kind=""), dict(count=True), dict(count=-1), dict(key_bytes=0),
                       dict(key_bytes=1.3), dict(count=None)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                allocate([{**item, **change}])
        for value in (True, None, 0, 0.5, -1):
            with self.assertRaises(ValueError):
                allocate([item], value)


class CapacityTests(unittest.TestCase):
    def test_default_single_instance(self):
        self.assertEqual(DEFAULT_CAPACITY["services"], 1)
        self.assertEqual(DEFAULT_CAPACITY["busy_pct"], 100)
        self.assertEqual(DEFAULT_CAPACITY["current_gib"], 128)
        self.assertEqual(DEFAULT_CAPACITY["waterline_pct"], 90)
        self.assertEqual(DEFAULT_CAPACITY["overhead_pct"], 10)
        for keys, states, required, extra in ((1510, 257, 64, 0), (4672, 288, 160, 32)):
            with self.subTest(full_keys=keys):
                allocation = a5(keys, states)
                result = recommend(allocation, {})
                self.assertEqual(result["required_gib"], required)
                self.assertEqual(result["total_gib"], required)
                self.assertEqual(result["extra_gib"], extra)
                self.assertEqual(result["fits_current"], extra == 0)
                self.assertEqual(result["pressure_gib"], result["pool_pressure_gib"])
                self.assertEqual(result, recommend(allocation, {"busy_pct": None}))
        with self.assertRaisesRegex(ValueError, "单实例"):
            recommend(a5(1510, 257), {"busy_pct": 80})

    def test_all_static_a5_rows(self):
        # Expected per-service recommendations from docs/design/08, table 4.2.
        for keys, states, expected in (
            (1510, 257, (30, 59, 32, 52, 64)),
            (4672, 288, (73, 146, 80, 128, 160)),
            (1510, 131, (25, 50, 28, 44, 55)),
            (4672, 224, (71, 141, 78, 124, 155)),
            (1510, 384, (34, 67, 37, 59, 74)),
            (4672, 384, (76, 152, 84, 134, 167)),
            (1510, 1510, (72, 144, 79, 127, 158)),
            (4672, 4672, (222, 444, 245, 391, 489)),
        ):
            with self.subTest(keys=keys, states=states):
                allocation = a5(keys, states)
                values = tuple(
                    recommend(allocation, dict(services=2, busy_pct=p, overhead_pct=a))["required_gib"]
                    for p, a in [(50, 0), (100, 0), (50, 10), (80, 10), (100, 10)]
                )
                self.assertEqual(values, expected)

    def test_hotspot_and_total(self):
        allocation = a5(4672, 288)
        self.assertEqual(allocation["key_count"], 5536)
        result = recommend(allocation, DUAL_INSTANCE)
        self.assertEqual(result["pressure_gib"], 114.91734375)
        self.assertEqual(result["pool_pressure_gib"], 143.6466796875)
        self.assertEqual(result["headroom_gib"], 0.28265625)
        self.assertEqual(result["max_busy_pct"], 80.19)
        self.assertTrue(result["fits_current"])
        self.assertIsNone(result["host_fits"])
        self.assertTrue(recommend(allocation, {"services": 2, "busy_pct": 80.19})["fits_current"])
        self.assertFalse(recommend(allocation, {"services": 2, "busy_pct": 80.2})["fits_current"])
        self.assertEqual(recommend(allocation, {**DUAL_INSTANCE, "occupied_gib": 1})["required_gib"], 129)
        self.assertEqual(recommend(a5(4768, 288), DUAL_INSTANCE)["required_gib"], 130)
        concentrated = recommend(allocation, {"services": 2, "busy_pct": None, "host_gib": 256})
        self.assertFalse(concentrated["fits_current"])
        self.assertEqual(concentrated["pool_pressure_gib"], result["pool_pressure_gib"])
        self.assertEqual(concentrated["required_gib"], 160)
        self.assertEqual(concentrated["extra_gib"], 32)
        self.assertEqual(concentrated["total_gib"], 320)
        self.assertEqual(concentrated["host_shortfall_gib"], 64)
        self.assertFalse(concentrated["feasible"])
        self.assertFalse(concentrated["host_fits"])
        json.dumps(concentrated, allow_nan=False)

    def test_exact_fit_then_one_more_byte(self):
        options = dict(services=2, current_gib=70, busy_pct=50, overhead_pct=0, host_gib=140)
        row = dict(kind="GQA", count=126, key_bytes=GIB)
        exact = recommend(allocate([row]), options)
        self.assertTrue(exact["fits_current"] and exact["host_fits"])
        self.assertEqual(exact["headroom_gib"], 0)
        self.assertEqual(exact["required_gib"], 70)
        larger = allocate([row, dict(kind="extra", count=1, key_bytes=1)], 1)
        result = recommend(larger, options)
        self.assertFalse(result["fits_current"])
        self.assertFalse(result["feasible"])
        self.assertEqual(result["required_gib"], 71)
        self.assertEqual(result["max_busy_pct"], 49.99)

    def test_decimal_step_and_one_indivisible_key(self):
        single = allocate([dict(kind="x", count=1, key_bytes=3 * GIB // 4)])
        result = recommend(single, dict(
            services=4, overhead_pct=0, waterline_pct=100, busy_pct=25,
            current_gib=0.5, step_gib=0.25, host_gib=3, limit_gib=0.5,
        ))
        self.assertEqual(result["required_gib"], 0.75)
        self.assertEqual(result["extra_gib"], 0.25)
        self.assertFalse(result["fits_current"])
        self.assertTrue(result["host_fits"])
        self.assertFalse(result["limit_fits"])
        self.assertFalse(result["feasible"])

    def test_odd_8b_key_count_changes_sizing_and_reverse_together(self):
        scenario = preset("qwen3-8b").scenario("BF16")
        scenario["deployment"]["local_service_mode"] = "in_process"
        scenario["workload"].update(input_len=128, data_num=93, repeat_rate=.9)
        scenario["capacity"].update(services=2, busy_pct=50, current_gib=1, host_gib=2)
        # One 18 MiB key per request. Each GiB holds at most 46 complete
        # keys under the 90% planning line and the 10% reserve.
        report = plan(scenario)
        row = report["placements"]["selected"]
        self.assertEqual(row["total_gib"], 4)
        self.assertFalse(row["fits_current"])
        self.assertFalse(row["feasible"])
        self.assertAlmostEqual(row["busy_pct"], 100 * 47 / 93)
        self.assertEqual(row["calculation"]["without_reserve_gib"], 2)
        self.assertTrue(any("整键" in text for text in row["warnings"]))
        self.assertEqual(report["reverse"]["selected"], 92)
        self.assertEqual(report["reverse"]["concentrated"], 46)
        scenario["workload"]["data_num"] = 92
        row = plan(scenario)["placements"]["selected"]
        self.assertEqual(row["total_gib"], 2)
        self.assertTrue(row["fits_current"] and row["feasible"])

    def test_whole_keys_across_distinct_sizes_and_summary_fallback(self):
        # All three keys are at least 5 GiB after alignment. An instance
        # must hold two, and placing 5+5 separately from 7 achieves 10.
        rows = [dict(kind="x", count=1, key_bytes=i * GIB - 1) for i in (5, 7, 5)]
        allocation = allocate(rows + [dict(kind="empty", count=0, key_bytes=99 * GIB)])
        cap = dict(services=2, busy_pct=50, waterline_pct=100, overhead_pct=0, step_gib=.5)
        self.assertEqual(recommend(allocation, cap)["required_gib"], 10)
        self.assertEqual(recommend(allocation, {**cap, "busy_pct": 100})["required_gib"], 17)
        with self.assertRaisesRegex(ValueError, "不一致"):
            recommend({**allocation, "allocated_bytes": 18 * GIB}, cap)
        allocation.pop("objects")
        limited = recommend(allocation, cap)
        self.assertEqual(limited["required_gib"], 8.5)
        self.assertTrue(any("未提供对齐" in text for text in limited["warnings"]))

    def test_non_workload_occupancy_and_current_checks(self):
        result = recommend(allocate([]), dict(
            occupied_gib=1.25, temporary_gib=0.75, current_gib=2,
            step_gib=0.25, waterline_pct=80, services=3,
        ))
        self.assertFalse(result["background_fits"])
        self.assertEqual(result["pool_pressure_gib"], 6)
        self.assertEqual(result["total_gib"], 7.5)
        self.assertIsNone(result["max_busy_pct"])
        self.assertFalse(recommend(allocate([]), {"limit_gib": 127})["current_valid"])
        self.assertFalse(recommend(allocate([]), {"services": 2, "host_gib": 255})["current_valid"])
        self.assertFalse(recommend(allocate([]), {"step_gib": 3})["current_valid"])

    def test_bad_inputs(self):
        for options in (
            dict(waterline_pct=0), dict(waterline_pct=101), dict(step_gib=0),
            dict(current_gib=-1), dict(overhead_pct=-1), dict(services=True),
            dict(services=1.5), dict(services=2, busy_pct=49), dict(busy_pct=101),
            dict(occupied_gib=float("inf")), dict(temporary_gib=float("nan")),
            dict(limit_gib="512"), dict(host_gib=-1), dict(missing_field=1),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                recommend(allocate([]), options)
        with self.assertRaises(ValueError):
            recommend({"allocated_bytes": 1, "largest_key_bytes": 2}, {})


class CalculationTests(unittest.TestCase):
    def test_a5_reserve_and_zero_reserve_baseline(self):
        for keys, states, allocated, reserve, total, baseline, gap in (
            (1510, 257, 52.26104736328125, 5.226104736328125, 64, 59, 0.787152099609375),
            (4672, 288, 130.587890625, 13.0587890625, 160, 146, 0.5466796875),
        ):
            with self.subTest(keys=keys):
                allocation = a5(keys, states)
                result = recommend(allocation, {}, explain=True)
                calc = result["calculation"]
                self.assertEqual(calc["allocation_gib"], allocated)
                self.assertEqual(calc["reserve_gib"], reserve)
                self.assertEqual(calc["equalization_gib"], 0)
                self.assertEqual(calc["without_reserve_gib"], baseline)
                self.assertEqual(calc["previous_total_gib"], total - 1)
                self.assertEqual(calc["previous_gap_per_instance_gib"], gap)
                self.assertEqual(result["total_gib"], total)
                self.assertEqual(result["extra_total_gib"], max(0, total - 128))
                self.assertNotIn("calculation", recommend(allocation, {}))

                no_reserve = recommend(allocation, {"overhead_pct": 0}, explain=True)
                detail = no_reserve["calculation"]
                self.assertEqual(detail["reserve_gib"], 0)
                self.assertEqual(detail["before_waterline_gib"], allocated)
                self.assertAlmostEqual(detail["before_rounding_gib"], allocated / 0.9)
                self.assertEqual(detail["without_reserve_gib"], baseline)
                self.assertEqual(no_reserve["total_gib"], baseline)

    def test_dual_instance_breakdown_and_previous_step(self):
        # Only 10 GiB of new keys get the reserve. Each instance already
        # needs 1.5 GiB, and the busiest handles 8.8 GiB of new pressure.
        allocation = allocate([dict(kind="full", count=10, key_bytes=GIB)])
        options = dict(**DUAL_INSTANCE, occupied_gib=1, temporary_gib=0.5,
                       waterline_pct=80, current_gib=12.5, step_gib=0.5)
        report = recommend(allocation, options, explain=True)
        calc = report["calculation"]
        expected = {
            "allocation_gib": 10, "reserve_gib": 1, "background_gib": 3,
            "equalization_gib": 6.6, "before_waterline_gib": 20.6,
            "waterline_allowance_gib": 5.15, "before_rounding_gib": 25.75,
            "rounding_gib": 0.25, "without_reserve_gib": 24,
            "previous_total_gib": 25, "previous_gap_per_instance_gib": 0.3,
        }
        for key, value in expected.items():
            self.assertEqual(calc[key], value, key)
        parts = ("allocation_gib", "reserve_gib", "background_gib",
                 "equalization_gib", "waterline_allowance_gib", "rounding_gib")
        self.assertAlmostEqual(sum(calc[key] for key in parts), report["total_gib"])
        self.assertEqual(report["pool_pressure_gib"], 14)
        self.assertEqual(report["total_gib"], 26)
        self.assertEqual(report["extra_total_gib"], 1)
        self.assertEqual(report["current_total_gib"], calc["previous_total_gib"])
        self.assertEqual(report["headroom_gib"], -calc["previous_gap_per_instance_gib"])
        self.assertFalse(report["fits_current"])
        self.assertTrue(recommend(allocation, {**options, "current_gib": 13})["fits_current"])
        # The adjacent legal tier is independent of a misaligned current size.
        off_step = recommend(allocation, {**options, "current_gib": 12.75}, explain=True)
        self.assertFalse(off_step["current_valid"])
        self.assertEqual(off_step["calculation"], calc)
        self.assertEqual(off_step["extra_total_gib"], 0.5)

    def test_aligned_key_can_override_nominal_share(self):
        allocation = allocate([dict(kind="large", count=1, key_bytes=3 * GIB // 4 - 1)])
        options = dict(services=2, busy_pct=50, waterline_pct=100, overhead_pct=0, step_gib=0.25)
        result = recommend(allocation, options, explain=True)
        calc = result["calculation"]
        self.assertEqual(calc["allocation_gib"], 0.75)
        self.assertEqual(calc["equalization_gib"], 0.75)
        self.assertEqual(calc["waterline_allowance_gib"], 0)
        self.assertEqual(calc["rounding_gib"], 0)
        self.assertEqual(calc["previous_gap_per_instance_gib"], 0.25)
        self.assertEqual(result["total_gib"], 1.5)

    def test_empty_pool_has_no_previous_step(self):
        report = recommend(allocate([]), {}, explain=True)
        calc = report["calculation"]
        self.assertEqual(report["total_gib"], 0)
        self.assertEqual(calc["without_reserve_gib"], 0)
        self.assertIsNone(calc["previous_total_gib"])
        self.assertIsNone(calc["previous_gap_per_instance_gib"])


class ReverseTests(unittest.TestCase):
    def test_default_single_instance_limits(self):
        for prefix_count, expected in ((1, 263), (32, 61)):
            def fits(n):
                groups = min(prefix_count, n)
                allocation = a5(102 * groups + 11 * n, groups + 2 * n)
                return recommend(allocation, {})["fits_current"]

            with self.subTest(prefix_count=prefix_count):
                self.assertEqual(max_requests(fits), expected)
                self.assertTrue(fits(expected))
                self.assertFalse(fits(expected + 1))

    def test_fixed_32_prefix_boundary(self):
        def passed(n, busy):
            groups = min(32, n)
            result = recommend(a5(102 * groups + 11 * n, groups + 2 * n), {"services": 2, "busy_pct": busy})
            return result["fits_current"] and result["current_valid"]

        for busy, target in [(80, 128), (100, 61)]:
            self.assertEqual(max_requests(lambda n: passed(n, busy)), target)
            self.assertTrue(passed(target, busy))
            self.assertFalse(passed(target + 1, busy))

    def test_search_bounds(self):
        for n in (0, 1, 2, 17, 22, 23, 50):
            with self.subTest(n=n):
                self.assertEqual(max_requests(lambda k: k <= n, limit=23), min(n, 23))
        self.assertEqual(max_requests(lambda n: True, limit=1), 1)
        with self.assertRaises(ValueError):
            max_requests(lambda n: 1)
        with self.assertRaises(ValueError):
            max_requests(lambda n: True, limit=0)


if __name__ == "__main__":
    unittest.main()
