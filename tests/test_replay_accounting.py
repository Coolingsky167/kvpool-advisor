"""The accounting policy and cross-request HBM reuse are independent."""

from collections import Counter
from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_advisor import settings
from kvpool_advisor.replay_cache import CacheMiss, ReplayCache
from kvpool_advisor.single_cache import run_single
from kvpool_advisor.trace import Request
from kvpool_advisor.workload import PC90_WORKLOAD


R1_BLOCK = 35_979_264
STEP = R1_BLOCK / 2**30


def small(**opts):
    data = get_profile("deepseek-r1").scenario()
    data["deployment"]["block_alignment"] = 512
    data["workload"].update(input_len=1025, shared_tokens=1025, data_num=4, prefix_num=1)
    data["capacity"].update(step_gib=STEP, current_gib=3*STEP)
    data["replay"] = opts
    return data


class AccountingTests(TestCase):
    def test_defaults_and_legacy_single_detection(self):
        self.assertEqual(settings({})["accounting"], "pool")
        self.assertTrue(settings({})["hbm_enabled"])
        for key, value in (("warmup_pct", 0), ("trace_source", "synthetic"), ("single_block_size", 512)):
            old = plan(small(hbm_enabled=False, **{key: value}))["replay"]
            self.assertEqual(old["settings"]["accounting"], "reference")
            self.assertIn("兼容旧版", old["warnings"][0])
            with self.assertRaises(ValueError):
                settings({"accounting": "pool", "hbm_enabled": False, key: value})
        for bad in (None, "", "hbm", 0):
            with self.assertRaises(ValueError):
                settings({"accounting": bad})

    def test_pool_without_local_reuse_keeps_publication_and_eviction_rules(self):
        enabled = plan(small())["replay"]
        disabled = plan(small(hbm_enabled=False, hbm_blocks=0, hbm_gib=0))["replay"]
        self.assertEqual(disabled["settings"]["accounting"], "pool")
        self.assertEqual(disabled["settings"]["high_pct"], 90)
        self.assertNotIn("hbm_blocks", disabled["settings"])
        self.assertEqual((disabled["hbm_slots"], disabled["min_slots"]), (0, 3))
        self.assertEqual(enabled["reference"]["hbm_tokens"], 3*1024)
        self.assertEqual(disabled["reference"]["hbm_tokens"], 0)
        self.assertEqual(disabled["reference"]["external_tokens"], 3*1024)
        self.assertEqual(disabled["reference"]["writes"], 2)
        self.assertEqual(enabled["reference"]["writes"], 2)
        self.assertEqual(disabled["reference"]["computed_tokens"], 1028)
        self.assertEqual(disabled["reference"]["hbm_evictions"], 0)
        with self.assertRaisesRegex(ValueError, "水线"):
            plan(small(hbm_enabled=False, low_pct=90, high_pct=80))

    def test_flash_next_pc90_boundaries_by_accounting_not_hbm_switch(self):
        data = get_profile("qwen3.8-flash-next").scenario()
        data["workload"] = {**PC90_WORKLOAD, "prefix_num": 32}
        for name, cap, endpoint in (("pool", 254, 896), ("reference", 99, 921)):
            points = []
            for enabled in (False, True):
                opts = dict(accounting=name, hbm_enabled=enabled, target_pct=95,
                            min_gib=cap-1, max_gib=cap)
                if name == "reference":
                    opts["warmup_pct"] = 0
                r = plan(dict(data, replay=opts))["replay"]
                self.assertEqual(r["selected_gib"], cap)
                self.assertFalse(r["points"][0]["meets"])
                self.assertEqual(r["trace"][32]["external_tokens"], endpoint*128)
                self.assertEqual(r["reference"]["external_tokens"], 96*endpoint*128)
                self.assertEqual(r["reference"]["hbm_tokens"], 0)
                points.append([(p["external_tokens"], p["writes"], p["evictions"]) for p in r["points"]])
            self.assertEqual(points[0], points[1])

    def test_reference_hbm_splits_partial_tails_and_scores_only_after_warmup(self):
        data = small(accounting="reference", hbm_blocks=3, warmup_pct=25, external_target_pct=100)
        r = plan(data)["replay"]
        self.assertEqual((r["hbm_slots"], r["selected_gib"]), (2, 3*STEP))
        self.assertEqual(r["trace"][0]["request"], 2)
        self.assertEqual(r["reference"]["hbm_tokens"], 3*512)
        self.assertEqual(r["reference"]["external_tokens"], 3*513)
        self.assertEqual(r["reference"]["external_rate"], 1)
        self.assertEqual(r["reference"]["causes"], {"both": 3})
        self.assertEqual(r["reference"]["read_bytes"], 6*R1_BLOCK)
        self.assertEqual(r["points"][1]["external_tokens"], 0)
        self.assertEqual(r["points"][2]["external_tokens"], r["reference"]["external_tokens"])
        self.assertIn("官网", " ".join(r["warnings"]))
        data["replay"].update(hbm_blocks=4)
        covered = plan(data)["replay"]
        self.assertEqual(covered["reference"]["hbm_rate"], 1)
        self.assertIsNone(covered["reference"]["external_rate"])
        self.assertNotIn("retention", covered["reference"])
        self.assertIsNone(covered["selected_gib"])
        self.assertIn("无定义", covered["reason"])

    def test_reference_variable_paths_against_independent_per_request_attribution(self):
        rows = (Request(1, 513, (1, 2)), Request(2, 1536, (1, 3, 4)),
                Request(3, 1024, (1, 3)), Request(4, 1, (5,))) * 4
        meta = dict(count=len(rows), block_size=512, groups_known=True)
        for slots in (1, 2, 3, 5):
            data = small(accounting="reference", hbm_blocks=slots+1, warmup_pct=25)
            del data["workload"]
            with patch("kvpool_advisor.dataset_trace._read", return_value=(rows, meta, "test")):
                r = plan(dict(data, dataset_trace="r1_chat_1"))["replay"]
            _, local = run_single(rows, 512, R1_BLOCK, slots*R1_BLOCK, 4, detail=True)
            for p in r["points"]:
                _, pool = run_single(rows, 512, R1_BLOCK, int(p["gib"] * 2**30), 4, detail=True)
                extra = sum(max(0, d["external_tokens"] - h["external_tokens"]) for h, d in zip(local, pool))
                self.assertEqual(p["external_tokens"], extra)
                self.assertEqual(p["computed_tokens"] + p["hbm_tokens"] + extra, p["tokens"])
                self.assertEqual(p["writes"], sum(d["writes"] for d in pool))
                self.assertEqual(p["reads"], sum(max(0, d["reads"]-h["reads"]) for h, d in zip(local, pool)))
            self.assertEqual(r["current"]["causes"], dict(Counter(row["cause"] for row in r["trace"])))

    def test_cache_separates_modes_and_reuses_the_same_unscored_curve(self):
        cache = ReplayCache()
        data = small(accounting="reference", hbm_enabled=True, hbm_blocks=3, warmup_pct=0)
        plan(data, replay_cache=cache)
        with patch("kvpool_advisor.single_planner._index", side_effect=AssertionError):
            data["replay"]["target_pct"] = 95
            result = plan(data, replay_cache=cache, cache_only=True)
            self.assertEqual(result["replay"]["selected_gib"], 3*STEP)
            for change in (dict(hbm_enabled=False), dict(hbm_blocks=4)):
                with self.assertRaises(CacheMiss):
                    plan(dict(data, replay={**data["replay"], **change}), replay_cache=cache, cache_only=True)
        with self.assertRaises(CacheMiss):
            plan(small(hbm_enabled=False), replay_cache=cache, cache_only=True)
