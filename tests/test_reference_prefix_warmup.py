"""AISBench prepends new prefix probes. The site warm-up skips existing rows."""

import json
from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import CacheMiss, ReplayCache
from kvpool_advisor.single_cache import run_single
from kvpool_advisor.single_trace import load_single_trace, trace_info
from kvpool_advisor.site_trace import export_jsonl
from kvpool_advisor.workload import PC90_WORKLOAD


def scenario(groups=1, **load):
    item = get_profile("qwen3.8-flash-next").scenario()
    item["workload"] = dict(PC90_WORKLOAD, prefix_num=groups, prefix_test=True, **load)
    item["deployment"].update(block_alignment=1792, max_batched_tokens=8192)
    item["replay"] = dict(accounting="reference", hbm_enabled=False)
    return item


class ReferencePrefixWarmupTests(TestCase):
    def test_pc90_reference_both_groups_cold_and_warm(self):
        for groups in (1, 32):
            for enabled in (False, True):
                with self.subTest(groups=groups, prefix_test=enabled):
                    item = scenario(groups)
                    item["workload"]["prefix_test"] = enabled
                    item["replay"].update(warmup_pct=0, external_target_pct=88.8671875)
                    report = plan(item)
                    replay = report["replay"]
                    info, ref = replay["single"], replay["reference"]
                    probes = groups if enabled else 0
                    hits = (128 if enabled else 128 - groups) * 65 * 1792
                    self.assertEqual(report["workload"]["data_num"], 128)
                    self.assertEqual((info["total_requests"], info["warmup_requests"],
                                      info["measured_requests"]), (128 + probes, probes, 128))
                    self.assertEqual(info["prefix_warmup_requests"], probes)
                    self.assertEqual(ref["tokens"], 128 * 131072)
                    self.assertEqual(ref["external_tokens"], hits)
                    self.assertEqual(ref["external_rate"], hits / ref["tokens"])
                    self.assertEqual([p["request"] for p in replay["trace"]], list(range(1, 129)))
                    self.assertEqual(replay["current"]["external_tokens"], hits)
                    self.assertFalse(replay["current"]["underfilled"])
                    self.assertEqual(replay["selected_gib"] is not None, enabled)
                    if enabled:
                        self.assertEqual(ref["warmup"]["tokens"], groups * 117964)
                        self.assertEqual(ref["warmup"]["writes"], groups * 66)
                        # Full-rate reuse can require more DRAM than the warm
                        # footprint, which is legal for standalone probes.
                        self.assertGreater(replay["selected_gib"] * 2**30,
                                           probes * 66 * info["block_bytes"])
                        self.assertTrue(replay["current"]["meets"])

    def test_implicit_site_default_does_not_skip_test_requests(self):
        item = scenario(2, input_len=513, shared_tokens=513, data_num=4, dp=2)
        item["replay"].update(single_block_size=512, external_target_pct=100)
        replay = plan(item)["replay"]
        self.assertEqual(replay["settings"]["warmup_pct"], 0)
        self.assertEqual(replay["single"]["warmup_requests"], 4)
        self.assertEqual(replay["single"]["measured_requests"], 4)
        self.assertEqual(replay["reference"]["external_tokens"], 4 * 513)
        self.assertEqual(replay["reference"]["writes"], 0)
        self.assertEqual(replay["reference"]["warmup"]["writes"], 4)
        self.assertEqual(replay["selected_gib"], 1)
        item["replay"]["warmup_pct"] = 1
        for fn in (plan, export_jsonl):
            with self.assertRaisesRegex(ValueError, "互斥"):
                fn(item)

    def test_dp_export_preserves_whole_blocks_only_across_different_lengths(self):
        item = scenario(2, data_num=4, input_len=13, shared_tokens=9, dp=2, seed=1024)
        item["replay"].update(single_block_size=4)
        rows = [json.loads(line) for line in export_jsonl(item).splitlines()]
        self.assertEqual([r["input_length"] for r in rows], [9] * 4 + [13] * 4)
        self.assertTrue(all(set(r) == {"block_size", "input_length", "hash_ids"} for r in rows))
        paths = [r["hash_ids"] for r in rows]
        self.assertEqual(paths[:4], [[1, 2, 3], [1, 2, 3], [4, 5, 6], [4, 5, 6]])
        for i, path in enumerate(paths[4:]):
            warm = paths[(i % 2) * 2]
            self.assertEqual(path[:2], warm[:2])
            self.assertNotEqual(path[2], warm[2])
        self.assertEqual(len({k for path in paths for k in path}), 14)

    def test_index_matches_per_request_lru_around_small_capacities(self):
        item = scenario(2, data_num=6, input_len=13, shared_tokens=9)
        item["replay"].update(single_block_size=4)
        item["capacity"].update(step_gib=1/32768, current_gib=1/4096)
        info = trace_info("synthetic", item["workload"], item["deployment"])
        requests = load_single_trace(info, 4)
        r = plan(item)["replay"]
        self.assertEqual(r["trace"][0]["request"], 1)
        for point in r["points"]:
            expected, _ = run_single(requests, 4, r["single"]["block_bytes"],
                                      int(point["gib"] * 2**30), 2)
            for k in ("external_tokens", "writes", "evictions", "reads", "peak_blocks"):
                self.assertEqual(point[k], expected[k], (k, point["gib"]))
            startup, _ = run_single(requests[:2], 4, r["single"]["block_bytes"],
                                    int(point["gib"] * 2**30), 0)
            for k in ("writes", "evictions", "tokens", "used_bytes"):
                self.assertEqual(point["warmup"][k], startup[k], (k, point["gib"]))
            self.assertFalse(point["underfilled"])

    def test_hbm_distribution_uses_all_requests_and_cache_retargets(self):
        item = scenario(1, data_num=207, input_len=13, shared_tokens=9)
        item["replay"].update(single_block_size=4, hbm_enabled=True, hbm_blocks=3)
        cache = ReplayCache()
        r = plan(item, replay_cache=cache)["replay"]
        ref = r["reference"]
        self.assertEqual(ref["hit_distribution"], [
            dict(hbm_tokens=4, external_tokens=4, requests=207)])
        self.assertEqual(ref["external_rate"], 4/9)
        self.assertEqual(len(r["trace"]), 200)
        self.assertEqual(r["trace"][0]["hbm_tokens"], 4)
        with patch("kvpool_advisor.single_planner._index", side_effect=AssertionError):
            item["replay"]["external_target_pct"] = 44
            again = plan(item, replay_cache=cache, cache_only=True)["replay"]
            self.assertEqual(again["selected_gib"], 1)
            self.assertEqual(again["trace"][0]["request"], 1)
            item["workload"]["prefix_test"] = False
            item["replay"]["warmup_pct"] = 0
            with self.assertRaises(CacheMiss):
                plan(item, replay_cache=cache, cache_only=True)

    def test_combined_work_limit_includes_probes(self):
        item = scenario(1, data_num=10000, input_len=10, shared_tokens=9)
        item["replay"]["single_block_size"] = 4
        with self.assertRaisesRegex(ValueError, "回放规模"):
            export_jsonl(item)
        item["workload"].update(data_num=100, prefix_num=100, input_len=8000, shared_tokens=7999)
        item["replay"]["single_block_size"] = 1
        with self.assertRaisesRegex(ValueError, "回放规模"):
            export_jsonl(item)
