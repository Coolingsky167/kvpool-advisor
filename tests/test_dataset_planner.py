"""The same recorded requests drive static sizing and both replay engines."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.dataset_trace import persist
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import CacheMiss, ReplayCache
from kvpool_advisor.trace import Request


def scenario(ref, model="deepseek-r1", block=512):
    data = get_profile(model).scenario()
    del data["workload"]
    data["dataset_trace"] = ref
    data["deployment"]["block_alignment"] = block
    data["capacity"]["current_gib"] = 1
    return data


class DatasetPlannerTests(TestCase):
    def test_shards_are_applied_consistently_to_variable_length_recordings(self):
        data = scenario(self.recording(), "qwen3.8-flash-next")
        data["deployment"].update(tp=2, pp=2)
        data["policy"] = {"mode": "dense"}
        for backend in ("memcache", "mooncake"):
            with self.subTest(backend=backend):
                result = plan(dict(data, replay=dict(accounting="pool", backend=backend, hbm_enabled=False, max_gib=1)))
                self.assertEqual(result["demand"]["full_keys"], 2)
                parallel = result["layout"]["parallel"]
                self.assertEqual(parallel["groups"][0]["key_count"], 4)
                self.assertEqual(parallel["groups"][-1]["key_count"], 4 if backend == "memcache" else 2)
                self.assertEqual(result["replay"]["current"]["tokens"], 2563)
                self.assertEqual("placeholder_bytes" in result["replay"]["reference"], backend == "memcache")

    def recording(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        local = patch("kvpool_advisor.dataset_trace.local_base", return_value=Path(folder.name))
        local.start()
        self.addCleanup(local.stop)
        # R2 repeats a partial page, R4 ends on a block boundary, R5 has no
        # public block. R3 shares R1's first block across group boundaries.
        rows = (Request(1, 513, (11, 12)), Request(1, 513, (11, 12)),
                Request(2, 1024, (11, 13)), Request(3, 512, (11,)), Request(4, 1, (22,)))
        return persist("hash_ids", 512, rows, True)

    def test_real_identities_public_keys_and_partial_tails(self):
        data = scenario(self.recording())
        with patch("kvpool_advisor.replay_planner.synthetic_trace", side_effect=AssertionError), \
                patch("kvpool_advisor.single_planner.load_single_trace", side_effect=AssertionError):
            static = plan(data)
            dual = plan(dict(data, replay=dict(max_gib=1)))
            one = plan(dict(data, replay=dict(accounting="reference", hbm_enabled=False, warmup_pct=0)))
        self.assertEqual(static["workload"], dual["workload"])
        self.assertEqual(static["workload"], one["workload"])
        self.assertEqual(static["allocation"], dual["allocation"])
        self.assertEqual(static["demand"]["full_keys"], 2)
        self.assertEqual(static["demand"]["no_sharing_full_keys"], 5)
        self.assertNotIn("sensitivity", static)
        self.assertIn("reason", static["reverse"])
        self.assertEqual(dual["replay"]["min_slots"], 2)
        self.assertEqual(dual["replay"]["reference"]["writes"], 2)
        self.assertEqual([r["hbm_tokens"] for r in dual["replay"]["trace"]], [0, 512, 512, 0, 0])
        self.assertEqual([r["external_tokens"] for r in one["replay"]["trace"]], [0, 513, 512, 512, 0])
        self.assertEqual(one["replay"]["reference"]["writes"], 4)
        self.assertEqual(one["replay"]["single"]["trace_source"], data["dataset_trace"])
        self.assertEqual(dual["replay"]["reference"]["tokens"], 2563)
        self.assertEqual(one["replay"]["reference"]["tokens"], 2563)

    def test_block_merge_and_invalid_sources(self):
        ref = self.recording()
        data = scenario(ref, block=1024)
        self.assertEqual(plan(data)["demand"]["full_keys"], 1)
        one = plan(dict(data, replay=dict(accounting="reference", hbm_enabled=False, warmup_pct=0)))
        self.assertEqual(one["replay"]["reference"]["external_tokens"], 513)
        for change in (dict(workload={}), dict(dataset_trace="missing"),
                       dict(replay=dict(accounting="reference", hbm_enabled=False, trace_source="synthetic"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan({**data, **change})
        for block, lookahead in ((128, 0), (512, 1)):
            data["deployment"].update(block_alignment=block, hash_lookahead=lookahead)
            with self.assertRaisesRegex(ValueError, "前瞻"):
                plan(data)

    def test_large_mixed_length_sweep_fails_before_replay(self):
        self.recording()
        rows = (Request(1, 512, (1,)), Request(2, 600 * 512, tuple(range(600))))
        data = scenario(persist("hash_ids", 512, rows, True))
        data["capacity"].update(step_gib=.001)
        data["replay"] = dict(accounting="reference", hbm_enabled=False)
        with patch("kvpool_advisor.single_planner.run_single", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "增大步长"):
                plan(data)
        data["replay"]["max_gib"] = .2
        result = plan(data)["replay"]
        self.assertEqual(result["single"]["warmup_requests"], 0)
        self.assertEqual(result["reference"]["tokens"], 601 * 512)

    def test_context_warning_preserves_rows_and_hbm_admission_is_mandatory(self):
        data = scenario(self.recording())
        data["deployment"]["max_model_len"] = 1024
        self.assertIn("不做截断", " ".join(plan(data)["assumptions"]))
        for enabled in (True, False):
            opts = dict(accounting="pool" if enabled else "reference", hbm_enabled=enabled, max_gib=1)
            result = plan(dict(data, replay=opts))
            self.assertIn("不做截断", " ".join(result["replay"]["warnings"]))
            self.assertIn("不做截断", result["workload"]["context_warning"])
            self.assertEqual(result["workload"]["tokens"], 2563)
        with self.assertRaisesRegex(ValueError, "HBM"):
            plan(dict(data, replay=dict(hbm_blocks=2)))

    def test_retarget_never_mixes_recordings(self):
        for enabled in (True, False):
            cache = ReplayCache()
            data = scenario("r1_chat_32")
            data["replay"] = dict(accounting="pool" if enabled else "reference", hbm_enabled=enabled, max_gib=1)
            first = plan(data, replay_cache=cache)
            data["replay"]["target_pct"] = 95
            with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError), \
                    patch("kvpool_advisor.single_planner._index", side_effect=AssertionError):
                again = plan(data, replay_cache=cache, cache_only=True)
                self.assertEqual(first["replay"]["reference"]["tokens"], again["replay"]["reference"]["tokens"])
                with self.assertRaises(CacheMiss):
                    plan(dict(data, dataset_trace="r1_raw_32"), replay_cache=cache, cache_only=True)

    def test_bundled_r1_tracks(self):
        for style in ("raw", "chat"):
            for groups, unique, external in ((1, 3558, 0), (32, 10688, 11304960)):
                data = scenario(f"r1_{style}_{groups}")
                dual = plan(dict(data, replay=dict(max_gib=1)))
                self.assertEqual(dual["demand"]["full_keys"], unique)
                self.assertEqual(dual["replay"]["reference"]["external_tokens"], external)
                self.assertEqual(dual["replay"]["reference"]["tokens"], dual["workload"]["tokens"])
                opts = dict(accounting="reference", hbm_enabled=False, target_pct=95, warmup_pct=50)
                one = plan(dict(data, replay=opts))
                self.assertEqual(one["replay"]["trace"][0]["request"], 65)
                self.assertEqual(one["replay"]["reference"]["external_tokens"], 7536640)
                self.assertEqual(one["replay"]["selected_gib"], 8 if groups == 1 else
                                 (274 if style == "raw" else 275))

    def test_snapshot_geometry_is_checked(self):
        data = scenario("r1_chat_1", model="qwen3.6-35b-a3b")
        result = plan(dict(data, replay=dict(max_gib=1)))
        self.assertGreater(result["demand"]["checkpoints"], 0)
        self.assertEqual(result["allocation"]["key_count"], result["replay"]["reference"]["writes"])
        data["dataset_trace"] = self.recording()
        with self.assertRaisesRegex(ValueError, "变长"):
            plan(data)
        opts = dict(accounting="reference", hbm_enabled=False)
        self.assertEqual(plan(dict(data, replay=opts))["workload"]["tokens"], 2563)
