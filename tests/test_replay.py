"""End-to-end cold replay and component-level recovery invariants."""

import json
from copy import deepcopy
from io import StringIO
from contextlib import redirect_stdout
from unittest import TestCase

from kvpool_advisor.cli import main
from kvpool_advisor.dram import Dram
from kvpool_advisor.planner import a5_scenario, plan
from kvpool_advisor.presets import preset
from kvpool_advisor.replay import run_trace
from kvpool_advisor.replay_advisor import scan, settings
from kvpool_advisor.replay_policy import CheckpointPolicy, FullPolicy
from kvpool_advisor.trace import Request


def gqa(**options):
    s = preset("qwen3-8b").scenario("BF16")
    s["workload"].update(input_len=257, data_num=6, prefix_num=2, shared_tokens=128)
    s["replay"] = {"hbm_blocks": 4, **options}
    return s


class FullReplayTests(TestCase):
    def test_8b_two_groups_route_to_hbm_or_dram(self):
        s = gqa()
        original = deepcopy(s)
        r = plan(s)
        self.assertEqual(s, original)
        self.assertEqual(json.loads(json.dumps(r)), r)
        self.assertEqual(r["scope"], "sequential_replay")
        cold = r["replay"]
        warm = plan(gqa(hbm_blocks=13, target_pct=95))["replay"]
        for series in (cold, warm):
            self.assertEqual(series["reference"]["tokens"], 1542)
            self.assertEqual(series["reference"]["computed_tokens"], 1030)
            self.assertEqual(series["reference"]["writes"], 8)
            self.assertEqual(series["reference"]["write_bytes"], 8 * 18 * 2**20)
            self.assertEqual([row["group"] for row in series["trace"]], [1, 2] * 3)
            self.assertIsNone(series["selected_gib"])
        self.assertEqual((cold["reference"]["hbm_tokens"], cold["reference"]["external_tokens"]), (0, 512))
        self.assertEqual((warm["reference"]["hbm_tokens"], warm["reference"]["external_tokens"]), (512, 0))
        self.assertNotIn("retention", warm["current"])
        self.assertIsNone(warm["points"][0]["meets"])
        self.assertEqual(warm["trace"][2]["cause"], "local")
        self.assertIn("未设置", cold["reason"])

    def test_shared_full_adapter_independent_of_model_name_and_static_options(self):
        s = gqa(target_pct=95)
        r = plan(s)["replay"]
        s["model"].update(name="other GQA", model_type="llama", architectures=["LlamaForCausalLM"])
        s["capacity"].update(overhead_pct=100, waterline_pct=1)
        s["workload"].update(request_rate=1, concurrency=1)
        self.assertEqual(plan(s)["replay"], r)
        del s["model"]
        s["layout"] = dict(name="verified", block_size=128, full_key_bytes=18 * 2**20, state_group_bytes=[])
        self.assertEqual(plan(s)["replay"], r)
        del s["replay"]["hbm_blocks"]
        with self.assertRaisesRegex(ValueError, "hbm_blocks"):
            plan(s)

    def test_8b_replay_grid(self):
        s = preset("qwen3-8b").scenario("BF16")
        s["workload"].update(repeat_rate=0.9, prefix_num=4)
        s["replay"] = dict(hbm_gib=5, target_pct=95)
        r = plan(s)["replay"]
        self.assertEqual(r["selected_gib"], 20)
        self.assertEqual(r["reference"]["external_tokens"], 28 * 201 * 128)
        self.assertEqual([p["external_tokens"] for p in r["points"][18:21]], [591744, 720384, 720384])
        self.assertEqual(r["trace"][4]["reads"], 201)
        self.assertEqual(r["trace"][4]["writes"], 23)
        s["replay"].update(hbm_gib=44, max_gib=1)
        warm = plan(s)["replay"]
        self.assertEqual(warm["reference"]["hbm_tokens"], 720384)
        self.assertEqual(warm["reference"]["external_tokens"], 0)
        self.assertIsNone(warm["selected_gib"])

    def test_cli_replay_with_exact_block_override(self):
        out = StringIO()
        with redirect_stdout(out):
            rc = main(["replay", "--scheduler", "serial", "--prefix-num", "1", "--target-pct", "95",
                       "--max-gib", "5", "--hbm-blocks", "1820", "--format", "json"])
        self.assertEqual(rc, 0)
        result, = json.loads(out.getvalue())
        replay = result["replay"]
        self.assertEqual(replay["selected_gib"], 4)
        self.assertEqual(replay["hbm_slots"], 1819)
        self.assertEqual(replay["trace"][1]["pool_full_blocks"], 102)
        self.assertEqual(replay["trace"][1]["restored_blocks"], 56)
        self.assertIn("R2 在 HBM 连续匹配", replay["warnings"][0])

    def test_final_token_and_unpublished_tail(self):
        for length, saved, reused in ((127, 0, 0), (128, 1, 0), (256, 2, 128), (257, 2, 256)):
            s = gqa(hbm_blocks=20)
            s["workload"].update(input_len=length, shared_tokens=length, prefix_num=1)
            rows = plan(s)["replay"]["trace"]
            self.assertEqual(rows[0]["writes"], saved)
            self.assertEqual(rows[1]["hbm_tokens"], reused)
            self.assertGreater(rows[1]["computed_tokens"], 0)

    def test_ten_access_hand_example_and_absolute_target(self):
        requests = tuple(Request(1, 129, (ord(k),)) for k in "ABCDEBCDEA")
        def execute(capacity, occupied, detail):
            return run_trace(requests, FullPolicy(128, 2**30, 1), 2,
                             Dram(capacity, occupied_bytes=occupied), detail=detail)

        for opts, answer in (({}, None), ({"target_pct": 80}, 5), ({"target_pct": 95}, 5),
                             ({"external_target_pct": 80}, None),
                             ({"target_pct": 80, "external_target_pct": 40}, 5)):
            r = scan(execute, {"current_gib": 4}, settings(opts), work_per_run=10)
            self.assertEqual(r["selected_gib"], answer)
            self.assertEqual(r["reference"]["external_tokens"], 640)
            self.assertEqual([p["external_tokens"] for p in r["points"][-3:]], [384, 640, 640])
            self.assertEqual([p["failures"] for p in r["points"][-3:]], [2, 0, 0])
            self.assertEqual(r["points"][-2]["external_rate"], 640 / 1290)
            self.assertEqual(r["points"][-2]["delta_tokens"], 256)
            self.assertEqual(r["trace_gib"], answer or 4)

    def test_non_monotonic_grid_and_host_constraints(self):
        requests = tuple(Request(1, 129, (k,)) for k in [*range(1, 40), 5])
        def execute(capacity, occupied, detail):
            return run_trace(requests, FullPolicy(128, 2**30, 1), 2, Dram(capacity), detail=detail)
        for host, expected in ((37, None), (40, 38), (44, 38)):
            r = scan(execute, {"host_gib": host}, settings({"target_pct": 100}), work_per_run=40)
            self.assertEqual(r["selected_gib"], expected)
            peak = r["reference"]["external_tokens"]
            self.assertEqual([p["external_tokens"] for p in r["points"][38:41]], [peak, 0, peak])
            self.assertFalse(r["current"]["legal"])

    def test_fixed_occupancy_and_scan_limits(self):
        s = gqa(target_pct=95, max_gib=1.25)
        s["capacity"].update(occupied_gib=.5, temporary_gib=.5,
                             current_gib=1.2, step_gib=.25, limit_gib=1)
        r = plan(s)["replay"]
        self.assertEqual([p["gib"] for p in r["points"]], [1, 1.25])
        self.assertTrue(r["points"][0]["failures"])
        self.assertFalse(r["points"][1]["legal"])
        self.assertFalse(r["current"]["legal"])
        self.assertIsNone(r["selected_gib"])
        self.assertEqual(r["trace_gib"], 1.2)
        self.assertEqual(r["reference"]["used_bytes"], 2**30 + 8 * 18 * 2**20)

    def test_invalid_config_and_bounded_resources(self):
        for patch in ({"hbm_blocks": 3}, {"low_pct": 90}, {"high_pct": 101},
                      {"max_gib": 513}, {"max_gib": .5}, {"target_pct": True},
                      {"local_states": []}, {"external_target_pct": -1}, {"extra": 42}):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                plan(gqa(**patch))
        s = gqa()
        s["workload"]["data_num"] = 2**30
        with self.assertRaisesRegex(ValueError, "规模"):
            plan(s)
        s = gqa()
        s["capacity"].update(services=0)
        with self.assertRaisesRegex(ValueError, "实例"):
            plan(s)
        with self.assertRaisesRegex(ValueError, "对象清单"):
            plan({"objects": [], "replay": {}})


class HybridReplayTests(TestCase):
    def test_empty_group_forces_common_boundary_not_longest_full(self):
        p = CheckpointPolicy(128, 4, 2, (3, 3, 3))
        q = Request(1, 513, (1, 2, 3, 4))
        store = Dram(None)
        for key in q.keys:
            store.put(key, 4)
        for group in range(3):
            store.put((2, group), 3)
        for group in (0, 2):
            store.put((4, group), 3)
        store.reserve((4, 1), 3)
        match = p.match(q, store)
        self.assertEqual((match.full, match.boundary.end), (4, 2))
        self.assertEqual(store.reads, 0)
        store.commit((4, 1))
        self.assertEqual(p.match(q, store).boundary.end, 4)
        store = Dram(None)
        for key in (1, 3, 4, (4, 0), (4, 1), (4, 2)):
            store.put(key, 1)
        self.assertEqual(p.match(q, store).boundary.end, 0)
        self.assertEqual(p.match(q, store, 2).boundary.end, 4)

    def test_local_and_dram_increments_do_not_overlap(self):
        policy = CheckpointPolicy(128, 4, 2, (3, 3, 3), keep_intermediate=True)
        store = Dram(None)
        for key in (3, 4, (4, 0), (4, 1), (4, 2)):
            store.put(key, 4)
        requests = (Request(1, 513, (1, 2, 5, 6)), Request(1, 513, (1, 2, 3, 4)))
        metrics, rows = run_trace(requests, policy, 32, store, detail=True)
        self.assertEqual(rows[1]["cause"], "both")
        self.assertEqual(rows[1]["reads"], 5)
        self.assertEqual((metrics["hbm_tokens"], metrics["external_tokens"]), (256, 256))
        self.assertEqual(metrics["external_rate"], 256 / (1026 - 256))
        self.assertEqual(metrics["external_share"], 256 / 1026)

    def test_failed_read_does_not_count_as_recovery(self):
        class Failed(Dram):
            def read(self, key):
                return False if key == 2 else super().read(key)
        store = Failed(None)
        store.put(1, 4)
        store.put(2, 4)
        metrics, rows = run_trace((Request(1, 257, (1, 2)),), FullPolicy(128, 4, 1),
                                  3, store, detail=True)
        self.assertEqual(metrics["reads"], 1)
        self.assertEqual(metrics["external_tokens"], 0)
        self.assertEqual(rows[0]["cause"], "load_failed")

    def test_hbm_state_retention_and_branch_are_separate_from_store(self):
        for mode, policy, local, external in (
            ("fixed", "boundaries", [0, 0, 0], [0, 64512, 64512]),
            ("fixed", "all", [0, 64512, 64512], [0, 0, 0]),
            ("junction", "boundaries", [0, 0, 117504], [0, 64512, 0]),
            ("dense", "all", [0, 117504, 117504], [0, 0, 0]),
        ):
            s = a5_scenario()
            s["policy"]["mode"] = mode
            s["workload"].update(data_num=3)
            s["replay"] = {"max_gib": 2, "local_states": policy}
            r = plan(s)["replay"]
            self.assertEqual([t["hbm_tokens"] for t in r["trace"]], local)
            self.assertEqual([t["external_tokens"] for t in r["trace"]], external)
            self.assertEqual(r["trace"][1]["hbm_full_blocks"], 102)
            if mode == "junction":
                self.assertEqual(r["trace"][1]["save_points"], [102, 113])

    def test_identical_aligned_prompts_keep_last_key_and_extra_branch(self):
        s = a5_scenario()
        s["policy"]["mode"] = "junction"
        s["deployment"]["hash_lookahead"] = 0
        s["workload"].update(input_len=29 * 1152, data_num=3, repeat_rate=1)
        s["replay"] = {"max_gib": 3}
        report = plan(s)
        self.assertEqual(report["demand"]["checkpoints"], 2)
        self.assertEqual(report["allocation"]["key_count"], 35)
        self.assertEqual(report["replay"]["reference"]["writes"], 35)
        self.assertEqual(report["placements"]["selected"]["total_gib"], 2)

    def test_junction_before_first_checkpoint(self):
        s = a5_scenario()
        s["policy"]["mode"] = "junction"
        s["workload"].update(data_num=3, repeat_rate=0.45)
        s["replay"] = {"max_gib": 10}
        report = plan(s)
        rows = report["replay"]["trace"]
        self.assertEqual(rows[1]["save_points"], [51, 107, 113])
        self.assertEqual(rows[2]["hbm_tokens"], 51 * 1152)
        self.assertEqual(report["demand"]["checkpoints"], 3 + 1 + 2 * 2)

    def test_imported_state_at_local_branch_can_be_reused(self):
        s = a5_scenario()
        s["workload"].update(data_num=3, shared_tokens=56 * 1152 + 1)
        s["replay"] = {"max_gib": 10}
        for mode, third_local in (("junction", 64512), ("fixed", 0)):
            s["policy"]["mode"] = mode
            rows = plan(s)["replay"]["trace"]
            self.assertEqual(rows[1]["external_tokens"], 64512)
            self.assertEqual(rows[2]["hbm_tokens"], third_local)
            self.assertEqual(rows[2]["external_tokens"], 64512 - third_local)

    def test_junction_with_limited_hbm(self):
        s = a5_scenario(2)
        s["policy"]["mode"] = "junction"
        s["workload"]["data_num"] = 10
        s["capacity"]["step_gib"] = .25
        s["replay"] = {"hbm_blocks": 249, "target_pct": 95}
        result = plan(s)["replay"]
        self.assertEqual(result["reference"]["external_tokens"], 834048)
        self.assertEqual(result["selected_gib"], 7.25)

    def test_pool_match_alone_does_not_invent_a_branch(self):
        s = a5_scenario(32)
        s["policy"]["mode"] = "junction"
        s["replay"] = {"max_gib": 1}
        r = plan(s)["replay"]
        self.assertEqual(r["trace"][32]["save_points"], [112, 113])
        self.assertEqual(r["trace"][32]["hbm_full_blocks"], 0)
        self.assertEqual(r["reference"]["writes"], 5536)
        s["policy"]["mode"] = "bounded"
        with self.assertRaisesRegex(ValueError, "上界"):
            plan(s)

    def test_a5_pc90_independent_cold_sweeps(self):
        for groups, steps, n, expected, lower, hits, evicted in (
            (1, 59, 127, 4, 0, 127, 2142), (32, 146, 96, 113, 88, 92, 1896)
        ):
            s = a5_scenario(groups)
            s["replay"] = {"target_pct": 95}
            result = plan(s)
            r = result["replay"]
            self.assertEqual((r["hbm_slots"], r["min_slots"]), (1819, 129))
            self.assertEqual(r["reference"]["peak_bytes"], result["allocation"]["allocated_bytes"])
            self.assertEqual(r["reference"]["external_tokens"], n * 64512)
            self.assertEqual(len(r["points"]), steps)
            self.assertEqual(r["selected_gib"], expected)
            self.assertEqual(r["points"][expected-2]["external_tokens"], lower * 64512)
            self.assertEqual(r["points"][expected-1]["external_tokens"], hits * 64512)
            self.assertEqual(r["points"][expected-1]["evictions"], evicted)
            self.assertEqual(next(p["gib"] for p in r["points"] if p["external_tokens"] == r["reference"]["external_tokens"]),
                             4 if groups == 1 else 116)
            self.assertEqual(r["trace"][0]["save_points"], [56, 112, 113])
            self.assertEqual(r["trace"][groups]["reads"], 59)
            for field in ("reads", "writes", "evictions", "failures", "computed_tokens",
                          "hbm_tokens", "external_tokens", "read_bytes", "write_bytes"):
                self.assertEqual(sum(t[field] for t in r["trace"]), r["points"][expected-1][field])
            for row in r["trace"]:
                self.assertEqual(row["hbm_tokens"] + row["external_tokens"] + row["computed_tokens"], 131072)
            if groups == 32:
                self.assertEqual([t["request"] for t in r["trace"] if t["cause"] == "evicted"], [55, 77, 99, 121])
