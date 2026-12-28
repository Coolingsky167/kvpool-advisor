"""Admission vs. live allocations when checkpoint and working states span multiple slots."""

from random import Random
import unittest

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.dram import Dram
from kvpool_advisor.planner import plan
from kvpool_advisor.replay import run_trace
from kvpool_advisor.replay_policy import CheckpointPolicy
from kvpool_advisor.trace import Request, synthetic_trace


class WeightedAdmission(unittest.TestCase):
    def test_single_checkpoint_is_not_double_charged(self):
        for name, width in (("cohere-command-r7b-12-2024", 96), ("kimi-k3", 127)):
            with self.subTest(name=name):
                scenario = get_profile(name).scenario()
                scenario["workload"].update(input_len=4096, data_num=3, prefix_num=1)
                required = 32 + width
                scenario["replay"] = {"hbm_blocks": required + 1, "max_gib": 1}
                result = plan(scenario)["replay"]
                self.assertEqual(result["min_slots"], required)
                self.assertEqual(result["reference"]["peak_slots"], required)
                self.assertIn("每个等效槽", "".join(result["warnings"]))
                scenario["replay"]["hbm_blocks"] -= 1
                with self.assertRaisesRegex(ValueError, "等效总块数"):
                    plan(scenario)

    def test_unpublished_tail_uses_live_window_without_growing_dram_keys(self):
        scenario = get_profile("gemma-4-e4b").scenario()
        scenario["workload"].update(input_len=255, data_num=1)
        scenario["replay"] = {"hbm_blocks": 11, "max_gib": 1}
        report = plan(scenario)
        layout, result = report["layout"], report["replay"]
        # One published 128-token state (5 MiB), the working 255-token
        # window (just under 10 MiB), and two KV pages of 2 MiB each.
        self.assertEqual(layout["state_slot_widths"], [3])
        self.assertEqual(layout["tail_slot_widths"], [5])
        self.assertEqual(result["reference"]["write_bytes"], 7 << 20)
        self.assertEqual(result["min_slots"], 10)
        self.assertEqual(result["reference"]["peak_slots"], 10)
        scenario["replay"]["hbm_blocks"] = 10
        with self.assertRaisesRegex(ValueError, "HBM"):
            plan(scenario)
        scenario["workload"]["input_len"] = 64
        result = plan(scenario)["replay"]
        self.assertEqual(result["min_slots"], 3)
        self.assertEqual(result["reference"]["peak_slots"], 3)
        self.assertEqual(result["reference"]["write_bytes"], 0)

    def test_shared_branch_may_need_an_extra_set_of_states(self):
        scenario = get_profile("gemma-4-e4b").scenario()
        scenario["workload"].update(input_len=4096, data_num=2, prefix_num=1)
        scenario["replay"] = {"max_gib": 1}
        for mode, expected in (("fixed", 42), ("junction", 52), ("dense", 52)):
            scenario["policy"] = {"mode": mode}
            result = plan(scenario)["replay"]
            self.assertEqual(result["min_slots"], expected)
            self.assertEqual(result["reference"]["peak_slots"], expected)
        scenario["policy"] = {"mode": "junction"}
        scenario["workload"]["prefix_num"] = 2
        self.assertEqual(plan(scenario)["replay"]["min_slots"], 42)

    def test_tail_widths_match_groups_and_default_to_snapshot_widths(self):
        base = dict(block_size=4, full_bytes=2, chunk_blocks=1,
                    state_bytes=(3, 7), state_widths=(2, 4))
        self.assertEqual(CheckpointPolicy(**base).tail_widths, (2, 4))
        for widths in ((1,), (1, 2, 3), (True, 1), (1, 0)):
            with self.assertRaises(ValueError):
                CheckpointPolicy(**base, tail_widths=widths)

    def test_random_admission_bound_covers_observed_active_widths(self):
        rng = Random(42010)
        for _ in range(600):
            tokens, chunk = rng.randint(1, 70), rng.randint(1, 12)
            full = (tokens - rng.randrange(2)) // 4
            shared = rng.randint(0, full)
            request = Request(1, tokens, tuple(range(full)))
            groups = rng.randint(1, 3)
            widths = tuple(rng.randint(1, 10) for _ in range(groups))
            tail = tuple(rng.randint(1, 12) for _ in range(groups))
            mode = rng.choice(("fixed", "junction", "dense"))
            policy = CheckpointPolicy(
                4, 2, chunk, mode=mode, state_bytes=tuple(2 * n for n in widths),
                state_widths=widths, tail_widths=tail, workspace=rng.randint(0, 4),
                keep_intermediate=bool(rng.randrange(2)),
            )
            bound = policy.required_slots(request, may_branch=bool(shared))
            batch = synthetic_trace({"data_num": 8, "prefix_groups": rng.randint(1, 4),
                                     "input_len": tokens}, full, shared)
            result, _ = run_trace(batch, policy, bound, Dram(rng.choice((None, 16, 128))))
            self.assertLessEqual(result["peak_slots"], bound)
            if mode != "junction":
                # The cold first request reaches the bound with no optional
                # branching. One fewer slot must cause an allocation failure.
                self.assertEqual(result["peak_slots"], bound)
                with self.assertRaisesRegex(ValueError, "HBM"):
                    run_trace(batch[:1], policy, bound - 1, Dram(None))
