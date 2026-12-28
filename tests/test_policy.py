"""Contract examples for the workload and public prefill policy, independent of 02–04."""

import json
import unittest

from kvpool_advisor.policy import plan_objects
from kvpool_advisor.workload import PC90_WORKLOAD, parse_aisbench, parse_workload


A5_LAYOUT = {
    "block_size": 1152,
    "hash_lookahead": 1,
    "full_key_bytes": 25952256,
    "state_group_bytes": [21954560, 21954560, 21954560],
}
FIXED = {"mode": "fixed", "chunk_budget": 65535, "max_states": 3}


def plan(mode="fixed", **options):
    load = parse_workload({**PC90_WORKLOAD, **options})
    return plan_objects(A5_LAYOUT, load, {**FIXED, "mode": mode})


class WorkloadTests(unittest.TestCase):
    command = (
        "python3 aisbench_test.py --input_len 131072 --output_len 1 "
        "--data_num 128 --concurrency 32 --request_rate 0 "
        "--dataset_type prefix_cache --repeat_rate 0.9"
    )

    def test_command_and_aliases(self):
        self.assertEqual(parse_aisbench(self.command), PC90_WORKLOAD)
        self.assertEqual(
            parse_aisbench(self.command + " --prefix_num=32 --prefix_test false"),
            {**PC90_WORKLOAD, "prefix_num": 32},
        )
        command = (
            "--input 131072 --output_len 1 --datat_num 128 "
            "--concurrency 32 --request 0 -repeat_rate 0.9 --prefix-num '32'"
        )
        self.assertEqual(parse_aisbench(command), {**PC90_WORKLOAD, "prefix_num": 32})

    def test_prefix_test_as_flag_or_explicit_boolean(self):
        for arg in ("--prefix_test", "--prefix-test=1", "--prefix_test true"):
            with self.subTest(arg=arg):
                result = parse_aisbench(self.command + " " + arg + " --dp 2 --prefix_num 32")
                self.assertEqual(result, dict(PC90_WORKLOAD, prefix_test=True, prefix_num=32, dp=2))
        self.assertTrue(parse_aisbench(self.command + " --prefix_test")["prefix_test"])
        for bad in ("--dp 0", "--prefix_test --prefix_test", "--prefix_test="):
            with self.subTest(arg=bad), self.assertRaises(ValueError):
                parse_aisbench(self.command + " " + bad)

    def test_reject_unrecognized_or_ambiguous_commands(self):
        for cmd in (
            "", "--input_len 1", self.command + " --prefix_test=invalid",
            self.command + " --datat_num 1", self.command + " --random",
            self.command + " ; echo other", self.command + " --prefix_num $(id)",
            self.command.replace("prefix_cache", "random"),
            self.command.replace("aisbench_test.py", "unrelated_script.py"),
        ):
            with self.subTest(cmd=cmd), self.assertRaises(ValueError):
                parse_aisbench(cmd)

    def test_decimal_and_override(self):
        raw = {**PC90_WORKLOAD, "input_len": 100, "repeat_rate": 0.29}
        self.assertEqual(parse_workload(raw)["shared_tokens"], 29)
        reconfigured = {**parse_workload(raw), "repeat_rate": 0.8}
        self.assertEqual(parse_workload(reconfigured)["shared_tokens"], 80)
        self.assertNotIn("shared_tokens", raw)
        load = parse_workload({**raw, "shared_tokens": 0})
        self.assertEqual((load["shared_source"], load["shared_tokens"]), ("override", 0))
        self.assertEqual(parse_workload(PC90_WORKLOAD)["shared_tokens"], 117964)
        self.assertEqual(parse_workload({**raw, "data_num": 1})["effective_concurrency"], 1)
        json.dumps(load, allow_nan=False)

    def test_input_validation(self):
        for change in (
            {"repeat_rate": 1.01}, {"repeat_rate": float("nan")},
            {"shared_tokens": 131073}, {"prefix_num": 0}, {"data_num": -1},
            {"input_len": 1.8}, {"concurrency": True}, {"request_rate": -1},
            {"prefix_test": 1}, {"repeat_rates": 0.9}, {"input_len": 2**40},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                parse_workload({**PC90_WORKLOAD, **change})


class PolicyTests(unittest.TestCase):
    def test_pc90_histograms(self):
        expected = {
            "fixed": (257, 288),
            "junction": (131, 224),
            "bounded": (384, 384),
            "dense": (1510, 4672),
        }
        for mode, counts in expected.items():
            for prefixes, full, checkpoints in zip((1, 32), (1510, 4672), counts):
                with self.subTest(mode=mode, prefixes=prefixes):
                    result = plan(mode, prefix_num=prefixes)
                    self.assertEqual(result["full_blocks"], 113)
                    self.assertEqual(result["shared_blocks"], 102)
                    self.assertEqual(result["tail_tokens"], 896)
                    self.assertEqual(result["full_keys"], full)
                    self.assertEqual(result["checkpoints"], checkpoints)
                    self.assertEqual([o["count"] for o in result["objects"]],
                                     [full] + [checkpoints] * 3)
        main = plan(prefix_num=32)
        self.assertEqual(main["endpoints"], [56, 112, 113])
        self.assertEqual(sum(row["key_bytes"] * row["count"] for row in main["objects"]),
                         140217679872)

    def test_partial_prefix_cycles(self):
        for n, full, checkpoints in (
            (0, 0, 0), (31, 3503, 93), (32, 3616, 96), (33, 3627, 98),
        ):
            with self.subTest(n=n):
                result = plan("junction", data_num=n, prefix_num=32)
                self.assertEqual(result["full_keys"], full)
                self.assertEqual(result["checkpoints"], checkpoints)

    def test_hash_lookahead(self):
        for n, blocks in ((1152, 0), (1153, 1)):
            self.assertEqual(plan(input_len=n)["full_blocks"], blocks)
        self.assertEqual(plan(prefix_num=32, shared_tokens=117504)["full_keys"], 4768)
        self.assertEqual(plan(prefix_num=32, shared_tokens=117505)["full_keys"], 4672)
        self.assertEqual(plan(repeat_rate=1)["full_keys"], 113)
        self.assertEqual(plan("dense", shared_tokens=0)["checkpoints"], 14464)

    def test_derived_chunk_positions(self):
        load = parse_workload({**PC90_WORKLOAD, "input_len": 10 * 1152 + 1, "data_num": 3,
                               "shared_tokens": 4 * 1152 + 1})
        rules = {"mode": "fixed", "chunk_budget": 3 * 1152}
        fixed = plan_objects(A5_LAYOUT, load, rules)
        self.assertEqual(fixed["endpoints"], [3, 6, 9, 10])
        self.assertEqual(fixed["checkpoints"], 1 + 3 * 3)
        branch = plan_objects(A5_LAYOUT, load, {**rules, "mode": "junction"})
        self.assertEqual(branch["checkpoints"], 4 + 1 + 2 * 2)
        exact = plan_objects(A5_LAYOUT, load, {**rules, "chunk_budget": 5 * 1152})
        self.assertEqual(exact["endpoints"], [5, 10])

    def test_reject_unavailable_scenarios(self):
        for shared in (0, 56 * 1152 + 1, 131072):
            with self.subTest(shared=shared), self.assertRaises(ValueError):
                plan("junction", shared_tokens=shared)
        for policy in ({"mode": "bounded"}, {"mode": "other"},
                       {"mode": "fixed", "chunk_budget": 100}):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                plan_objects(A5_LAYOUT, parse_workload(PC90_WORKLOAD), policy)
        with self.assertRaisesRegex(ValueError, "4096"):
            plan(input_len=2**31 - 1)

    def test_gqa_does_not_need_chunk_or_state_policy(self):
        layout = {"block_size": 128, "hash_lookahead": 0,
                  "full_key_bytes": 18 * 1024**2, "state_group_bytes": []}
        for concurrency in (1, 32):
            load = parse_workload({**PC90_WORKLOAD, "input_len": 28672, "repeat_rate": 0,
                                   "data_num": 32, "concurrency": concurrency})
            result = plan_objects(layout, load, {"mode": "fixed"})
            self.assertEqual(result["full_keys"] * layout["full_key_bytes"], 126 * 1024**3)
            self.assertEqual(result["checkpoints"], 0)
            self.assertEqual(len(result["objects"]), 1)
