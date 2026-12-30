"""Offline regression from supported inputs to a complete planning report."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

from kvpool_advisor.planner import a5_scenario, plan


ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30
AISBENCH = (
    "python3 aisbench_test.py --input_len 131072 --output_len 1 --data_num 128 "
    "--concurrency 32 --request_rate 0 --dataset_type prefix_cache "
    "--repeat_rate 0.9 --prefix_num 32"
)

# Frozen expectations from docs/cases/validation-cases.md and design/08.
# Columns: prefix count, policy, Full keys, checkpoints, bytes, per-service
# GiB with at most 80% on the busiest service, then with 100% on one service.
PC90 = (
    (1, "fixed", 1510, 257, 56_114_872_320, 52, 64),
    (1, "junction", 1510, 131, 47_816_048_640, 44, 55),
    (1, "bounded", 1510, 384, 64_479_559_680, 59, 74),
    (1, "dense", 1510, 1510, 138_642_063_360, 127, 158),
    (32, "fixed", 4672, 288, 140_217_679_872, 128, 160),
    (32, "junction", 4672, 224, 136_002_404_352, 124, 155),
    (32, "bounded", 4672, 384, 146_540_593_152, 134, 167),
    (32, "dense", 4672, 4672, 428_964_052_992, 391, 489),
)


def two_instance_scenario(prefix_num):
    scenario = a5_scenario(prefix_num)
    scenario["capacity"].update(services=2, busy_pct=80)
    return scenario


def gqa_scenario():
    scenario = a5_scenario()
    scenario["model"] = {
        "model_type": "qwen3", "num_hidden_layers": 36,
        "num_key_value_heads": 8, "head_dim": 128,
    }
    scenario["deployment"].update(mtp_steps=0, mtp_full_layers=0, hash_lookahead=0)
    scenario["workload"].update(input_len=28672, data_num=32, repeat_rate=0)
    scenario["capacity"].update(services=2, busy_pct=50, overhead_pct=0, current_gib=70)
    return scenario


class PlanningIntegrationTests(unittest.TestCase):
    def test_pc90_default_single_instance(self):
        for groups, total, retained in ((1, 64, 263), (32, 160, 61)):
            with self.subTest(groups=groups):
                result = plan(a5_scenario(groups))
                self.assertEqual(result["capacity"]["services"], 1)
                self.assertEqual(result["capacity"]["busy_pct"], 100)
                placement = result["placements"]["selected"]
                self.assertEqual(placement["required_gib"], total)
                self.assertEqual(placement["total_gib"], total)
                self.assertEqual(result["reverse"]["selected"], retained)
                self.assertEqual(placement["fits_current"], groups == 1)

    def test_pc90_all_policies_and_sensitivity(self):
        for groups, mode, full, states, expected, selected, concentrated in PC90:
            with self.subTest(groups=groups, mode=mode):
                scenario = two_instance_scenario(groups)
                scenario["policy"]["mode"] = mode
                result = plan(scenario)
                self.assertEqual(result["workload"]["shared_tokens"], 117964)
                self.assertEqual(result["layout"]["block_size"], 1152)
                demand = result["demand"]
                self.assertEqual((demand["full_blocks"], demand["shared_blocks"]), (113, 102))
                self.assertEqual((demand["full_keys"], demand["checkpoints"]), (full, states))
                self.assertEqual(result["allocation"]["key_count"], full + 3 * states)
                self.assertEqual(result["allocation"]["payload_bytes"], expected)
                self.assertEqual(result["allocation"]["allocated_bytes"], expected)
                self.assertEqual(result["placements"]["selected"]["required_gib"], selected)
                self.assertEqual(result["placements"]["selected"]["total_gib"], 2 * selected)
                self.assertEqual(result["placements"]["concentrated"]["required_gib"], concentrated)
                preview = result["sensitivity"][mode]
                self.assertEqual(preview["allocated_bytes"], expected)
                self.assertEqual(preview["required_gib"], selected)
                self.assertEqual(preview["concentrated_gib"], concentrated)
                if mode != "fixed":
                    self.assertIn("reason", result["reverse"])

    def test_reverse_results_hold_at_boundary_only(self):
        scenario = two_instance_scenario(32)
        scenario["capacity"]["host_gib"] = 256
        result = plan(scenario)
        self.assertEqual(result["placements"]["selected"]["max_busy_pct"], 80.19)
        self.assertTrue(result["placements"]["selected"]["feasible"])
        self.assertFalse(result["placements"]["concentrated"]["feasible"])
        self.assertEqual(result["placements"]["concentrated"]["host_shortfall_gib"], 64)
        for label, last in (("selected", 128), ("concentrated", 61)):
            self.assertEqual(result["reverse"][label], last)
            for n in (last, last + 1):
                scenario["workload"]["data_num"] = n
                with self.subTest(placement=label, n=n):
                    placement = plan(scenario)["placements"][label]
                    self.assertEqual(placement["fits_current"], n == last)

    def test_one_shared_token_changes_registration(self):
        scenario = two_instance_scenario(32)
        for tokens, blocks, keys, registered in (
            (117505, 102, 4672, 128),
            (117504, 101, 4768, 130),
        ):
            with self.subTest(shared_tokens=tokens):
                scenario["workload"]["shared_tokens"] = tokens
                result = plan(scenario)
                self.assertEqual(result["demand"]["shared_blocks"], blocks)
                self.assertEqual(result["demand"]["full_keys"], keys)
                self.assertEqual(result["placements"]["selected"]["required_gib"], registered)

    def test_independent_runs_do_not_mutate_input_or_defaults(self):
        base = a5_scenario(1)
        snapshot = deepcopy(base)
        expected = plan(base)
        self.assertEqual(base, snapshot)
        other = two_instance_scenario(32)
        other["workload"]["shared_tokens"] = 0
        other["model"]["text_config"]["linear_conv_kernel_dim"] = 5
        changed = plan(other)
        self.assertEqual(changed["demand"]["shared_blocks"], 0)
        self.assertIn("unavailable", changed["sensitivity"]["junction"])
        changed["model"]["layer_types"].clear()
        self.assertEqual(a5_scenario(1), snapshot)
        self.assertEqual(plan(snapshot), expected)

    def test_gqa_switch_and_exact_equal_share(self):
        result = plan(gqa_scenario())
        self.assertEqual(result["demand"]["checkpoints"], 0)
        self.assertEqual(result["allocation"]["allocated_bytes"], 126 * GIB)
        self.assertEqual(result["placements"]["selected"]["required_gib"], 70)
        self.assertEqual(result["placements"]["selected"]["headroom_gib"], 0)
        self.assertEqual(result["reverse"]["selected"], 32)

    def test_manual_objects_agree_with_model_but_cannot_be_inverted(self):
        predicted = plan(a5_scenario(32))
        result = plan({"objects": predicted["demand"]["objects"]})
        self.assertEqual(result["source"], "histogram")
        self.assertEqual(result["allocation"], predicted["allocation"])
        self.assertEqual(result["placements"], predicted["placements"])
        self.assertIn("reason", result["reverse"])
        self.assertNotIn("selected", result["reverse"])

    def test_invalid_scenarios_cannot_fall_back_to_presets(self):
        for case in (
            {"objects": [], "model": {}},
            {**a5_scenario(), "policy": {"mode": "unknown"}},
            {**a5_scenario(), "workload": AISBENCH + " --prefix_num 1"},
            {**a5_scenario(), "capacity": {"services": 2, "busy_pct": 49}},
            {**a5_scenario(), "workload": {**a5_scenario()["workload"], "input_len": 262144}},
        ):
            with self.assertRaises(ValueError):
                plan(case)


class CliIntegrationTests(unittest.TestCase):
    def call_cli(self, *args, expected=0, launcher=False):
        entry = [str(ROOT / "run.py")] if launcher else ["-m", "kvpool_advisor"]
        env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8",
                   PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run(
            [sys.executable, *entry, *map(str, args)], cwd=ROOT, env=env,
            text=True, encoding="utf-8", capture_output=True, timeout=20,
        )
        self.assertEqual(proc.returncode, expected, proc.stderr)
        if expected:
            self.assertTrue(proc.stderr.strip())
            self.assertNotIn("Traceback", proc.stderr)
        return proc.stdout

    def test_source_launcher_and_template_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            scenario = Path(temp) / "两组 PC90.json"
            report = Path(temp) / "结果.json"
            self.call_cli("template", "-o", scenario, launcher=True)
            configs = json.loads(scenario.read_text(encoding="utf-8"))
            expected = [a5_scenario(1), a5_scenario(32)]
            for item in expected:
                item["deployment"]["nodes"] = 1
                cap = item["capacity"]
                cap["current_total_gib"] = cap.pop("current_gib") * cap.pop("services")
                cap.pop("busy_pct")
            self.assertEqual(configs, expected)
            self.call_cli("plan", "--config", scenario, "--format", "json", "-o", report)
            results = json.loads(report.read_text(encoding="utf-8"))
            self.assertEqual(results, [plan(config) for config in configs])
            self.assertEqual(results, json.loads(self.call_cli("--format", "json")))

    def test_aisbench_and_cli_overrides(self):
        text = self.call_cli("--aisbench", AISBENCH, "--mode", "junction",
                             "--services", "2", "--busy-pct", "100",
                             "--host-gib", "256", "--format", "json")
        result, = json.loads(text)
        self.assertEqual(result["workload"]["prefix_num"], 32)
        self.assertEqual(result["policy"]["mode"], "junction")
        self.assertEqual(result["placements"]["selected"]["required_gib"], 155)
        self.assertFalse(result["placements"]["selected"]["feasible"])

    def test_default_text_shows_pool_total_without_placement_comparison(self):
        text = self.call_cli()
        self.assertIn("外池 DRAM 总需求 64 GiB（1 个实例", text)
        self.assertIn("外池 DRAM 总需求 160 GiB（1 个实例", text)
        self.assertNotRegex(text, "集中|最忙|偏载|每个实例|每端|单端|/端")
        self.assertLess(text.index("总需求"), text.index("有效载荷"))
        self.assertEqual(text.count("52.261047 GiB"), 1)
        self.assertEqual(text.count("130.587891 GiB"), 1)

    def test_text_breaks_down_multiple_instances_and_skips_repeated_scenario(self):
        options = ("--prefix-num", "32", "--services", "2")
        text = self.call_cli(*options, "--busy-pct", "80")
        self.assertIn("外池 DRAM 总需求 256 GiB（2 个实例", text)
        self.assertIn("每个实例注册 128 GiB", text)
        self.assertIn("最忙实例承担 80% 新增分配", text)
        self.assertIn("全部集中在一个实例时，共需 320 GiB，每个实例 160 GiB", text)
        self.assertIn("当前容量可保留 128 条，全部集中时 61 条", text)
        self.assertNotRegex(text, "最忙端|每端|单端|/端")
        concentrated = self.call_cli(*options, "--busy-pct", "100")
        self.assertIn("外池 DRAM 总需求 320 GiB（2 个实例", concentrated)
        self.assertNotIn("全部集中", concentrated)
        self.assertEqual(concentrated.count("61 条"), 1)

    def test_text_follows_each_layout_in_one_batch(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "mixed.json"
            config.write_text(json.dumps([gqa_scenario(), a5_scenario(32)]), encoding="utf-8")
            text = self.call_cli("--config", config)
            gqa, hybrid = text.split(a5_scenario()["model"]["name"])
            self.assertIn("Full Attention 7,168 个键", gqa)
            self.assertIn("126.000000 GiB", gqa)
            self.assertNotRegex(gqa, "GDN|线性注意力|检查点|完整状态|固定切分|保存策略")
            self.assertIn("固定切分", hybrid)
            self.assertIn("Full Attention 4,672 个键", hybrid)
            self.assertIn("线性注意力（GDN）288 份完整状态", hybrid)
            self.assertIn("同一检查点的 3 个状态组", hybrid)
            plain, mixed = json.loads(self.call_cli("--config", config, "--format", "json"))
            self.assertEqual(plain["demand"]["checkpoints"], 0)
            self.assertEqual(mixed["demand"]["checkpoints"], 288)
            self.assertNotIn("检查点", "".join(plain["assumptions"]))
            self.assertIn("检查点", "".join(mixed["assumptions"]))

    def test_text_for_imported_full_layout_with_batch_override(self):
        scenario = gqa_scenario()
        del scenario["model"]
        scenario["layout"] = {"name": "Full", "block_size": 128,
                              "full_key_bytes": 18 * 2**20, "state_group_bytes": []}
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "layout.json"
            config.write_text(json.dumps(scenario), encoding="utf-8")
            text = self.call_cli("--config", config, "--mode", "dense")
        self.assertIn("126.000000 GiB", text)
        self.assertNotRegex(text, "GDN|线性注意力|检查点|保存状态|固定切分|保存策略")

    def test_bad_inputs_and_output_guard(self):
        with tempfile.TemporaryDirectory() as temp:
            config = Path(temp) / "config.json"
            original = json.dumps(a5_scenario())
            config.write_text(original, encoding="utf-8")
            self.call_cli("--config", config, "-o", config, expected=2)
            self.assertEqual(config.read_text(encoding="utf-8"), original)
            for value in ("{", "[]", '{"objects": [123]}'):
                config.write_text(value, encoding="utf-8")
                self.call_cli("--config", config, expected=2)
        self.call_cli("--prefix-num", "0", expected=2)
        self.call_cli("--busy-pct", "nan", expected=2)
        self.call_cli("--services", "0", expected=2)
        self.call_cli("--services", "1", "--busy-pct", "80", expected=2)


if __name__ == "__main__":
    unittest.main()
