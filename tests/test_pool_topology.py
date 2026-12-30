"""V1.7 以全池总量为输入，验证部署推导、容量约束与旧输入的兼容性。"""

import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from kvpool_advisor.cli import _arguments, _scenarios, _text
from kvpool_advisor.planner import plan
from kvpool_advisor.presets import preset
from kvpool_advisor.recommendation import deployment_size
from kvpool_advisor.replay_cache import ReplayCache
from kvpool_advisor.topology_view import topology_panel
from kvpool_advisor.web import _switch_model, example_fields, scenario_from_form


def small(**changes):
    scenario = preset("qwen3-8b").scenario("BF16")
    scenario["deployment"].update(nodes=2, tp=4, pp=1, local_service_mode="in_process")
    scenario["workload"].update(input_len=129, data_num=3, prefix_num=1, shared_tokens=128)
    scenario["capacity"] = dict(current_total_gib=200, **changes)
    scenario["replay"] = dict(hbm_enabled=False, external_target_pct=50, max_gib=12)
    return scenario


def cli_item(*args):
    item, = _scenarios(_arguments().parse_args(args))
    return item


class PoolTopologyTests(unittest.TestCase):
    def test_automatic_registration_preserves_input_and_current_total(self):
        for pp in (1, 2):
            for nodes in (1, 2):
                for mode in ("standalone", "in_process"):
                    with self.subTest(pp=pp, nodes=nodes, mode=mode):
                        item = small()
                        item["deployment"].update(nodes=nodes, pp=pp, local_service_mode=mode)
                        original = deepcopy(item)
                        report = plan(item)
                        self.assertEqual(item, original)
                        info = report["pool_deployment"]
                        n = nodes if mode == "standalone" else 4 * pp
                        self.assertEqual((info["workers"], info["services"], info["source"]), (4 * pp, n, "auto"))
                        self.assertEqual(info["current"]["total_gib"], 200)
                        self.assertEqual(info["current"]["each_gib"], 200 // n)
                        self.assertEqual(info["current"]["per_node_gib"], 200 // nodes)
                        self.assertEqual(report["replay"]["current"]["gib"], 200)
                        self.assertEqual(info["recommendation"]["total_gib"], n)
                        self.assertIn(f"每节点 {n // nodes} GiB", _text(report))
                        json.dumps(report, allow_nan=False)

    def test_uneven_placement_and_tight_node_limit(self):
        item = small(services=3, host_gib=2)
        result = plan(item)
        info = result["pool_deployment"]
        self.assertFalse(info["current"]["aligned"])
        self.assertFalse(info["current"]["per_node_budget_ok"])
        self.assertIsNone(info["current"]["per_node_gib"])
        self.assertEqual(info["current"]["total_gib"], 200)
        self.assertEqual(result["replay"]["current"]["gib"], 200)
        self.assertEqual(result["capacity"]["host_gib"], 2)
        self.assertEqual(info["recommendation"]["node_groups"], [
            {"nodes": 1, "services_per_node": 2, "gib_per_node": 2},
            {"nodes": 1, "services_per_node": 1, "gib_per_node": 1}])
        item["capacity"]["host_gib"] = 1.99
        result = plan(item)
        self.assertIsNone(result["pool_deployment"]["recommendation"])
        self.assertNotIn("查看建议档", topology_panel(result))
        del item["replay"]
        result = plan(item)
        self.assertEqual(result["placements"]["selected"]["host_shortfall_gib"], 0.01)
        self.assertFalse(result["placements"]["selected"]["feasible"])
        self.assertIsNone(result["pool_deployment"]["recommendation"])

    def test_no_invented_contributors_and_manual_override(self):
        item = small(services=1)
        info = plan(item)["pool_deployment"]
        self.assertEqual((info["source"], info["auto_services"]), ("manual", 4))
        self.assertEqual(info["current"]["node_groups"][-1]["gib_per_node"], 0)
        del item["capacity"]["services"]
        item["deployment"]["nodes"] = 5
        info = plan(item)["pool_deployment"]
        self.assertEqual(info["services"], 4)
        self.assertEqual(info["current"]["node_groups"][-1]["services_per_node"], 0)
        self.assertTrue(any("没有贡献进程" in n for n in info["notes"]))

    def test_exact_budget_and_cache_use_updated_topology(self):
        item = small(host_gib=100)
        cache = ReplayCache()
        a = plan(item, replay_cache=cache)
        self.assertTrue(a["pool_deployment"]["current"]["per_node_budget_ok"])
        item["deployment"]["nodes"] = 1
        item["replay"]["external_target_pct"] = 60
        with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError):
            b = plan(item, replay_cache=cache, cache_only=True)
        self.assertFalse(b["pool_deployment"]["current"]["per_node_budget_ok"])
        self.assertFalse(b["replay"]["current"]["legal"])
        self.assertEqual(b["pool_deployment"]["recommendation"]["per_node_gib"], 4)
        self.assertEqual(a["replay"]["current"]["external_tokens"], b["replay"]["current"]["external_tokens"])

    def test_non_divisible_total_is_never_silently_rounded(self):
        item = small(services=3, step_gib=0.1, host_gib=0.2)
        item["capacity"]["current_total_gib"] = 0.3
        result = plan(item)
        current = result["pool_deployment"]["current"]
        self.assertTrue(current["aligned"])
        self.assertTrue(current["per_node_budget_ok"])
        self.assertEqual(result["replay"]["current"]["gib"], 0.3)
        item["capacity"]["current_total_gib"] = 0.29
        result = plan(item)
        self.assertFalse(result["pool_deployment"]["current"]["aligned"])
        self.assertEqual(result["replay"]["current"]["gib"], 0.29)
        self.assertEqual(result["pool_deployment"]["recommendation"]["total_gib"], 0.3)

    def test_invalid_topology_and_legacy_per_process(self):
        for section, key, value in (("deployment", "nodes", 0), ("deployment", "nodes", True),
                                    ("deployment", "nodes", 1.2), ("capacity", "current_total_gib", -1),
                                    ("capacity", "current_total_gib", False), ("capacity", "current_gib", 50),
                                    ("capacity", "services", 0), ("capacity", "services", True)):
            with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                item = small()
                item[section][key] = value
                plan(item)
        item = small()
        del item["deployment"]["nodes"]
        item["capacity"] = dict(current_gib=50)
        self.assertEqual(plan(item)["pool_deployment"]["current"]["total_gib"], 50)
        item["capacity"]["services"] = 4
        self.assertEqual(plan(item)["pool_deployment"]["current"]["total_gib"], 200)

    def test_cli_and_old_config_auto_migration(self):
        args = ("template", "--model", "qwen3.8-flash-next", "--tp", "4", "--pp", "2",
                "--nodes", "2", "--local-service-mode", "in_process")
        item = cli_item(*args, "--current-total-gib", "200")
        self.assertNotIn("services", item["capacity"])
        self.assertNotIn("current_gib", item["capacity"])
        self.assertEqual(plan(item)["pool_deployment"]["current"]["each_gib"], 25)
        item = cli_item(*args, "--current-gib", "25")
        self.assertEqual(plan(item)["pool_deployment"]["current"]["total_gib"], 200)
        item["capacity"] = dict(current_gib=50, services=4)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.json"
            path.write_text(json.dumps(item), encoding="utf8")
            upgraded = cli_item("plan", "--config", str(path), "--services", "auto")
        self.assertEqual(upgraded["capacity"]["current_total_gib"], 200)
        self.assertEqual(plan(upgraded)["pool_deployment"]["current"]["each_gib"], 25)

    def test_legacy_cli_per_process_keeps_single_contributor_unless_requested(self):
        args = ("template", "--model", "qwen3.8-flash-next", "--tp", "4",
                "--local-service-mode", "in_process", "--current-gib", "50")
        old = plan(cli_item(*args))["pool_deployment"]
        self.assertEqual((old["services"], old["current"]["total_gib"]), (1, 50))
        explicit = plan(cli_item(*args, "--services", "4"))["pool_deployment"]
        self.assertEqual((explicit["services"], explicit["current"]["total_gib"]), (4, 200))
        auto = plan(cli_item(*args, "--services", "auto"))["pool_deployment"]
        self.assertEqual((auto["services"], auto["current"]["total_gib"]), (4, 200))

    def test_model_switch_and_manual_count_are_independent_of_workload(self):
        fields = dict(example_fields("/replay/q38-32-bf16"), nodes="2", services="5",
                      local_service_mode="in_process", pp="2")
        switched = _switch_model(fields, "ref:deepseek-r1")
        for key in ("current_total_gib", "nodes", "services", "tp", "pp", "prefix_num", "prefix_test"):
            self.assertEqual(switched[key], fields[key])
        self.assertEqual(scenario_from_form(switched)["capacity"]["services"], 5)

    def test_backend_configuration_does_not_leak(self):
        item = small()
        for mode in ("standalone", "in_process"):
            item["deployment"]["local_service_mode"] = mode
            item["replay"]["backend"] = "mooncake"
            html = topology_panel(plan(item))
            self.assertIn("global_segment_size", html)
            self.assertNotIn("dram.size", html)
            item["replay"]["backend"] = "memcache"
            html = topology_panel(plan(item))
            self.assertIn("dram.size", html)
            self.assertNotIn("global_segment_size", html)
            self.assertEqual("MMC_LOCAL_SERVICE_DRAM_SIZE=0" in html, mode == "standalone")

    def test_reserve_is_absorbed_only_after_a_successful_reference_measurement(self):
        dist = dict(current_total_gib=200, services=8, step_total_gib=8)
        first = dict(gib=8, each_gib=1, tokens=100, hbm_tokens=0, external_tokens=89, external_rate=.89,
                     failures=0, blocked=False, key_fits=True, within_budget=True, meets=True, feasible=True)
        rounded = dict(first, gib=16, each_gib=2)
        proof = dict(first, gib=6, each_gib=.75, reference_meets=True, meets=False, feasible=False)
        def choose(*probes, explore=False):
            return deployment_size([*probes, first, rounded], first, dist, empty_stage=True, explore=explore)
        self.assertEqual(choose()["gib"], 16)
        self.assertEqual(choose(proof)["gib"], 8)
        self.assertEqual(choose(proof, explore=True)["reserve_base_gib"], 6)
        for change in (dict(gib=7), dict(external_tokens=88), dict(underfilled=True),
                       dict(failures=1), dict(warmup=dict(failures=1)), dict(key_fits=False)):
            self.assertEqual(choose(dict(proof, **change))["gib"], 16)
