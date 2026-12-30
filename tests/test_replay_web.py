"""Round-trip both planner modes through the local-only HTTP adapter."""

from html.parser import HTMLParser
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import threading
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

from kvpool_advisor.planner import plan
from kvpool_advisor.replay_advisor import DEFAULT_REPLAY
from kvpool_advisor.replay_cache import ReplayCache
from kvpool_advisor.topology_report import PAGES, SCENARIOS
from kvpool_advisor.web import LocalHandler, defaults, example_fields


class _QuietHandler(LocalHandler):
    def log_message(self, *args):
        pass


class _Form(HTMLParser):
    """Read successful controls from the actual rendered form, excluding buttons."""
    def __init__(self, html):
        super().__init__()
        self.fields = {}
        self.shortcuts = {}
        self.pc90 = {}
        self.textarea = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "data-pc90" in attrs:
            self.pc90 = json.loads(attrs["data-pc90"])
        if "data-groups" in attrs:
            self.shortcuts[attrs["data-groups"]] = "disabled" not in attrs
        if attrs.get("type") == "radio" and "checked" not in attrs:
            return
        if tag in ("input", "textarea", "select"):
            self.key = attrs.get("name")
            if not self.key:
                return  # File and import options do not belong to the scenario.
            if tag == "textarea":
                self.textarea = self.key
            if self.key in self.fields:
                raise ValueError("duplicate form control")
            self.fields[self.key] = attrs.get("value", "")
        elif tag == "option" and "selected" in attrs and self.key:
            self.fields[self.key] = attrs["value"]

    def handle_data(self, data):
        if self.textarea:
            self.fields[self.textarea] += data

    def handle_endtag(self, tag):
        if tag == "textarea":
            self.textarea = None


class ReplayWebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
        cls.server = server
        cls.addClassCleanup(server.server_close)
        cls.address = server.server_address
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)

    def post(self, fields, path="/", expected=200):
        client = HTTPConnection(*self.address, timeout=5)
        try:
            client.request("POST", path, urlencode(fields),
                           {"Content-Type": "application/x-www-form-urlencoded"})
            response = client.getresponse()
            body = response.read().decode("utf-8")
            self.assertEqual(response.status, expected, body[-800:])
            if expected != 200:
                self.assertIsNone(response.getheader("Content-Disposition"))
            return body
        finally:
            client.close()

    def test_offline_pp_comparison_is_read_only_and_only_serves_named_assets(self):
        for suffix, status, text in (("", 200, "相同容量下的命中率"), ("compare.js", 200, "PC90"),
                                     ("measurements.js", 200, "32-1-2-4"), ("bf16.js", 200, "32-1-1-4"),
                                     ("parallel.csv", 404, ""), ("bf16-curve.csv", 404, ""),
                                     ("../README.md", 404, "")):
            client = HTTPConnection(*self.address, timeout=5)
            try:
                client.request("GET", "/reports/pc90-pp/" + suffix)
                response = client.getresponse()
                self.assertEqual(response.status, status)
                self.assertIn(text, response.read().decode("utf-8"))
                if status == 200:
                    self.assertIn("script-src 'self'", response.getheader("Content-Security-Policy"))
            finally:
                client.close()

    def test_topology_report_links_recreate_all_16_form_inputs_without_computing(self):
        def read(path, status=200):
            client = HTTPConnection(*self.address, timeout=5)
            try:
                client.request("GET", path)
                response = client.getresponse()
                self.assertEqual(response.status, status)
                return response.read().decode("utf8")
            finally:
                client.close()
        with patch("kvpool_advisor.web.plan", side_effect=AssertionError):
            pages = {g: read(path) for path, g in PAGES.items()}
            self.assertEqual(len(SCENARIOS), 16)
            for path, (base, overrides) in SCENARIOS.items():
                expected = dict(example_fields(base), **overrides)
                self.assertIn(f'href="{path}"', pages[expected["prefix_num"]])
                response = read(path)
                self.assertIn("等待计算", response)
                self.assertEqual(_Form(response).fields, expected)
            read("/reports/pc90-topology/topology.csv", 404)
            read("/replay/q38-32-bf16/pp3/2/standalone", 404)

    def test_bookmarked_replay_still_loads_one_scenario(self):
        client = HTTPConnection(*self.address, timeout=8)
        try:
            client.request("GET", "/replay/8b")
            response = client.getresponse()
            body = response.read().decode("utf-8")
            self.assertEqual(response.status, 200)
            self.assertNotIn('href="/replay/', body)
            self.assertNotIn("最小达标 19 GiB", body)
            self.assertIn("等待计算", body)
            draft = _Form(body).fields
            self.assertEqual((draft["analysis"], draft["external_target_pct"]), ("external", ""))
            self.assertNotIn("target_pct", draft)
            self.assertNotIn("保留外池收益", body)
            self.assertIn("最小达标 19 GiB", self.post({**draft, "external_target_pct": "75"}))
        finally:
            client.close()

    def test_catalog_workload_is_retained_with_or_without_legacy_flag(self):
        src = {**example_fields("/replay/a5-32"), "switch_to": "ref:deepseek-v3.2"}
        with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError):
            retained = _Form(self.post(src)).fields
            self.assertEqual(retained["input_len"], "131072")
            kept = _Form(self.post({**src, "keep_load": "yes"})).fields
            self.assertEqual(retained, kept)
            self.assertEqual(kept, example_fields("/replay/deepseek-v32"))
            for field in ("input_len", "concurrency", "data_num", "prefix_num", "prefix_test", "external_target_pct"):
                self.assertEqual(kept[field], src[field])
            item, = json.loads(self.post(kept, "/scenario.json"))
            self.assertEqual(item["catalog"]["id"], "deepseek-v3.2")
            self.assertEqual(item["workload"]["input_len"], 131072)
            self.post({**kept, "input_len": "9999999"}, "/scenario.json", 400)
            self.post({**kept, "keep_load": "yes"}, "/scenario.json", 400)

    def test_catalog_refinement_is_interactive_only(self):
        fields = {**defaults("ref:deepseek-v3.2"), "analysis": "external",
                  "input_len": "8192", "data_num": "32", "prefix_num": "4",
                  "max_gib": "1024", "hbm_gib": "1", "external_target_pct": "75"}
        html = json.loads(self.post(fields, "/calculate"))["html"]
        self.assertIn("data-refine", html)
        with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError):
            self.assertNotIn("data-refine", self.post(fields, "/report.html"))
            report, = json.loads(self.post(fields, "/report.json"))
            self.assertTrue(report["replay"]["sampled"])
            self.assertIn("data-refine", json.loads(self.post(fields, "/retarget"))["html"])
            self.post({**fields, "min_gib": "1025"}, "/scenario.json", 400)

    def test_switch_run_and_export_same_scenario(self):
        initial = {**defaults("qwen3-8b"), "analysis": "static", "input_len": "28672", "data_num": "8", "prefix_num": "4", "repeat_rate": "0.9",
                   "hbm_gib": "5", "external_target_pct": "40", "max_gib": "25"}
        static = self.post(initial)
        self.assertIn('name="analysis" value="external"', static)
        self.assertNotIn('name="analysis" value="replay"', static)
        draft = self.post({**_Form(static).fields, "run": "external"})
        self.assertIn("等待计算", draft)
        self.assertNotIn("扫描内最小达标", draft)
        fields = _Form(draft).fields
        active = self.post(fields)
        self.assertEqual(fields, {**initial, "analysis": "external"})
        self.assertNotIn("local_states", fields)
        self.assertNotIn("线性注意力", active)
        self.assertIn("扫描内最小达标", active)
        self.assertIn("逐请求复用", active)
        self.assertIn("R5 · 组 1", active)
        self.assertIn("外池恢复", active)
        scenario, = json.loads(self.post(fields, "/scenario.json"))
        report, = json.loads(self.post(fields, "/report.json"))
        self.assertEqual(report, plan(scenario))
        self.assertEqual(report["scope"], "concurrent_replay")
        self.assertEqual(report["replay"]["schedule"]["concurrency"], 8)
        self.assertEqual(scenario["replay"]["external_target_pct"], 40)
        self.assertNotIn("target_pct", scenario["replay"])
        self.assertGreater(report["replay"]["selected_gib"], 0)
        exported = self.post(fields, "/report.html")
        self.assertNotIn("收益保留率", exported)
        self.assertIn("无限容量命中率", exported)
        self.assertIn("单 P 调度过程", exported)
        self.assertIn('class="rp-math"', exported)
        self.assertIn("驱逐", exported)
        self.assertNotIn("<form", exported)
        back = _Form(self.post({**fields, "run": "static"})).fields
        self.assertEqual(initial, back)
        plain, = json.loads(self.post(back, "/scenario.json"))
        self.assertNotIn("replay", plain)

    def test_hybrid_state_policy_and_reset_on_model_change(self):
        fields = {**defaults(), "data_num": "6", "prefix_num": "2", "max_gib": "5",
                  "hbm_blocks": "1820", "hbm_source": "blocks", "hbm_gib": "", "local_states": "all", "analysis": "external"}
        body = self.post(fields)
        self.assertEqual(_Form(body).fields, fields)
        for text in ("1,819", "保存状态位置", "R3 · 组 1", "R5 · 组 1", "56、112、113"):
            self.assertIn(text, body)
        scenario, = json.loads(self.post(fields, "/scenario.json"))
        self.assertEqual(scenario["replay"]["local_states"], "all")
        self.assertEqual(scenario["replay"]["hbm_blocks"], 1820)
        pure = self.post({**fields, "switch_to": "qwen3-8b"})
        converted = _Form(pure).fields
        self.assertEqual(converted["hbm_blocks"], "")
        self.assertEqual(converted["analysis"], "external")
        self.assertNotIn("local_states", converted)
        self.assertEqual(converted["hbm_source"], "budget")
        self.assertIn("等待计算", pure)
        self.assertEqual(converted["input_len"], "131072")
        self.assertIn("max_model_len", self.post(converted, expected=400))
        cold = self.post({**converted, "input_len": "28672", "repeat_rate": "0"})
        self.assertNotIn("收益保留率", cold)
        self.assertIn("无限容量命中率", cold)
        self.assertIn("0.00%", cold)

    def test_invalid_replay_has_no_export_and_escaped_input(self):
        fields = {**defaults(), "analysis": "replay", "data_num": "2", "max_gib": "2"}
        for change in ({"low_pct": "95"}, {"hbm_blocks": "3", "hbm_source": "blocks"}, {"mode": "bounded"},
                       {"external_target_pct": "101"}, {"analysis": "external", "external_target_pct": "<b>99</b>"},
                       {"analysis": "<b>bad</b>"}, {"local_states": "unknown"}):
            with self.subTest(change=change):
                body = self.post({**fields, **change}, "/report.html", 400)
                self.assertIn('role="alert"', body)
                self.assertNotIn("<b>99</b>", body)
                self.assertNotIn("<b>bad</b>", body)

    def test_legacy_tab_and_one_point_trace_without_current_capacity(self):
        old = {k: v for k, v in defaults().items() if k not in DEFAULT_REPLAY and k not in ("analysis", "hbm_source")}
        static = self.post(old)
        self.assertIn("静态估算 · 未回放", static)
        self.assertEqual(_Form(static).fields, {**defaults(), "analysis": "static"})
        fields = {**defaults(), "analysis": "external", "current_total_gib": "0", "input_len": "30",
                  "external_target_pct": "50", "data_num": "2"}
        body = self.post(fields)
        self.assertIn("当前档未评估", body)
        self.assertIn("无限容量参照", body)
        self.assertIn("1 档", body)
        self.assertIn("虚线目标 50%", body)
        self.assertNotIn("最小达标 DRAM 总量", body)

    def test_draft_changes_and_downloads_never_start_replay(self):
        fields = {**defaults(), "analysis": "external", "data_num": "15", "external_target_pct": "35", "max_gib": "7"}
        with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError("unexpected replay")):
            for path in ("/", "/replay/8b", "/replay/a5-1", "/replay/a5-32", "/replay/deepseek-v32"):
                client = HTTPConnection(*self.address, timeout=2)
                try:
                    client.request("GET", path)
                    res = client.getresponse()
                    self.assertEqual(res.status, 200)
                    body = res.read().decode("utf-8")
                    self.assertIn("等待计算", body)
                    self.assertNotIn("载入示例", body)
                    self.assertNotIn('class="rp-examples"', body)
                    self.assertIn('href="/">重置</a>', body)
                    self.assertIn("模型与精度", body)
                    self.assertEqual(set(_Form(body).shortcuts), {"1", "32"})
                finally:
                    client.close()
            for change in ({"switch_to": "qwen3-8b"}, {"run": "static"}, {"run": "replay"}):
                self.assertIn("等待计算", self.post({**fields, **change}))
            self.assertEqual(json.loads(self.post(fields, "/scenario.json"))[0]["replay"]["external_target_pct"], 35)
            for path in ("/retarget", "/report.html", "/report.json"):
                self.post(fields, path, 409)

    def test_only_explicit_calculation_can_fill_cache(self):
        fields = {**example_fields("/replay/8b"), "analysis":"external", "external_target_pct":"54", "scheduler":"serial",
                  "repeat_rate":"0.9", "prefix_num":"4", "hbm_gib":"5"}
        data = json.loads(self.post(fields, "/calculate"))
        self.assertIn("最小达标 19 GiB", data["html"])
        changes = {**fields, "external_target_pct":"75"}
        with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError("unexpected replay")):
            data = json.loads(self.post(changes, "/retarget"))
            self.assertIn("最小达标 20 GiB", data["html"])
            self.assertIn("20 GiB · 按输入 token", data["html"])
            self.assertIn("最小达标 20 GiB", self.post(changes, "/report.html"))
            report, = json.loads(self.post(changes, "/report.json"))
            self.assertEqual(report["replay"]["trace_gib"], 20)
            self.assertEqual(json.loads(self.post(changes, "/calculate")), data)
            self.post({**changes,"hbm_gib":"10"},"/retarget",409)
            self.post({**changes,"high_pct":"93"},"/report.json",409)
            self.post({**changes,"external_target_pct":"101"},"/retarget",400)
            absolute = {**changes, "analysis":"external", "external_target_pct":"90", "target_pct":"bad"}
            self.assertIn("超过当前回放的理论最高命中率", json.loads(self.post(absolute, "/retarget"))["html"])
            settings = json.loads(self.post(absolute, "/report.json"))[0]["replay"]["settings"]
            self.assertNotIn("target_pct", settings)
            self.assertEqual(settings["external_target_pct"], 90)
            self.assertIn("未设置复用目标", self.post({**changes, "external_target_pct":""}, "/retarget"))
        self.assertEqual(plan(json.loads(self.post(changes, "/scenario.json"))[0]), report)

    def test_external_target_does_not_hide_total_reuse_drop(self):
        fields = {**defaults(), "analysis": "external", "prefix_num": "2", "mode": "junction", "scheduler": "serial",
                  "local_states": "all", "data_num": "10", "hbm_source": "blocks", "hbm_blocks": "252",
                  "step_gib": "0.25", "external_target_pct": "29"}
        data = json.loads(self.post(fields, "/calculate"))
        self.assertNotIn("157.01%", data["html"])
        self.assertIn("最小达标 7 GiB", data["html"])
        self.assertIn("综合复用率为 63.63%，该档为 54.67%", data["html"])
        self.assertIn("无限容量命中率", data["html"])

    def test_current_capacity_above_scan_limit_not_selected(self):
        fields = {**example_fields("/replay/8b"), "analysis": "external", "prefix_num": "4", "hbm_gib": "5",
                  "repeat_rate": "0.9", "external_target_pct": "75", "max_gib": "18"}
        data = json.loads(self.post(fields, "/calculate"))
        self.assertIn("当前容量已达标，但超出扫描上限", data["html"])
        self.assertNotIn("扫描内最小达标 DRAM 总量", data["html"])

    def test_shared_pool_web_modes_retarget_and_exports(self):
        fields = dict(example_fields("/replay/q38-32-warm"), services="4", current_total_gib="128",
                      min_gib="192", max_gib="208", external_target_pct="88")
        for backend, total, each, parameter in (("memcache", 208, 52, "ock.mmc.local_service.dram.size"),
                                                 ("mooncake", 196, 49, "--global_segment_size")):
            with self.subTest(backend=backend):
                fields.update(backend=backend, local_service_mode="standalone")
                response = json.loads(self.post(fields, "/calculate"))
                self.assertIn(f'4 × {each} GiB', response["html"])
                self.assertIn(parameter, response["html"])
                self.assertIn("当前 128 GiB", response["html"])
                self.assertIn(f"需新增 {total - 128} GiB", response["html"])
                if backend == "mooncake":
                    self.assertNotIn("不保证降至低水位", response["html"])
                    self.assertIn("Mooncake Store 驱逐过程", response["html"])
                with patch("kvpool_advisor.concurrent.run_concurrent", side_effect=AssertionError), \
                     patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError):
                    fields.update(local_service_mode="in_process")
                    again = json.loads(self.post(fields, "/calculate"))
                    self.assertIn("in_process", again["html"])
                    exported, = json.loads(self.post(fields, "/report.json"))
                    self.assertEqual(exported["replay"]["selected_gib"], total)
                    self.assertEqual(exported["replay"]["trace_gib"], total)
                    self.assertIn(f'4 × {each} GiB', self.post(fields, "/report.html"))
                    retarget = json.loads(self.post(dict(fields, external_target_pct="81.82"), "/retarget"))
                    if backend == "memcache":
                        self.assertIn("建议配置　4 × 50 GiB", retarget["html"])
                        self.assertIn("4 × 49 GiB", retarget["html"])
                        self.assertIn("参考首档为 195 GiB", retarget["html"])

    def test_legacy_tab_converts_per_process_amount_once(self):
        legacy = dict(example_fields("/replay/q38-32-bf16"), services="4", current_gib="50")
        del legacy["nodes"], legacy["current_total_gib"]
        item, = json.loads(self.post(legacy, "/scenario.json"))
        self.assertEqual(item["capacity"]["current_total_gib"], 200)
        self.assertNotIn("current_gib", item["capacity"])
        self.assertEqual(item["capacity"]["services"], 4)
        self.assertEqual(item["deployment"]["nodes"], 1)
        self.post(dict(legacy, current_total_gib="200"), "/scenario.json", 400)
        self.post(dict(legacy, current_gib="NaN"), "/scenario.json", 400)

    def test_auto_count_round_trips_without_pinning_old_mode(self):
        fields = dict(example_fields("/replay/q38-1-bf16"), nodes="2", pp="2",
                      data_num="4", min_gib="6", max_gib="8", grid_mode="exact")
        for mode, processes, per in (("standalone", 2, 100), ("in_process", 8, 25), ("standalone", 2, 100)):
            fields.update(local_service_mode=mode)
            saved, = json.loads(self.post(fields, "/scenario.json"))
            self.assertNotIn("services", saved["capacity"])
            self.assertEqual(saved["capacity"]["current_total_gib"], 200)
            result = json.loads(self.post(fields, "/calculate"))
            self.assertIn("全池、节点与进程", result["html"])
            report, = json.loads(self.post(fields, "/report.json"))
            info = report["pool_deployment"]
            self.assertEqual((info["services"], info["current"]["each_gib"]), (processes, per))
            self.assertEqual(info["current"]["per_node_gib"], 100)
            self.assertEqual(info["recommendation"]["total_gib"], 8)
            self.assertEqual(info["recommendation"]["per_node_gib"], 4)
            html = self.post(fields, "/report.html")
            self.assertIn(f'dram.size = {8 // processes}GB', html)
            self.assertEqual("MMC_LOCAL_SERVICE_DRAM_SIZE=0" in html, mode == "standalone")

    def test_mooncake_ratio_inactive_fields_and_cache(self):
        fields = dict(example_fields("/replay/q38-1-warm"), backend="mooncake", low_pct="invalid",
                      mooncake_eviction_pct="10", services="3", min_gib="4", max_gib="9")
        out = json.loads(self.post(fields, "/calculate"))
        self.assertIn("基础驱逐比例 10%", out["html"])
        scenario, = json.loads(self.post(fields, "/scenario.json"))
        self.assertNotIn("low_pct", scenario["replay"])
        self.assertEqual(scenario["replay"]["mooncake_eviction_pct"], 10)
        self.post(dict(fields, mooncake_eviction_pct="7"), "/retarget", 409)
        for ratio in ("0", "101", "bad"):
            self.post(dict(fields, mooncake_eviction_pct=ratio), "/calculate", 400)
        old = {k: v for k, v in fields.items() if k not in ("backend", "mooncake_eviction_pct")}
        old.update(low_pct="80")
        saved, = json.loads(self.post(old, "/scenario.json"))
        self.assertEqual(saved["capacity"]["services"], 1)
        self.assertEqual(saved["replay"]["backend"], "memcache")

    def test_download_validates_replay_settings_without_running_engine(self):
        cases = (("deepseek-v4.1-flash", {"window_policy": "omit"}),
                 ("qwen3.6-35b-a3b", {"mode": "bounded"}),
                 ("kimi-k3", {"hbm_source": "blocks", "hbm_blocks": "8"}),
                 ("deepseek-v3", {"local_service_mode": "in_process", "services": "0"}))
        with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError("unexpected replay")):
            for model, values in cases:
                fields = {**defaults("ref:" + model), "analysis": "replay", "input_len": "8192",
                          "prefix_num": "4", "data_num": "32"}
                with self.subTest(model=model):
                    self.post({**fields, **values}, "/scenario.json", 400)
                    item, = json.loads(self.post(fields, "/scenario.json"))
                    self.assertEqual(item["catalog"]["id"], model)
                    self.assertIn("replay", item)

    def test_legacy_tab_never_treats_retired_target_as_external_hit_rate(self):
        old = {**defaults(), "analysis":"replay", "target_pct":"30", "external_target_pct":"98"}
        for key in ("hbm_source", "prefix_test", "dp"):
            del old[key]
        html = self.post({**old, "run": "replay"})
        draft = _Form(html).fields
        self.assertNotIn("target_pct", draft)
        self.assertEqual((draft["analysis"], draft["external_target_pct"], draft["prefix_test"]),
                         ("external", "98", "false"))
        self.assertLess(html.index("data-calculate"), html.index("data-export"))
        del old["external_target_pct"]
        for draft in (old, {**old, "external_target_pct": ""}):
            item, = json.loads(self.post(draft, "/scenario.json"))
            self.assertNotIn("target_pct", item["replay"])
            self.assertIsNone(item["replay"]["external_target_pct"])
            self.assertIs(item["workload"]["prefix_test"], False)

    def test_submitted_decimal_must_not_round_across_a_block_or_target(self):
        fields = {**defaults("qwen3-8b"), "analysis": "replay", "input_len": "1280", "data_num": "128"}
        for key, value in (("repeat_rate", "0.89999999999999999"), ("external_target_pct", "95.000000000000001"),
                           ("hbm_gib", "4.99999999999999999")):
            response = self.post({**fields, key: value}, "/calculate", 400)
            self.assertIn("精度过高", json.loads(response)["error"])

    def test_oversize_async_request_explains_failure(self):
        response = self.post({**defaults(), "command": "a" * 32768}, "/calculate", 413)
        self.assertIn("32 KiB", json.loads(response)["error"])

    def test_oversize_sweep_exports_only_the_exact_last_result(self):
        fields = {**defaults(), "analysis": "external", "data_num": "5", "external_target_pct": "35", "max_gib": "5"}
        with patch.object(self.server, "_replay_cache", ReplayCache(max_bytes=1), create=True):
            data = json.loads(self.post(fields, "/calculate"))
            self.assertIn("最小达标 4 GiB", data["html"])
            with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError("unexpected replay")):
                self.assertIn("最小达标 4 GiB", self.post(fields, "/report.html"))
                report, = json.loads(self.post(fields, "/report.json"))
                self.assertEqual(report["replay"]["settings"]["external_target_pct"], 35)
                for path in ("/retarget", "/report.json"):
                    self.post({**fields, "external_target_pct": "39"}, path, 409)
