"""HTTP smoke tests against a temporary loopback-only planner."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import threading
import unittest
from urllib.parse import urlencode

from kvpool_advisor.planner import plan
from kvpool_advisor.web import LocalHandler, defaults


def static_fields(*models):
    """Explicitly request whole-batch retention for these static capacity checks."""
    return {**defaults(*models), "analysis": "static"}


def short_gqa():
    """A fixed, valid 8B workload for the byte and budget regression cases."""
    return {**static_fields("qwen3-8b"), "input_len": "28672", "repeat_rate": "0", "data_num": "32"}


class QuietHandler(LocalHandler):
    def log_message(self, *args):
        pass


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        cls.addClassCleanup(server.server_close)
        cls.address = server.server_address
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)

    def request(self, path="/", data=None, **headers):
        client = HTTPConnection(*self.address, timeout=5)
        if data is not None:
            headers.setdefault("Content-Type", "application/x-www-form-urlencoded")
            headers.setdefault("Origin", "http://%s:%s" % self.address)
        try:
            client.request("GET" if data is None else "POST", path, data, headers)
            response = client.getresponse()
            return response.status, response.headers, response.read().decode("utf-8")
        finally:
            client.close()

    def assert_input_value(self, body, name, value):
        self.assertRegex(body, rf'<input\b(?=[^>]*\bname="{name}")(?=[^>]*\bvalue="{value}")[^>]*>')

    def export_one(self, fields, path="/report.json"):
        status, headers, body = self.request(path, urlencode(fields))
        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "application/json")
        result, = json.loads(body)
        return result

    def test_interactive_form_defaults_to_one_prefix_group(self):
        status, headers, body = self.request()
        self.assertEqual(status, 200)
        self.assertEqual(headers.get_content_type(), "text/html")
        self.assertEqual(defaults()["model_id"], "qwen3.6-35b")
        self.assertEqual(defaults()["analysis"], "external")
        self.assertIn('name="analysis" value="external" checked', body)
        self.assertIn("MemCache 部署估算", body)
        self.assertEqual(static_fields()["prefix_num"], "1")
        self.assert_input_value(body, "prefix_num", 1)
        self.assertNotIn('name="prefixes"', body)
        self.assertIn('name="switch_to"', body)
        for name in defaults():
            self.assertIn(f'name="{name}"', body)
        status, _, body = self.request(data=urlencode({**static_fields(), "prefix_num": "32"}))
        self.assertEqual(status, 200)
        self.assert_input_value(body, "prefix_num", 32)
        self.assertIn("4,672", body)

    def test_switch_model_retains_workload_and_hides_hybrid_inputs(self):
        retained = {"prefix_num": "32", "services": "2", "busy_pct": "75", "current_total_gib": "320",
                    "waterline_pct": "85", "host_gib": "512"}
        form = urlencode({**static_fields(), **retained, "local_service_mode": "in_process", "switch_to": "qwen3-8b"})
        status, _, body = self.request(data=form)
        self.assertEqual(status, 200)
        gqa = short_gqa()
        self.assertEqual(gqa["model_id"], "qwen3-8b")
        self.assert_input_value(body, "input_len", 131072)
        self.assert_input_value(body, "model_id", "qwen3-8b")
        for key, value in retained.items():
            self.assert_input_value(body, key, value)
        hybrid_fields = ("mode", "max_states", "chunk_budget", "conv_dtype", "ssm_dtype")
        for key in hybrid_fields:
            self.assertNotIn(key, gqa)
            self.assertNotIn(f'name="{key}"', body)
        for path in ("/", "/report.html"):
            status, _, body = self.request(path, urlencode(gqa))
            self.assertEqual(status, 200)
            self.assertNotIn("GDN", body)
            self.assertNotIn("状态份数", body)
        report = self.export_one(gqa)
        self.assertEqual(report["layout"]["state_group_bytes"], [])
        self.assertEqual(report["allocation"]["allocated_bytes"], 126 * 1024**3)

        form = urlencode({**gqa, **retained, "local_service_mode": "in_process",
                          "weight_format": "FP8", "switch_to": "qwen3.6-35b"})
        status, _, body = self.request(data=form)
        self.assertEqual(status, 200)
        self.assert_input_value(body, "input_len", 28672)
        for key, value in retained.items():
            self.assert_input_value(body, key, value)
        for key in hybrid_fields:
            self.assertIn(f'name="{key}"', body)

    def test_weight_variants_change_identity_but_not_cache_geometry(self):
        cases = (("qwen3.6-35b", "W8A8 MXFP8", "BF16"), ("qwen3-8b", "BF16", "FP8"))
        for model_id, original, variant in cases:
            with self.subTest(model_id=model_id):
                base = short_gqa() if model_id == "qwen3-8b" else static_fields(model_id)
                self.assertEqual(base["weight_format"], original)
                status, _, page = self.request(data=urlencode(base))
                self.assertEqual(status, 200)
                for weight in (original, variant):
                    self.assertIn(f'value="{weight}"', page)
                fields = {**base, "weight_format": variant}
                first, second = self.export_one(base), self.export_one(fields)
                self.assertEqual(second["model"]["weight_format"], variant)
                self.assertNotEqual(first["model"]["name"], second["model"]["name"])
                for key in ("deployment", "layout", "allocation", "placements"):
                    self.assertEqual(first[key], second[key])
                self.assertEqual(plan(self.export_one(fields, "/scenario.json")), second)

    def test_cache_precisions_are_independent_of_weight_format(self):
        fields = {**short_gqa(), "weight_format": "FP8"}
        for dtype, gib in (("bf16", 126), ("fp16", 126), ("fp32", 252)):
            with self.subTest(dtype=dtype):
                report = self.export_one({**fields, "kv_dtype": dtype})
                self.assertEqual(report["deployment"]["kv_dtype"], dtype)
                self.assertEqual(report["model"]["weight_format"], "FP8")
                self.assertEqual(report["allocation"]["allocated_bytes"], gib * 1024**3)

    def test_hybrid_state_precisions_change_external_allocation(self):
        baseline = self.export_one(static_fields())
        for dtype, value, key, expected in (
            ("ssm_dtype", "bf16", "recurrent_layer_bytes", 1048576),
            ("conv_dtype", "fp32", "conv_layer_bytes", 196608),
        ):
            with self.subTest(dtype=dtype):
                fields = {**static_fields(), dtype: value}
                report = self.export_one(fields)
                self.assertEqual(report["layout"][key], expected)
                self.assertEqual(report["deployment"][dtype], value)
                self.assertNotEqual(report["allocation"]["allocated_bytes"],
                                    baseline["allocation"]["allocated_bytes"])
                self.assertEqual(plan(self.export_one(fields, "/scenario.json")), report)

    def test_invalid_weight_and_cache_combinations_are_rejected(self):
        for model_id, change in (
            ("qwen3.6-35b", {"weight_format": "FP8"}),
            ("qwen3-8b", {"weight_format": "W8A8 MXFP8"}),
            ("qwen3-8b", {"ssm_dtype": "fp32"}),
            ("qwen3-8b", {"kv_dtype": "fp8"}),
            ("qwen3.6-35b", {"conv_dtype": "invalid"}),
            ("qwen3.6-35b", {"ssm_dtype": "int8"}),
        ):
            with self.subTest(model=model_id, change=change):
                form = urlencode({**static_fields(model_id), **change})
                status, headers, _ = self.request("/report.json", form)
                self.assertEqual(status, 400)
                self.assertNotIn("Content-Disposition", headers)

    def test_unknown_models_and_multiple_prefix_values_are_rejected(self):
        for change in ({"switch_to": "missing"}, {"model_id": "missing"},
                       {"prefix_num": "1,32"}, {"prefix_num": "1，32"}):
            with self.subTest(change=change):
                status, _, _ = self.request(data=urlencode({**static_fields(), **change}))
                self.assertEqual(status, 400)

    def test_json_exports_round_trip_and_portable_html(self):
        form = urlencode({**static_fields(), "prefix_num": "32", "shared_tokens": "117504"})
        exports = {}
        for path in ("/scenario.json", "/report.json", "/report.html"):
            status, headers, body = self.request(path, form)
            self.assertEqual(status, 200)
            self.assertIn("attachment", headers["Content-Disposition"])
            if path.endswith(".json"):
                self.assertEqual(headers.get_content_type(), "application/json")
                exports[path] = json.loads(body)
            else:
                self.assertEqual(headers.get_content_type(), "text/html")
                self.assertNotIn("<form", body)
                self.assertIn("4,768", body)
        reports = exports["/report.json"]
        self.assertEqual([plan(s) for s in exports["/scenario.json"]], reports)
        self.assertEqual(len(reports), 1)
        self.assertEqual(reports[0]["placements"]["selected"]["total_gib"], 163)

    def test_standalone_uses_one_provider_and_reports_only_the_pool_total(self):
        self.assertEqual(static_fields()["local_service_mode"], "standalone")
        self.assertEqual(static_fields()["services"], "")
        self.assertEqual(static_fields()["busy_pct"], "")
        for prefix, total, requests in (("1", 64, 263), ("32", 160, 61)):
            fields = {**static_fields(), "prefix_num": prefix}
            report = self.export_one(fields)
            self.assertEqual(report["reverse"]["selected"], requests)
            self.assertEqual(report["placements"]["selected"]["total_gib"], total)
            self.assertEqual(report["sensitivity"]["fixed"]["total_gib"], total)
            status, _, html = self.request("/report.html", urlencode(fields))
            self.assertEqual(status, 200)
            self.assertIn("建议外池 DRAM 总容量", html)
            self.assertIn(f'class="big">{total} <small>GiB</small>', html)
            for old in ("GiB / 端", "每端", "单端", "最忙", "全集中", "份额上限"):
                self.assertNotIn(old, html)

    def test_in_process_multi_instance_reports_pool_total_before_breakdown(self):
        fields = {**static_fields(), "local_service_mode": "in_process", "services": "2",
                  "busy_pct": "80", "prefix_num": "32", "current_total_gib": "240"}
        report = self.export_one(fields)
        self.assertEqual(report, plan(self.export_one(fields, "/scenario.json")))
        selected = report["placements"]["selected"]
        self.assertEqual((selected["total_gib"], selected["required_gib"]), (256, 128))
        self.assertEqual((selected["current_total_gib"], selected["extra_total_gib"]), (240, 16))
        self.assertEqual(report["sensitivity"]["fixed"]["total_gib"], 256)
        self.assertEqual(report["sensitivity"]["fixed"]["concentrated_total_gib"], 320)
        status, _, html = self.request(data=urlencode(fields))
        self.assertEqual(status, 200)
        self.assertIn('class="big">256 <small>GiB</small>', html)
        self.assertIn("2 个实例 × 128 GiB / 实例", html)
        self.assertIn("外池需增加 16 GiB", html)
        self.assertLess(html.index("<summary>高级配置"), html.index('name="services"'))
        self.assertLess(html.index("<summary>高级配置"), html.index('name="busy_pct"'))
        self.assertNotIn("最忙端", html)

    def test_standalone_shared_providers_and_deployment_validation(self):
        fields = {**static_fields(), "services": "2", "busy_pct": "80"}
        scenario = self.export_one(fields, "/scenario.json")
        self.assertEqual(scenario["deployment"]["local_service_mode"], "standalone")
        self.assertEqual(scenario["capacity"]["services"], 2)
        self.assertEqual(scenario["capacity"]["busy_pct"], 80)
        self.assertEqual(plan(scenario)["placements"]["selected"]["busy_pct"], 80)
        evenly = self.export_one({**static_fields(), "services": "3"}, "/scenario.json")
        self.assertEqual(evenly["capacity"]["busy_pct"], "equal")
        self.assertAlmostEqual(plan(evenly)["placements"]["selected"]["busy_pct"], 100/3)
        self.assertEqual(self.request(data=urlencode({**fields, "local_service_mode": "other"}))[0], 400)
        single = self.export_one({**static_fields(), "local_service_mode": "in_process"})
        self.assertEqual(single["placements"]["selected"]["total_gib"], 64)
        self.assertEqual(self.request(data=urlencode({**fields, "local_service_mode": "in_process",
                                                      "busy_pct": "49"}))[0], 400)

    def test_chart_traces_static_estimate_and_the_smaller_step(self):
        for groups, keys, states, total, margin, baseline, previous, gap in (
            ("1", "1,510", "257", "64", "5.23", 59, 63, "0.787"),
            ("32", "4,672", "288", "160", "13.06", 146, 159, "0.547"),
        ):
            fields = {**static_fields(), "prefix_num": groups}
            for path in ("/", "/report.html"):
                status, _, body = self.request(path, urlencode(fields))
                self.assertEqual(status, 200)
                self.assertIn("静态估算 · 未回放", body)
                self.assertIn(f"{keys} 键 × 24.75 MiB", body)
                self.assertIn(f"{states} 份 × 62.8125 MiB", body)
                self.assertIn(f"额外预留 {margin} GiB", body)
                self.assertIn(f"0% 时共需 <b>{baseline} GiB</b>", body)
                self.assertIn(f"降一档至 {previous} GiB", body)
                self.assertIn(f"水线内还差 <b>{gap} GiB</b>", body)
                self.assertIn(f"<b>{total} GiB</b>", body)
            report = self.export_one(fields)
            changed = self.export_one({**fields, "concurrency": "1"})
            self.assertEqual(report["placements"], changed["placements"])
            self.assertEqual(report["placements"]["selected"]["calculation"]["without_reserve_gib"], baseline)

    def test_chart_uses_actual_policy_values_and_handles_zero(self):
        fields = {**short_gqa(), "waterline_pct": "80", "overhead_pct": "0",
                  "occupied_gib": "1", "temporary_gib": "1", "step_gib": "4"}
        status, _, body = self.request(data=urlencode(fields))
        self.assertEqual(status, 200)
        for value in ("+ 0%", "已有与暂存", "÷ 80%", "步长 4 GiB", "<b>160 GiB</b>"):
            self.assertIn(value, body)
        self.assertNotIn("预留改为 0%", body)
        self.assertNotIn("线性注意力", body)
        status, _, body = self.request(data=urlencode({**static_fields(), "input_len": "8"}))
        self.assertEqual(status, 200)
        self.assertIn('<b>0 GiB</b>', body)
        self.assertNotIn('降一档至', body)

    def test_margin_only_warning_is_distinct_from_a_base_shortfall(self):
        fields = {**short_gqa(), "current_total_gib": "150"}
        for changed, status_text in (
            ({}, "计入预留后超线"),
            ({"overhead_pct": "0"}, "当前容量充足"),
            ({"current_total_gib": "139"}, "需要扩容"),
        ):
            status, _, body = self.request(data=urlencode({**fields, **changed}))
            self.assertEqual(status, 200)
            self.assertIn(status_text, body)

    def test_aisbench_overrides_manual_request_fields(self):
        command = ("python3 aisbench_test.py --input 131072 --output_len 1 --datat_num 128 "
                   "--concurrency 32 --request 0 -repeat_rate 0.9 --prefix_num 32")
        fields = {**static_fields(), "command": command, "input_len": "1", "shared_tokens": "0"}
        status, _, body = self.request(data=urlencode(fields))
        self.assertEqual(status, 200)
        self.assert_input_value(body, "prefix_num", 32)
        status, _, body = self.request("/report.json", urlencode(fields))
        self.assertEqual(status, 200)
        report, = json.loads(body)
        self.assertEqual(report["workload"]["prefix_num"], 32)
        self.assertEqual(report["demand"]["full_keys"], 4672)

    def test_rejected_form_is_escaped_and_not_exported(self):
        invalid = urlencode({**static_fields(), "prefix_num": '<b>invalid</b>'})
        status, headers, body = self.request("/report.html", invalid)
        self.assertEqual(status, 400)
        self.assertNotIn("Content-Disposition", headers)
        self.assertNotIn("<b>invalid</b>", body)
        self.assertIn("&lt;b&gt;invalid&lt;/b&gt;", body)
        self.assertIn('role="alert"', body)
        self.assertEqual(self.request(data=urlencode(static_fields()) + "&data_num=2")[0], 400)
        self.assertEqual(self.request(data="{}", **{"Content-Type": "application/json"})[0], 415)

    def test_loopback_host_and_origin_checks(self):
        self.assertEqual(self.request(Host="outside.invalid")[0], 403)
        self.assertEqual(self.request(data=urlencode(static_fields()), Origin="https://outside.invalid")[0], 403)
        self.assertEqual(self.request(Host=f"localhost:{self.address[1]}")[0], 200)
        self.assertEqual(self.request("/missing")[0], 404)
