"""Web deployment estimates, draft compatibility and replay cache boundaries."""
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch
from urllib.parse import urlencode

from kvpool_advisor.web import defaults, example_fields, scenario_from_form
from tests.test_replay_web import _Form, _QuietHandler


class DeploymentWebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        server = ThreadingHTTPServer(("127.0.0.1", 0), _QuietHandler)
        cls.addClassCleanup(server.server_close)
        cls.address = server.server_address
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02})
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(server.shutdown)

    def request(self, path, fields=None, expected=200, origin=None):
        client = HTTPConnection(*self.address, timeout=10)
        try:
            if fields is None:
                client.request("GET", path)
            elif isinstance(fields, bytes):
                headers = {"Content-Type": "application/octet-stream"}
                if origin:
                    headers["Origin"] = origin
                client.request("POST", path, fields, headers)
            else:
                client.request("POST", path, urlencode(fields),
                               {"Content-Type": "application/x-www-form-urlencoded"})
            response = client.getresponse()
            body = response.read().decode("utf-8")
            self.assertEqual(response.status, expected, body[-600:])
            return body
        finally:
            client.close()

    def test_fixed_workload_and_command_survive_model_and_objective_switches(self):
        command = ("--input 131072 --output_len 1 --datat_num 128 --concurrency 32 "
                   "--request 0 -repeat_rate 0.9 --prefix_num 32")
        f = _Form(self.request("/")).fields
        self.assertEqual([f[k] for k in ("input_len", "data_num", "prefix_num", "accounting")],
                         ["131072", "128", "1", "pool"])
        f.update(command=command, input_len="unknown", data_num="9", shared_tokens="101",
                 trace_source="r1_raw_32", prefix_test="true", dp="3")
        with patch("kvpool_advisor.web.plan", side_effect=AssertionError("draft ran a plan")), \
             patch("kvpool_advisor.dataset_trace.dataset_info", side_effect=AssertionError("read dataset")):
            for step in ({"switch_to": "qwen3-8b"}, {"run": "external"}, {"switch_to": "ref:deepseek-r1"},
                         {"run": "replay"}, {"run": "static"}):
                f = _Form(self.request("/", {**f, **step})).fields
                self.assertEqual(f["command"], command)
                self.assertEqual((f["trace_source"], f["prefix_test"], f["dp"]), ("r1_raw_32", "true", "3"))
                self.assertEqual(f["accounting"], "pool")
                self.assertEqual((f["data_num"], f["shared_tokens"], f["input_len"]), ("9", "101", "unknown"))
        f["trace_source"] = "synthetic"
        out = json.loads(self.request("/calculate", f))["fields"]
        self.assertEqual(out["command"], command)
        self.assertEqual((out["prefix_num"], out["input_len"], out["data_num"]), ("32", "131072", "128"))
        self.assertEqual(out["shared_tokens"], "")

    def test_r1_examples_keep_their_recorded_dataset_for_all_goals(self):
        for groups in (1, 32):
            src = f"r1_chat_{groups}"
            f = _Form(self.request(f"/replay/r1-{groups}")).fields
            self.assertEqual((f["model_id"], f["kv_dtype"]), ("ref:deepseek-r1", "fp8_int8"))
            self.assertEqual(f["current_total_gib"], defaults("ref:deepseek-r1")["current_total_gib"])
            self.assertEqual((f["external_target_pct"], f["accounting"], f["hbm_enabled"]), ("", "pool", "false"))
            self.assertEqual(f["trace_source"], src)
            for goal, hbm in (("static", "false"), ("replay", "false"), ("external", "true")):
                f.update(analysis=goal, hbm_enabled=hbm, input_len="bad", block_size="128",
                         command="ignore this draft", max_gib="2")
                item, = json.loads(self.request("/scenario.json", f))
                self.assertEqual(item["dataset_trace"], src)
                self.assertNotIn("workload", item)
                self.assertEqual(item["deployment"]["block_alignment"], 512)
                self.assertNotIn("trace_source", item.get("replay", {}))
                self.assertEqual("replay" in item, goal != "static")
                if goal != "static":
                    self.assertEqual(item["replay"]["accounting"], "pool")
                    self.assertIs(item["replay"]["hbm_enabled"], hbm == "true")
                    self.assertNotIn("warmup_pct", item["replay"])
                if goal == "static":
                    report, = json.loads(self.request("/report.json", f))
                    self.assertEqual(report["workload"]["trace_source"], src)
                    self.assertEqual(report["workload"]["data_num"], 128)

    def test_upload_uses_a_separate_explicit_body_and_selectable_dataset(self):
        with TemporaryDirectory() as folder, patch("kvpool_advisor.dataset_trace.local_base", return_value=Path(folder)):
            route = "/dataset?mode=raw&block_size=16"
            payload = b'{"hash_ids":[1,2],"input_length":32}\n{"hash_ids":[1,3],"input_length":23}\n'
            with patch("kvpool_advisor.web.plan", side_effect=AssertionError("import ran a plan")):
                self.request(route, b"", 403, origin="https://outside.invalid")
                self.assertIn("error", json.loads(self.request(route, b"not-json", 400)))
                data = json.loads(self.request(route, payload))
                self.assertEqual((data["block_size"], data["total_requests"]), (16, 2))
                self.assertTrue(data["ref"].startswith("upload_"))
                draft = self.request("/model?id=deepseek-r1")
                self.assertIn(data["ref"], draft)
                self.assertIn("不保存正文", draft)
                f = _Form(draft).fields
                self.assertEqual(set(f), set(defaults("ref:deepseek-r1")))
            f.update(analysis="static", trace_source=data["ref"], command="bad", input_len="bad", block_size="1024")
            result, = json.loads(self.request("/report.json", f))
            self.assertEqual(result["workload"]["tokens"], 55)
            self.assertEqual(result["layout"]["block_size"], 16)
            self.assertEqual(result["demand"]["full_keys"], 2)

    def test_new_example_and_switch_only_build_drafts(self):
        with patch("kvpool_advisor.web.plan", side_effect=AssertionError("draft ran a plan")):
            home = self.request("/")
            self.assertNotIn('href="/replay/mooncake-r1"', home)
            self.request("/replay/mooncake-r1", expected=404)
            self.assertIn("HBM 跨请求复用", home)
            self.assertIn("MemCache 部署估算", home)
            self.assertIn('formaction="/trace.jsonl"', home)
            self.assertEqual(_Form(home).fields, defaults())
            self.assertEqual(defaults()["hbm_enabled"], "true")
            self.assertEqual(defaults()["accounting"], "pool")
            self.assertEqual(defaults()["trace_source"], "synthetic")
            sample = self.request("/replay/r1-32")
            self.assertIn("等待计算", sample)
            fields = _Form(sample).fields
            self.assertEqual(fields, example_fields("/replay/r1-32"))
            self.assertEqual(fields["model_id"], "ref:deepseek-r1")
            self.assertEqual(fields["kv_dtype"], "fp8_int8")
            self.assertEqual(fields["block_size"], "512")
            self.assertEqual(fields["external_target_pct"], "")
            self.assertEqual(fields["accounting"], "pool")
            draft = _Form(self.request("/", {**fields, "switch_to": "qwen3-8b"})).fields
            self.assertEqual(draft["hbm_enabled"], "false")
            self.assertEqual(draft["accounting"], "pool")
            self.assertEqual(draft["trace_source"], "r1_chat_32")
            self.assertNotIn("warmup_pct", draft)
            self.assertNotIn("single_block_size", draft)
            self.assertNotIn("block_size", draft)

    def test_deployment_mode_is_fixed_on_all_web_entry_points(self):
        for path in ("/", "/model?id=deepseek-r1", "/replay/q38-1", "/replay/q38-32-warm",
                     "/replay/r1-1", "/replay/r1-32", "/replay/8b"):
            with self.subTest(path=path):
                page = self.request(path)
                self.assertIn("MemCache 部署估算", page)
                self.assertRegex(page, r'<input\b(?=[^>]*type="hidden")(?=[^>]*name="accounting")[^>]*>')
                fields = _Form(page).fields
                self.assertEqual((fields["analysis"], fields["accounting"]), ("external", "pool"))
                for retired in ("网站对照", "完整池化", "计算口径", "网站预热", "网站轨迹",
                                'name="warmup_pct"', 'name="single_block_size"', 'value="reference"'):
                    self.assertNotIn(retired, page, retired)

    def test_older_tabs_keep_hbm_and_static_mode_ignores_new_fields(self):
        for model in ("qwen3-8b", "ref:deepseek-r1"):
            fields = {**defaults(model), "analysis": "replay", "input_len": "8192", "data_num": "32"}
            old = {k: v for k, v in fields.items()
                   if k not in {"hbm_enabled", "accounting", "single_block_size", "trace_source", "warmup_pct"}}
            data, = json.loads(self.request("/scenario.json", old))
            self.assertIs(data["replay"]["hbm_enabled"], True)
            self.assertNotIn("warmup_pct", data["replay"])
            static = {**fields, "analysis": "static", "hbm_enabled": "false", "warmup_pct": "bad"}
            self.assertEqual(scenario_from_form(static), scenario_from_form({**fields, "analysis": "static"}))

    def test_stale_forms_never_infer_accounting_from_hbm(self):
        for enabled in ("false", "true"):
            draft = {**example_fields("/replay/r1-32"), "hbm_enabled": enabled,
                     "warmup_pct": "12.5", "single_block_size": "64", "command": "inactive manual command"}
            del draft["accounting"]
            changed = _Form(self.request("/", {**draft, "switch_to": "ref:qwen3.8-flash-next"})).fields
            self.assertEqual(changed["accounting"], "pool")
            self.assertNotIn("warmup_pct", changed)
            self.assertNotIn("single_block_size", changed)
            for name in ("trace_source", "command", "hbm_enabled", "analysis", "prefix_num"):
                self.assertEqual(changed[name], draft[name])
            item, = json.loads(self.request("/scenario.json", draft))
            self.assertEqual(item["replay"]["accounting"], "pool")
            self.assertIs(item["replay"]["hbm_enabled"], enabled == "true")
            self.assertNotIn("warmup_pct", item["replay"])
            self.assertNotIn("single_block_size", item["replay"])
            self.assertEqual(item["dataset_trace"], "r1_chat_32")
            self.assertNotIn("workload", item)

    def test_hbm_and_scheduler_are_independent_of_deployment_accounting(self):
        for scheduler in ("serial", "concurrent"):
            for hbm in ("true", "false"):
                with self.subTest(scheduler=scheduler, hbm=hbm):
                    f = {**example_fields("/replay/q38-1"), "scheduler": scheduler,
                         "hbm_enabled": hbm, "input_len": "8192", "data_num": "8",
                         "hbm_source": "blocks", "hbm_blocks": "1024", "max_gib": "4",
                         "high_pct": "91", "low_pct": "78", "local_states": "all",
                         "recurrent": "bf16_fp16", "chunk_budget": "2048"}
                    needs_slots = hbm == "true" or scheduler == "concurrent"
                    hidden = {"hbm_gib"}
                    if not needs_slots:
                        hidden.update(("hbm_source", "hbm_blocks"))
                    if hbm == "false":
                        hidden.add("local_states")
                    dirty = {**f, **{name: "ignored" for name in hidden}}
                    item, = json.loads(self.request("/scenario.json", dirty))
                    self.assertEqual(item, scenario_from_form(f))
                    opts = item["replay"]
                    self.assertEqual(opts["accounting"], "pool")
                    self.assertEqual(opts["scheduler"], scheduler)
                    self.assertIs(opts["hbm_enabled"], hbm == "true")
                    self.assertEqual("hbm_blocks" in opts, needs_slots)
                    self.assertEqual("local_states" in opts, hbm == "true")
                    self.assertNotIn("warmup_pct", opts)
                    self.assertIn("policy", item)
                    self.assertEqual(item["catalog"]["recurrent"], "bf16_fp16")
                    self.assertEqual(item["deployment"]["max_batched_tokens"], 2048)
                    self.assertEqual((opts["high_pct"], opts["low_pct"]), (91, 78))
                    self.assertTrue(json.loads(self.request("/calculate", f))["replay"])
                    same = {**f, "external_target_pct": "40"}
                    self.request("/retarget", same)
                    report, = json.loads(self.request("/report.json", same))
                    self.assertNotIn("single", report["replay"])
                    self.assertEqual("schedule" in report["replay"], scheduler == "concurrent")
                    self.assertEqual(report["replay"]["settings"]["accounting"], "pool")
                    self.assertIs(report["replay"]["settings"]["hbm_enabled"], hbm == "true")
                    self.assertEqual(report["replay"]["settings"]["external_target_pct"], 40)

    def test_q38_presets_are_drafts_with_explicit_state_assumptions(self):
        with patch("kvpool_advisor.web.plan", side_effect=AssertionError("draft ran a plan")):
            for group in ("1", "32"):
                page = self.request("/replay/q38-" + group)
                self.assertIn("建模假设", page)
                self.assertIn("官方提供 MemCache 部署示例", page)
                self.assertIn("等待计算", page)
                draft = _Form(page).fields
                self.assertEqual(draft["prefix_num"], group)
                self.assertEqual((draft["accounting"], draft["hbm_enabled"]), ("pool", "false"))
                item = scenario_from_form(draft)
                self.assertEqual(item["catalog"]["id"], "qwen3.8-flash-next")
                self.assertEqual(item["catalog"]["kv"], "bf16_fp16")
                self.assertEqual(item["catalog"]["index"], "bf16_fp16")
                self.assertEqual(item["catalog"]["recurrent"], "fp32")
                self.assertEqual(item["deployment"]["block_alignment"], 1792)
                self.assertEqual(item["deployment"]["max_batched_tokens"], 8192)
                self.assertEqual(item["policy"]["mode"], "fixed")
                self.assertIs(item["workload"]["prefix_test"], False)
                self.assertIsNone(item["replay"]["external_target_pct"])
                self.assertNotIn("target_pct", item["replay"])
                self.assertEqual(item["replay"]["grid_mode"], "auto")
                self.assertNotIn("min_gib", item["replay"])
                self.assertIsNone(item["replay"]["max_gib"])
                self.assertEqual(item["replay"]["scheduler"], "concurrent")
                self.assertEqual(item["replay"]["hbm_gib"], 44)

    def test_warmup_draft_survives_switches_but_does_not_modify_dataset(self):
        page = self.request("/replay/q38-32")
        self.assertIn("--prefix_test", page)
        form = _Form(page)
        self.assertEqual(form.shortcuts, {"1": True, "32": True})
        self.assertEqual(form.pc90["input_len"], 131072)
        self.assertTrue(form.pc90.keys().isdisjoint({"prefix_test", "dp", "command"}))
        fields = form.fields
        self.assertEqual((fields["prefix_test"], fields["dp"]), ("false", "1"))
        fields.update(prefix_test="true", dp="2")
        for switch in ({"switch_to": "ref:deepseek-r1"}, {"run": "static"}, {"run": "external"}):
            fields = _Form(self.request("/", {**fields, **switch})).fields
            self.assertEqual((fields["prefix_test"], fields["dp"]), ("true", "2"))
            item, = json.loads(self.request("/scenario.json", fields))
            self.assertIs(item["workload"]["prefix_test"], True)
            self.assertEqual((item["workload"]["dp"], item["workload"]["data_num"]), (2, 128))
        fields.update(trace_source="r1_chat_32", warmup_pct="25")
        item, = json.loads(self.request("/scenario.json", fields))
        self.assertNotIn("workload", item)
        self.assertNotIn("warmup_pct", item["replay"])
        self.assertEqual(item["dataset_trace"], "r1_chat_32")

    def test_command_overrides_manual_warmup_and_never_double_warms(self):
        command = ("--input 131072 --output_len 1 --datat_num 128 --concurrency 32 "
                   "--request 0 -repeat_rate 0.9 --prefix_num 32")
        f = {**example_fields("/replay/q38-32"), "prefix_test": "true", "dp": "2",
             "min_gib": "205", "max_gib": "205", "warmup_pct": "unused"}
        self.assertNotIn("warmup_pct", scenario_from_form(f)["replay"])
        for bad in ({"prefix_test": "maybe"}, {"dp": "0"}, {"dp": "1.5"}):
            self.request("/scenario.json", {**f, **bad}, 400)
        cold = {**f, "command": command, "warmup_pct": "25"}
        one, = json.loads(self.request("/scenario.json", cold))
        self.assertIs(one["workload"]["prefix_test"], False)
        self.assertNotIn("warmup_pct", one["replay"])
        warm = {**f, "prefix_test": "false", "command": command + " --prefix_test --dp 3"}
        switched = _Form(self.request("/", {**warm, "switch_to": "ref:deepseek-r1"}))
        self.assertEqual(switched.shortcuts, {"1": False, "32": False})
        self.assertEqual(switched.fields["command"], warm["command"])
        self.assertIs(scenario_from_form(switched.fields)["workload"]["prefix_test"], True)
        two, = json.loads(self.request("/scenario.json", warm))
        self.assertIs(two["workload"]["prefix_test"], True)
        self.assertEqual(two["workload"]["dp"], 3)
        self.assertNotIn("warmup_pct", two["replay"])
        out = json.loads(self.request("/calculate", warm))["fields"]
        self.assertEqual((out["prefix_test"], out["dp"]), ("true", "3"))
        self.assertEqual(scenario_from_form(out), two)

    def test_q38_ceilings_and_cached_window_are_based_on_formal_tokens(self):
        for groups, cold, cold_blocks in ((1, "88.14%", 124 * 65 + 3 * 64), (32, "65.64%", 6145)):
            fields = {**example_fields(f"/replay/q38-{groups}"), "current_total_gib": "300",
                      "min_gib": "300", "max_gib": "300"}
            for warm in (False, True):
                with self.subTest(groups=groups, warm=warm):
                    fields["prefix_test"] = str(warm).lower()
                    if warm:
                        self.request("/retarget", fields, 409)
                    data = json.loads(self.request("/calculate", fields))
                    html = data["html"]
                    self.assertIn("理论最高命中率" if warm else "无限容量命中率", html)
                    self.assertIn("88.87%" if warm else cold, html)
                    self.assertIn(f"额外预热 {groups} 条，128 条正式请求全部计分" if warm else "不预热，全部计分", html)
                    self.assertNotIn("收益保留率", html)
                    report, = json.loads(self.request("/report.json", fields))
                    result = report["replay"]
                    self.assertEqual(result["ceiling"]["query_tokens"], 128 * 131072)
                    self.assertEqual(result["ceiling"]["measured_requests"], 128)
                    self.assertEqual(result["schedule"]["concurrency"], 32)
                    hits = (128 * 65 if warm else cold_blocks) * 1792
                    self.assertEqual(result["ceiling"]["hit_tokens"], hits)
                    self.assertEqual(result["current"]["external_tokens"], hits)
                    self.assertNotIn("retention", result["current"])
                    self.assertIsNone(result["selected_gib"])

    def test_trace_export_is_explicit_and_never_runs_planner(self):
        f = example_fields("/replay/q38-32")
        with patch("kvpool_advisor.web.plan", side_effect=AssertionError("export ran a plan")):
            client = HTTPConnection(*self.address, timeout=10)
            try:
                client.request("POST", "/trace.jsonl", urlencode(f),
                               {"Content-Type": "application/x-www-form-urlencoded"})
                response = client.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.headers.get_content_type(), "application/x-ndjson")
                self.assertIn("pc90-trace.jsonl", response.getheader("Content-Disposition"))
                data = response.read().decode("utf-8")
            finally:
                client.close()
            rows = [json.loads(line) for line in data.splitlines()]
            self.assertEqual(len(rows), 128)
            self.assertEqual(set(rows[0]), {"input_length", "block_size", "hash_ids"})
            self.assertEqual((rows[0]["input_length"], rows[0]["block_size"]), (131072, 1792))
            self.assertEqual(rows[0]["hash_ids"][:65], rows[32]["hash_ids"][:65])
            self.assertNotEqual(rows[0]["hash_ids"][65], rows[32]["hash_ids"][65])
            warm = self.request("/trace.jsonl", {**f, "prefix_test": "true"})
            prefix_rows = [json.loads(line) for line in warm.splitlines()]
            self.assertEqual(len(prefix_rows), 160)
            self.assertEqual(prefix_rows[0]["input_length"], 117964)
            self.assertEqual(prefix_rows[0]["hash_ids"][:65], prefix_rows[32]["hash_ids"][:65])
            self.assertNotEqual(rows[0]["hash_ids"][0], rows[1]["hash_ids"][0])
            self.assertEqual(self.request("/trace.jsonl", {**f, "analysis": "static"}), data)
            real = example_fields("/replay/r1-1")
            before = self.request("/trace.jsonl", real)
            after = self.request("/trace.jsonl", {**real, "analysis": "static", "input_len": "bad",
                                                   "command": "unused", "block_size": "16"})
            self.assertEqual(before, after)
            self.assertEqual(json.loads(before.splitlines()[0])["block_size"], 512)

    @patch("kvpool_advisor.dataset_trace.dataset_info", return_value={"block_size": 512})
    def test_recorded_trace_owns_input_lengths_and_block_size(self, _info):
        for model in ("ref:deepseek-r1", "qwen3-8b"):
            fields = {**defaults(model), "analysis": "replay", "hbm_enabled": "false",
                      "trace_source": "mooncake_fast25"}
            clean = scenario_from_form(fields)
            dirty = scenario_from_form({**fields, "block_size": "bad", "input_len": "bad", "prefix_num": "bad",
                                        "command": "invalid command", "repeat_rate": "bad"})
            self.assertEqual(clean, dirty)
            self.assertNotIn("workload", clean)
            self.assertEqual(clean["replay"]["accounting"], "pool")
            self.assertEqual(clean["dataset_trace"], "mooncake_fast25")
            self.assertNotIn("trace_source", clean["replay"])
            self.assertEqual(clean["deployment"]["block_alignment"], 512)

    def test_retired_accounting_cannot_be_run_or_exported_by_an_old_tab(self):
        for model in ("qwen3.6-35b", "ref:deepseek-r1"):
            for enabled in ("true", "false"):
                fields = {**defaults(model), "analysis": "external", "accounting": "reference",
                          "hbm_enabled": enabled, "warmup_pct": "50"}
                if not model.startswith("ref:"):
                    fields["single_block_size"] = "512"
                with patch("kvpool_advisor.web.plan", side_effect=AssertionError("retired replay was run")):
                    for route in ("/calculate", "/retarget", "/scenario.json", "/report.json", "/report.html"):
                        with self.subTest(model=model, hbm=enabled, route=route):
                            self.request(route, fields, 400)

    def test_reject_invalid_active_values_only(self):
        fields = {**defaults(), "analysis": "replay", "hbm_enabled": "false"}
        for bad in ({"high_pct": "101"}, {"low_pct": "91"}, {"high_pct": "NaN"},
                    {"trace_source": "arbitrary-file"}, {"hbm_enabled": "yes"},
                    {"scheduler": "invalid"}, {"accounting": "invalid"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                scenario_from_form({**fields, **bad})
        dirty = {**fields, "warmup_pct": "bad", "single_block_size": "bad"}
        item, = json.loads(self.request("/scenario.json", dirty))
        self.assertEqual(item, scenario_from_form(fields))

    def test_synthetic_block_size_is_owned_by_deployment(self):
        for model in ("qwen3-8b", "qwen3.6-35b", "ref:deepseek-r1"):
            fields = {**defaults(model), "analysis": "replay", "single_block_size": "512",
                      "hbm_enabled": "false", "input_len": "8192"}
            if model.startswith("ref:"):
                fields["block_size"] = "256"
            expected = scenario_from_form(fields)["deployment"]["block_alignment"]
            item, = json.loads(self.request("/scenario.json", fields))
            self.assertEqual(item["deployment"]["block_alignment"], expected)
            self.assertNotIn("single_block_size", item["replay"])
            self.assertEqual(item["replay"]["accounting"], "pool")

    def test_only_calculate_warms_cache_and_target_reuses_it(self):
        fields = {**defaults("ref:deepseek-r1"), "analysis": "external", "hbm_enabled": "false",
                  "external_target_pct": "50", "block_size": "512", "data_num": "8", "prefix_num": "2",
                  "max_gib": "4", "current_total_gib": "2", "input_len": "8192"}
        self.request("/retarget", fields, 409)
        scenario, = json.loads(self.request("/scenario.json", fields))
        self.assertEqual(scenario["deployment"]["block_alignment"], 512)
        self.request("/retarget", fields, 409)
        output = json.loads(self.request("/calculate", fields))
        self.assertTrue(output["replay"])
        changed = {**fields, "external_target_pct": "55"}
        with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError("rebuilt curve")):
            result = json.loads(self.request("/retarget", changed))
            stale = json.loads(self.request("/retarget", {**changed, "warmup_pct": "50"}))
            self.assertEqual(result, stale)
        self.assertEqual(result["fields"]["external_target_pct"], "55")
        self.assertIn("外池", result["html"])
        self.request("/report.json", changed)
        self.request("/report.html", changed)
        self.request("/retarget", {**changed, "high_pct": "92"}, 409)
        self.request("/retarget", {**changed, "hbm_enabled": "true"}, 409)
