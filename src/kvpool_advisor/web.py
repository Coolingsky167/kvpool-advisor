"""Local-only web adapter. Scenario forms and explicit JSONL imports are separate."""

from __future__ import annotations

import json
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

from .advisor import DEFAULT_CAPACITY
from . import topology_report
from .backends import DEFAULT_BACKEND, MOONCAKE_EVICTION_PCT
from .catalog import CatalogProfile, PREFIX
from .catalog_layout import infer_qsa_block
from .catalog_view import block_options
from .planner import plan
from .presets import DEFAULT_MODEL, Q38_BLOCK, REPLAY_EXAMPLES, new_catalog_scenario, preset
from .replay_advisor import DEFAULT_REPLAY, NEW_RUN_SCHEDULER, settings
from .replay_cache import ReplayCache, CacheMiss
from .view import page, results_html
from .workload import PC90_WORKLOAD, parse_aisbench

_MAX_BODY = 32 * 1024
_SCRIPT = "\n;\n".join(Path(__file__).with_name(name).read_text(encoding="utf-8")
                         for name in ("planner.js", "schedule.js"))
_ASYNC = {"/calculate", "/retarget"}


_LOAD_FIELDS = ("input_len", "output_len", "data_num", "concurrency",
                "repeat_rate", "prefix_num", "request_rate")
_REPLAY_FIELDS = {"analysis", "hbm_source", *DEFAULT_REPLAY} - {"target_pct"}
_FORM_DEFAULTS = {"accounting": "pool", "backend": DEFAULT_BACKEND, "mooncake_eviction_pct": str(MOONCAKE_EVICTION_PCT),
                  "scheduler": NEW_RUN_SCHEDULER, "hbm_enabled": "true", "trace_source": "synthetic",
                  "prefix_test": "false", "dp": "1", "tp": "1", "pp": "1"}
_RETIRED_MODE = "此回放模式已停用。请刷新页面，确认 MemCache 部署参数后重新计算。"
_R1_EXAMPLES = {"/replay/r1-1": "r1_chat_1", "/replay/r1-32": "r1_chat_32"}
_Q38_MODEL = PREFIX + "qwen3.8-flash-next"
_Q38_EXAMPLES = {f"/replay/q38-{group}{suffix}": group
                 for group in ("1", "32") for suffix in ("", "-warm", "-bf16")}
_EXAMPLE_PATHS = {*REPLAY_EXAMPLES, *_R1_EXAMPLES, *_Q38_EXAMPLES, *topology_report.SCENARIOS}


def defaults(model_id=DEFAULT_MODEL):
    profile = preset(model_id)
    library = isinstance(profile, CatalogProfile)
    scenario = new_catalog_scenario(profile) if library else profile.scenario(profile.model["weight_format"])
    model = scenario["catalog" if library else "model"]
    dep = scenario["deployment"]
    cap = scenario["capacity"]
    fields = {
        "model_id": model_id, "weight_format": model["weight_format"],
        "kv_dtype": model["kv"] if library else dep["kv_dtype"], "local_service_mode": "standalone",
        **{k: str(PC90_WORKLOAD[k]) for k in _LOAD_FIELDS},
        **{k: "" if v is None else str(v) for k, v in cap.items() if k != "current_gib"},
        "nodes": "1", "services": "", "current_total_gib": str(cap["current_gib"] * cap["services"]),
        "busy_pct": "", "shared_tokens": "", "command": "", "analysis": "external", "hbm_source": "budget",
        **_FORM_DEFAULTS, "grid_mode": "auto", "min_gib": "",
        **{k: "" if v is None else str(v) for k, v in DEFAULT_REPLAY.items() if k in _REPLAY_FIELDS},
    }
    if library:
        fields.update(block_size=str(dep["block_alignment"]))
        for key in ("index", "recurrent", "window_policy"):
            if key in model:
                fields[key] = model[key]
    if profile.hybrid:
        fields.update(mode="fixed", max_states="3", chunk_budget=str(dep["max_batched_tokens"]))
        if not library:
            fields.update(ssm_dtype=dep["ssm_dtype"], conv_dtype=dep["conv_dtype"])
    else:
        fields.pop("local_states")
        fields["step_budget"] = str(dep["max_batched_tokens"])
    return fields


def example_fields(path):
    if path in topology_report.SCENARIOS:
        base, overrides = topology_report.SCENARIOS[path]
        return {**example_fields(base), **overrides}
    if path in _Q38_EXAMPLES:
        if path.endswith("-bf16"):
            return {**defaults(_Q38_MODEL), "hbm_enabled": "false", "prefix_num": _Q38_EXAMPLES[path],
                    "prefix_test": "true", "tp": "4", "pp": "1", "current_total_gib": "200",
                    "kv_dtype": "bf16_fp16", "index": "bf16_fp16", "recurrent": "bf16_fp16",
                    "block_size": "auto", "mode": "fixed", "external_target_pct": "88"}
        warm = path.endswith("-warm")
        return {**defaults(_Q38_MODEL), "hbm_enabled": "false", "prefix_num": _Q38_EXAMPLES[path],
                "prefix_test": "true" if warm else "false",
                "kv_dtype": "bf16_fp16", "index": "bf16_fp16", "recurrent": "fp32", "mode": "fixed"}
    if path in _R1_EXAMPLES:
        return {**defaults(PREFIX + "deepseek-r1"),
                "hbm_enabled": "false", "trace_source": _R1_EXAMPLES[path],
                "kv_dtype": "fp8_int8", "block_size": "512",
                "prefix_num": path.rsplit("-", 1)[-1]}
    _, model_id, changes = REPLAY_EXAMPLES[path]
    fields = {**defaults(model_id), **changes}
    if path == "/replay/8b":
        fields.update(input_len="28672", data_num="32")
    return fields


def scenario_from_form(fields):
    """Resolve a single workload using the same scenario contract as the CLI."""
    def numeric(key, integer=False):
        value = fields[key].strip()
        if len(value) > 32:
            raise ValueError(f"{key} 数值过长")
        try:
            number = int(value) if integer else float(value)
        except ValueError:
            raise ValueError(f"{key} 需要填写" + ("整数" if integer else "数值")) from None
        if not math.isfinite(number):
            raise ValueError(f"{key} 必须是有限数值")
        if not integer:
            try:
                if Decimal(value) != Decimal(str(number)):
                    raise ValueError(f"{key} 精度过高，请缩短数值以避免跨越计算边界")
            except InvalidOperation:
                raise ValueError(f"{key} 数值格式或范围无效") from None
        return number

    profile = preset(fields["model_id"])
    base = profile.scenario(fields["weight_format"])
    source = fields.get("trace_source", "synthetic")
    trace_block = None
    if source != "synthetic":
        from .dataset_trace import dataset_info
        trace_block = dataset_info(source)["block_size"]
        base["dataset_trace"] = source
        del base["workload"]
    elif fields["command"].strip():
        base["workload"] = parse_aisbench(fields["command"])
    else:
        value = fields["prefix_num"].strip()
        if not value.isascii() or not value.isdigit() or not 0 < numeric("prefix_num", True):
            raise ValueError("前缀组数只接受一个正整数，例如 1 或 32")
        prefix_test = fields.get("prefix_test", "false")
        if prefix_test not in ("true", "false"):
            raise ValueError("请选择是否启用 AISBench 前缀预热")
        load = {**PC90_WORKLOAD, "prefix_test": prefix_test == "true"}
        if load["prefix_test"]:
            load["dp"] = numeric("dp", True) if "dp" in fields else 1
        for key in _LOAD_FIELDS:
            load[key] = numeric(key, key not in ("repeat_rate", "request_rate"))
        if fields["shared_tokens"].strip():
            load["shared_tokens"] = numeric("shared_tokens", True)
        base["workload"] = load
    if fields["analysis"] in ("replay", "external"):
        if fields.get("accounting", "pool") != "pool":
            raise ValueError(_RETIRED_MODE)
        enabled = fields.get("hbm_enabled", "true")
        if enabled not in ("true", "false"):
            raise ValueError("请选择是否启用 HBM 回放")
        hbm = enabled == "true"
        opts = {
            "accounting": "pool", "backend": fields.get("backend", DEFAULT_BACKEND), "hbm_enabled": hbm,
            "high_pct": numeric("high_pct"),
            "scheduler": fields.get("scheduler", NEW_RUN_SCHEDULER),
            "max_gib": numeric("max_gib") if fields["max_gib"].strip() else None,
            "external_target_pct": numeric("external_target_pct") if fields.get("external_target_pct", "").strip() else None,
        }
        if opts["backend"] == DEFAULT_BACKEND:
            opts["low_pct"] = numeric("low_pct")
        elif opts["backend"] == "mooncake":
            opts["mooncake_eviction_pct"] = numeric("mooncake_eviction_pct")
        if hbm or opts["scheduler"] == "concurrent":
            if fields["hbm_source"] not in ("budget", "blocks"):
                raise ValueError("请选择按单卡预算或实际物理块数计算 HBM")
            budget = fields["hbm_source"] == "budget"
            opts.update(hbm_gib=numeric("hbm_gib") if budget else None,
                        hbm_blocks=None if budget else numeric("hbm_blocks", integer=True))
            if hbm and profile.hybrid:
                opts["local_states"] = fields["local_states"]
        opts["grid_mode"] = fields["grid_mode"]
        if fields["min_gib"].strip():
            opts["min_gib"] = numeric("min_gib")
        settings(opts)
        base["replay"] = opts
    elif fields["analysis"] != "static":
        raise ValueError("请选择容量规划目标")
    cap = base["capacity"]
    base["deployment"].update(local_service_mode=fields["local_service_mode"],
                              tp=numeric("tp", True), pp=numeric("pp", True), nodes=numeric("nodes", True))
    cap.pop("current_gib")
    cap.pop("services")
    for key in list(cap):
        if key == "busy_pct":
            if fields["analysis"] == "static" and fields[key].strip():
                cap[key] = numeric(key)
            else:
                cap[key] = "equal"
        elif key in ("host_gib", "limit_gib") and not fields[key].strip():
            cap[key] = None
        else:
            cap[key] = numeric(key)
    cap["current_total_gib"] = numeric("current_total_gib")
    if fields["services"].strip():
        cap["services"] = numeric("services", True)
    if isinstance(profile, CatalogProfile):
        base["catalog"]["kv"] = fields["kv_dtype"]
        for key in ("index", "recurrent", "window_policy"):
            if key in base["catalog"]:
                base["catalog"][key] = fields[key]
        if trace_block is not None:
            block = trace_block
        elif fields["block_size"] == "auto":
            block = infer_qsa_block(profile, base["catalog"], base["deployment"]["tp"])
        else:
            block = numeric("block_size", True)
        base["deployment"]["block_alignment"] = block
        if not profile.hybrid:
            base["deployment"]["max_batched_tokens"] = max(4096, base["deployment"]["block_alignment"])
    else:
        base["deployment"]["kv_dtype"] = fields["kv_dtype"]
        if trace_block is not None:
            base["deployment"]["block_alignment"] = trace_block
        if profile.hybrid:
            base["deployment"].update(ssm_dtype=fields["ssm_dtype"], conv_dtype=fields["conv_dtype"])
    if profile.hybrid:
        base["deployment"]["max_batched_tokens"] = numeric("chunk_budget", True)
        base["policy"] = {"mode": fields["mode"], "max_states": numeric("max_states", True) if fields["mode"] == "bounded" else 3}
    if not profile.hybrid and base.get("replay", {}).get("scheduler") == "concurrent":
        base["deployment"]["max_batched_tokens"] = numeric("step_budget", True)
    return base


def _switch_model(fields, model_id):
    """Keep the entire workload draft, including inputs hidden by another source."""
    if fields["model_id"] == model_id:
        return fields.copy()
    new = defaults(model_id)
    for key in (*(DEFAULT_CAPACITY.keys() - {"current_gib"}), "nodes", "current_total_gib",
                *_LOAD_FIELDS, "command", "shared_tokens", "local_service_mode",
                *(_REPLAY_FIELDS - {"hbm_blocks", "hbm_source", "local_states"}), *_FORM_DEFAULTS):
        new[key] = fields[key]
    if not new["hbm_gib"].strip():
        new["hbm_gib"] = str(DEFAULT_REPLAY["hbm_gib"])
    for key in ("grid_mode", "min_gib", "block_size"):
        if key in fields and key in new:
            if key == "block_size":
                # Flash-Next's page geometry belongs to this deployment. A
                # recorded trace always supplies its own block size on submit.
                if model_id == _Q38_MODEL or (fields["model_id"] == _Q38_MODEL
                                              and fields[key] == str(Q38_BLOCK)):
                    continue
                if fields[key] not in block_options(preset(model_id)):
                    continue
            new[key] = fields[key]
    return new


class LocalHandler(BaseHTTPRequestHandler):
    def _json(self, value, status=200, download=None):
        return self._reply(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                      indent=2 if download else None), status, "application/json", download)

    def _error(self, fields, message, status=400):
        if self.path in _ASYNC:
            return self._json({"error": message}, status)
        return self._reply(page([], fields, message), status)

    def _reply(self, payload, status=200, mime="text/html", download=None):
        data = payload.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; style-src 'unsafe-inline'; script-src 'self'; "
                         "connect-src 'self'; form-action 'self'; frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        if download:
            self.send_header("Content-Disposition", f'attachment; filename="{download}"')
        try:
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # A config edit can discard an in-flight result in the browser.
            self.close_connection = True

    def _allowed(self):
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        port = self.server.server_port
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and origin in (None, f"http://{host}")

    def do_GET(self):
        if not self._allowed():
            return self.send_error(403)
        if self.path == "/favicon.ico":
            return self._reply("", 204)
        if self.path == "/planner.js":
            return self._reply(_SCRIPT, mime="text/javascript")
        # Fixed, read-only regression artifacts from the source checkout.
        # Never interpolate a request path into a filesystem path.
        if self.path in topology_report.PAGES:
            if not topology_report.DATA.is_file():
                return self.send_error(404)
            return self._reply(topology_report.comparison_page(topology_report.PAGES[self.path]))
        report = {"/reports/pc90-pp/": "compare.html",
                  "/reports/pc90-pp/compare.js": "compare.js",
                  "/reports/pc90-pp/bf16.js": "bf16.js",
                  "/reports/pc90-pp/measurements.js": "measurements.js"}.get(self.path)
        if report:
            artifact = Path(__file__).resolve().parents[2] / "examples/qwen38-pc90/v1.6.2" / report
            if not artifact.is_file():
                return self.send_error(404)
            mime = "text/javascript" if report.endswith(".js") else "text/html"
            return self._reply(artifact.read_text(encoding="utf-8"), mime=mime)
        if self.path.startswith("/model?"):
            values = parse_qs(self.path.partition("?")[2]).get("id", [])
            try:
                if len(values) != 1:
                    raise ValueError()
                fields = defaults(PREFIX + values[0])
            except ValueError:
                return self.send_error(404)
        elif self.path in _EXAMPLE_PATHS:
            fields = example_fields(self.path)
        elif self.path == "/":
            fields = defaults()
        else:
            return self.send_error(404)
        self._reply(page([], fields))

    def do_POST(self):
        if not self._allowed():
            return self.send_error(403)
        if self.path.partition("?")[0] == "/dataset":
            from .dataset_http import import_dataset
            return import_dataset(self)
        if self.path not in {"/", "/report.json", "/report.html", "/scenario.json", "/trace.jsonl", *_ASYNC}:
            return self.send_error(404)
        if self.headers.get_content_type() != "application/x-www-form-urlencoded":
            return self.send_error(415)
        fields = defaults()
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= _MAX_BODY:
                # Windows may reset a connection closed with unread form
                # bytes, hiding the 413 response even for a slight overrun.
                if length > 0:
                    self.rfile.read(min(length, 1 << 20))
                return self._error(fields, "表单为空或超过 32 KiB，请缩短 AISBench 命令。", 413)
            form = parse_qs(self.rfile.read(length).decode("utf-8"), keep_blank_values=True,
                            max_num_fields=64, errors="strict")
            if any(len(values) != 1 for values in form.values()):
                raise ValueError("表单包含重复参数，请重置后再试")
            fields = defaults(form.get("model_id", [""])[0])
            switch = form.pop("switch_to", None)
            keep_load = form.pop("keep_load", None)  # Older tabs offered opt-in retention.
            if keep_load and (not switch or keep_load != ["yes"]):
                raise ValueError("仅切换模型时可选择沿用请求负载")
            run = form.pop("run", None)
            # For tabs left open across upgrades, keep the previous settings.
            # A retired relative target cannot stand in for an absolute hit rate.
            form.pop("target_pct", None)
            if "step_budget" in fields:
                form.setdefault("step_budget", [fields["step_budget"]])
            if "block_size" not in fields:
                form.setdefault("grid_mode", [fields["grid_mode"]])
                form.setdefault("min_gib", [""])
            if "backend" not in form and form.get("local_service_mode") == ["standalone"]:
                # Pre-1.5 standalone tabs never exposed the count.
                form.update(services=["1"], busy_pct=[""])
            if "current_gib" in form and "current_total_gib" not in form and "nodes" not in form:
                # 旧页面的数值为每进程容量。先换算成总量，切换模型和导出时也不重复相乘。
                per = form.pop("current_gib")[0]
                count = form.get("services", [""])[0]
                if not count.isascii() or not count.isdigit() or len(count) > 16 or int(count) <= 0:
                    raise ValueError("贡献进程数必须为正整数")
                try:
                    value = Decimal(per)
                    if len(per) > 32 or not value.is_finite() or abs(value.adjusted()) > 308:
                        raise ValueError("每进程容量数值超出范围")
                    form["current_total_gib"] = [str(value * int(count))]
                except InvalidOperation:
                    raise ValueError("请检查旧页面的每进程容量") from None
                form["nodes"] = ["1"]
            for key in ("prefix_test", "dp", "scheduler", "backend", "mooncake_eviction_pct", "tp", "pp"):
                form.setdefault(key, [fields[key]])
            if form.get("analysis") == ["replay"]:
                form["analysis"] = ["external"]
                form.setdefault("external_target_pct", [""])
            # Old tabs included inactive fields even for normal deployment runs.
            # Don't silently reinterpret a comparison as a deployment estimate.
            form.pop("single_block_size", None)
            form.pop("warmup_pct", None)
            if form.setdefault("accounting", ["pool"]) != ["pool"]:
                if form.get("analysis") != ["static"]:
                    raise ValueError(_RETIRED_MODE)
                form["accounting"] = ["pool"]
            if "trace_source" not in form and "hbm_enabled" not in form:
                for key in ("trace_source", "hbm_enabled"):
                    form[key] = [fields[key]]
            if form.keys() == fields.keys() - {"hbm_source"}:
                source = "blocks" if form["hbm_blocks"][0].strip() else "budget"
                form["hbm_source"] = [source]
            if form.keys() not in (fields.keys(), fields.keys() - _REPLAY_FIELDS):
                raise ValueError("表单字段不完整或重复，请重置后再试")
            if "analysis" not in form:
                fields["analysis"] = "static"  # Pre-replay forms always requested batch retention.
            fields.update((name, values[0]) for name, values in form.items())
            if switch or run:
                if (switch and run) or self.path != "/":
                    raise ValueError("请先切换配置再操作")
                if switch:
                    fields = _switch_model(fields, switch[0])
                elif run[0] in ("static", "replay", "external"):
                    fields["analysis"] = "external" if run[0] == "replay" else run[0]
                else:
                    raise ValueError("请选择容量规划目标")
                return self._reply(page([], fields))

            item = scenario_from_form(fields)
            if self.path == "/trace.jsonl":
                from .site_trace import export_jsonl
                return self._reply(export_jsonl(item), mime="application/x-ndjson", download="pc90-trace.jsonl")
            if self.path == "/scenario.json":
                # Run exactly the same input checks as a calculation, stopping
                # at the simulation boundary. No cache and no cold sweep.
                try:
                    plan(item, cache_only=True)
                except CacheMiss:
                    pass
                return self._json([item], download="kvpool-scenario.json")
            if self.path == "/retarget" and "replay" not in item:
                raise ValueError("复用已有曲线需要选择回放目标")
            # Only explicit calculate actions may launch a cold sweep.
            if not hasattr(self.server, "_replay_cache"):
                self.server.__dict__.setdefault("_replay_cache", ReplayCache())
            cache = self.server._replay_cache
            readonly = self.path not in {"/", "/calculate"}
            # Keep one exact report for export even when the whole sweep
            # was too large for the cache. Never use it to score a new goal.
            previous = getattr(self.server, "_last_report", None)
            if self.path in ("/report.json", "/report.html") and previous and previous[0] == item:
                result = previous[1]
            else:
                result = plan(item, replay_cache=cache, cache_only=readonly)
                if not readonly or self.path == "/retarget":
                    self.server._last_report = (item, result)
            if fields["command"].strip() and "dataset_trace" not in item:
                fields.update((key, str(item["workload"][key])) for key in _LOAD_FIELDS)
                fields["prefix_test"] = str(item["workload"]["prefix_test"]).lower()
                fields["dp"] = str(item["workload"].get("dp", 1))
                fields["shared_tokens"] = ""
            if self.path in _ASYNC:
                return self._json({"html": results_html([result]), "fields": fields,
                                   "replay": "replay" in result})
            if self.path == "/report.json":
                return self._json([result], download="kvpool-report.json")
            if self.path == "/report.html":
                return self._reply(page([result]), download="kvpool-report.html")
            self._reply(page([result], fields))
        except CacheMiss as exc:
            self._error(fields, str(exc), 409)
        except (ValueError, OverflowError) as exc:
            self._error(fields, str(exc))


def serve(port=0, open_browser=False):
    if not 0 <= port <= 65535:
        raise ValueError("端口应在 0 至 65535 之间")
    with ThreadingHTTPServer(("127.0.0.1", port), LocalHandler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"KV Pool  {url}   Ctrl+C 停止", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
