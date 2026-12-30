"""End-to-end checks for the two stores, both schedulers, CLI and UI."""
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from kvpool_advisor.cli import main
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_advisor import _candidate_indices
from kvpool_advisor.replay_cache import CacheMiss, ReplayCache
from kvpool_advisor.view import page
from kvpool_advisor.web import _switch_model, defaults, example_fields, scenario_from_form


def flash(**changes):
    fields = dict(example_fields("/replay/q38-32-warm"), tp="2", pp="2",
                  min_gib="128", max_gib="128", grid_mode="exact", external_target_pct="88")
    fields.update(changes)
    return scenario_from_form(fields)


class ParallelReplayTests(unittest.TestCase):
    def test_flash_next_automatic_geometry_and_fixed_reference(self):
        fields = example_fields("/replay/q38-32-bf16")
        self.assertEqual(fields["block_size"], "auto")
        for dtype, sizes in (("bf16_fp16", [896, 896, 512]), ("fp32", [1664, 1664, 896])):
            for tp, block in zip((1, 2, 4), sizes):
                s = scenario_from_form(dict(fields, tp=str(tp), recurrent=dtype))
                self.assertEqual(s["deployment"]["block_alignment"], block)
                self.assertEqual(s["deployment"]["max_batched_tokens"], 8192)
                self.assertEqual(s["workload"]["prefix_num"], 32)
        self.assertEqual(example_fields("/replay/q38-32-warm")["block_size"], "1792")
        for invalid in (dict(tp="0"), dict(tp="3"), dict(kv_dtype="fp8_int8"), dict(recurrent="bad")):
            with self.assertRaises(ValueError):
                scenario_from_form(dict(fields, **invalid))
        # 真实轨迹的块长已由导入时的哈希决定，不允许被自动模式重新解释。
        data = scenario_from_form(dict(fields, trace_source="r1_chat_1", tp="2"))
        self.assertEqual(data["deployment"]["block_alignment"], 512)

    def test_bf16_200_gib_and_eviction_boundary(self):
        fields = example_fields("/replay/q38-32-bf16")
        item = scenario_from_form(dict(fields, min_gib="164", max_gib="168", grid_mode="exact"))
        result = plan(item)
        r = result["replay"]
        c = r["current"]
        self.assertEqual((r["selected_gib"], r["capacity_overview"]["recommendation"]["gib"]), (165, 168))
        self.assertEqual((c["external_tokens"], c["tokens"]), (128 * 230 * 512, 128 * 131072))
        self.assertEqual(c["peak_bytes"], 10688 * 13369344 + 811 * (58834944 + 737280))
        self.assertEqual(c["evictions"] + c["failures"] + c["warmup"]["evictions"] + c["warmup"]["failures"], 0)
        self.assertEqual(r["points"][0]["external_tokens"], 125 * 230 * 512)
        self.assertEqual(r["points"][1]["external_tokens"], c["external_tokens"])
        self.assertGreater(r["points"][-1]["evictions"], 0)
        self.assertIn("GDN 递归状态 BF16 / FP16", page([result]))

    def test_automatic_bf16_pp2_fits_scan_limit(self):
        item = flash(tp="4", pp="2", recurrent="bf16_fp16", block_size="auto",
                     current_total_gib="200", min_gib="200", max_gib="200")
        result = plan(item)
        self.assertEqual(result["replay"]["current"]["external_tokens"], 15073280)
        self.assertEqual(result["layout"]["parallel"]["pp_lookup"]["placeholder_key_bytes"], 512 * 1024)

    def test_engine_arguments_cli_geometry(self):
        for extra, expected in (([], 512), (["--block-size", "auto"], 512), (["--block-size", "1792"], 1792)):
            output = io.StringIO()
            with redirect_stdout(output):
                code = main(["template", "--model", "qwen3.8-flash-next", "--tp", "4",
                             "--mamba-ssm-cache-dtype", "bfloat16", "--max-num-batched-tokens", "8192", *extra])
            self.assertEqual(code, 0)
            scenario, = json.loads(output.getvalue())
            self.assertEqual(scenario["catalog"]["recurrent"], "bf16_fp16")
            self.assertEqual(scenario["deployment"]["block_alignment"], expected)
            self.assertEqual(scenario["deployment"]["max_batched_tokens"], 8192)

    def test_legacy_default_and_explicit_single_rank_are_identical(self):
        item = flash(tp="1", pp="1", data_num="4", prefix_num="1")
        explicit = plan(item)
        for key in ("tp", "pp"):
            item["deployment"].pop(key)
        self.assertEqual(explicit, plan(item))
        self.assertEqual([g["key_count"] for g in explicit["layout"]["parallel"]["groups"]], [1] * 5)

    def test_smallest_rank_budget_and_user_override_are_separate(self):
        base = dict(data_num="4", prefix_num="1")
        z = plan(flash(**base))
        self.assertEqual(z["replay"]["hbm_slots"], 4037)
        largest = max(piece["aligned_key_bytes"] for g in z["layout"]["parallel"]["groups"] for piece in g["pieces"])
        self.assertEqual(z["replay"]["distribution"]["largest_key_bytes"], largest)
        override = plan(flash(hbm_source="blocks", hbm_blocks="201", **base))
        self.assertEqual(override["replay"]["hbm_slots"], 200)
        self.assertEqual(z["allocation"], override["allocation"])
        with self.assertRaisesRegex(ValueError, "HBM"):
            plan(flash(hbm_source="blocks", hbm_blocks="6", **base))

    def test_local_reuse_preserves_input_and_token_totals(self):
        one = plan(flash(tp="1", pp="1", prefix_num="1", data_num="3", hbm_enabled="true"))
        many = plan(flash(prefix_num="1", data_num="3", hbm_enabled="true"))
        self.assertEqual(many["workload"], one["workload"])
        self.assertEqual(one["replay"]["hbm_slots"], 1039)
        for report in (one, many):
            current = report["replay"]["current"]
            self.assertGreater(current["hbm_tokens"], 0)
            self.assertEqual(current["hbm_tokens"] + current["external_tokens"] + current["computed_tokens"],
                             report["workload"]["input_len"] * report["workload"]["data_num"])

    def test_replayed_rows_reconcile_physical_write_counts(self):
        for backend in ("memcache", "mooncake"):
            for scheduler in ("serial", "concurrent"):
                with self.subTest(backend=backend, scheduler=scheduler):
                    z = plan(flash(prefix_num="1", data_num="8", scheduler=scheduler, backend=backend))
                    r = z["replay"]
                    current = r["current"]
                    self.assertEqual(current["external_tokens"], 8 * 65 * 1792)
                    # MemCache 另查 PP1 两个占位键。Mooncake 仅读取持层阶段。
                    ple = 4 if backend == "memcache" else 2
                    self.assertEqual(current["reads"], 8 * (65 * 4 + 3 * 4 + ple))
                    for key in ("reads", "writes", "read_bytes", "write_bytes"):
                        self.assertEqual(sum(row[key] for row in r["trace"]), current[key])
                    self.assertEqual(current["warmup"]["used_bytes"] + current["write_bytes"], current["used_bytes"])
                    if scheduler == "concurrent":
                        self.assertEqual(current["serial"]["writes"], plan(flash(
                            prefix_num="1", data_num="8", scheduler="serial", backend=backend))["replay"]["current"]["writes"])

    def test_tier_denominators_under_fixed_and_projected_hbm(self):
        for slots, local, extra in [(1039, 0, 0), (2300, 931840, 0), (2350, 1397760, 2096640),
                                    (4037, 14909440, 0)]:
            with self.subTest(slots=slots):
                changes = {} if slots == 4037 else dict(hbm_source="blocks", hbm_blocks=str(slots + 1))
                z = plan(flash(hbm_enabled="true", **changes))
                r = z["replay"]
                self.assertEqual(r["hbm_slots"], slots)
                self.assertEqual(r["current"]["hbm_tokens"], local)
                self.assertEqual(r["current"]["external_tokens"], extra)
                self.assertEqual(r["current"]["external_rate"], extra / (16777216 - local))
                self.assertEqual(r["current"]["reuse_rate"], (local + extra) / 16777216)
                html = page([z])
                self.assertIn(f'外池命中率按本地未命中的 {16777216 - local:,} 个 token 计算', html)
                if slots == 4037:
                    self.assertIn("综合复用 88.87%", html)
                    self.assertIn("无限容量对照中外池也没有额外命中", html)

    def test_pc90_each_tp_reaches_the_cap_with_complete_checkpoint_groups(self):
        for tp, first, peak in [(1, 205, 235221184512), (2, 208, 239643303936), (4, 207, 239943745536)]:
            with self.subTest(tp=tp):
                r = plan(flash(tp=str(tp), pp="1", min_gib=str(first - 1), max_gib=str(first),
                               current_total_gib=str(first)))["replay"]
                main, state = min(tp, 2), tp * 4
                self.assertEqual(r["selected_gib"], first)
                self.assertEqual(r["reference"]["peak_bytes"], peak)
                self.assertEqual(r["points"][0]["external_tokens"], 14556416)
                self.assertFalse(r["points"][0]["meets"])
                point = r["current"]
                self.assertEqual(point["warmup"]["writes"], 32 * 65 * main + 559 * state)
                self.assertEqual(point["external_tokens"], 128 * 65 * 1792)
                self.assertEqual(point["reads"], 128 * (65 * main + state))
                self.assertEqual(point["writes"], 128 * (8 * main + 2 * state))
                self.assertEqual(point["failures"] + point["warmup"]["failures"], 0)

    def test_tp2_209_now_preserves_group_four(self):
        r = plan(flash(pp="1", min_gib="209", max_gib="209", current_total_gib="209"))["replay"]
        first = r["schedule"]["eviction_events"][0]
        self.assertEqual((first["phase"], first["step"], first["keys"], first["evicted"]),
                         ("R", 133, 10744, 1193))
        self.assertEqual(r["trace"][67]["external_tokens"], 65 * 1792)
        self.assertEqual(r["current"]["external_tokens"], 14909440)

    def test_pp2_scope_and_effect_of_warm_prefix_eviction(self):
        for tp, keys, quota in [(1, 314, 34), (2, 628, 69), (4, 948, 105)]:
            with self.subTest(tp=tp):
                args = dict(tp=str(tp), pp="2", prefix_num="1", current_total_gib="6", min_gib="5")
                z = plan(flash(**args, max_gib="8"))
                r = z["replay"]
                self.assertEqual(r["selected_gib"], 6)
                self.assertFalse(r["points"][0]["meets"])
                self.assertEqual(r["current"]["external_tokens"], 128 * 65 * 1792)
                self.assertEqual(r["capacity_overview"]["recommendation"]["gib"], 8)
                self.assertEqual(r["reference"]["placeholder_keys"], 273 * tp)
                self.assertEqual(r["reference"]["placeholder_bytes"], 273 * tp * 3670016 // min(tp, 2))
                lookup = r["capacity_overview"]["pp_lookup"]
                self.assertEqual((lookup["state_keys"], lookup["placeholder_keys"], lookup["required_keys"]),
                                 (tp, tp, 2 * tp))
                self.assertEqual(lookup["scope"], "conditional")
                html = page([z])
                self.assertIn("建议配置　1 × 8 GiB", html)
                self.assertIn("核对部署版本", html)
                event = next(e for e in r["schedule"]["eviction_events"] if e["phase"] == "R")
                self.assertEqual(event["step"], 4)
                self.assertEqual((event["keys"], event["evicted"]), (keys, quota))
                self.assertTrue(all(row["external_tokens"] == 65 * 1792 for row in r["trace"]))

    def test_pp2_tp4_memcache_estimate_and_verified_recommendation(self):
        args = dict(tp="4", pp="2", min_gib="208", max_gib="216", current_total_gib="208")
        z = plan(flash(**args))
        r = z["replay"]
        overhead = 815 * 4 * 1792 * 256 * 2 * 2
        self.assertEqual((r["selected_gib"], r["reference"]["peak_bytes"]), (213, 239983804416 + overhead))
        self.assertEqual(r["reference"]["placeholder_bytes"], overhead)
        self.assertEqual(r["current"]["external_tokens"], 14436352)
        self.assertEqual(r["current"]["warmup"]["writes"], 32 * 65 * 4 + 559 * 32)
        self.assertEqual(r["points"][4]["external_tokens"], 14556416)
        self.assertEqual(r["points"][5]["external_tokens"], 14909440)
        rec = r["capacity_overview"]["recommendation"]
        self.assertEqual((rec["gib"], rec["extra_total_gib"], rec["external_rate"]), (216, 8, 65 * 1792 / 131072))
        html = page([z])
        self.assertIn("空阶段占位键", html)
        self.assertNotIn("仍缺 2 个", html)
        self.assertIn("扫描内首个达标档 213 GiB", html)
        self.assertIn("建议 216 GiB", html)
        self.assertIn("5.571 GiB", html)
        for changes in (dict(backend="mooncake"), dict(pp="1")):
            other = plan(flash(**{**args, **changes, "data_num": "4", "prefix_num": "1"}))
            self.assertIsNone(other["replay"]["capacity_overview"]["pp_lookup"])
            self.assertNotIn("空阶段占位键", page([other]))

    def test_small_auto_scan_preserves_endpoints_and_registration_budget(self):
        for limit in range(3, 8):
            work = 40_000_000 // (limit + 3)
            for n in (1, 4):
                with self.subTest(limit=limit, n=n):
                    grid = _candidate_indices(dict(services=n), dict(grid_mode="auto"), 1, 240, work)
                    self.assertEqual(grid, sorted(set(grid)))
                    self.assertEqual((len(grid), grid[0], grid[-1]), (limit, 1, 240))
                    self.assertTrue(all(i % n == 0 for i in grid[1:]))
                    with self.assertRaisesRegex(ValueError, "扫描规模过大"):
                        _candidate_indices(dict(services=n), dict(grid_mode="exact"), 1, 240, work)

    def test_parallel_pc90_boundary_and_evictions(self):
        for backend, first in (("memcache", 211), ("mooncake", 197)):
            with self.subTest(backend=backend):
                z = plan(flash(backend=backend, min_gib=str(first - 1), max_gib=str(first + 1)))
                r = z["replay"]
                self.assertFalse(r["sampled"])
                self.assertEqual(r["selected_gib"], first)
                self.assertFalse(r["points"][0]["meets"])
                self.assertEqual(r["points"][1]["external_tokens"], 14909440)
                self.assertEqual(r["current"]["external_tokens"], 0)
                self.assertGreater(r["current"]["evictions"], 0)
                self.assertEqual(r["trace_gib"], first)
                self.assertEqual(r["points"][1]["writes"], sum(row["writes"] for row in r["trace"]))
                self.assertEqual(r["points"][1]["write_bytes"], sum(row["write_bytes"] for row in r["trace"]))
                current = plan(flash(backend=backend))["replay"]
                self.assertEqual(current["trace_gib"], 128)
                self.assertEqual(current["trace"][0]["lost_phase"], "W")
                self.assertEqual(current["current"]["writes"], sum(row["writes"] for row in current["trace"]))

    def test_target_change_reuses_records_but_not_other_parallel_shapes(self):
        c = ReplayCache()
        item = flash(prefix_num="1", data_num="3", min_gib="1", max_gib="800", grid_mode="auto")
        measured = plan(item, replay_cache=c)["replay"]
        self.assertTrue(measured["sampled"])
        self.assertIn(f'抽样实算 {len(measured["points"])} 档', measured["reason"])
        self.assertIn(measured["selected_gib"] - 1, [p["gib"] for p in measured["points"]])
        item["replay"]["external_target_pct"] = 80
        with patch("kvpool_advisor.replay_planner.create_pool", side_effect=AssertionError):
            changed = plan(item, replay_cache=c, cache_only=True)["replay"]
            self.assertEqual([p["gib"] for p in measured["points"]], [p["gib"] for p in changed["points"]])
            item["deployment"]["tp"] = 4
            with self.assertRaises(CacheMiss):
                plan(item, replay_cache=c, cache_only=True)

    def test_210_gib_partial_miss_and_which_trace_is_shown(self):
        z = plan(flash(current_total_gib="210", min_gib="210", max_gib="210"))
        r = z["replay"]
        self.assertIsNone(r["selected_gib"])
        self.assertEqual(r["trace_gib"], 210)
        self.assertEqual([row["request"] for row in r["trace"] if not row["external_tokens"]], [66, 94, 118])
        row = r["trace"][65]
        self.assertEqual(row["lost_step"], 128)
        self.assertEqual(row["partial_shards"], dict(block=1, group=0, ready=3, total=4))
        self.assertEqual(r["current"]["external_tokens"], (125 * 65 - 2) * 1792)
        html = page([z])
        self.assertIn("210 GiB 回放中有 1 条正式请求遇到分片不全", html)
        self.assertIn("仅 3/4 片可读", html)

    def test_suppliers_are_independent_from_parallelism(self):
        params = dict(prefix_num="1", data_num="4", min_gib="4", max_gib="8")
        single = plan(flash(**params))
        multi = plan(flash(**params, services="4", current_total_gib="128", local_service_mode="in_process"))
        self.assertEqual(multi["layout"], single["layout"])
        self.assertEqual(multi["replay"]["distribution"]["current_total_gib"], 128)
        self.assertEqual(multi["replay"]["selected_gib"], 8)
        self.assertEqual(multi["replay"]["current"]["external_rate"], single["replay"]["current"]["external_rate"])

    def test_model_switch_preserves_tp_pp_and_workload(self):
        before = dict(defaults(), tp="4", pp="2", data_num="25", concurrency="7", prefix_num="3")
        fields = _switch_model(before, "ref:qwen3.8-flash-next")
        for name in ("tp", "pp", "data_num", "concurrency", "prefix_num"):
            self.assertEqual(fields[name], before[name])
        self.assertEqual(fields["services"], "")
        self.assertEqual(fields["current_total_gib"], before["current_total_gib"])
        self.assertEqual(plan(scenario_from_form(dict(fields, analysis="static")))["capacity"]["services"], 1)
        self.assertEqual(scenario_from_form(fields)["deployment"]["tp"], 4)

    def test_uneven_shards_render_consistently_in_static_and_replay(self):
        item = flash(data_num="2", prefix_num="1")
        for replay in (True, False):
            if not replay:
                del item["replay"]
            html = page([plan(item)])
            self.assertIn("TP2 × PP2", html)
            self.assertIn("每个前缀块 4 键，合计 44.625 MiB", html)
            self.assertIn("PP1 · 层 27、31、…、47（6 层）", html)
            self.assertIn('title="层 24、28、32、36、40、44"', html)
            self.assertIn("压缩索引按每层 2 份", html)
            self.assertIn("GDN 组 3（4 键）", html)
            self.assertIn("PLE 短卷积（2 个状态键，另有 2 个占位键）", html)
            self.assertIn("PLE 占位估算", html)
            self.assertIn("PP1 · 无本组层", html)
            self.assertEqual("仍要求引擎开启前缀缓存" in html, replay)
            self.assertNotIn("未拆分物理分片", html)
            self.assertNotIn("一个延续状态键", html)

    def test_cli_aliases_and_json(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = main(["plan", "--model", "qwen3.8-flash-next", "--tensor-parallel-size", "4",
                         "--pipeline-parallel-size", "2", "--format", "json"])
        self.assertEqual(code, 0)
        report, = json.loads(output.getvalue())
        self.assertEqual(report["layout"]["block_size"], 1792)
        self.assertEqual([g["key_count"] for g in report["layout"]["parallel"]["groups"]], [4, 8, 8, 8, 8])
