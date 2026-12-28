"""Rendered workload identity, full-batch net footprint, and scoring windows."""

from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.planner import plan
from kvpool_advisor.trace import Request
from kvpool_advisor.view import page, results_html


def scenario(mode, model="deepseek-r1"):
    item = get_profile(model).scenario()
    item["deployment"]["block_alignment"] = 512
    if mode != "static":
        item["replay"] = dict(accounting="pool" if mode == "dual" else "reference", hbm_enabled=mode == "dual", target_pct=90, max_gib=1)
    return item


def imported(mode, *, hybrid=False, context_limit=None):
    item = scenario(mode, "qwen3.6-35b-a3b" if hybrid else "deepseek-r1")
    if context_limit is not None:
        item["deployment"]["max_model_len"] = context_limit
    if mode == "single":
        item["replay"]["warmup_pct"] = 50
    item.pop("workload")
    item["dataset_trace"] = "upload_" + "b" * 64
    # Different request IDs stand in for unknown group IDs. Neither those
    # numbers nor the placeholder concurrency should appear as observations.
    if hybrid:
        rows = (Request(1, 1024, (1, 2)), Request(2, 1024, (1, 2)), Request(3, 1024, (1, 3)))
    else:
        rows = (Request(1, 513, (1, 2)), Request(2, 1029, (1, 3, 4)), Request(3, 1024, (1, 3)))
    meta = dict(kind="token_ids", count=3, block_size=512, groups_known=False)
    with patch("kvpool_advisor.dataset_trace._read", return_value=(rows, meta, "b" * 64)):
        return plan(item)


class WorkloadViewTests(TestCase):
    def test_imported_net_matches_engine_and_first_card_is_unambiguous(self):
        for mode in ("static", "dual", "single"):
            report = imported(mode)
            for html in (results_html([report]), page([report])):
                with self.subTest(mode=mode, offline=html.startswith("<!doctype")):
                    card = html.split("<article", 1)[1].split("</article>", 1)[0]
                    for value in ("导入 · Token ID", "3 条请求", "513–1,029 token", "总输入 2,566 token",
                                  "512 token / 块", "整批总净量"):
                        self.assertIn(value, card)
                    for value in ("原始并发", "同组", "组前缀", " · 组 ", "目标重复率", "AISBench 合成",
                                  "总输入 3,087 token", "每条输入 1,029 token", "3 × 1,029", "指定共享 0"):
                        self.assertNotIn(value, html)
                    self.assertIn("未按所选模型重新分词", html)
                    if mode == "single":
                        ref = report["replay"]["reference"]
                        self.assertEqual(ref["peak_blocks"], 4)
                        self.assertIn(f'title="{ref["peak_bytes"]:,} B"', card)
                        self.assertIn("含预热请求", card)
                        self.assertIn("前 1 条预热，后 2 条计分", card)
                        self.assertIn("计分输入 2,053 token", card)
                        self.assertIn("<th>R2</th>", html)
                        self.assertNotIn("HBM", html)
                    else:
                        net = report["allocation"]["allocated_bytes"]
                        self.assertEqual(report["demand"]["full_keys"], 2)
                        self.assertIn(f'title="{net:,} B"', card)
                        self.assertIn("5 个完整块", html)
                        self.assertIn("2 个前缀键", html)
                        self.assertIn("单请求构成按最长输入展示", html)
                        if mode == "dual":
                            self.assertIn("不预热，全部计分", card)
                            self.assertIn("<th>R1</th>", html)

    def test_hybrid_trace_uses_actual_checkpoint_count(self):
        report = imported("static", hybrid=True)
        html = page([report])
        self.assertIn("完整块及状态逐键去重、对齐", html)
        self.assertIn("去重后估算为 <b>2 份</b>", html)
        for value in ("每组共享", "各组首条", "策略对比", "若取消前缀共享"):
            self.assertNotIn(value, html)

    def test_context_overflow_is_visible_on_first_card(self):
        for mode in ("static", "dual", "single"):
            report = imported(mode, context_limit=1024)
            card = results_html([report]).split("</article>", 1)[0]
            self.assertIn("不做截断", card)
            self.assertIn("总输入 2,566 token", card)
            self.assertNotIn("建议外池 DRAM 总容量", card)

    def test_synthetic_cold_run_does_not_claim_tokenizer_measurements(self):
        for mode in ("static", "dual", "single"):
            item = scenario(mode)
            item["workload"].update(input_len=1025, data_num=4, prefix_num=2, repeat_rate=.9)
            if mode == "single":
                item["replay"]["warmup_pct"] = 0
            html = results_html([plan(item)])
            for value in ("AISBench 合成请求", "2 组前缀", "总输入 4,100 token", "目标重复率 90.00%"):
                self.assertIn(value, html)
            if mode != "static":
                self.assertIn("R1 · 组 1", html)
                self.assertIn("不预热，全部计分", html)
            self.assertNotIn("含预热请求", html)
            self.assertNotIn("分词轨迹", html)

    def test_recorded_group_and_template_are_visible_and_labels_are_escaped(self):
        item = scenario("single")
        item.pop("workload")
        item["dataset_trace"] = "r1_chat_32"
        item["replay"]["warmup_pct"] = 0
        report = plan(item)
        html = results_html([report])
        for value in ("分词轨迹", "聊天模板", "32 组", "128 条请求", "R1 · 组 1", "seed 1024"):
            self.assertIn(value, html)
        self.assertNotIn("同组共享 0", html)
        one, two = imported("static"), imported("dual")
        for row in (one, two, report):
            row["workload"]["trace_label"] = "<b>label & name</b>"
        html = page([one, two, report])
        self.assertIn("&lt;b&gt;label &amp; name&lt;/b&gt;", html)
        self.assertNotIn("<b>label & name</b>", html)
        self.assertNotIn("&amp;lt;b&amp;gt;", html)
