"""Single-tier presentation must use scoring metadata, never the static layout."""

import unittest
from unittest.mock import patch

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.planner import a5_scenario, plan
from kvpool_advisor.trace import Request
from kvpool_advisor.view import page, results_html


def _mooncake_report():
    # Exercise the planner and view without requiring a local copy of the public trace.
    scenario = get_profile("deepseek-r1").scenario("FP8")
    scenario["capacity"].update(current_gib=1000, step_gib=.01)
    scenario["replay"] = dict(accounting="reference", hbm_enabled=False, external_target_pct=50, max_gib=1000,
                              warmup_pct=50, trace_source="mooncake_fast25")
    info = dict(trace_source="mooncake_fast25", total_requests=600, average_input=1024,
                max_input=1024, workload={"data_num": 600})
    requests = tuple(Request(i, 1024, (i % 2, 2+i)) for i in range(600))
    with patch("kvpool_advisor.single_planner.trace_info", return_value=info), \
            patch("kvpool_advisor.single_planner.load_single_trace", return_value=requests):
        return plan(scenario)


class SingleViewTests(unittest.TestCase):
    def test_mooncake_results_and_download(self):
        report = _mooncake_report()
        for html in (results_html([report]), page([report])):
            for text in ("单层外池", "DeepSeek-R1", "权重 FP8", "KV BF16", "Mooncake", "前 300 条预热",
                         "后 300 条计分", "50.00%", "最小达标 0.11 GiB", "低一档 0.1 GiB", "虚线目标 50%",
                         "预热未满", "不参与推荐", "共 100,000 档", "前 200 条计分请求",
                         "<span>R301</span>", "<span>R500</span>", "<th>R301</th>",
                         "叶块", "70,272 B", "35,979,264 B"):
                self.assertIn(text, html, text)
            for text in ("HBM", "本地未中", "两级", "综合复用", "水线", "快照", "静态对照",
                         "完整记录见结果 JSON", "组前缀", "组 300", "R1</span>", "抽样", "data-refine", "<script"):
                self.assertNotIn(text, html, text)

    def test_no_reuse_or_target_reference_only(self):
        scenario = a5_scenario(4)
        scenario["workload"].update(input_len=513, data_num=4, repeat_rate=0)
        scenario["capacity"]["current_gib"] = 0
        scenario["replay"] = dict(accounting="reference", hbm_enabled=False, warmup_pct=0, external_target_pct=20)
        html = results_html([plan(scenario)])
        for text in ("4 组前缀", "不预热，全部计分", "无限容量参照", "当前档未评估",
                     "理论最高命中率", "虚线目标 20%", "0.00%", "尾块", "R1 · 组 1"):
            self.assertIn(text, html)
        for text in ("HBM", "Mooncake", "预热未满", "最小达标"):
            self.assertNotIn(text, html)

    def test_legacy_static_and_two_tier_remain_available_in_mixed_exports(self):
        scenario = a5_scenario()
        scenario["workload"]["data_num"] = 2
        static = plan(scenario)
        dual = plan({**scenario, "replay": {"max_gib": 2}})
        html = page([_mooncake_report(), static, dual])
        for text in ("单层外池", "静态估算 · 未回放", "静态对照", "HBM 命中率", "综合复用率"):
            self.assertIn(text, html)
