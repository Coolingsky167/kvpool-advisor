"""UI fixtures verify the schedule payload never changes the replay accounting."""

from copy import deepcopy
from html import unescape
import json
import re
from unittest import TestCase

from kvpool_advisor.planner import plan
from kvpool_advisor.schedule_view import render_schedule
from kvpool_advisor.view import page, results_html
from kvpool_advisor.web import example_fields, scenario_from_form


def fixture():
    row = dict(request=1, group=10, arrive_step=1, probe_step=3, admit_step=4, finish_step=5,
               probes=2, lost_step=2, lost_phase="R", reason="所需键已驱逐", computed_tokens=128,
               hbm_tokens=0, external_tokens=0, save_points=[1, 2])
    warm = dict(row, lost_step=None, lost_phase=None, reason="首次访问")
    return dict(trace_gib=128, settings=dict(high_pct=90, low_pct=80), trace=[row],
                schedule=dict(warmup_rows=[warm], budget=8192, concurrency=32,
                              steps=[["W", 1, 123, 0, [], 72, 0, 1],
                                     ["R", 2, 112, 3, [9, 10], 64, 31, 1]]))


def extract(html):
    return json.loads(unescape(html.split("<template data-sc-data>")[1].split("</template>")[0]))


class ScheduleViewTests(TestCase):
    def test_serial_or_empty_is_omitted(self):
        self.assertEqual(render_schedule({"trace": [{}]}), "")
        self.assertEqual(render_schedule({"schedule": {}, "trace": []}), "")

    def test_show_phases_and_step_events_without_extra_trace_data(self):
        source = fixture()
        original = deepcopy(source)
        html = render_schedule(source)
        self.assertEqual(source, original)
        for text in ("128 GiB", "单 P 调度过程", "8,192", "正式并发 32", 'data-phase="W"',
                     'data-phase="R"', "第 3 轮首次查询"):
            self.assertIn(text, html)
        data = extract(html)
        self.assertEqual(data["steps"], original["schedule"]["steps"])
        self.assertEqual(data["W"][0]["reason"], "首次访问")
        self.assertEqual(data["R"][0]["lost_step"], 2)
        self.assertNotIn("save_points", data["R"][0])
        self.assertNotIn(" name=", html)
        self.assertEqual(html.count("<button"), html.count('type="button"'))

    def test_unknown_groups_and_partial_trace(self):
        source = fixture()
        source["schedule"].update(warmup_rows=[], truncated=True)
        source["trace_gib"] = None
        html = render_schedule(source, groups=False)
        self.assertIn("无限容量参照", html)
        self.assertIn("仅展示部分轮次", html)
        self.assertNotIn('data-phase="W"', html)
        data = extract(html)
        self.assertNotIn("group", data["R"][0])
        self.assertEqual(data["steps"][1][4], [])

    def test_eviction_audit_uses_execution_phase_and_keeps_same_step_passes(self):
        source = fixture()
        event = dict(phase="W", step=1, trigger_pct=91, keys=201, target=24, evicted=23,
                     skipped=178, freed_bytes=3 << 29, before_bytes=120 << 30, after_bytes=237 << 29)
        source["schedule"].update(eviction_event_count=543, eviction_events=[
            event, dict(event, phase="R", step=2), dict(event, phase="R", step=2, trigger_pct=93, idle=True),
        ])
        original = deepcopy(source)
        html = render_schedule(source, groups=False)
        self.assertEqual(source, original)
        self.assertIn('<details class="rp-audit sc-evictions">', html)
        for part in ("MemCache 驱逐过程 · 128 GiB · 共 543 次 · 仅展示前 3 次", "预热 S1", "正式 S2 · 补检",
                     "91%", "93%", "201", "24", "23", "178", "1.5 GiB", "120 GiB", "118.5 GiB",
                     'title="1,610,612,736 B"', "不保证降至低水位", "⌊N × (p − 80%) ÷ 90%⌋"):
            self.assertIn(part, html)
        self.assertEqual(html.count('data-sc-eviction="R2"'), 2)
        self.assertNotIn(' name=', html)

    def test_empty_audit_distinct_from_missing_legacy_data(self):
        source = fixture()
        self.assertNotIn("MemCache 驱逐过程", render_schedule(source))
        source["schedule"].update(eviction_event_count=0, eviction_events=[])
        html = render_schedule(source)
        self.assertIn("本档无驱逐任务", html)
        self.assertNotIn("<table", html)

    def test_eviction_links_match_chart_totals_in_live_and_exported_results(self):
        fields = dict(example_fields("/replay/8b"), prefix_test="true", data_num="8", prefix_num="4",
                      input_len="8192", max_gib="2", current_total_gib="2", concurrency="4")
        report = plan(scenario_from_form(fields))
        events = report["replay"]["schedule"]["eviction_events"]
        ids = [f'{e["phase"]}{e["step"]}' for e in events]
        self.assertEqual({key[0] for key in ids}, {"W", "R"})
        self.assertLess(len(set(ids)), len(ids))
        for html in (results_html([report]), page([report])):
            self.assertEqual(re.findall(r'data-sc-eviction="([WR]\d+)"', html), ids)
            totals = {phase + str(step): count for phase, step, _, count, *_ in extract(html)["steps"]}
            for key in set(ids):
                self.assertEqual(totals[key], sum(e["evicted"] for i, e in zip(ids, events) if i == key))

    def test_payload_is_inert_in_html(self):
        source = fixture()
        reason = "</template><script>x</script>&"
        source["trace"][0]["reason"] = reason
        html = render_schedule(source)
        self.assertNotIn("<script", html)
        self.assertEqual(extract(html)["R"][0]["reason"], reason)

    def test_step_details_round_trip_independently_of_group_labels(self):
        source = fixture()
        audit = [9, 10, [[8, 256], [9, 7168]], 65, 5, 4, 1]
        source["schedule"]["steps"][-1].append(audit)
        for groups in (True, False):
            html = render_schedule(source, groups=groups)
            data = extract(html)
            self.assertEqual(data["budget"], 8192)
            self.assertEqual(data["steps"][-1][8], audit)
            for label in ("本轮查询", "计算分配", "剩余预算", "外池读取", "新分配", "发布可读", "写入失败"):
                self.assertIn(label, html)
