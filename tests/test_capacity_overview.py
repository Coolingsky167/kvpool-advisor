"""The top card should answer a sizing question without conflating it with current DRAM."""

from unittest import TestCase

from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import ReplayCache
from kvpool_advisor.replay_view import replay_panels
from kvpool_advisor.web import example_fields, scenario_from_form


def example(groups, low, high, **changes):
    form = example_fields(f"/replay/q38-{groups}-warm")
    form.update(min_gib=str(low), max_gib=str(high), external_target_pct="90")
    return scenario_from_form({**form, **changes})


class OverviewTests(TestCase):
    def test_impossible_goal_shows_first_capacity_at_bound_without_selecting_it(self):
        item, cache = example(32, 192, 205), ReplayCache()
        report = plan(item, replay_cache=cache)
        replay = report["replay"]
        summary = replay["capacity_overview"]
        self.assertTrue(summary["layout_ok"] and summary["at_bound"])
        self.assertEqual((summary["verdict"], summary["focus_gib"]), ("unreachable", 205))
        self.assertIsNone(replay["selected_gib"])
        self.assertEqual(replay["trace_gib"], 128)
        self.assertEqual([x["gib"] for x in summary["comparisons"]], [194, 200, 205, None])
        html = replay_panels(report, "Flash", interactive=True)
        primary = html.split("<details", 1)[0]
        for text in ("外池命中目标 90% 不可达", "达到上限的首档", "205", "88.87%", "当前 128 GiB",
                     "0.00%", "32 组前缀", "开启预热", "单 P 并发 32", "1.13 个百分点",
                     "116,480 / 131,072 token", 'data-set-goal="85"'):
            self.assertIn(text, primary)
        self.assertIn("上限首档 205 GiB", html)
        self.assertIn("整批总净量", html)
        self.assertNotIn("整批总净量", primary)
        self.assertNotIn("data-set-goal", replay_panels(report, "Flash"))
        item["replay"]["external_target_pct"] = 85
        report = plan(item, replay_cache=cache, cache_only=True)
        replay = report["replay"]
        self.assertEqual((replay["selected_gib"], replay["sustained_gib"]), (200, 200))
        self.assertEqual(replay["capacity_overview"]["focus_gib"], 200)
        item["replay"]["external_target_pct"] = 81.82
        report = plan(item, replay_cache=cache, cache_only=True)
        self.assertEqual(report["replay"]["capacity_overview"]["focus_gib"], 194)
        self.assertIn("从 197 GiB", replay_panels(report, "Flash").split("<details", 1)[0])

    def test_empty_goal_gives_plateau_and_exact_first_88_percent(self):
        report = plan(example(1, 5, 7, external_target_pct=""))
        summary = report["replay"]["capacity_overview"]
        self.assertEqual((summary["verdict"], summary["focus_gib"]), ("explore", 6))
        self.assertEqual(summary["comparisons"][2]["gib"], 6)
        self.assertIsNone(report["replay"]["selected_gib"])

    def test_small_search_range_is_not_a_proof(self):
        report = plan(example(32, 128, 128, external_target_pct="85"))
        summary = report["replay"]["capacity_overview"]
        self.assertEqual((summary["verdict"], summary["focus_gib"]), ("not_found", None))
        self.assertIn("扫描内未找到达标档位", replay_panels(report, "Flash"))

    def test_legacy_geometry_is_only_an_algorithm_comparison(self):
        report = plan(example(1, 128, 128, prefix_test="false", block_size="128", chunk_budget="4096"))
        replay = report["replay"]
        self.assertEqual(replay["current"]["external_tokens"], 14565376)
        self.assertEqual(replay["current"]["evictions"], 0)
        self.assertFalse(replay["capacity_overview"]["layout_ok"])
        self.assertFalse(replay["capacity_overview"]["comparisons"])
        html = replay_panels(report, "Flash", interactive=True)
        self.assertIn("暂不推荐", html)
        self.assertIn("86.82%", html)
        self.assertIn("1,536", html)
        self.assertNotIn("是达到理论最高命中率的首个可用档位", html)
