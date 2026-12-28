"""Ensure the documented source adapters can be substituted independently."""

import json
from pathlib import Path
import unittest

from kvpool_advisor.planner import a5_scenario, plan
from kvpool_advisor.view import page


def load(name):
    path = Path(__file__).resolve().parents[1] / "examples" / name
    return json.loads(path.read_text(encoding="utf-8"))


class ExampleTests(unittest.TestCase):
    def test_three_entry_points_agree(self):
        model = plan(a5_scenario(32))
        imported = plan(load("imported-layout.json"))
        histogram = plan(load("objects.json"))
        self.assertEqual(imported["source"], "layout")
        self.assertEqual(imported["reverse"], model["reverse"])
        for report in [imported, histogram]:
            self.assertEqual(report["allocation"], model["allocation"])
            self.assertEqual(report["placements"], model["placements"])
        self.assertIn("reason", histogram["reverse"])
        html = page([model, imported, histogram])
        self.assertEqual(html.count("<article"), 3)

    def test_reject_ambiguous_or_partial_layout(self):
        raw = load("imported-layout.json")
        for patch in [{"block_size": 1151}, {"state_group_bytes": None}, {"full_key_bytes": 0},
                      {"state_group_bytes": [False]}, {"shared_blocks": 102}]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                plan({**raw, "layout": {**raw["layout"], **patch}})
        with self.assertRaises(ValueError):
            plan({**raw, "model": a5_scenario()["model"]})

    def test_a5_template_and_gqa(self):
        self.assertEqual(load("a5-pc90.json"), [a5_scenario(1), a5_scenario(32)])
        gqa = plan(load("gqa.json"))
        self.assertEqual(gqa["allocation"]["payload_bytes"], 126 * 2**30)
        self.assertEqual(gqa["placements"]["selected"]["required_gib"], 70)

    def test_report_escapes_untrusted_names(self):
        raw = load("imported-layout.json")
        raw["layout"]["name"] = "<script>alert(1)</script>"
        html = page([plan(raw)])
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
