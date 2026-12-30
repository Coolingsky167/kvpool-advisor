"""Flash-Next's web deployment is independent of workload and recorded traces."""

from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor.catalog import PREFIX, get_profile
from kvpool_advisor.web import _switch_model, defaults, example_fields, scenario_from_form

FLASH = PREFIX + "qwen3.8-flash-next"
R1 = PREFIX + "deepseek-r1"


class FlashWebDefaultsTests(TestCase):
    def test_web_picker_and_all_examples_share_geometry(self):
        forms = [defaults(FLASH), _switch_model(defaults(), FLASH)]
        forms.extend(example_fields(f"/replay/q38-{n}{suffix}")
                     for n in (1, 32) for suffix in ("", "-warm"))
        for form in forms:
            with self.subTest(groups=form["prefix_num"], warm=form["prefix_test"]):
                self.assertEqual((form["block_size"], form["chunk_budget"]), ("1792", "8192"))
                dep = scenario_from_form(form)["deployment"]
                self.assertEqual((dep["block_alignment"], dep["max_batched_tokens"]), (1792, 8192))
        dep = get_profile("qwen3.8-flash-next").scenario()["deployment"]
        self.assertEqual((dep["block_alignment"], dep["max_batched_tokens"]), (128, 4096))

    def test_picker_preserves_draft_and_never_transfers_the_flash_default_back(self):
        form = defaults(R1)
        form.update(analysis="external", scheduler="concurrent", hbm_enabled="false",
                    external_target_pct="85", prefix_num="32", prefix_test="true",
                    dp="2", concurrency="17", repeat_rate="0.75", current_total_gib="200")
        for old_block in ("128", "512"):
            form["block_size"] = old_block
            switched = _switch_model(form, FLASH)
            self.assertEqual((switched["block_size"], switched["chunk_budget"]), ("1792", "8192"))
            for name in ("analysis", "scheduler", "hbm_enabled", "external_target_pct", "prefix_num",
                         "prefix_test", "dp", "concurrency", "repeat_rate", "current_total_gib"):
                self.assertEqual(switched[name], form[name], name)
            self.assertEqual(_switch_model(switched, R1)["block_size"], defaults(R1)["block_size"])

    def test_pasted_command_remains_authoritative_after_switch(self):
        form = defaults(R1)
        form["command"] = ("--input_len 131072 --output_len 1 --data_num 128 --concurrency 32 "
                           "--request_rate 0 --dataset_type prefix_cache --repeat_rate 0.9 "
                           "--seed 1024 --prefix_num 32 --prefix_test")
        switched = _switch_model(form, FLASH)
        self.assertEqual(switched["command"], form["command"])
        load = scenario_from_form(switched)["workload"]
        self.assertEqual((load["prefix_num"], load["prefix_test"], load["seed"]), (32, True, 1024))

    def test_user_edits_and_legacy_inputs_are_not_silently_rewritten(self):
        for block, budget in ((2048, 16384), (128, 4096)):
            form = dict(defaults(FLASH), block_size=str(block), chunk_budget=str(budget))
            self.assertEqual(_switch_model(form, FLASH), form)
            for goal in ("static", "external"):
                dep = scenario_from_form(dict(form, analysis=goal))["deployment"]
                self.assertEqual((dep["block_alignment"], dep["max_batched_tokens"]), (block, budget))

    @patch("kvpool_advisor.dataset_trace.dataset_info", return_value={"block_size": 512})
    def test_dataset_block_size_wins_with_and_without_hbm(self, _info):
        for hbm in ("true", "false"):
            form = dict(example_fields("/replay/r1-32"), hbm_enabled=hbm)
            switched = _switch_model(form, FLASH)
            item = scenario_from_form(switched)
            self.assertEqual(item["replay"]["accounting"], "pool")
            self.assertIs(item["replay"]["hbm_enabled"], hbm == "true")
            self.assertEqual(item["dataset_trace"], "r1_chat_32")
            self.assertEqual(item["deployment"]["block_alignment"], 512)
            self.assertNotIn("workload", item)
            self.assertEqual(switched["block_size"], "1792")
