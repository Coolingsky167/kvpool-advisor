"""Capacities are sampled. A proof that a target cannot be met must not be."""

from unittest import TestCase

from kvpool_advisor.ceiling import finalize_replay
from kvpool_advisor.planner import plan
from kvpool_advisor.replay_cache import ReplayCache
from kvpool_advisor.web import example_fields, scenario_from_form


def flash(**changes):
    form = example_fields("/replay/q38-1")
    form.update(scheduler="concurrent", min_gib="128", max_gib="128")
    return scenario_from_form({**form, **changes})


class ReplayBoundTests(TestCase):
    def test_aligned_cold_steps_prove_limit_even_on_a_sample(self):
        item = flash(block_size="128", chunk_budget="4096", min_gib="", max_gib="",
                     external_target_pct="90")
        r = plan(item)["replay"]
        c = r["ceiling"]
        self.assertTrue(r["sampled"])
        self.assertEqual(c["query_tokens"], 128 * 131072)
        self.assertEqual(c["upper_tokens"], 127 * (921 // 32 * 32) * 128)
        self.assertEqual(c["upper_tokens"], c["hit_tokens"])
        self.assertTrue(c["stable"])
        self.assertTrue(c["target_exceeds_bound"])
        self.assertIn("86.81640625%", r["reason"])
        self.assertIn("896 块", str(c["steps"]))
        self.assertIsNone(r["selected_gib"])

    def test_dynamic_reference_is_below_the_shared_prefix_bound(self):
        # The residual scheduling budget changes checkpoints in this case.
        item = flash(external_target_pct="88.15")
        cache = ReplayCache()
        r = plan(item, replay_cache=cache)["replay"]
        c = r["ceiling"]
        self.assertFalse(c["stable"])
        self.assertEqual(c["upper_tokens"], 127 * 65 * 1792)
        self.assertLess(c["hit_tokens"], c["upper_tokens"])
        self.assertFalse(c["target_exceeds_bound"])
        self.assertIsNone(r["selected_gib"])
        self.assertNotIn("单靠扩容", r["reason"])
        item["replay"]["external_target_pct"] = 90
        r = plan(item, replay_cache=cache, cache_only=True)["replay"]
        self.assertTrue(r["ceiling"]["target_exceeds_bound"])
        self.assertIn("共享前缀", r["reason"])
        self.assertIn("共享前缀上界", str(r["ceiling"]["steps"]))

    def test_no_match_in_a_sample_is_not_proof_of_an_impossible_goal(self):
        item = flash(data_num="4", input_len="16384", step_gib="0.01",
                     min_gib="", max_gib="6", external_target_pct="60")
        item["capacity"]["host_gib"] = 0.01
        r = plan(item)["replay"]
        self.assertTrue(r["sampled"])
        self.assertIsNone(r["selected_gib"])
        self.assertFalse(r["ceiling"]["target_exceeds_bound"])
        self.assertNotIn("单靠扩容", r["reason"])

    def test_warmup_breaks_the_cold_checkpoint_grid(self):
        r = plan(flash(block_size="128", chunk_budget="4096", prefix_test="true"))["replay"]
        c = r["ceiling"]
        self.assertEqual(c["upper_tokens"], 128 * 921 * 128)
        self.assertTrue(c["stable"])
        self.assertFalse(c["target_exceeds_bound"])
        for target, exceeds in [("88.8671875", False), ("88.87", True)]:
            r = plan(flash(prefix_test="true", external_target_pct=target))["replay"]
            self.assertIs(r["ceiling"]["target_exceeds_bound"], exceeds)

    def test_no_hard_limit_inferred_from_a_variable_hbm_denominator(self):
        report = plan(flash(hbm_enabled="true", prefix_test="true", external_target_pct="90"))
        r = report["replay"]
        self.assertIsNone(r["ceiling"]["upper_tokens"])
        self.assertFalse(r["ceiling"]["target_exceeds_bound"])
        self.assertNotIn("单靠扩容", r["reason"])
        # A fully covered denominator must not compare as a zero hit rate.
        ref = r["reference"]
        ref.update(hbm_tokens=ref["tokens"], external_tokens=0, external_rate=None)
        c = finalize_replay(report)["replay"]["ceiling"]
        self.assertIsNone(c["upper_tokens"])
        self.assertFalse(c["target_exceeds_bound"])
        self.assertIn("无定义", r["reason"])

    def test_identical_aligned_prompts_leave_a_token_for_logits(self):
        item = flash(input_len="8192", block_size="128", chunk_budget="4096",
                     repeat_rate="1", data_num="3")
        r = plan(item)["replay"]
        self.assertEqual(r["ceiling"]["upper_tokens"], 2 * 4096)
        self.assertEqual(r["reference"]["external_tokens"], 2 * 4096)
