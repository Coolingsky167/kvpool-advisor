"""Protocol, phase accounting and end-to-end checks for AISBench --prefix_test."""

from unittest import TestCase
from unittest.mock import patch

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.dram import Dram
from kvpool_advisor.planner import plan
from kvpool_advisor.replay import run_trace
from kvpool_advisor.replay_advisor import scan, settings
from kvpool_advisor.replay_cache import CacheMiss, ReplayCache
from kvpool_advisor.replay_policy import CheckpointPolicy, FullPolicy
from kvpool_advisor.trace import Request, prefix_warmup, synthetic_trace
from kvpool_advisor.workload import PC90_WORKLOAD, parse_workload


def flash(groups, enabled, *, hbm=False, gib=256):
    scenario = get_profile("qwen3.8-flash-next").scenario()
    scenario["workload"] = dict(PC90_WORKLOAD, prefix_num=groups, prefix_test=enabled, seed=1024)
    scenario["deployment"].update(block_alignment=1792, max_batched_tokens=8192)
    scenario["capacity"]["current_gib"] = gib
    scenario["replay"] = dict(accounting="pool", hbm_enabled=hbm, min_gib=gib, max_gib=gib)
    return scenario


class PrefixIdentityTests(TestCase):
    def test_dp_group_order_extra_prefixes_and_partial_tail(self):
        load = parse_workload(dict(PC90_WORKLOAD, input_len=512, shared_tokens=257, data_num=1,
                                   prefix_test=True, prefix_num=3, dp=2))
        for include_tail, lookahead, full in ((True, 0, 4), (False, 1, 3)):
            short = prefix_warmup(load, 128, lookahead, include_tail=include_tail)
            scored, = synthetic_trace(load, full, 2)
            self.assertEqual([q.group for q in short], [1, 1, 2, 2, 3, 3])
            self.assertEqual(short[::2], short[1::2])
            self.assertEqual(short[0].keys[:2], scored.keys[:2])
            self.assertEqual(len(short[0].keys), 2 + include_tail)
            generated = {k for q in short for k in q.keys}
            self.assertEqual(len(generated), 3 * (2 + include_tail))
            self.assertTrue(generated.isdisjoint(scored.keys[2:]))

    def test_empty_prefix_and_identical_tails(self):
        load = parse_workload(dict(PC90_WORKLOAD, input_len=257, repeat_rate=1, prefix_test=True))
        self.assertEqual(prefix_warmup(load, 128, include_tail=True)[0], synthetic_trace(load, 3, 3)[0])
        self.assertEqual(prefix_warmup(dict(load, shared_tokens=0), 128), ())
        self.assertEqual(prefix_warmup(dict(load, prefix_test=False), 128), ())
        with self.assertRaisesRegex(ValueError, "规模"):
            prefix_warmup(dict(load, dp=10**9), 128)


class WarmupPhaseTests(TestCase):
    def test_evictions_survive_but_warmup_reads_and_writes_are_unscored(self):
        a, b = Request(1, 3, (1,)), Request(2, 3, (2,))
        pool = Dram(2, high_pct=75, low_pct=50)
        m, rows = run_trace((a,), FullPolicy(2, 1, 1), 2, pool, detail=True,
                            hbm_enabled=False, warmup=(a, a, b))
        w = m["warmup"]
        self.assertEqual((w["writes"], w["evictions"], w["used_bytes"]), (2, 1, 1))
        self.assertEqual((pool.reads, m["reads"], m["read_bytes"]), (1, 0, 0))
        self.assertEqual((m["tokens"], m["writes"], m["evictions"], m["evicted_bytes"]), (3, 1, 1, 1))
        self.assertEqual((rows[0]["request"], rows[0]["cause"]), (1, "evicted"))

    def test_warmup_write_failure_remains_ineligible_despite_local_hit(self):
        q = Request(1, 3, (1,))

        def evaluate(capacity, occupied, detail):
            return run_trace((q,), FullPolicy(2, 2**31, 1), 2, Dram(capacity),
                             warmup=(q,), detail=detail)

        report = scan(evaluate, {"current_gib": 1}, settings({"max_gib": 1}), work_per_run=2)
        m = report["current"]
        self.assertEqual((m["warmup"]["failures"], m["failures"], m["hbm_tokens"]), (1, 0, 2))
        self.assertFalse(m["feasible"])

    def test_aligned_prompt_requires_logits_and_warm_prefix_needs_live_state(self):
        q = Request(1, 256, (0, 1))
        m, _ = run_trace((q,), FullPolicy(128, 1, 4), 2, Dram(None), hbm_enabled=False, warmup=(q,))
        self.assertEqual(m["external_tokens"], 128)
        policy = CheckpointPolicy(128, 1, 4, (1,))
        required = policy.required_slots(q, warm_start=True)
        m, _ = run_trace((q,), policy, required, Dram(None), warmup=(Request(1, 128, (0,)),))
        self.assertEqual((required, m["peak_slots"], m["hbm_tokens"]), (4, 4, 128))


class FlashPC90Tests(TestCase):
    def test_cold_and_warm_shared_checkpoints(self):
        for groups in (1, 32):
            for enabled in (False, True):
                with self.subTest(groups=groups, enabled=enabled):
                    report = plan(flash(groups, enabled))
                    r = report["replay"]
                    ref, rows = r["reference"], r["trace"]
                    hits, blocks = (128, 65) if enabled else (128 - groups, 64)
                    self.assertEqual((len(rows), rows[0]["request"], ref["tokens"]), (128, 1, 128 * 131072))
                    self.assertEqual(ref["external_tokens"], hits * blocks * 1792)
                    self.assertEqual(ref["peak_bytes"], report["allocation"]["allocated_bytes"])
                    self.assertEqual(r["ceiling"]["rate"], hits * blocks * 1792 / (128 * 131072))
                    self.assertEqual(ref["hit_distribution"][-1],
                                     dict(requests=hits, hbm_tokens=0, external_tokens=blocks * 1792))
                    self.assertEqual(sum(x["requests"] for x in ref["hit_distribution"]), 128)
                    for k in ("reads", "writes", "evictions", "failures", "external_tokens", "write_bytes"):
                        self.assertEqual(ref[k], sum(row[k] for row in rows))
                    if enabled:
                        w = ref["warmup"]
                        self.assertEqual((w["requests"], w["tokens"], w["writes"]),
                                         (groups, groups * 117964, groups * (65 + 17 * 4)))
                        self.assertEqual(rows[0]["save_points"], [69, 73])
                        self.assertEqual(ref["peak_bytes"], w["used_bytes"] + ref["write_bytes"])
                    else:
                        self.assertNotIn("warmup", ref)
                        self.assertEqual(rows[0]["save_points"][-4:], [64, 68, 72, 73])

    def test_capacity_steps_bracketing_the_full_hit_rate(self):
        # Adjacent integer-GiB samples from the four exhaustive scans.
        for groups, enabled, gib in ((1, False, 6), (1, True, 6), (32, False, 204), (32, True, 203)):
            with self.subTest(groups=groups, enabled=enabled):
                scenario = flash(groups, enabled, gib=gib)
                hits, blocks = (128, 65) if enabled else (128 - groups, 64)
                target = hits * blocks * 1792 * 100 / (128 * 131072)
                scenario["replay"].update(min_gib=gib - 1, external_target_pct=target)
                r = plan(scenario)["replay"]
                self.assertEqual([p["meets"] for p in r["points"]], [False, True])
                self.assertEqual(r["selected_gib"], gib)

    def test_finite_pool_cannot_assume_warm_prefixes_survive(self):
        r = plan(flash(32, True, gib=128))["replay"]
        self.assertGreater(r["current"]["warmup"]["evictions"], 0)
        self.assertEqual(r["current"]["external_tokens"], 0)
        self.assertGreater(r["reference"]["external_tokens"], 0)

    def test_hbm_and_cache_identity_are_independent_of_scoring(self):
        cache = ReplayCache()
        scenario = flash(1, True, hbm=True)
        r = plan(scenario, replay_cache=cache)["replay"]
        self.assertEqual(r["reference"]["hbm_tokens"], 128 * 65 * 1792)
        self.assertEqual(r["reference"]["external_tokens"], 0)
        scenario["replay"]["external_target_pct"] = 85
        with patch("kvpool_advisor.replay_planner.run_trace", side_effect=AssertionError):
            cached = plan(scenario, replay_cache=cache, cache_only=True)["replay"]
            self.assertEqual(cached["trace"], r["trace"])
            for changes in ({"prefix_test": False}, {"prefix_test": True, "dp": 2}):
                scenario["workload"].update(changes)
                with self.assertRaises(CacheMiss):
                    plan(scenario, replay_cache=cache, cache_only=True)

    def test_large_dp_refused_before_generating_warmup(self):
        scenario = flash(32, True)
        scenario["workload"]["dp"] = 250
        with patch("kvpool_advisor.replay_planner.prefix_warmup", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "规模"):
                plan(scenario)
