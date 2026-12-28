"""Scheduler invariants and manually checkable single-P examples."""

import unittest

from kvpool_advisor.concurrent import required_slots, run_concurrent
from kvpool_advisor.replay_policy import CheckpointPolicy, FullPolicy
from kvpool_advisor.scheduled_dram import ScheduledDram
from kvpool_advisor.trace import Request, prefix_warmup, synthetic_trace


def pc90(groups, gib, *, detail=True, warm=True, hbm=False):
    load = dict(prefix_test=warm, data_num=128, input_len=131072, shared_tokens=117964,
                prefix_num=groups, prefix_groups=groups)
    policy = CheckpointPolicy(1792, 45_416_448, 4, (115_642_368,), state_widths=(3,))
    return run_concurrent(
        synthetic_trace(load, 73, 65), policy, 1024, ScheduledDram(gib << 30),
        budget=8192, concurrency=32, detail=detail, hbm_enabled=hbm,
        warmup=prefix_warmup(load, 1792) if warm else None, warm_concurrency=groups)


class SchedulerTests(unittest.TestCase):
    def test_pc90_dynamic_checkpoints_and_first_miss(self):
        metrics, rows = pc90(32, 128)
        schedule = rows[0]["schedule"]
        warm = schedule["warmup_rows"]
        self.assertEqual(warm[0]["save_points"], [*range(4, 65, 4), 65])
        self.assertEqual(warm[1]["save_points"], [3, *range(6, 63, 4), 65])
        self.assertEqual(warm[2]["save_points"], [1, *range(4, 65, 4), 65])
        self.assertEqual(metrics["warmup"]["tokens"], 32 * 117964)
        self.assertEqual(metrics["warmup"]["writes"], 32 * (65 + 17) + 15)
        self.assertEqual(metrics["warmup"]["evictions"], 684)
        self.assertEqual(metrics["evictions"], 11_693)
        self.assertEqual(metrics["tokens"], 128 * 131072)
        self.assertEqual(metrics["external_tokens"], 0)
        self.assertEqual(metrics["failures"], 0)
        self.assertEqual(metrics["steps"], 128 * 73 // 4 + 1)
        self.assertEqual(rows[0]["finish_step"], 20)
        self.assertEqual((rows[1]["probe_step"], rows[1]["admit_step"]), (1, 19))
        self.assertEqual(rows[2]["probe_step"], 19)
        self.assertEqual(rows[32]["arrive_step"], 21)
        r10 = rows[9]
        self.assertEqual((r10["lost_phase"], r10["lost_step"]), ("R", 21))
        self.assertEqual((r10["probe_step"], r10["admit_step"], r10["finish_step"]), (147, 165, 184))
        self.assertEqual(r10["cause"], "evicted")
        self.assertIn(10, next(s[4] for s in schedule["steps"] if s[:2] == ["R", r10["lost_step"]]))
        for phase, requests, counters in (("W", warm, metrics["warmup"]), ("R", rows, metrics)):
            steps = [s for s in schedule["steps"] if s[0] == phase]
            events = [e for e in schedule["eviction_events"] if e["phase"] == phase]
            self.assertEqual(len(events), counters["eviction_rounds"])
            self.assertEqual(sum(e["target"] for e in events), counters["eviction_target"])
            self.assertEqual(sum(e["evicted"] for e in events), counters["evictions"])
            self.assertEqual(sum(e["freed_bytes"] for e in events), counters["evicted_bytes"])
            self.assertTrue(all(e["before_bytes"] - e["after_bytes"] == e["freed_bytes"] for e in events))
            self.assertEqual(len(steps), counters["steps"])
            self.assertTrue(all(0 < s[5] <= 8192 and s[6] + s[7] <= 32 for s in steps))
            self.assertEqual(sum(s[5] for s in steps), counters["computed_tokens"])
            self.assertEqual(sum(s[3] for s in steps), counters["evictions"])
            self.assertEqual(sum(s[8][1] - s[8][0] + 1 for s in steps if s[8][0]), counters["probes"])
            self.assertTrue(all(sum(t for _, t in s[8][2]) == s[5] for s in steps))
            for i, key in enumerate(("reads", "writes", "writes", "failures"), start=3):
                self.assertEqual(sum(s[8][i] for s in steps), counters[key])
        self.assertEqual(steps[0][8], [1, 2, [[1, 7168]], 0, 5, 0, 0])
        self.assertEqual(steps[18][8][:3], [2, 3, [[1, 1792], [2, 5376]]])
        for phase, requests, counters in (("W", warm, metrics["warmup"]), ("R", rows, metrics)):
            for k in ("evictions", "writes", "reads", "failures", "write_bytes", "read_bytes",
                      "computed_tokens", "external_tokens", "hbm_tokens", "probes", "matched_tokens"):
                self.assertEqual(sum(q[k] for q in requests), counters[k], (phase, k))
        self.assertEqual(pc90(32, 128, detail=False), (metrics, []))

    def test_pc90_warm_prefix_loads_one_state_and_retries_do_not_overcount(self):
        m, rows = pc90(1, 128)
        self.assertEqual(m["external_tokens"], 128 * 65 * 1792)
        self.assertEqual(m["reads"], 128 * 66)
        self.assertEqual(m["matched_tokens"], m["external_tokens"])
        self.assertGreater(m["probes"], m["requests"])
        self.assertEqual(rows[0]["save_points"], [69, 73])
        local, _ = pc90(1, 128, hbm=True)
        self.assertEqual(local["hbm_tokens"], m["external_tokens"])
        self.assertEqual(local["external_tokens"], 0)

    def test_same_step_not_visible_then_publication_visible(self):
        req = Request(1, 5, (1,))
        for local in (True, False):
            m, rows = run_concurrent((req,) * 3, FullPolicy(4, 1, 4), 12, ScheduledDram(None),
                                     budget=16, concurrency=2, detail=True, hbm_enabled=local)
            self.assertEqual([r["restored_blocks"] for r in rows], [0, 0, 1])
            self.assertEqual([r["admit_step"] for r in rows], [1, 1, 2])
            self.assertEqual(m["writes"], 1)
            self.assertEqual(m["hbm_tokens"], 4 if local else 0)
            self.assertEqual(m["external_tokens"], 0 if local else 4)

    def test_aggregate_slot_pressure_even_with_reuse_disabled(self):
        req = Request(1, 8, (1, 2))
        policy = CheckpointPolicy(4, 1, 8, (1,), state_widths=(3,))
        slots = required_slots(policy, req)
        self.assertEqual(slots, 8)
        self.assertEqual(required_slots(policy, Request(1, 8, ()), full_count=2), slots)
        with self.assertRaisesRegex(ValueError, "HBM"):
            run_concurrent((req,), policy, slots - 1, ScheduledDram(None), budget=32, concurrency=2)
        m, rows = run_concurrent((req,) * 2, policy, slots, ScheduledDram(None),
                                 budget=32, concurrency=2, detail=True, hbm_enabled=False)
        self.assertEqual([r["admit_step"] for r in rows], [1, 2])
        self.assertEqual(m["peak_reserved_slots"], slots)

    def test_worker_reads_after_both_probes_and_before_batch(self):
        events = []

        class Store(ScheduledDram):
            def promote(self, keys):
                events.append("probe")
                super().promote(keys)

            def read(self, key):
                events.append("read")
                return super().read(key)

            def begin_batch(self):
                events.append("batch")
                super().begin_batch()

        store = Store(None)
        store.put(1, 1)
        reqs = Request(1, 9, (1, 2)), Request(1, 9, (1, 3))
        m, _ = run_concurrent(reqs, FullPolicy(4, 1, 4), 8, store, budget=16, concurrency=2)
        self.assertEqual(events[:5], ["probe", "probe", "read", "read", "batch"])
        self.assertEqual((m["reads"], m["writes"]), (2, 2))
        self.assertFalse(store.unpin(1))

    def test_failed_get_preserves_admission_metric_and_recomputes(self):
        class Failed(ScheduledDram):
            def read(self, key):
                return False

        pool = Failed(None)
        pool.put(1, 1)
        m, rows = run_concurrent((Request(1, 9, (1, 2)),), FullPolicy(4, 1, 1), 8, pool,
                                 budget=4, concurrency=1, detail=True)
        self.assertEqual(rows[0]["cause"], "load_failed")
        self.assertEqual((m["matched_tokens"], m["external_tokens"], m["computed_tokens"]), (4, 0, 9))
        self.assertEqual(sum(s[5] for s in rows[0]["schedule"]["steps"]), 9)

    def test_batch_watermark_per_request_and_group_with_deduplication(self):
        snapshots = []

        class Store(ScheduledDram):
            def begin_batch(self):
                snapshots.append(self.used_bytes)
                return super().begin_batch()

        pool = Store(20, high_pct=37.5, low_pct=25)
        reqs = tuple(Request(k, 4, (k,)) for k in (1, 2, 3, 3))
        policy = CheckpointPolicy(4, 3, 4, (1, 1))
        m, rows = run_concurrent(reqs, policy, 20, pool, budget=16, concurrency=4, detail=True)
        # Request two triggers at 8/20 bytes. Request four duplicates three's
        # pending set. Of nine keys, floor(9 * (40 - 25) / 37.5) = 3 are evicted.
        # The idle pass at 10/20 removes four more, charged to the last writer.
        self.assertEqual(snapshots, [0, 3, 4, 5, 8, 9, 10, 13, 14, 10])
        self.assertEqual([r["evictions"] for r in rows], [0, 3, 4, 0])
        self.assertEqual(m["writes"], 9)
        self.assertEqual((m["evictions"], m["evicted_bytes"], m["used_bytes"]), (7, 13, 2))
        self.assertEqual(rows[0]["schedule"]["steps"][0][2:5], [2, 7, [1, 2, 3]])

    def test_read_leases_limit_one_pass_without_reclaiming_on_release(self):
        pool = ScheduledDram(100, 75, 25)
        for key in range(1, 5):
            pool.put(key, 20)
        writer = Request(1, 21, (1, 2, 3, 4, 5))
        reader = Request(1, 17, (1, 2, 3, 4))
        m, rows = run_concurrent((writer, reader, reader), FullPolicy(4, 20, 4), 8, pool,
                                 budget=8, concurrency=1, hbm_enabled=False, detail=True)
        # At step 2 the four read leases protect the prefix. Only the newly
        # published fifth key can be evicted. Both readers still hit all four.
        self.assertEqual([r["external_tokens"] for r in rows], [16, 16, 16])
        self.assertEqual((m["eviction_target"], m["evictions"], m["eviction_shortfall"]), (5, 3, 2))
        self.assertFalse(m["blocked"])
        schedule = rows[0]["schedule"]
        self.assertEqual(schedule["eviction_event_count"], 2)
        self.assertEqual([(e["step"], e["idle"], e["keys"], e["target"], e["evicted"])
                          for e in schedule["eviction_events"]],
                         [(2, False, 5, 3, 1), (3, True, 4, 2, 2)])

    def test_unaligned_full_layout_and_dense_state_policy(self):
        req = Request(1, 13, (1, 2, 3))
        m, rows = run_concurrent((req,), FullPolicy(4, 1, 1), 12,
                                 ScheduledDram(None), budget=7, concurrency=1, detail=True)
        self.assertEqual(m["writes"], 3)
        self.assertEqual([s[5] for s in rows[0]["schedule"]["steps"]], [7, 6])
        m, rows = run_concurrent((req,), CheckpointPolicy(4, 1, 3, (2, 1), mode="dense"),
                                 12, ScheduledDram(None), budget=12, concurrency=1, detail=True)
        self.assertEqual(m["writes"], 9)
        self.assertEqual(rows[0]["save_points"], [1, 2, 3])

    def test_idle_pressure_can_survive_warmup_into_a_read_only_phase(self):
        req = Request(1, 17, (1, 2, 3, 4))
        pool = ScheduledDram(100, 80, 50, occupied_bytes=78)
        metrics, rows = run_concurrent((req,), FullPolicy(4, 5, 4), 8, pool,
                                       budget=20, concurrency=1, detail=True, warmup=(req,))
        self.assertEqual((metrics["writes"], metrics["evictions"]), (0, 1))
        self.assertEqual(rows[0]["evictions"], 1)
        self.assertEqual(rows[0]["schedule"]["warmup_rows"][0]["evictions"],
                         metrics["warmup"]["evictions"])

    def test_last_idle_reclaim_counted_in_phase_and_request(self):
        req = Request(1, 9, (1, 2))
        policy = CheckpointPolicy(4, 3, 2, (2,))
        pool = ScheduledDram(10, high_pct=75, low_pct=60)
        m, rows = run_concurrent((req,), policy, 8, pool, budget=8, concurrency=1, detail=True)
        self.assertEqual((m["evictions"], rows[0]["evictions"]), (1, 1))
        self.assertEqual(m["used_bytes"], 5)


if __name__ == "__main__":
    unittest.main()
