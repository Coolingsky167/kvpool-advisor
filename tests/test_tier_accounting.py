"""Independent Full queue reference and static/dynamic hybrid cross-checks."""

import unittest

from kvpool_advisor.dram import Dram
from kvpool_advisor.policy import plan_objects
from kvpool_advisor.replay import run_trace
from kvpool_advisor.replay_policy import CheckpointPolicy, FullPolicy
from kvpool_advisor.trace import Request, synthetic_trace
from kvpool_advisor.workload import PC90_WORKLOAD, parse_workload


def slow_trace(requests, slots, capacity):
    """Model each queue as a list. Unit-sized keys and one private partial page.

    All requests have eight full blocks and a partial tail. During prefill
    the local prefix is pinned, so at most slots - 9 old pages can survive.
    Every full block is released in reverse order. The DRAM list goes
    from oldest to newest, with at most three distinct keys per batch.
    """
    idle, dram = [], []

    def pressure():
        if 10 * len(dram) > 9 * capacity:
            return 100 * len(dram) // capacity
        return None

    def evict(percent):
        if percent is None or not dram:
            return 0
        # At 90/80 the quota is always at most the number of keys.
        count = max(1, len(dram) * (percent - 80) // 90)
        del dram[:count]
        return count

    def refresh(key):
        dram.remove(key)
        dram.append(key)

    for number, req in enumerate(requests, 1):
        local = 0
        for key in req.keys:
            if key not in idle:
                break
            idle.remove(key)
            local += 1
        # The lookup touches all candidates, including keys beyond a gap.
        for key in req.keys[local:]:
            if key in dram:
                refresh(key)
        external = 0
        for key in req.keys[local:]:
            if key not in dram:
                break
            refresh(key)
            external += 1
        written = removed = failed = 0
        for start in range(local + external, len(req.keys), 3):
            batch = req.keys[start:start + 3]
            snapshot = pressure() if any(key not in dram for key in batch) else None
            pending = []
            for key in batch:
                if key in dram:
                    refresh(key)
                elif len(dram) + len(pending) == capacity:
                    failed += 1
                else:
                    pending.append(key)
            dram.extend(pending)
            written += len(pending)
            removed += evict(snapshot)
        if number == len(requests):
            removed += evict(pressure())
        del idle[:max(0, len(idle) + 9 - slots)]
        idle.extend(reversed(req.keys))
        yield (local * 4, external * 4, 33 - (local + external) * 4,
               external, written, removed, failed, len(dram))


class TierAccounting(unittest.TestCase):
    def test_unlimited_hybrid_writes_equal_deduplicated_static_keys(self):
        # With ample HBM all local branches remain recognizable. Vary
        # alignment, last-token treatment, shared fractions and chunk ends.
        tested = 0
        for length in range(1, 18):
            for shared in range(length + 1):
                for groups in (1, 3):
                    load = parse_workload(dict(PC90_WORKLOAD, input_len=length, data_num=7,
                                               prefix_num=groups, shared_tokens=shared))
                    for ahead in (0, 1):
                        layout = dict(block_size=2, full_key_bytes=5, state_group_bytes=[3],
                                      hash_lookahead=ahead)
                        batch = synthetic_trace(load, (length - ahead) // 2, max(0, shared - ahead) // 2)
                        for chunk in range(1, 6):
                            for mode in ("fixed", "junction", "dense"):
                                static = plan_objects(layout, load, dict(mode=mode, chunk_budget=chunk * 2,
                                                                         allow_no_branch=True))
                                policy = CheckpointPolicy(2, 5, chunk, state_bytes=(3,), mode=mode)
                                metrics, _ = run_trace(batch, policy, 256, Dram(None))
                                label = (length, shared, groups, ahead, chunk, mode)
                                self.assertEqual(metrics["writes"], static["full_keys"] + static["checkpoints"], label)
                                self.assertEqual(metrics["write_bytes"],
                                                 5 * static["full_keys"] + 3 * static["checkpoints"], label)
                                tested += 1
        self.assertEqual(tested, 10_200)

    def test_partial_hbm_followed_by_external_restore(self):
        columns = ("hbm_tokens", "external_tokens", "computed_tokens", "reads",
                   "writes", "evictions", "failures", "used_bytes")
        mixed = failures = cases = 0
        for groups in (1, 2, 3, 4):
            for shared in (0, 1, 5, 8):
                batch = tuple(Request(i % groups, 33, tuple(
                    (i % groups if j < shared else i + groups) * 8 + j for j in range(8)
                )) for i in range(19))
                for slots in (9, 12, 15, 17, 22, 28, 36):
                    for capacity in (10, 13, 19, 26, 40):
                        cases += 1
                        expected = list(slow_trace(batch, slots, capacity))
                        metrics, rows = run_trace(batch, FullPolicy(4, 1, 3), slots,
                                                  Dram(capacity), detail=True)
                        actual = [tuple(row[k] for k in columns) for row in rows]
                        self.assertEqual(actual, expected, (groups, shared, slots, capacity))
                        failed = sum(row["failures"] for row in rows)
                        self.assertEqual((metrics["failures"], metrics["failed_bytes"]), (failed, failed))
                        failures += failed
                        self.assertLessEqual(metrics["peak_slots"], slots)
                        self.assertEqual(metrics["used_bytes"],
                                         metrics["write_bytes"] - metrics["evicted_bytes"])
                        mixed += sum(h > 0 and e > 0 for h, e, *_ in actual)
        self.assertEqual(cases, 560)
        self.assertGreater(mixed, 0)
        self.assertGreater(failures, 0)
