"""Shards are independent eviction objects but atomic recovery units."""

import unittest

from kvpool_advisor.mooncake_store import MooncakeStore
from kvpool_advisor.replay_policy import CheckpointPolicy, FullPolicy
from kvpool_advisor.scheduled_dram import MemCache
from kvpool_advisor.sharded_pool import ShardedPool
from kvpool_advisor.trace import Request


class ShardedPoolTests(unittest.TestCase):
    def test_partial_prefix_stops_and_restores_only_missing_shard(self):
        for backend in (MemCache, MooncakeStore):
            with self.subTest(backend=backend):
                store = backend(None)
                pool = ShardedPool(store, ((10, 20),))
                req = Request(1, 31, (1, 2, 3))
                policy = FullPolicy(10, 30, 2)
                _, fresh = pool.reserve_batch(req.keys, 30)
                self.assertEqual(fresh, [(1, 0), (2, 0), (3, 0), (1, 1), (2, 1), (3, 1)])
                self.assertEqual(pool.pending_bytes(fresh), 90)
                self.assertEqual(pool.reason(1), "pending")
                self.assertNotIn(1, pool)
                store.cancel((2, 1))
                pool.publish()
                self.assertEqual(policy.match(req, pool).boundary.end, 1)
                self.assertEqual(policy.partial_gap(req, pool, policy.match(req, pool)),
                                 dict(block=2, group=0, ready=1, total=2))
                self.assertIn(3, pool)
                self.assertFalse(pool.read(2))
                self.assertFalse(pool.pin(2))
                self.assertEqual(pool.reads, 0)
                self.assertEqual(pool.read_bytes, 0)
                self.assertFalse(store.unpin((2, 0)))
                _, new = pool.reserve_batch(req.keys, 30)
                self.assertEqual(new, [(2, 1)])
                self.assertEqual(pool.pending_bytes(new), 20)
                pool.publish()
                self.assertEqual(policy.match(req, pool).boundary.end, 3)
                self.assertEqual(pool.writes, 6)
                self.assertEqual(pool.write_bytes, 90)
                self.assertIsNone(pool.reserve_batch(req.keys, 30))
                self.assertTrue(pool.read(2))
                self.assertEqual((pool.reads, pool.read_bytes), (2, 30))

    def test_missing_checkpoint_piece_falls_back_to_prior_complete_endpoint(self):
        policy = CheckpointPolicy(10, 8, 2, state_bytes=(20, 30))
        pool = ShardedPool(MemCache(None), ((4, 4), (10, 10), (10, 10, 10)))
        req = Request(1, 41, (1, 2, 3, 4))
        pool.reserve_batch(req.keys, 8)
        for i, size in enumerate(policy.state_bytes):
            pool.reserve_batch(((2, i), (4, i)), size)
        pool.backend.cancel(((4, 1), 2))
        pool.publish()
        match = policy.match(req, pool)
        self.assertEqual(match.full, 4)
        self.assertEqual(match.boundary.end, 2)
        self.assertEqual(policy.partial_gap(req, pool, match),
                         dict(block=4, group=2, ready=2, total=3))
        self.assertEqual(match.boundary.states, ((2, 0), (2, 1)))
        self.assertEqual(pool.reserve_batch(((4, 1),), 30)[1], [((4, 1), 2)])
        pool.publish()
        self.assertEqual(policy.match(req, pool).boundary.end, 4)

    def test_eviction_of_one_piece_invalidates_whole_block_and_keeps_other_bytes(self):
        for backend in (MemCache, MooncakeStore):
            with self.subTest(backend=backend):
                pool = ShardedPool(backend(42), ((10, 10),))
                pool.reserve_batch((1, 2), 20)
                pool.publish()
                self.assertTrue(pool.pin(1))
                evicted = pool.advance(finish=True)
                self.assertEqual(evicted, [(2, 0)])
                self.assertEqual(pool.used_bytes, 30)
                self.assertIn(1, pool)
                self.assertNotIn(2, pool)
                self.assertIn((2, 1), pool.backend)
                self.assertEqual(pool.reason(2), "evicted")
                self.assertTrue(pool.unpin(1))
                self.assertEqual(pool.reserve_batch((2,), 20)[1], [(2, 0)])
                pool.publish()
                self.assertIn(2, pool)
                self.assertEqual(pool.used_bytes, 40)

    def test_failed_second_piece_is_not_a_hit(self):
        for backend in (MemCache, MooncakeStore):
            with self.subTest(backend=backend):
                pool = ShardedPool(backend(15), ((9, 7),))
                pool.reserve_batch((5,), 16)
                pool.publish()
                self.assertEqual((pool.failures, pool.failed_bytes), (1, 7))
                self.assertEqual(pool.reason(5), "failed")
                self.assertEqual(pool.used_bytes, 9)
                self.assertFalse(pool.read(5))
                self.assertEqual((pool.reads, pool.read_bytes), (0, 0))

    def test_repeated_probe_uses_live_contents(self):
        pool = ShardedPool(MemCache(42), ((10, 10),))
        candidates = (1,)
        pool.promote(candidates)
        pool.reserve_batch((1, 2), 20)
        pool.publish()
        pool.promote(candidates)
        self.assertEqual(pool.advance(finish=True), [(2, 0)])
        self.assertIn(1, pool)
        self.assertEqual(pool.reads, 0)
