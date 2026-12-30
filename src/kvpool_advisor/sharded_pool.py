"""Logical group interface over a backend containing individual physical keys."""
from __future__ import annotations

from .pool_backend import ReplayPool


def shard_sizes(groups):
    """The ordinal of a shard is stable across all requests and capacities."""
    return tuple(tuple(piece["aligned_key_bytes"] for piece in group["pieces"]
                       for _ in range(piece["writers"])) for group in groups)


def placeholder_shards(groups):
    """Pairs of group and shard ordinals in the same order as shard_sizes."""
    return frozenset((g, i) for g, group in enumerate(groups)
                     for i, part in enumerate(p for p in group["pieces"] for _ in range(p["writers"]))
                     if part.get("placeholder"))


class ShardedPool:
    """The scheduler operates on a prefix id or (prefix id, state group).

    The underlying pool receives (logical key, shard ordinal). Allocation,
    eviction and counters stay physical. Matching never consumes a subset.
    """

    def __init__(self, backend: ReplayPool, sizes: tuple[tuple[int, ...], ...], *, placeholders=()):
        self.backend = backend
        self.sizes = sizes
        self.ordinals = tuple(range(len(group)) for group in sizes)
        self._last_candidates = None
        self._expanded = ()
        self.placeholders = placeholders
        self.placeholder_keys = self.placeholder_bytes = 0

    def __getattr__(self, name):
        return getattr(self.backend, name)

    @staticmethod
    def logical_key(physical):
        return physical[0]

    @staticmethod
    def _index(key):
        return 0 if isinstance(key, int) else key[1] + 1

    def __contains__(self, key):
        pool = self.backend
        for i in self.ordinals[self._index(key)]:
            if (key, i) not in pool:
                return False
        return True

    def reason(self, key):
        reasons = {self.backend.reason((key, i)) for i in self.ordinals[self._index(key)]}
        return next(r for r in ("failed", "evicted", "pending", "cold", "resident") if r in reasons)

    def coverage(self, key):
        """Read-only probe for explaining a partial miss, without renewing leases."""
        ranks = self.ordinals[self._index(key)]
        return sum((key, i) in self.backend for i in ranks), len(ranks)

    def promote(self, keys):
        # The FCFS head may be probed on every chunk of its predecessor.
        # Reuse just its immutable key list. Residency and leases are always
        # checked afresh after writes or evictions between those probes.
        if keys is not self._last_candidates:
            self._expanded = tuple((key, i) for key in keys for i in self.ordinals[self._index(key)])
            self._last_candidates = keys
        self.backend.promote(self._expanded)

    def read(self, key):
        if key not in self:
            self.backend.read_misses += 1
            return False
        for i in self.ordinals[self._index(key)]:
            self.backend.read((key, i))
        return True

    def pin(self, key):
        if key not in self:
            return False
        for i in self.ordinals[self._index(key)]:
            self.backend.pin((key, i))
        return True

    def unpin(self, key):
        released = True
        for i in self.ordinals[self._index(key)]:
            released &= self.backend.unpin((key, i))
        return released

    def reserve_batch(self, keys, size):
        """Each writer submits its slice of the same group as a separate batch."""
        keys = tuple(keys)
        if not keys:
            return None
        group = self._index(keys[0])
        fresh, queued = [], None
        for i, shard_bytes in enumerate(self.sizes[group]):
            batch = self.backend.reserve_batch(((key, i) for key in keys), shard_bytes)
            if batch is not None:
                trigger, accepted = batch
                queued = bool(queued or trigger)
                fresh.extend(accepted)
                if self.placeholders and (group, i) in self.placeholders:
                    self.placeholder_keys += len(accepted)
                    self.placeholder_bytes += len(accepted) * shard_bytes
        return None if queued is None else (queued, fresh)
