"""MemCache single-medium model. See docs/review/v1.3-memcache.md."""

from collections.abc import Hashable, Iterable
from fractions import Fraction

from .pool_backend import ReplayPool


class MemCache(ReplayPool):
    """One asynchronous task, a byte watermark and a key-count eviction quota.

    The scheduler supplies the clock. Model a global LRU of logical keys,
    approximating the sharded object lists of the metadata service.
    """

    def __init__(self, capacity_bytes: int | None, high_pct: float = 90,
                 low_pct: float = 80, occupied_bytes: int = 0):
        super().__init__(capacity_bytes, occupied_bytes)
        if (type(high_pct) not in (float, int) or type(low_pct) not in (float, int)
                or not 0 <= low_pct < high_pct <= 100):
            raise ValueError("DRAM 高低水线应满足 0 ≤ 低线 < 高线 ≤ 100")
        # The source uses whole percentages. Keep decimal inputs exact for
        # sensitivity studies, but always floor the observed percentage.
        self._high_pct = Fraction(str(high_pct))
        self._low_pct = Fraction(str(low_pct))
        self._trigger_pct: int | None = None
        if capacity_bytes is not None:
            self._high = capacity_bytes * self._high_pct // 100
            # A permanently excessive background is a structural constraint.
            # Finishing above the low mark is normal, even without leases.
            self.blocked = occupied_bytes > self._high

    def touch(self, key: Hashable) -> None:
        self._lru.move_to_end(key)

    def promote(self, keys: Iterable[Hashable]) -> None:
        """BatchExist refreshes all resident candidates, even past a gap."""
        lru = self._lru
        for key in keys:
            if key in lru:
                lru.move_to_end(key)

    def reserve(self, key: Hashable, size: int) -> bool:
        """A duplicate save checks existence and refreshes recency."""
        allocated = super().reserve(key, size)
        if not allocated and key in self._lru:
            self.touch(key)
        return allocated

    def begin_batch(self) -> bool:
        # GetNeedEvictList snapshots the current usage, excluding the
        # requested allocation. Never replace a snapshot already in flight.
        if (self._trigger_pct is None and self.capacity_bytes is not None
                and self.used_bytes > self._high):
            self._trigger_pct = self.used_bytes * 100 // self.capacity_bytes
            return True
        return False

    def _quota(self, pct: int, count: int) -> int:
        # mmc_meta_container_sharded_lru.cpp: EvictMedia uses the census
        # at execution, including protected objects. No byte stop condition.
        if not count or pct <= self._low_pct:
            return 0
        return max(1, min(count, count * (pct - self._low_pct) // self._high_pct))

    def advance(self, *, finish: bool = False) -> list[Hashable]:
        """One queued pass. Model one idle check at the phase boundary."""
        if finish:
            self.begin_batch()
        self.last_eviction = None
        pct = self._trigger_pct
        if pct is None:
            return []
        self._trigger_pct = None
        count = len(self._lru) + len(self._pending)
        target = self._quota(pct, count)
        if not target:
            return []
        before = self.used_bytes
        removed = []
        skipped = 0
        # Traverse only once. A live read lease or uncommitted reservation
        # cannot satisfy the quota. Unpinning never resumes this pass.
        for key in self._lru:
            if key in self._refs:
                skipped += 1
                continue
            removed.append(key)
            if len(removed) == target:
                break
        if len(removed) < target:
            skipped += len(self._pending)
        for key in removed:
            self.used_bytes -= self._lru.pop(key)
            self._missing[key] = "evicted"
        freed = before - self.used_bytes
        self.evictions += len(removed)
        self.evicted_bytes += freed
        self.eviction_rounds += 1
        self.eviction_target += target
        self.eviction_shortfall += target - len(removed)
        self.last_eviction = dict(trigger_pct=pct, keys=count, target=target,
                                  evicted=len(removed), skipped=skipped, freed_bytes=freed,
                                  before_bytes=before, after_bytes=self.used_bytes)
        return removed


# Preserve imports used by V1.2 replay experiments.
ScheduledDram = MemCache
