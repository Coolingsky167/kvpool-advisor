"""Single-namespace, single-replica Mooncake Store DRAM simulation.

Source baseline kvcache-ai/Mooncake 1c39085e, mooncake-store:
  include/types.h, src/master_service.cpp (EvictionThreadFunc, BatchEvict,
  BatchExistKey, PutStart, FinishWritePublicationLocked),
  src/eviction/evictor.cpp (Aim), src/metadata/lease_eviction_index.cpp.

The replay clock is a sequence of scheduler boundaries, not wall time.
"""

from collections.abc import Hashable, Iterable
from fractions import Fraction
from math import ceil

from .pool_backend import ReplayPool


MOONCAKE_EVICTION_PCT = 5


class MooncakeStore(ReplayPool):
    """Check pressure after publication, evict by approximate lease deadline.

    A read lease protects the current interval, including its eviction pass.
    The real default is 10 s. Without request times we cannot convert this to
    a number of scheduler steps. A new publication gets a zero-length lease.
    """

    def __init__(self, capacity_bytes: int | None, high_pct: float = 90,
                 low_pct: float = 0, occupied_bytes: int = 0, *,
                 mooncake_eviction_pct: float = MOONCAKE_EVICTION_PCT):
        # low_pct is the unused MemCache argument in the shared factory.
        super().__init__(capacity_bytes, occupied_bytes)
        if type(high_pct) not in (float, int) or not 0 < high_pct <= 100:
            raise ValueError("Mooncake Store 高水位应大于 0% 且不超过 100%")
        if (type(mooncake_eviction_pct) not in (float, int)
                or not 0 < mooncake_eviction_pct <= 100):
            raise ValueError("Mooncake Store 基础驱逐比例应大于 0% 且不超过 100%")
        self._high_pct = Fraction(str(high_pct))
        self._eviction_pct = Fraction(str(mooncake_eviction_pct))
        self._allocation_pressure = False
        # Stable order for renewals with the same logical expiry tick.
        self._renewed: dict[Hashable, None] = {}
        if capacity_bytes is not None:
            self._high = capacity_bytes * self._high_pct // 100
            self.blocked = occupied_bytes > self._high

    def touch(self, key: Hashable) -> None:
        if key in self._lru:
            self._renewed[key] = None

    def promote(self, keys: Iterable[Hashable]) -> None:
        # BatchExistKey grants a read lease to each existing key in the batch.
        for key in keys:
            self.touch(key)

    def reserve(self, key: Hashable, size: int) -> bool:
        allocated = super().reserve(key, size)
        if not allocated:
            if key in self._lru:
                self.touch(key)
            elif key not in self._pending:
                # The failed PUT stays failed, reclamation is asynchronous.
                self._allocation_pressure = True
        return allocated

    def _pressured(self) -> bool:
        return (self.capacity_bytes is not None
                and (self.used_bytes > self._high or self._allocation_pressure))

    def begin_batch(self) -> bool:
        return self._pressured()

    def reserve_batch(self, keys: Iterable[Hashable], size: int):
        # Attribute a newly triggered sweep to the batch that crossed the
        # threshold. The quota itself uses usage at the next clock boundary.
        result = super().reserve_batch(keys, size)
        if result is None:
            return None
        already_pressured, fresh = result
        return not already_pressured and self._pressured(), fresh

    def advance(self, *, finish: bool = False) -> list[Hashable]:
        self.last_eviction = None
        removed = []
        if self._pressured() and self._lru:
            removed = self._sweep()
        # Keep the pressure signal if the master found indexed objects but
        # all were protected (BatchEvict). Wall-time backoff is not modeled.
        if removed or not self._lru:
            self._allocation_pressure = False
        # Renewed keys expire after this boundary's new zero-lease PUTs.
        # Preserve the order of already eligible keys across sweeps.
        for key in self._renewed:
            self._lru.move_to_end(key)
        self._renewed.clear()
        return removed

    def _sweep(self) -> list[Hashable]:
        # Only completed objects enter the lease index. Pending writes count
        # towards bytes in use, never towards the number of filed objects.
        count = len(self._lru)
        before = self.used_bytes
        pct = Fraction(100 * before, self.capacity_bytes)
        ratio_pct = self._eviction_pct + max(0, pct - self._high_pct)
        target = min(count, ceil(count * ratio_pct / 100))
        skipped = 0
        removed = []
        for key in self._lru:
            if key in self._refs or key in self._renewed:
                skipped += 1
                continue
            removed.append(key)
            if len(removed) == target:
                break
        for key in removed:
            self.used_bytes -= self._lru.pop(key)
            self._missing[key] = "evicted"
        freed = before - self.used_bytes
        self.evictions += len(removed)
        self.evicted_bytes += freed
        self.eviction_rounds += 1
        self.eviction_target += target
        self.eviction_shortfall += target - len(removed)
        self.last_eviction = dict(trigger_pct=float(pct), keys=count, target=target,
                                  evicted=len(removed), skipped=skipped, freed_bytes=freed,
                                  before_bytes=before, after_bytes=self.used_bytes)
        return removed
