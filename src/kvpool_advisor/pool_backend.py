"""Shared replay backend contract and byte accounting for opaque objects."""

from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Hashable, Iterable


class ReplayPool(ABC):
    """A session spans warmup and measurement. Schedulers own the clock.

    None capacity is the unbounded reference run. Only published objects
    are readable. Backends own probe effects, admission and eviction.
    """

    def __init__(self, capacity_bytes: int | None, occupied_bytes: int = 0):
        if capacity_bytes is not None and (type(capacity_bytes) is not int or capacity_bytes < 0):
            raise ValueError("DRAM 容量应为非负整数字节或 None")
        if (type(occupied_bytes) is not int or occupied_bytes < 0
                or capacity_bytes is not None and occupied_bytes > capacity_bytes):
            raise ValueError("DRAM 固定占用应为非负整数字节且不超过注册容量")
        self.capacity_bytes = capacity_bytes
        self.occupied_bytes = occupied_bytes
        self._lru: OrderedDict[Hashable, int] = OrderedDict()
        self._pending: dict[Hashable, int] = {}
        self._refs: dict[Hashable, int] = {}
        self._missing: dict[Hashable, str] = {}
        self.used_bytes = self.peak_bytes = occupied_bytes
        self.reads = self.read_bytes = self.read_misses = 0
        self.writes = self.write_bytes = 0
        self.failures = self.failed_bytes = 0
        self.evictions = self.evicted_bytes = 0
        self.blocked = False
        self.eviction_rounds = self.eviction_target = self.eviction_shortfall = 0
        self.last_eviction: dict | None = None

    def __contains__(self, key: Hashable) -> bool:
        """Probe without changing recency or read counters."""
        return key in self._lru

    def reason(self, key: Hashable) -> str:
        if key in self._lru:
            return "resident"
        if key in self._pending:
            return "pending"
        return self._missing.get(key, "cold")

    def read(self, key: Hashable) -> bool:
        """Simulate a completed read with no outstanding references."""
        size = self._lru.get(key)
        if size is None:
            self.read_misses += 1
            return False
        self.touch(key)
        self.reads += 1
        self.read_bytes += size
        return True

    def pin(self, key: Hashable) -> bool:
        """Protect an object across multiple events without recording a read."""
        if key not in self._lru:
            return False
        self._refs[key] = self._refs.get(key, 0) + 1
        return True

    def unpin(self, key: Hashable) -> bool:
        count = self._refs.get(key, 0)
        if not count:
            return False
        if count == 1:
            del self._refs[key]
        else:
            self._refs[key] = count - 1
        return True

    def reserve(self, key: Hashable, size: int) -> bool:
        """Return True only for a new allocation. Repeated probes are free."""
        if type(size) is not int or size <= 0:
            raise ValueError("DRAM 单键分配量应为正整数字节")
        if key in self._lru or key in self._pending:
            return False
        used = self.used_bytes + size
        if self.capacity_bytes is not None and used > self.capacity_bytes:
            # No speculative eviction to make a failed allocation succeed.
            self.failures += 1
            self.failed_bytes += size
            self._missing[key] = "failed"
            return False
        self._pending[key] = size
        self.used_bytes = used
        if used > self.peak_bytes:
            self.peak_bytes = used
        return True

    def commit(self, key: Hashable) -> bool:
        size = self._pending.pop(key, None)
        if size is None:
            return False
        self._missing.pop(key, None)
        self._lru[key] = size
        self.writes += 1
        self.write_bytes += size
        return True

    def cancel(self, key: Hashable) -> bool:
        size = self._pending.pop(key, None)
        if size is None:
            return False
        self.used_bytes -= size
        return True

    def put(self, key: Hashable, size: int) -> bool:
        """Seed one published key outside the simulation clock."""
        if self.reserve(key, size):
            return self.commit(key)
        return key in self._lru

    @abstractmethod
    def touch(self, key: Hashable) -> None:
        """Refresh a resident entry on read."""

    @abstractmethod
    def promote(self, keys: Iterable[Hashable]) -> None:
        """Apply any side effects of a lookup, without counting reads."""

    @abstractmethod
    def begin_batch(self) -> bool:
        """Observe an allocation boundary. Return whether cleanup was queued."""

    def reserve_batch(self, keys: Iterable[Hashable], size: int):
        """Reserve a logical group once. No allocation for a duplicate-only batch.

        Return None if no new object needed space, otherwise (queued, keys).
        The latter can be empty when all requested allocations failed.
        """
        fresh = []
        queued = None
        for key in keys:
            if key in self._pending:
                continue
            if queued is None and key not in self._lru:
                queued = bool(self.begin_batch())
            if self.reserve(key, size):
                fresh.append(key)
        return None if queued is None else (queued, fresh)

    @property
    def pending_count(self) -> int:
        return len(self._pending)

    @staticmethod
    def logical_key(key):
        return key

    def pending_bytes(self, keys) -> int:
        return sum(self._pending[key] for key in keys)

    def publish(self) -> None:
        for key in tuple(self._pending):
            self.commit(key)

    @abstractmethod
    def advance(self, *, finish: bool = False) -> list[Hashable]:
        """Run due work at a clock boundary and return evicted keys in order."""
