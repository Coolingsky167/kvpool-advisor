"""Physical HBM slot accounting for a single replay engine."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable, Iterable


class HBM:
    """Reference-counted slots with one shared queue across cache groups.

    The caller supplies usable slots after removing the permanent null slot.
    Keys encode group and prefix identity. The same key may occupy several
    physical slots, e.g. when a partially restorable prefix is recomputed.
    """

    def __init__(self, slots: int):
        if type(slots) is not int or slots <= 0:
            raise ValueError("HBM 可用物理槽数必须为正整数")
        self.slots = slots
        self.evictions = 0
        self.active = 0
        self.peak_active = 0
        # Slot IDs start at 1. Materialize metadata only on first use.
        self._keys: list[Hashable | None] = [None]
        self._refs = [0]
        self._widths = [0]
        self._used = 0  # keyed or active, measured in equivalent pool slots
        self._copies: dict[Hashable, dict[int, None]] = {}
        self._anonymous: list[int] = []
        self._idle: OrderedDict[int, None] = OrderedDict()

    def __contains__(self, key: Hashable) -> bool:
        """A probe does not pin a slot or change eviction order."""
        return key in self._copies

    def _activate(self, slot: int) -> None:
        self._refs[slot] = 1
        self.active += self._widths[slot]
        if self.active > self.peak_active:
            self.peak_active = self.active

    def pin(self, key: Hashable) -> int:
        """Hold a reference to the earliest surviving copy of a cached key."""
        copies = self._copies.get(key)
        if not copies:
            raise ValueError("HBM 未命中，无法引用该键")
        slot = next(iter(copies))
        if self._refs[slot]:
            self._refs[slot] += 1
        else:
            del self._idle[slot]
            self._activate(slot)
        return slot

    def allocate(self, key: Hashable | None = None, width: int = 1) -> int:
        """One opaque handle can span several slots, e.g. a large state snapshot."""
        if type(width) is not int or width < 1:
            raise ValueError("键占用的槽数必须为正整数")
        if self.active + width > self.slots:
            raise ValueError("HBM 物理槽均在使用，无法容纳当前请求，请增大 KV 预算或物理块数")
        while self._used + width > self.slots:
            slot, _ = self._idle.popitem(last=False)
            old_key = self._keys[slot]
            copies = self._copies[old_key]
            del copies[slot]
            if not copies:
                del self._copies[old_key]
            self._used -= self._widths[slot]
            self._anonymous.append(slot)
            self.evictions += 1
        if self._anonymous:
            slot = self._anonymous.pop()
        else:
            slot = len(self._keys)
            self._keys.append(None)
            self._refs.append(0)
            self._widths.append(0)

        self._keys[slot] = key
        self._widths[slot] = width
        self._used += width
        if key is not None:
            self._copies.setdefault(key, {})[slot] = None
        self._activate(slot)
        return slot

    def release(self, slot: int) -> None:
        """Drop one reference. A cached slot stays readable until overwritten."""
        if type(slot) is not int or not 0 < slot < len(self._refs) or not self._refs[slot]:
            raise ValueError("HBM 物理槽无效或没有活跃引用")
        self._refs[slot] -= 1
        if not self._refs[slot]:
            self.active -= self._widths[slot]
            if self._keys[slot] is None:
                self._used -= self._widths[slot]
                self._anonymous.append(slot)
            else:
                self._idle[slot] = None

    def release_many(self, slots: Iterable[int]) -> None:
        """The caller determines the eviction priority within one release."""
        for slot in slots:
            self.release(slot)
