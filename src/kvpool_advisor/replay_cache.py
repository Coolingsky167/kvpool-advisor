"""Bounded, in-memory cache of unscored measurements for the local web UI."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import json
from threading import Lock
import zlib


class CacheMiss(Exception):
    """A read-only selection has no complete measurement set to use."""


def _encode(value, *, canonical=False):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=canonical).encode()


class _Measurements:
    """A single cold sweep. Never expose mutable scan or trace data to a caller."""

    def __init__(self, key: bytes, max_bytes: int):
        self.size = len(key)
        self.max_bytes = max_bytes
        self.points = {}

    def read(self, capacity, occupied, detail):
        point = self.points.get((capacity, occupied))
        if point is None:
            raise CacheMiss("当前配置暂无回放结果，请先点击计算")
        metrics, rows = point
        return json.loads(metrics), json.loads(zlib.decompress(rows)) if detail else []

    def record(self, evaluate):
        def measured(capacity, occupied, detail):
            key = (capacity, occupied)
            if key in self.points:
                return self.read(capacity, occupied, detail)
            if self.size > self.max_bytes:
                # The cold calculation remains usable even when the whole
                # sweep cannot be retained within the memory budget.
                return evaluate(capacity, occupied, detail)
            metrics, rows = evaluate(capacity, occupied, True)
            # Capture raw counters before the advisor adds target-dependent
            # fields. Only the selected capacity's trace will be decompressed.
            summary = _encode(metrics)
            trace = zlib.compress(_encode(rows), level=1)
            self.size += len(summary) + len(trace)
            if self.size <= self.max_bytes:
                self.points[key] = summary, trace
            else:
                self.points.clear()
            return metrics, rows if detail else []

        return measured


class ReplayCache:
    """LRU by complete scenario, bounded by entry count and serialized payload.

    Publish a sweep only after all candidates succeed. Serialize cold builders
    to coalesce repeated clicks and bound temporary memory. Readers never wait
    for a cold sweep, and never fall back to running a simulation.
    """

    def __init__(self, max_entries=8, max_bytes=64 << 20):
        if any(type(value) is not int or value <= 0 for value in (max_entries, max_bytes)):
            raise ValueError("缓存容量与场景数须为正数")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._size = 0
        self._entries = OrderedDict()
        self._lock = Lock()
        self._builder = Lock()

    def _get(self, key):
        with self._lock:
            hit = self._entries.get(key)
            if hit is not None:
                self._entries.move_to_end(key)
            return hit

    def single_profile(self, inputs, build, *, cache_only):
        """A stack-distance index replaces every per-capacity replay in this mode.

        Store the entire unscored index once as a compressed detail payload.
        Reuse the normal sweep's byte budget, concurrency and read-only rules.
        """
        def measure(*_):
            return {}, build()

        with self.measurements(("single-prefix-v1", inputs), measure, cache_only=cache_only) as read:
            return read(None, 0, True)[1]

    @contextmanager
    def measurements(self, inputs, evaluate, *, cache_only):
        """Yield a scan-compatible accessor, keeping selection outside the cache."""
        key = _encode(inputs, canonical=True)
        hit = self._get(key)
        if hit is not None:
            yield hit.read
            return
        if cache_only:
            raise CacheMiss("当前配置没有可用的缓存，请点击计算。若反复出现，请缩小扫描范围或增大注册步长。")
        with self._builder:
            hit = self._get(key)
            if hit is not None:
                yield hit.read
                return
            sweep = _Measurements(key, self._max_bytes)
            yield sweep.record(evaluate)
            if sweep.size > self._max_bytes:
                return
            with self._lock:
                while self._entries and (len(self._entries) >= self._max_entries
                                         or self._size + sweep.size > self._max_bytes):
                    _, oldest = self._entries.popitem(last=False)
                    self._size -= oldest.size
                self._entries[key] = sweep
                self._size += sweep.size
