"""Explicitly enabled replay backends. One independent session per capacity."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import ceil

from .mooncake_store import MOONCAKE_EVICTION_PCT, MooncakeStore
from .pool_backend import ReplayPool
from .scheduled_dram import MemCache


@dataclass(frozen=True)
class Backend:
    name: str
    revision: str
    create: Callable[..., ReplayPool]
    no_eviction_bytes: Callable[[int, dict], int]
    assumption: str


def _watermark_bound(peak_bytes: int, options: dict) -> int:
    # Exact equality never triggers the high-water check. Other backends
    # may use a different rule to reproduce their unbounded reference.
    return ceil(peak_bytes * 100 / Fraction(str(options["high_pct"])))


DEFAULT_BACKEND = "memcache"
_ENABLED = {
    "memcache": Backend(
        "MemCache", "key-quota-v1", MemCache, _watermark_bound,
        "MemCache 按批前占用快照和执行时键数计算驱逐配额。候选探测刷新全局 LRU，"
        "每个逻辑键计一个对象，阶段结束补检一次。低水位参与计算配额，不保证回落至低水位。",
    ),
    "mooncake": Backend(
        "Mooncake Store", "lease-quota-v1", MooncakeStore, _watermark_bound,
        "Mooncake Store 单副本 DRAM，按逻辑组计键。每轮发布后超过高水位或分配失败时，"
        f"按登记键数和所选基础驱逐比例（默认 {MOONCAKE_EVICTION_PCT}%）计算配额。新键发布时租约为零，"
        "探测、读取和重复写命中的键保护到本轮结束。默认 10 秒读租约仅按轮次近似，"
        "未模拟真实时延、软固定、放置偏载或内存碎片。",
    ),
}


def get_backend(key: str = DEFAULT_BACKEND) -> Backend:
    if not isinstance(key, str) or key not in _ENABLED:
        raise ValueError("未开放的外池后端，当前仅支持 memcache 或 mooncake")
    return _ENABLED[key]


def create_pool(backend: Backend, opts: dict, capacity_bytes: int | None,
                occupied_bytes: int) -> ReplayPool:
    """Start an isolated session, forwarding only the selected backend's options."""
    args = capacity_bytes, opts["high_pct"], opts["low_pct"], occupied_bytes
    if opts.get("backend") == "mooncake":
        return backend.create(*args, mooncake_eviction_pct=opts.get(
            "mooncake_eviction_pct", MOONCAKE_EVICTION_PCT))
    return backend.create(*args)
