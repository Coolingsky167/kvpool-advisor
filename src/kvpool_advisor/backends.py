"""Explicitly enabled replay backends. One independent session per capacity."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from math import ceil

from .mooncake_store import MOONCAKE_EVICTION_PCT, MooncakeStore
from .pool_backend import ReplayPool
from .scheduled_dram import MemCache
from .storage import aligned_bytes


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
        "每个写入键计一个对象，阶段结束补检一次。低水位参与计算配额，不保证回落至低水位。",
    ),
    "mooncake": Backend(
        "Mooncake Store", "lease-quota-v1", MooncakeStore, _watermark_bound,
        "Mooncake Store 单副本 DRAM，按写入键计数。每轮发布后超过高水位或分配失败时，"
        f"按登记键数和所选基础驱逐比例（默认 {MOONCAKE_EVICTION_PCT}%）计算配额。新键发布时租约为零，"
        "探测、读取和重复写命中的键保护到本轮结束。默认 10 秒读租约仅按轮次近似，"
        "未模拟真实时延、软固定、放置偏载或内存碎片。",
    ),
}


def get_backend(key: str = DEFAULT_BACKEND) -> Backend:
    if not isinstance(key, str) or key not in _ENABLED:
        raise ValueError("未开放的外池后端，当前仅支持 memcache 或 mooncake")
    return _ENABLED[key]


def project_pool_layout(layout: dict, model: dict, deployment: dict, scenario: dict) -> list[str]:
    """Use the same projection for synthetic requests and every recorded length."""
    from .parallel import project_layout

    alignment = scenario.get("alignment_bytes", 4096)
    backend = scenario.get("replay", {}).get("backend", DEFAULT_BACKEND)
    notes = project_layout(layout, model, deployment, alignment)
    _apply_pool_layout(layout, backend, alignment)
    if lookup := layout.get("parallel", {}).get("pp_lookup"):
        notes.append(
            f'MemCache 每个状态保存点估计额外占用 {lookup["placeholder_bytes"]:,} B，'
            f'含 {lookup["placeholder_keys"]} 个空阶段占位键。按跨阶段查键可用估算，'
            '实际发布行为和申请页大小需核对部署版本。')
    return notes


def _apply_pool_layout(layout: dict, backend: str, alignment: int) -> None:
    """Add backend-only objects after the per-rank HBM geometry is final.

    AscendStore 78db716 uses the projected group's manager config for align
    writers. MemCache GVA probes all PP stages. Assume successful publication
    on a compatible build. Mooncake's owner map only addresses holding stages.
    """
    parallel = layout.get("parallel")
    if not parallel or parallel["pp"] == 1 or backend != "memcache":
        return
    group = next((g for g in parallel["groups"] if g["kind"] == "ple"), None)
    if not group or len(group["pieces"]) == parallel["pp"]:
        return
    owners = {part["pp_rank"] for part in group["pieces"]}
    empty = [s["pp_rank"] for s in parallel["stages"] if s["pp_rank"] not in owners]
    tp = parallel["tp"]
    # 空组的 page_size_bytes 取决于首个注册缓存。用单层、单 rank 主 K/V 页
    # 近似，不重复计入压缩索引，也不增加 HBM 槽或虚构 PLE 层。
    pages = len(layout["full_layer_ids"]) * parallel["writers_per_stage"]
    page = (layout["block_kv_bytes"] + pages - 1) // pages
    allocated = aligned_bytes(page, alignment)
    count = len(empty) * tp
    parallel["pp_lookup"] = dict(
        scope="conditional", state_keys=group["key_count"], required_keys=parallel["pp"] * tp,
        empty_stages=empty, placeholder_keys=count, placeholder_key_bytes=page,
        aligned_key_bytes=allocated, placeholder_bytes=count * allocated,
    )
    for rank in empty:
        group["pieces"].append(dict(pp_rank=rank, writers=tp, tp_stride=1,
                                    key_bytes=page, aligned_key_bytes=allocated, placeholder=True))
    group["pieces"].sort(key=lambda part: part["pp_rank"])
    group["key_count"] += count
    group["payload_bytes"] += count * page
    group["allocated_bytes"] += count * allocated


def create_pool(backend: Backend, opts: dict, capacity_bytes: int | None,
                occupied_bytes: int) -> ReplayPool:
    """Start an isolated session, forwarding only the selected backend's options."""
    args = capacity_bytes, opts["high_pct"], opts["low_pct"], occupied_bytes
    if opts.get("backend") == "mooncake":
        return backend.create(*args, mooncake_eviction_pct=opts.get(
            "mooncake_eviction_pct", MOONCAKE_EVICTION_PCT))
    return backend.create(*args)
