"""08: equal service registrations on one host, for a fixed retention window."""

from collections.abc import Callable
from fractions import Fraction
from math import ceil

from .capacity_config import DEFAULT_CAPACITY, parse_capacity, public

_GIB = 1 << 30


def _whole_key_floor(allocation: dict, services: int) -> int:
    """Lower bound in bytes for one instance, without materializing keys.

    Among N keys of size at least S, some instance holds ceil(N/services)
    of those keys. This is exact for balanced equal-size keys. With mixed
    sizes the bound alone cannot establish a feasible placement.
    """
    largest = allocation["largest_key_bytes"]
    if services == 1 or "objects" not in allocation:
        return largest
    rows = allocation["objects"]
    if not isinstance(rows, list):
        raise ValueError("分配明细 objects 应为对齐后的对象桶列表")
    counts = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("分配明细中每个对象桶应为字典")
        count, size = row.get("count"), row.get("aligned_key_bytes")
        if type(count) is not int or count < 0 or type(size) is not int or size <= 0:
            raise ValueError("分配明细需要非负整数键数和正整数对齐字节")
        if count:
            counts[size] = counts.get(size, 0) + count
    if (max(counts, default=0) != largest or
            sum(size * count for size, count in counts.items()) != allocation["allocated_bytes"]):
        raise ValueError("分配明细与分配总量或最大键大小不一致")
    seen = bound = 0
    for size in sorted(counts, reverse=True):
        seen += counts[size]
        bound = max(bound, ((seen + services - 1) // services) * size)
    return bound


def recommend(allocation: dict, capacity: dict, *, explain=False) -> dict:
    """Return a conditional plan for the allocation and the current resource limits.

    The busy share bounds the busiest single service. The aggregate pool
    receives the new objects once, even when the busy share is 100%.
    """
    if not isinstance(allocation, dict):
        raise ValueError("allocation 应为分配汇总")
    allocated = allocation.get("allocated_bytes")
    largest = allocation.get("largest_key_bytes")
    if (type(allocated) is not int or type(largest) is not int
            or not 0 <= largest <= allocated or (allocated > 0 and largest == 0)):
        raise ValueError("allocated_bytes 与 largest_key_bytes 应为一致的非负整数字节")

    c = parse_capacity(capacity)
    services, step, current = c["services"], c["step_gib"], c["current_gib"]
    limit, host = c["limit_gib"], c["host_gib"]
    waterline = c["waterline_pct"] / 100
    background = c["occupied_gib"] + c["temporary_gib"]
    share = Fraction(1) if c["busy_pct"] is None else c["busy_pct"] / 100
    overhead = 1 + c["overhead_pct"] / 100
    base = Fraction(allocated, _GIB)
    whole_key_bytes = _whole_key_floor(allocation, services)
    base_busy = max(share * base, Fraction(whole_key_bytes, _GIB))
    incremental = base * overhead
    busy = base_busy * overhead
    pressure = background + busy
    pool_pressure = services * background + incremental
    # Size all equal instances for the tighter of the pool and instance limits.
    # Keep rational values through the final per-instance step rounding.
    def size(factor):
        instance_pressure = background + factor * max(base_busy, base / services)
        before_rounding = instance_pressure / waterline
        return instance_pressure, before_rounding, step * ceil(before_rounding / step)

    binding, unrounded, required = size(overhead)
    total = services * required

    budget = current * waterline
    headroom = budget - pressure
    pool_headroom = services * budget - pool_pressure
    max_busy_pct = None
    if incremental:
        # Truncate down so the published percentage is safe as an input limit.
        maximum = max(0, min(1, (budget - background) / incremental))
        max_busy_pct = (maximum * 10000 // 1) / 100

    host_fits = None if host is None else total <= host
    limit_fits = None if limit is None else required <= limit
    aligned = current % step == 0
    current_valid = (
        aligned and (limit is None or current <= limit)
        and (host is None or current * services <= host)
    )
    warnings = []
    if c["busy_pct"] is None and services > 1:
        warnings.append("最忙实例的份额未知，按全部新增数据集中在一个实例上试算。")
    elif busy > share * incremental:
        warnings.append(f"整键不可拆分，最忙实例至少承担 {whole_key_bytes:,} B 新增分配，"
                        "已将设定份额提高至该下限。实际放置可能需要更多容量。")
    elif share * services == 1 and services > 1:
        warnings.append("均分是算术下限，需核实实际放置和每个实例的连续空间。")
    if services > 1 and share < 1 and "objects" not in allocation:
        warnings.append("未提供对齐后的键数明细，仅按总量、份额和最大键估算下限。")
    if background > budget:
        warnings.append("每个实例的已有占用和暂存量已超过当前规划线。")
    if not aligned:
        warnings.append("当前每实例注册量不是指定步长的整数倍，请核对已生效容量。")
    if limit is not None and current > limit:
        warnings.append("当前注册量超过给定的单实例上限。")
    if host is not None and services * current > host:
        warnings.append("当前配置在贡献进程最多的节点上超过单节点净预算。")
    if limit_fits is False:
        warnings.append("所需注册量超过单实例上限，当前约束下不可部署该档位。")
    if host is None:
        warnings.append("未提供主机可注册净预算，需核实主机余量。")
    elif not host_fits:
        warnings.append("所需注册量在贡献进程最多的节点上超过单节点净预算。")
    result = {
        "required_gib": public(required),
        "total_gib": public(total),
        "current_total_gib": public(services * current),
        "extra_total_gib": public(max(Fraction(0), total - services * current)),
        "extra_gib": public(max(Fraction(0), required - current)),
        "current_budget_gib": public(budget),
        "pressure_gib": public(pressure),
        "pool_pressure_gib": public(pool_pressure),
        "headroom_gib": public(headroom),
        "pool_headroom_gib": public(pool_headroom),
        "busy_pct": public((base_busy / base if base else share) * 100),
        "max_busy_pct": max_busy_pct,
        "fits_current": headroom >= 0 and pool_headroom >= 0,
        "background_fits": background <= budget,
        "current_valid": current_valid,
        "feasible": host_fits is not False and limit_fits is not False,
        "host_fits": host_fits,
        "limit_fits": limit_fits,
        "host_shortfall_gib": None if host is None else public(max(Fraction(0), total - host)),
        "warnings": warnings,
    }
    if explain:
        previous = required - step if required else None
        result["calculation"] = {
            "allocation_gib": public(base),
            "reserve_gib": public(incremental - base),
            "background_gib": public(services * background),
            "equalization_gib": public(services * binding - pool_pressure),
            "before_waterline_gib": public(services * binding),
            "waterline_allowance_gib": public(services * (unrounded - binding)),
            "before_rounding_gib": public(services * unrounded),
            "rounding_gib": public(total - services * unrounded),
            "without_reserve_gib": public(services * size(1)[2]),
            "previous_total_gib": None if previous is None else public(services * previous),
            "previous_gap_per_instance_gib": None if previous is None else public(binding - previous * waterline),
        }
    return result


def max_requests(fits: Callable[[int], bool], limit: int = 1_000_000) -> int:
    """Largest passing positive count up to limit, or 0. Requires monotonic fits."""
    if not callable(fits) or type(limit) is not int or limit < 1:
        raise ValueError("反查需要单调判断函数和正整数范围上限")

    def passes(n: int) -> bool:
        result = fits(n)
        if type(result) is not bool:
            raise ValueError("反查判断函数必须返回布尔值")
        return result

    lo, hi = 0, 1
    while passes(hi):
        if hi == limit:
            return limit
        lo, hi = hi, min(2 * hi, limit)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if passes(mid):
            lo = mid
        else:
            hi = mid
    return lo
