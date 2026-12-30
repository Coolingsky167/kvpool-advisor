"""Exact decimal validation shared by static and replay planning."""

from fractions import Fraction
from math import isfinite

# Scenario assumptions, not measurements. overhead_pct is an optional planning
# margin on the new, already aligned allocation. It excludes known occupancy.
DEFAULT_CAPACITY = {
    "services": 1,
    "current_gib": 128,
    "host_gib": None,
    "step_gib": 1,
    "limit_gib": None,
    "busy_pct": 100,
    "waterline_pct": 90,
    "overhead_pct": 10,
    "occupied_gib": 0,
    "temporary_gib": 0,
}


def number(name: str, value: int | float) -> Fraction:
    if type(value) not in (int, float) or (type(value) is float and not isfinite(value)):
        raise ValueError(f"{name} 应是有限数值")
    if value < 0:
        raise ValueError(f"{name} 不能为负")
    # Interpret decimal configuration values as entered, never as binary floats.
    return Fraction(str(value))


def public(value: Fraction) -> int | float:
    """Round only when serializing a report, after all decisions are final."""
    if value.denominator == 1:
        return value.numerator
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError("数值超出报告支持的范围") from exc


def capacity_defaults(raw: dict) -> dict:
    # "equal" keeps exact thirds (etc.) until the per-instance step rounding.
    # A historical explicit null still denotes unknown, worst-case placement.
    values = {**DEFAULT_CAPACITY, **raw}
    if values["services"] != 1 and "busy_pct" not in raw:
        values["busy_pct"] = "equal"
    return values


def parse_capacity(raw: dict) -> dict:
    if not isinstance(raw, dict):
        raise ValueError("capacity 应为配置对象")
    unknown = raw.keys() - DEFAULT_CAPACITY.keys()
    if unknown:
        raise ValueError(f"未支持的容量参数 {next(iter(unknown))}")
    c = capacity_defaults(raw)
    n = c["services"]
    if type(n) is not int or n < 1:
        raise ValueError("贡献 DRAM 的实例数 services 必须是正整数")
    if c["busy_pct"] == "equal":
        c["busy_pct"] = Fraction(100, n)
    for field, value in c.items():
        # 拓扑换算可能得到无限循环小数，保留分数直到判定步长和预算之后。
        if field in ("current_gib", "host_gib") and isinstance(value, Fraction):
            if value < 0:
                raise ValueError(f"{field} 不能为负")
            continue
        if field == "services" or (field == "busy_pct" and isinstance(value, Fraction)) or (
                value is None and field in {"busy_pct", "limit_gib", "host_gib"}):
            continue
        c[field] = number(field, value)
    if c["step_gib"] <= 0:
        raise ValueError("每实例注册步长 step_gib 必须大于 0")
    if not 0 < c["waterline_pct"] <= 100:
        raise ValueError("waterline_pct 必须大于 0 且不超过 100")
    if c["overhead_pct"] > 100:
        raise ValueError("overhead_pct 不得超过 100")
    if c["busy_pct"] is not None and not 100 <= c["busy_pct"] * n <= 100 * n:
        if n == 1:
            raise ValueError("单实例承担全部新增数据，请将 busy_pct 设为 100 或调整实例数 services")
        raise ValueError("最忙实例占比 busy_pct 不得低于均分份额或超过 100%，未知时请使用 null")
    return c
