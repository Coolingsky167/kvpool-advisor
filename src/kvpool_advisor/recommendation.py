"""Select a rounded, already measured deployment size without moving the hit boundary."""
from __future__ import annotations

from fractions import Fraction
from math import ceil

from .capacity_config import public


def preferred_size(first, registration, empty_stage):
    """Whole-pool planning policy, independent of physical admission and eviction."""
    # 容量是全池 GiB。小池的空阶段页大小受注册顺序影响，额外留一个
    # 2 GiB 档。微型负载不强制增加整 GiB。最后才按实例注册步长对齐。
    if first >= 128:
        unit, reserve = 8, 0
    elif empty_stage and first >= 4:
        unit, reserve = 2, 2
    else:
        return first, 0, 0
    rounded = ceil((first + reserve) / unit) * unit
    return ceil(rounded / registration) * registration, unit, reserve


def reserve_probe(start, registration, empty_stage):
    """小池空阶段的 2 GiB 预留可能已包含在进程对齐产生的余量中。"""
    if empty_stage and 6 <= start < 128 and registration > 2:
        return (start // 2 - 1) * 2
    return None


def _covers_reserve(point, first, explore):
    # 探针可不满足注册步长。只有无写入异常、达到相同命中率的点能证明已有余量。
    if not (point.get("key_fits") and point.get("within_budget")):
        return False
    if not explore and not point.get("reference_meets"):
        return False
    if (point["failures"] or point["blocked"] or point.get("underfilled")
            or point.get("warmup", {}).get("failures")):
        return False
    denom = point["tokens"] - point["hbm_tokens"]
    return (denom > 0 and point["external_tokens"] * (first["tokens"] - first["hbm_tokens"])
            >= first["external_tokens"] * denom)


def deployment_size(points, first, distribution, *, empty_stage, explore=False):
    """Round only to a feasible, tested point with no loss of external hit rate.

    The first passing point remains the basis of the curve and its trace.
    A smaller grid, a resource ceiling or a regression can prevent rounding.
    """
    start = Fraction(str(first["gib"]))
    step = Fraction(str(distribution["step_total_gib"]))
    wanted, unit, reserve = preferred_size(start, step, empty_stage)
    base = None
    probe = reserve_probe(start, step, empty_stage)
    if probe is not None:
        # 仅用同一注册档内的参考点证明余量。最终选择的仍是可配置且已回放的档位。
        for point in reversed(points):
            amount = Fraction(str(point["gib"]))
            if (4 <= amount <= probe and amount > start - step
                    and _covers_reserve(point, first, explore)):
                base, wanted = point["gib"], start
                break
    chosen, fallback = first, None
    if wanted > start:
        other = next((p for p in points if p["gib"] == public(wanted)), None)
        if other is None:
            fallback = "untested"
        elif not other["feasible"]:
            fallback = "infeasible"
        elif (not explore and not other["meets"]) or (
                other["tokens"] == other["hbm_tokens"] or
                other["external_tokens"] * (first["tokens"] - first["hbm_tokens"]) <
                first["external_tokens"] * (other["tokens"] - other["hbm_tokens"])):
            fallback = "regression"
        else:
            chosen = other
    amount = Fraction(str(chosen["gib"]))
    extra = max(Fraction(), amount - Fraction(str(distribution["current_total_gib"])))
    return dict(gib=chosen["gib"], each_gib=chosen["each_gib"], external_rate=chosen["external_rate"],
                first_gib=first["gib"], preferred_gib=public(wanted), unit_gib=unit,
                reserve_gib=reserve, reserve_base_gib=base, fallback=fallback, extra_total_gib=public(extra),
                extra_each_gib=public(extra / distribution["services"]))
