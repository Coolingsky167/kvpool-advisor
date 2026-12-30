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


def deployment_size(points, first, distribution, *, empty_stage, explore=False):
    """Round only to a feasible, tested point with no loss of external hit rate.

    The first passing point remains the basis of the curve and its trace.
    A smaller grid, a resource ceiling or a regression can prevent rounding.
    """
    start = Fraction(str(first["gib"]))
    step = Fraction(str(distribution["step_total_gib"]))
    wanted, unit, reserve = preferred_size(start, step, empty_stage)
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
                reserve_gib=reserve, fallback=fallback, extra_total_gib=public(extra),
                extra_each_gib=public(extra / distribution["services"]))
