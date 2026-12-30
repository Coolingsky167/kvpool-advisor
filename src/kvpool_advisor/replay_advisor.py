"""08: compare cold runs without assuming monotonicity or a model family."""

from __future__ import annotations

from fractions import Fraction
from math import ceil, floor

from .capacity_config import number as parse_number, parse_capacity, public
from .backends import DEFAULT_BACKEND, MOONCAKE_EVICTION_PCT, get_backend
from .recommendation import deployment_size, preferred_size, reserve_probe

GIB = 1 << 30
# New UI and command-line runs follow the workload window. Older stored
# scenarios without an explicit scheduler retain the historical engine.
NEW_RUN_SCHEDULER = "concurrent"
DEFAULT_REPLAY = {
    "hbm_gib": 44, "hbm_blocks": None, "local_states": "boundaries",
    "high_pct": 90, "low_pct": 80, "target_pct": None,
    "external_target_pct": None, "max_gib": None,
}


def settings(raw: dict) -> dict:
    single_fields = {"warmup_pct", "trace_source", "single_block_size"}
    if not isinstance(raw, dict) or raw.keys() - DEFAULT_REPLAY.keys() - single_fields - {
            "min_gib", "grid_mode", "hbm_enabled", "accounting", "scheduler", "backend", "mooncake_eviction_pct"}:
        raise ValueError("replay 需为受支持的回放参数对象，请核对字段")
    enabled = raw.get("hbm_enabled", True)
    if type(enabled) is not bool:
        raise ValueError("hbm_enabled 必须为布尔值")
    legacy = not enabled and bool(single_fields.intersection(raw))
    accounting = raw.get("accounting", "reference" if legacy else "pool")
    if accounting not in ("pool", "reference"):
        raise ValueError("accounting 只支持 pool 或 reference")
    reference = accounting == "reference"
    if reference and "backend" in raw:
        raise ValueError("backend 仅用于池化回放")
    if "mooncake_eviction_pct" in raw and raw.get("backend") != "mooncake":
        raise ValueError("mooncake_eviction_pct 仅用于 Mooncake Store 后端")
    scheduler = raw.get("scheduler", "serial")
    if scheduler not in ("serial", "concurrent"):
        raise ValueError("scheduler 只支持 serial 或 concurrent")
    concurrent = scheduler == "concurrent"
    if concurrent and reference:
        raise ValueError("单 P 并发回放仅适用于完整池化。网站对照按轨迹顺序计算。")
    if not reference and single_fields.intersection(raw):
        raise ValueError("预热、对照轨迹和参考块长只适用于 reference 口径")
    # Inactive controls cannot affect validation, cache identity or reporting.
    ignored = set()
    if not enabled:
        ignored.add("local_states")
        if not concurrent:
            ignored.update(("hbm_gib", "hbm_blocks"))
    if reference:
        ignored.update(("local_states", "high_pct", "low_pct"))
    raw = {k: v for k, v in raw.items() if k not in ignored}
    if reference:
        raw.setdefault("warmup_pct", 50)
        raw.setdefault("trace_source", "synthetic")
        if parse_number("warmup_pct", raw["warmup_pct"]) >= 100:
            raise ValueError("预热比例必须在 0% 到 100% 之间，且小于 100%")
        if raw["trace_source"] not in ("synthetic", "mooncake_fast25"):
            raise ValueError("单层回放仅支持合成负载或 Mooncake FAST25")
        if "single_block_size" in raw and (type(raw["single_block_size"]) is not int
                or not 1 <= raw["single_block_size"] <= 8192):
            raise ValueError("单层块长必须为 1 至 8192 的整数")
    opts = {**DEFAULT_REPLAY, **raw, "accounting": accounting, "hbm_enabled": enabled}
    if not reference:
        opts["scheduler"] = scheduler
        opts["backend"] = raw.get("backend", DEFAULT_BACKEND)
        get_backend(opts["backend"])
        if opts["backend"] == "mooncake":
            # Mooncake uses an eviction ratio. Inactive MemCache values
            # must not affect validation, the cache key, or the simulation.
            opts["low_pct"] = 0
            ratio = opts.setdefault("mooncake_eviction_pct", MOONCAKE_EVICTION_PCT)
            if not 0 < parse_number("mooncake_eviction_pct", ratio) <= 100:
                raise ValueError("Mooncake 基础驱逐比例必须大于 0% 且不超过 100%")
    if opts.get("grid_mode", "exact") not in ("auto", "exact"):
        raise ValueError("扫描方式需要选择自动或逐档")
    if opts.get("min_gib") is not None:
        parse_number("min_gib", opts["min_gib"])
    for key in ("hbm_gib", "max_gib", "target_pct", "external_target_pct", "low_pct", "high_pct"):
        value = opts[key]
        if value is None and key in ("max_gib", "target_pct", "external_target_pct"):
            continue
        if key == "hbm_gib" and value is None and opts["hbm_blocks"] is not None:
            continue
        number = parse_number(key, value)
        if key.endswith("_pct") and number > 100:
            raise ValueError(f"{key} 不得超过 100%")
        if key != "low_pct" and not number:
            raise ValueError(f"{key} 需要大于 0，不设目标请留空")
    if opts["max_gib"] is not None and (opts.get("min_gib") or 0) > opts["max_gib"]:
        raise ValueError("扫描下限不能超过扫描上限")
    if opts["low_pct"] >= opts["high_pct"]:
        raise ValueError("DRAM 低水线应低于高水线")
    blocks = opts["hbm_blocks"]
    if blocks is not None and (type(blocks) is not int or blocks <= 1):
        raise ValueError("HBM 物理总块数须为大于 1 的整数，包含一个永久空槽")
    if opts["local_states"] not in ("boundaries", "all"):
        raise ValueError("未知 HBM 状态保留方式")
    for key in ignored:
        del opts[key]
    return opts


def _assess(point, ref, opts, legal):
    """Evaluate targets on exact integer token counts before formatting."""
    e, baseline = point["external_tokens"], ref["external_tokens"]
    remaining = point["tokens"] - point["hbm_tokens"]
    # Historical inputs may still impose a relative token threshold.
    # Evaluate it directly on counts and never emit a secondary ratio.
    limits = [(opts["target_pct"], baseline), (opts["external_target_pct"], remaining)]
    tests = [e * 100 >= Fraction(str(target)) * denominator if denominator else None
             for target, denominator in limits if target is not None]
    writable = not (point["failures"] or point["blocked"] or point.get("underfilled")
                    or point.get("warmup", {}).get("failures"))
    feasible = legal and writable
    point.update(feasible=feasible, meets=None if not tests or None in tests else feasible and all(tests),
                 delta_tokens=None, legal=legal)
    # The logical pool curve can establish a reference before enforcing
    # deployment constraints. This never makes the point deployable.
    return writable and bool(tests) and all(tests)


def capacity_overview(replay, layout):
    """Compare feasible grid points only. Keep a fallback distinct from target selection."""
    opts, ceiling = replay["settings"], replay["ceiling"]
    applicable = layout.get("qsa_alignment_ok") is not False
    chosen = replay["selected_gib"]
    target = opts.get("external_target_pct")
    best = focus = None
    best_rate = Fraction(0)
    rates = []
    for p in replay["points"]:
        denominator = p["tokens"] - p["hbm_tokens"]
        if not p["feasible"] or not denominator:
            continue
        rate = Fraction(p["external_tokens"], denominator)
        rates.append((p["gib"], rate))
        if rate > best_rate:
            best_rate, best = rate, p
        if p["gib"] == chosen:
            focus = p
    if chosen is not None:
        verdict = "met"
    elif ceiling["target_exceeds_bound"]:
        verdict = "unreachable"
    elif target is not None or opts.get("target_pct") is not None:
        verdict = "not_found"
    else:
        verdict = "explore"
    # The first observation of a maximum is useful even when the requested
    # hit rate is impossible. It never marks that capacity as having passed.
    focus = focus or best
    upper = ceiling["upper_tokens"]
    at_bound = bool(focus and upper is not None and
                    focus["external_tokens"] * ceiling["query_tokens"] ==
                    upper * (focus["tokens"] - focus["hbm_tokens"]))
    # Shortcuts are absolute external hit rates, scored with the same integer
    # numerators, per-point denominators and feasibility filters as the scan.
    comparisons = []
    if applicable and not opts.get("target_pct") and best_rate >= Fraction(4, 5):
        for goal in (80, 85, 88, 90):
            first = next((gib for gib, rate in rates if 100 * rate >= goal), None)
            impossible = upper is not None and goal * ceiling["query_tokens"] > upper * 100
            comparisons.append(dict(goal=goal, gib=first, unreachable=impossible))
    lookup = layout.get("parallel", {}).get("pp_lookup")
    recommendation = None
    if (applicable and verdict in ("met", "explore") and focus and
            opts.get("backend") == "memcache" and not opts.get("target_pct")):
        recommendation = deployment_size(replay["points"], focus, replay["distribution"],
                                         empty_stage=bool(lookup), explore=verdict == "explore")
    return dict(verdict=verdict, layout_ok=applicable, at_bound=at_bound, pp_lookup=lookup,
                recommendation=recommendation,
                focus_gib=focus["gib"] if focus is not None else None,
                focus_each_gib=focus["each_gib"] if focus is not None else None,
                focus_rate=focus["external_rate"] if focus is not None else None,
                comparisons=comparisons)


def _bounds(capacity, opts):
    cap = parse_capacity(capacity)
    n = cap["services"]
    if n != 1 and opts["accounting"] != "pool":
        raise ValueError("网站对照只支持 1 个实例，多实例请使用池化回放")
    occupied = ceil(n * (cap["occupied_gib"] + cap["temporary_gib"]) * GIB)
    step = cap["step_gib"]
    if step * GIB < 1:
        raise ValueError("回放注册步长至少需要 1 字节")
    lower = Fraction(str(opts.get("min_gib") or 0))
    first = max(1, ceil(Fraction(occupied, GIB) / step), ceil(lower / step))
    last = None if opts["max_gib"] is None else floor(Fraction(str(opts["max_gib"])) / step)
    if last is not None and last < first:
        raise ValueError("扫描区间内没有能容纳固定占用的正容量档，请调整范围或步长")
    return cap, occupied, first, last


def _candidate_indices(cap, opts, first, last, work):
    """Always simulate each selected sample. Never infer values between samples."""
    count = last - first + 1
    limit = min(512, 40_000_000 // max(1, work) - 3)
    if count <= limit:
        return range(first, last + 1)
    if opts.get("grid_mode") != "auto" or limit < 3:
        raise ValueError(f"扫描规模过大，共 {count:,} 档，当前负载最多 {max(0, limit)} 档。"
                         "请缩小扫描区间、增大步长或缩短负载。")
    # Reserve room for both endpoints, the current configuration and
    # resource ceilings. The grid never depends on the retention target.
    # Heavy sharded replays may only allow 15–18 samples. Leave capacity
    # for a second pass near the best observed region and a rounded point.
    coarse = min(12, max(8, limit * 2 // 3))
    budget = min(limit, max(coarse, min(96, 6_000_000 // max(1, work))))
    n = cap["services"]
    if budget < 8:
        # Long prompts with many physical groups can afford just a few
        # samples. Keep the endpoints and prefer deployable registrations.
        # The current setting is measured independently by scan().
        selected = {first, last}
        lo, hi = (first + n - 1) // n, last // n
        for start, end, unit in ((lo, hi, n), (first, last, 1)):
            start += int(start * unit in selected)
            end -= int(end * unit in selected)
            count = min(budget - len(selected), end - start + 1)
            for i in range(1, count + 1):
                selected.add(unit * (start - 1 + i * (end - start + 2) // (count + 1)))
        return sorted(selected)
    if n > 1:
        # Keep the current point, the logical endpoints and both ends of
        # the deployable grid. Fill the budget with evenly spaced legal
        # registrations before using spare slots on the reference curve.
        step = cap["step_gib"]
        selected = {first, last}
        current = cap["current_gib"] * n / step
        if first <= current <= last and current.denominator == 1:
            selected.add(int(current))
        lo, hi = (first + n - 1) // n, last // n
        for ceiling in (cap["limit_gib"], None if cap["host_gib"] is None else cap["host_gib"] / n):
            if ceiling is not None:
                hi = min(hi, floor(ceiling / step))
        for start, end, unit in ((lo, hi, n), (first, last, 1)):
            slots = min(end - start + 1, budget - len(selected))
            if slots > 0:
                selected.update(unit * (start + i * (end - start) // max(1, slots - 1))
                                for i in range(slots))
        return sorted(selected)
    stride = (count + budget - 5) // (budget - 4)
    selected = set(range(first, last + 1, stride))
    selected.add(last)
    for key in ("current_gib", "host_gib", "limit_gib"):
        if cap[key] is not None:
            candidate = floor(cap[key] / cap["step_gib"])
            if first <= candidate <= last:
                selected.add(candidate)
    return sorted(selected)


def validate_range(capacity, opts, work):
    """Checks available without building a synthetic trace or a reference run."""
    cap, _, first, last = _bounds(capacity, opts)
    if last is not None:
        _candidate_indices(cap, opts, first, last, work)


def _refine_samples(measured, at_index, first, n, work, *, reserve=0):
    """Spend a small, fixed budget near the first measured maximum.

    The samples depend on physical counters and registration constraints,
    never the user-selected target. Do not extrapolate across untested gaps.
    """
    remaining = min(15, min(512, 40_000_000 // max(1, work) - 3) - len(measured) - reserve)
    first_legal = (first + n - 1) // n * n
    while remaining > 0:
        best = None
        rate = Fraction()
        for index in sorted(measured):
            point = measured[index]
            denom = point["tokens"] - point["hbm_tokens"]
            if point["feasible"] and denom and point["external_tokens"] > rate * denom:
                rate = Fraction(point["external_tokens"], denom)
                best = index
        if best is None:
            break
        left = max((i for i in measured if i % n == 0 and i < best), default=first_legal - n)
        gap = (best - left) // n - 1
        if gap <= 0:
            break
        count = min(gap, remaining, 5, max(2, remaining // 2))
        for k in range(1, count + 1):
            i = left + n * (k * (gap + 1) // (count + 1))
            measured[i] = at_index(i)
        remaining -= count


def _sample_rounded(measured, at_index, last, step, n, work, empty_stage):
    """Pre-measure rounded sizes for the observed rate frontier, independently of the goal."""
    remaining = min(5, min(512, 40_000_000 // max(1, work) - 3) - len(measured))
    if remaining <= 0:
        return
    peak = Fraction()
    candidates = []
    for i in sorted(measured):
        point = measured[i]
        denom = point["tokens"] - point["hbm_tokens"]
        if not point["feasible"] or not denom or point["external_tokens"] <= peak * denom:
            continue
        peak = Fraction(point["external_tokens"], denom)
        wanted, _, _ = preferred_size(i * step, n * step, empty_stage)
        j = int(wanted / step)
        if j <= last and j not in measured:
            candidates.append(j)
        probe = reserve_probe(i * step, n * step, empty_stage)
        if probe is not None:
            j = floor(probe / step)
            if max(min(measured), i - n + 1) <= j < i and j not in measured:
                candidates.append(j)
    for i in list(dict.fromkeys(reversed(candidates)))[:remaining]:
        measured[i] = at_index(i)


def scan(evaluate, capacity: dict, opts: dict, *, work_per_run: int,
         largest_key_bytes: int = 0, refine=False, empty_stage=False) -> dict:
    """evaluate(capacity_bytes | None, occupied_bytes, detail) returns (metrics, rows)."""
    cap, occupied, first, last = _bounds(capacity, opts)
    n, step = cap["services"], cap["step_gib"]
    registration = n * step
    current_gib = n * cap["current_gib"]
    whole_key_floor = occupied + n * largest_key_bytes
    ref, _ = evaluate(None, occupied, False)
    ref.update(gib=None)
    _assess(ref, ref, opts, True)
    if last is None:
        backend = get_backend(opts.get("backend", DEFAULT_BACKEND))
        sufficient_bytes = max(backend.no_eviction_bytes(ref["peak_bytes"], opts), whole_key_floor)
        last = max(first, ceil(Fraction(sufficient_bytes, GIB) / step))
        last = (last + n - 1) // n * n
    grid = _candidate_indices(cap, opts, first, last, work_per_run)
    sampled = len(grid) < last - first + 1

    def at(gib, detail=False):
        point, rows = evaluate(floor(gib * GIB), occupied, detail)
        each = gib / n
        aligned = gib > 0 and gib % registration == 0
        within_budget = ((cap["host_gib"] is None or gib <= cap["host_gib"])
                         and (cap["limit_gib"] is None or each <= cap["limit_gib"]))
        key_fits = gib * GIB >= whole_key_floor
        point.update(gib=public(gib), each_gib=public(each), aligned=aligned,
                     within_budget=within_budget, key_fits=key_fits)
        point["reference_meets"] = _assess(point, ref, opts, aligned and within_budget and key_fits)
        return point, rows

    measured = {i: at(i * step)[0] for i in grid}
    if sampled:
        round_sizes = opts.get("backend") == "memcache" and (empty_stage or last * step >= 128)
        def at_index(i):
            return at(i * step)[0]
        if refine:
            _refine_samples(measured, at_index, first, n, work_per_run, reserve=int(round_sizes))
        if round_sizes:
            _sample_rounded(measured, at_index, last, step, n, work_per_run, empty_stage)
        sampled = len(measured) < last - first + 1
    points = []
    previous = selected = current = reference_first = None
    for i in sorted(measured):
        amount = i * step
        point = measured[i]
        if previous is not None:
            point["delta_tokens"] = point["external_tokens"] - previous
        previous = point["external_tokens"]
        if selected is None and point["meets"]:
            selected = amount
        if reference_first is None and point["reference_meets"]:
            reference_first = amount
        if amount == current_gib:
            current = point
        points.append(point)

    warnings = []
    if current is None and current_gib * GIB >= occupied and current_gib > 0:
        current, _ = at(current_gib)
    if current is None:
        warnings.append("当前容量为零或小于固定占用，未回放该配置。")
    elif not current["key_fits"]:
        warnings.append("当前每实例容量扣除固定占用后放不下最大整键，聚合回放仅作对照。")
    elif not current["legal"]:
        warnings.append("当前容量不符合注册步长或已知资源限制，仅作对照。")
    if n > 1:
        warnings.append(f"共享池均分估算。{n} 个实例按全池容量统一回放，推荐总量步长为 {public(registration)} GiB。"
                        "未模拟分片偏载和跨实例路由，需核实各实例的可用空间。")
    if cap["host_gib"] is None:
        warnings.append("主机可注册净预算未知，入选档位仍需核实主机余量。")
    if any(p["hbm_tokens"] != ref["hbm_tokens"] for p in points):
        warnings.append("HBM 命中随容量变化，请同时核对综合复用率，外池参照并非理论上限。")
    if any((p["delta_tokens"] or 0) < 0 for p in points):
        warnings.append("部分相邻测点扩容后复用量下降，已独立评估各测点，未用二分法。")
    if any(p["blocked"] for p in points):
        warnings.append("部分档位仅固定占用就已超过高水位，无法通过驱逐解决，已排除。")
    if any(not p["within_budget"] for p in points):
        warnings.append("扫描中超出主机净预算或单实例上限的档位只展示指标，不参与推荐。")
    if n > 1 and any(p["aligned"] and not p["key_fits"] for p in points):
        warnings.append("单实例可用空间小于最大整键的档位不参与推荐。")
    if not ref["external_tokens"]:
        causes = "HBM 覆盖、重复前缀和可恢复位置" if opts.get("hbm_enabled", True) else "重复前缀和可恢复位置"
        warnings.append(f"无容量淘汰时外池增量为零。请检查{causes}。")

    target = opts["target_pct"]
    sustained = None
    if selected is not None:
        reason = "已扫描档位中满足目标和已知约束、无写入失败的最小容量。"
        if not sampled and opts.get("scheduler") == "concurrent":
            for point in reversed(points):
                if not point["legal"]:
                    continue
                if not point["meets"]:
                    break
                sustained = point["gib"]
            if sustained is None:
                reason += "较高档位出现回落，扫描内没有连续达标至末档的区间。"
            elif sustained != public(selected):
                reason += f"命中率有回落。已扫可用范围内，从 {sustained} GiB 到末档连续达标。"
    elif target is not None and not ref["external_tokens"]:
        reason = "外池参考收益为零，无法按相对目标选档。"
    elif target is None and opts["external_target_pct"] is None:
        reason = "未设置复用目标，展示各档命中率和当前配置，不指定最小容量。"
    elif current and current["meets"] and current_gib > last * step:
        reason = "扫描范围内没有达标档位。当前容量已达标，但超出扫描上限，仅作对照。"
    elif any(p["aligned"] and p["reference_meets"] and not p["within_budget"] for p in points):
        reason = "扫描范围内达到命中目标的可配置档位超出主机净预算或每实例上限。"
    elif any(p["aligned"] and p["reference_meets"] and not p["key_fits"] for p in points):
        reason = "扫描范围内达到命中目标的档位，单实例扣除固定占用后放不下最大整键。"
    elif n > 1 and reference_first is not None:
        reason = (f"全池参考档 {public(reference_first)} GiB 达标，按 {n} 个实例均分和每实例 "
                  f"{public(step)} GiB 步长，扫描范围内没有可配置且达标的档位。")
    else:
        reason = "扫描范围内没有同时满足目标和资源约束的档位。"
    if sampled:
        reason = (f'从 {last - first + 1:,} 档中抽样实算 {len(points)} 档。'
                  + ("本档为样本中最小达标值，未测档位仍可能达标。" if selected is not None
                     else "只判断已测样本。" + reason.replace("扫描范围内", "样本中")))
        warnings.insert(0, "抽样未覆盖所有容量，命中率可能不单调。可在计算高级设置中指定区间逐档复算。")
    elif opts.get("min_gib"):
        reason = "仅就指定区间判断。" + reason
    trace_gib = selected if selected is not None else current_gib if current else None
    if trace_gib is None:
        _, rows = evaluate(None, occupied, True)
    else:
        _, rows = at(trace_gib, True)
    extra = max(Fraction(), selected - current_gib) if selected is not None else None
    distribution = dict(
        services=n, current_total_gib=public(current_gib), step_total_gib=public(registration),
        fixed_total_bytes=occupied, largest_key_bytes=largest_key_bytes,
        reference_first_gib=public(reference_first) if reference_first is not None else None,
        selected_each_gib=public(selected / n) if selected is not None else None,
        extra_total_gib=public(extra) if extra is not None else None,
        extra_each_gib=public(extra / n) if extra is not None else None,
    )
    return {
        "distribution": distribution,
        **({"sustained_gib": sustained} if opts.get("scheduler") == "concurrent" else {}),
        "settings": opts, "reference": ref, "points": points, "current": current,
        "sampled": sampled, "candidate_count": last - first + 1,
        "selected_gib": public(selected) if selected is not None else None,
        "reason": reason, "trace_gib": public(trace_gib) if trace_gib is not None else None,
        "trace": rows, "warnings": warnings,
    }
