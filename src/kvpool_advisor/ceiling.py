"""Explain the same-workload, unlimited-DRAM replay from measured token counts."""

from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction


def pct(rate):
    if rate is None:
        return "—"
    value = (Decimal(str(rate)) * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{value:.2f}%"


def _concurrent_bound(report, measured, warm):
    """Bound synthetic external recovery independently of sampled capacities."""
    load, layout, policy = report["workload"], report["layout"], report["policy"]
    if (report["replay"]["settings"]["hbm_enabled"] or load.get("trace_source")
            or load.get("shared_source") not in ("target", "override")):
        return None, None
    eligible = measured if warm else measured - load["prefix_groups"]
    length, block = load["input_len"], layout["block_size"]
    common = min(report["demand"]["shared_blocks"], (length - 1) // block)
    budget = policy["chunk_budget"]
    step = None
    if (not warm and layout.get("state_group_bytes") and policy["mode"] == "fixed"
            and not layout.get("hash_lookahead") and budget % block == 0 and length % budget == 0):
        # The first cold request consumes whole steps. Its stored states
        # therefore fall on budget boundaries. Any later recovery, even
        # after eviction, leaves a whole number of steps, preserving this grid.
        step = budget // block
        common = common // step * step
    return eligible * common * block, step


def finalize_replay(report):
    """Derive explanations after scoring. Never depend on the displayed trace or its row limit."""
    r, load = report["replay"], report["workload"]
    ref, opts = r["reference"], r["settings"]
    single = r.get("single", {})
    measured = single.get("measured_requests", load.get("data_num"))
    warm = single.get("warmup_requests", ref.get("warmup", {}).get("requests", 0))
    remaining = ref["tokens"] - ref["hbm_tokens"]
    hits = ref["external_tokens"]
    points = [p for p in (*r["points"], r["current"]) if p]
    # A different recovery path may shift hits between tiers. In that case
    # the unlimited reference cannot be used to rule a target out.
    # Even when every *sampled* point agrees, a different budget could
    # change which restored checkpoints survive locally on another path.
    dynamic = (opts["hbm_enabled"] and report["layout"].get("state_group_bytes") and (
        load.get("trace_source") or opts.get("local_states") == "all"
        or report["policy"]["mode"] == "junction"))
    concurrent = opts.get("scheduler") == "concurrent"
    upper, fixed_step = None, None
    if concurrent:
        upper, fixed_step = _concurrent_bound(report, measured, warm)
        dynamic = upper is None or hits != upper
    same_base = all(p["hbm_tokens"] == ref["hbm_tokens"] for p in points)
    highest = max((p["external_tokens"] for p in points), default=0)
    stable = not dynamic and same_base and highest <= hits
    if stable:
        upper = hits
    if not remaining or not same_base or (upper is not None and max(hits, highest) > upper):
        upper = None
    target = opts["external_target_pct"]
    exceeds = (target is not None and upper is not None
               and Fraction(str(target)) * remaining > upper * 100)
    label = "理论最高命中率" if stable else "无限容量命中率"
    c = r["ceiling"] = dict(label=label, stable=stable, rate=ref["external_rate"],
                            measured_requests=measured, warmup_requests=warm,
                            input_tokens=ref["tokens"], hbm_tokens=ref["hbm_tokens"],
                            query_tokens=remaining, hit_tokens=hits,
                            upper_tokens=upper, target_exceeds_bound=exceeds)
    if stable and hits and not single:
        c["first_match_gib"] = next((p["gib"] for p in r["points"]
                                     if p["feasible"] and p["external_tokens"] == hits), None)
    if not single:
        feasible = [p for p in r["points"] if p["feasible"]]
        c["first_positive_gib"] = next((p["gib"] for p in feasible if p["external_tokens"]), None)
        if remaining and hits:
            c["first_reference_gib"] = next((
                p["gib"] for p in feasible if p["tokens"] > p["hbm_tokens"]
                and p["external_tokens"] * remaining >= hits * (p["tokens"] - p["hbm_tokens"])
            ), None)
    if load.get("prefix_test"):
        c["prefix_warmup_tokens"] = warm * load["shared_tokens"]
    c["steps"] = _steps(report, c, fixed_step)
    if not stable:
        r["warnings"].append("不同容量下的恢复路径可能改变命中分布。无限容量结果只作参照，选档按各档实算值判断。")
    if target is not None and r["selected_gib"] is None:
        if not remaining:
            note = "计分输入全部由 HBM 命中，外池命中率无定义。"
            r["reason"] = note if stable else "无限容量参照中，" + note + r["reason"]
        elif exceeds:
            # A user can enter the rounded headline (88.87%) even though
            # the exact fraction is slightly smaller (88.8671875%).
            exact = format(Decimal(upper * 100) / remaining, ".10f").rstrip("0").rstrip(".")
            title = "当前回放的理论最高命中率" if stable else "共享前缀允许的命中率上界"
            r["reason"] = (f"外池目标 {target}% 超过{title} {exact}%（按原始 token 数判断）。"
                           "按当前请求顺序和保存策略，单靠扩容无法达到目标。")
    if opts.get("target_pct") is None:
        opts.pop("target_pct", None)
    return report


def _steps(report, c, fixed_step=None):
    r, load, layout = report["replay"], report["workload"], report["layout"]
    n, warm = c["measured_requests"], c["warmup_requests"]
    steps = []

    def add(title, text):
        steps.append(dict(title=title, text=text))

    if load.get("prefix_test"):
        add("额外预热", f'{load["prefix_num"]:,} 组 × {load.get("dp", 1):,} 条 × {load["shared_tokens"]:,} token'
            f' = {c["prefix_warmup_tokens"]:,} token。只更新缓存，正式请求仍有 {n:,} 条。')
    elif warm:
        add("预热区间", f"前 {warm:,} 条只更新缓存，后 {n:,} 条计分。")
    synthetic = load.get("shared_source") in ("target", "override") and not load.get("trace_source")
    block = layout["block_size"]
    if synthetic:
        length, shared = load["input_len"], load["shared_tokens"]
        percent = format(Decimal(str(load["repeat_rate"])) * 100, "f")
        if "." in percent:
            percent = percent.rstrip("0").rstrip(".")
        prefix = (f"{length:,} × {percent}% 向下取整得 {shared:,} token" if load["shared_source"] == "target"
                  else f"指定共享 {shared:,} token")
        lookahead = layout.get("hash_lookahead", 0)
        common = max(0, shared - lookahead) // block
        if lookahead:
            prefix += f"，扣除哈希前瞻 {lookahead:,} token"
        prefix += f"，含 {common:,} 个完整块，每块 {block:,} token。"
        if "single" not in r and common * block == length:
            prefix += "末 token 需重算以产生 logits，恢复位置最多到倒数第二个整块。"
        if "single" in r and shared == length and length % block:
            prefix += "同组输入完全一致时，参考口径也能复用尾块的有效 token。"
        add("共享前缀", prefix)
        policy = report.get("policy", {})
        if "schedule" in r and layout.get("state_group_bytes") and policy.get("mode") == "fixed":
            budget = r["schedule"]["budget"]
            text = f"每轮共享 {budget:,} token，单条长输入每轮最多推进 {budget // block} 个整块。"
            if fixed_step:
                limit = min(common, (length - 1) // block)
                text += (f"无预热，输入长度恰好是每轮预算的整数倍，状态只落在每 {fixed_step:,} 块的边界。"
                         f"每条最多恢复 ⌊{limit:,} ÷ {fixed_step:,}⌋ × {fixed_step:,} = "
                         f"{limit // fixed_step * fixed_step:,} 块。")
            else:
                text += "新请求使用本轮剩余预算，保存位置随调度变化。"
            if warm and common:
                text += f"预热短请求在第 {common:,} 块留下末次完整状态。"
            add("状态位置", text)
        elif layout.get("state_group_bytes") and policy.get("mode") == "fixed":
            step = policy["chunk_budget"] // block
            ends = report["demand"]["endpoints"]
            limit = min(common, (length - 1) // block)
            end = max((i for i in ends if i <= limit), default=0)
            text = f'每步最多 ⌊{policy["chunk_budget"]:,} ÷ {block:,}⌋ = {step:,} 块。'
            if load.get("prefix_test") and end and end == common:
                if end % step:
                    text += f"预热先推进到第 {end - end % step:,} 块，最后再推进 {end % step} 块。"
                text += f"短前缀在第 {end:,} 块保存末次完整状态，正式请求可从这里恢复。"
            elif end:
                following = next((i for i in ends if i > common), None)
                if following:
                    text += f"完整请求的第 {following:,} 块已超出共享范围，"
                text += f"共享范围内最后可恢复的是第 {end:,} 块。"
            else:
                text += "共享范围内没有可直接恢复的完整状态。"
            add("状态位置", text)
    dist = r["reference"].get("hit_distribution", [])
    counts = {}
    for row in dist:
        e = row["external_tokens"]
        counts[e] = counts.get(e, 0) + row["requests"]
    missed = counts.pop(0, 0)
    if dist:
        c["requests_with_external_hits"] = n - missed
    text = ""
    if missed:
        if synthetic and not warm and not c["hbm_tokens"] and missed == load["prefix_groups"]:
            text = f"每组首条冷起，{n:,} − {missed:,} = {n - missed:,} 条命中。"
        else:
            text = f"{missed:,} 条没有外池命中。"
    if len(counts) == 1:
        amount, count = next(iter(counts.items()))
        if amount % block == 0:
            text += f"{count:,} 条 × {amount // block:,} 块 × {block:,} token"
        else:
            text += f"{count:,} 条 × {amount:,} token"
        text += f' = {c["hit_tokens"]:,} token。'
    else:
        if counts and len(counts) <= 4:
            text += " + ".join(f"{v:,} × {k:,}" for k, v in sorted(counts.items())) + " = "
        elif counts:
            text += f"{n - missed:,} 条逐条累加，共 "
        text += f'{c["hit_tokens"]:,} token。'
    add("外池命中", text)
    base = f'{n:,} × {load["input_len"]:,} = ' if synthetic else f"{n:,} 条计分请求共 "
    base += f'{c["input_tokens"]:,} token。'
    if r["settings"]["hbm_enabled"]:
        base += f'扣除 HBM 命中 {c["hbm_tokens"]:,}，剩余 {c["query_tokens"]:,} token。'
    add("计分输入", base)
    if synthetic and not c["stable"] and c["upper_tokens"] is not None:
        eligible = n if warm else n - load["prefix_groups"]
        upper = c["upper_tokens"]
        limit = upper // (eligible * block) if eligible else 0
        add("共享前缀上界", f'最多 {eligible:,} 条 × {limit:,} 块 × {block:,} token = {upper:,} token，'
            f'占计分输入 {pct(upper / c["query_tokens"])}。实际可恢复量还受状态位置和调度影响。')
    add(c["label"], (f'{c["hit_tokens"]:,} ÷ {c["query_tokens"]:,} = {pct(c["rate"])}。'
                     if c["query_tokens"] else "全部输入已由本地命中，外池分母为 0，命中率无定义。"))
    return steps
