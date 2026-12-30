"""Present pool sizing and the current installation as two separate quantities."""

from decimal import Decimal
from html import escape

from .capacity_view import grouped, number
from .ceiling import pct
from .parallel_view import pp_lookup_note
from .topology_view import topology_panel


def _scenario(report):
    r, load = report["replay"], report["workload"]
    labels = [escape(report["model"]["name"])]
    if parallel := report["layout"].get("parallel"):
        labels.append(f'TP{parallel["tp"]} × PP{parallel["pp"]}')
    if "minimum_qsa_block" in report["layout"]:
        dtype = "FP32" if report["deployment"]["ssm_dtype"] == "fp32" else "BF16 / FP16"
        labels.append(f"GDN 递归状态 {dtype}")
    if grouped(report):
        labels.append(f'{load["prefix_num"]:,} 组前缀')
    if not load.get("trace_source"):
        labels.append("开启预热" if load.get("prefix_test") else "不预热")
    else:
        labels.append("按轨迹回放")
    labels.append(f'单 P 并发 {r["schedule"]["concurrency"]:,}' if "schedule" in r else "串行回放")
    labels.append("先查 HBM" if r["settings"]["hbm_enabled"] else "直接查外池")
    labels.append(f'块长 {report["layout"]["block_size"]:,}')
    labels.append(f'预算 {report["policy"]["chunk_budget"]:,} token')
    return " · ".join(labels)


def _tier_contribution(replay):
    current = replay["current"]
    if not replay["settings"]["hbm_enabled"] or not current:
        return ""
    misses = current["tokens"] - current["hbm_tokens"]
    hint = (f'外池命中率按本地未命中的 {misses:,} 个 token 计算。' if misses
            else "本地已覆盖全部计分输入，外池命中率无分母。")
    if current["hbm_tokens"] and not current["external_tokens"] and not replay["reference"]["external_tokens"]:
        hint += "无限容量对照中外池也没有额外命中。"
    return f"""<div class="dv-tiers">
        <span>当前 {number(current["gib"])} GiB · 占全部计分输入</span>
        <strong>综合复用 {pct(current["reuse_rate"])}</strong>
        <span>HBM 复用 {pct(current["hbm_rate"])}　外池额外复用 {pct(current["external_share"])}</span>
        <small>{hint}</small></div>"""


def _targets(summary, target, sampled, interactive):
    if not summary["comparisons"]:
        return ""
    cells = []
    for item in summary["comparisons"]:
        goal, amount = item["goal"], item["gib"]
        label = f'{number(amount)} GiB' if amount is not None else (
            "不可达" if item["unreachable"] else "未找到")
        content = f'<span>{goal}%</span><b>{label}</b>'
        if interactive:
            cells.append(f'<button type="button" data-set-goal="{goal}" '
                         f'aria-label="查看外池命中目标 {goal}%，{label}" '
                         f'aria-pressed="{str(target == goal).lower()}">{content}</button>')
        else:
            cells.append(f'<div>{content}</div>')
    hint = "样本内首档" if sampled else "扫描内首档"
    if interactive:
        hint += " · 点击切换目标"
    return f'<div class="dv-targets"><small>{hint}</small><div>{"".join(cells)}</div></div>'


def _split(report):
    r = report["replay"]
    summary = r["capacity_overview"]
    deployment, dist = report.get("pool_deployment"), r.get("distribution")
    if not deployment or not dist:
        return ""
    n, total = dist["services"], dist["current_total_gib"]
    rec = summary.get("recommendation")
    each = rec["each_gib"] if rec else summary.get("focus_each_gib")
    extra = rec or dist
    deployable = summary["layout_ok"] and each is not None and summary["verdict"] in ("met", "explore")
    current = number(report["capacity"]["current_gib"])
    label = "达标配置" if summary["verdict"] == "met" else "最高命中档"
    if rec and rec["gib"] != rec["first_gib"]:
        label = "建议配置" if summary["verdict"] == "met" else "建议试配"
    allocation = (f'{label}　{n} × {number(each)} GiB' if deployable else
                  f'当前配置　{n} × {current} GiB')
    info = []
    if n > 1:
        info.append(f'共享池均分估算。当前 {n} × {current} = {number(total)} GiB，'
                    f'全池可配置步长 {number(dist["step_total_gib"])} GiB。')
        if deployable and rec and rec["gib"] != rec["first_gib"]:
            info.append(f'取整前首档为 {n} × {number(summary["focus_each_gib"])} GiB。')
        if deployable and extra["extra_total_gib"]:
            info.append(f'需新增 {number(extra["extra_total_gib"])} GiB，每实例增加 {number(extra["extra_each_gib"])} GiB。')
        ref = dist["reference_first_gib"]
        if deployable and ref is not None and ref != summary["focus_gib"]:
            info.append(f'已测全池参考首档为 {number(ref)} GiB，均分后按实际可配置档的命中率判定。')
    if dist["fixed_total_bytes"]:
        info.append(f'全池固定占用 {number(dist["fixed_total_bytes"] / 2**30)} GiB。')
    if r["settings"].get("backend") == "mooncake":
        info.append(f'基础驱逐比例 {number(r["settings"]["mooncake_eviction_pct"])}%。'
                    "按同一组逻辑 KV 对象估算。读租约仅按调度轮次近似，实际回收时机可能不同。")
    return f"""<div class="dv-split">
      <strong>{allocation}</strong>
      <span>{escape(deployment["owner"])} · <code>{escape(deployment["parameter"])}</code></span>
      {topology_panel(report)}
      {'<small>' + ''.join(info) + '</small>' if info else ''}
    </div>"""


def sizing_note(rec, sampled, explore=False):
    """Explain the deployment suggestion separately from the first simulated point."""
    if not rec or not rec["unit_gib"]:
        return ""
    scope = "样本内" if sampled else "扫描内"
    label = "最高命中首档" if explore else "首个达标档"
    start = f'{scope}{label} {number(rec["first_gib"])} GiB。'
    if rec.get("reserve_base_gib") is not None:
        return (start + f'参考点 {number(rec["reserve_base_gib"])} GiB 已达到相同命中率，'
                f'按进程均分后已含 {rec["reserve_gib"]} GiB 预留，不再加一档。')
    if rec["fallback"]:
        why = {"untested": "未在扫描中实算", "infeasible": "不满足资源或写入约束",
               "regression": "未达标或命中率回落"}[rec["fallback"]]
        return start + f'取整档 {number(rec["preferred_gib"])} GiB {why}，保留首档。'
    if rec["gib"] == rec["first_gib"]:
        return start + "已符合推荐步长。"
    reserve = f'预留 {rec["reserve_gib"]} GiB 后' if rec["reserve_gib"] else ""
    return (start + f'全池{reserve}按 {rec["unit_gib"]} GiB 向上取整并对齐注册步长，'
            f'建议 {number(rec["gib"])} GiB，已回放验证。')


def decision(report, interactive=False):
    r = report["replay"]
    summary, current, opts = r["capacity_overview"], r["current"], r["settings"]
    result, valid = summary["verdict"], summary["layout_ok"]
    lookup = summary.get("pp_lookup")
    target = opts["external_target_pct"]
    goal = f'{number(target)}%' if target is not None else ""
    amount, rate = summary["focus_gib"], summary["focus_rate"]
    rec = summary.get("recommendation")
    rounded = rec and rec["gib"] != rec["first_gib"]
    if rounded and result == "met":
        amount, rate = rec["gib"], rec["external_rate"]
    sampled = r["sampled"]
    scope = "样本内" if sampled else "扫描内"
    count = (f'抽样 {len(r["points"])} / {r["candidate_count"]} 档' if sampled
             else f'逐档扫描 · 步长 {number(report["capacity"]["step_gib"])} GiB')
    status = "外池 DRAM 容量"
    if result == "unreachable":
        status = f"外池命中目标 {goal} 不可达"
    elif result == "met":
        status = f"外池命中目标 {goal} 可达" if goal else "外池目标可达"
    elif result == "not_found":
        status = (f'当前档达到 {goal}，超出扫描范围' if current and current.get("meets")
                  else f'{scope}未找到达标档位' + (f' · 目标 {goal}' if goal else ""))
    if not valid and result != "unreachable":
        status = "块长不满足部署要求 · 仅作对照"
    elif valid and lookup:
        status += " · 需核对跨阶段复用"

    caption = "达到上限的首档" if summary["at_bound"] else "最高命中率的首档"
    rate_label = "理论最高命中率" if summary["at_bound"] else f"{scope}最高命中率"
    if result == "met":
        caption = "最小达标 DRAM 总量"
        rate_label = "达标档外池命中率"
    caption = scope + caption
    if rounded and result == "met":
        caption, rate_label = "建议外池 DRAM 总量", "建议档外池命中率"
    elif lookup:
        caption = "模拟" + caption
    if not valid:
        caption, rate_label, rate = "部署容量", r["ceiling"]["label"], r["ceiling"]["rate"]
    elif amount is None:
        caption, rate_label, rate = "可选容量", r["ceiling"]["label"], r["ceiling"]["rate"]

    delta = ""
    if not valid:
        capacity = '<b class="dv-word">暂不推荐</b>'
        delta = "请先调整块长"
    elif amount is None:
        capacity = '<b class="dv-word">未找到</b>'
        delta = "无可选的正命中档位"
    else:
        capacity = f'<b class="big">{number(amount)} <small>GiB</small></b>'
        if current:
            diff = Decimal(str(amount)) - Decimal(str(current["gib"]))
            delta = ("与当前容量相同" if not diff else
                     f'比当前{"多" if diff > 0 else "少"} {number(float(abs(diff)))} GiB')
        if result == "unreachable":
            delta = "仅供对照，未达到目标"
        elif result == "not_found":
            delta = "仅供对照"

    subtitle = "外池复用 / 本地未中" if opts["hbm_enabled"] else "外池复用 / 计分输入"
    if result == "unreachable" and rate is not None:
        gap = Decimal(str(target)) - Decimal(str(rate)) * 100
        if gap > 0:
            subtitle = f"距目标差 {gap:.2f} 个百分点" if gap >= Decimal("0.01") else "精确值略低于目标"
    dist = r.get("distribution", {})
    current_label = f'当前 {number(dist.get("current_total_gib", report["capacity"]["current_gib"]))} GiB'
    current_rate = pct(current["external_rate"]) if current else "—"
    current_note = "当前档未评估"
    if current:
        current_note = "当前档外池命中率"
        if not valid:
            current_note = "仅作逻辑对照"
        elif not current["feasible"]:
            current_note = "当前档不可选"
        elif current["meets"] is not None:
            current_note = "当前档已达标" if current["meets"] else "当前档未达标"

    sizing = sizing_note(rec, sampled, result == "explore")
    notes = [escape(sizing)] if sizing else []
    if not valid:
        minimum = report["layout"]["minimum_qsa_block"]
        notes.append(f'当前块长 {report["layout"]["block_size"]:,} 不满足 Ascend 页对齐要求。'
                     f'此 TP{report["deployment"]["tp"]} 配置需至少 {minimum:,} token，且为 128 的倍数。')
    if result in ("unreachable", "not_found"):
        notes.append(escape(r["reason"]))
    elif valid and result == "explore":
        if amount is not None:
            if summary["at_bound"]:
                notes.append("未设置复用目标。上方给出达到本场景理论最高命中率的首个可用档位。")
            else:
                notes.append("未设置复用目标。上方给出本次扫描中外池命中率最高的首个可用档位。")
        else:
            notes.append("未设置复用目标。本次扫描未找到有外池命中且符合资源约束的档位。")
    elif valid and r.get("sustained_gib") != summary["focus_gib"] and "sustained_gib" in r and not sampled:
        notes.append(escape(r["reason"]))
    elif valid and amount is not None and target is not None:
        notes.append(f"目标为 {goal}，按未舍入的 token 比例选档。")
    if valid and sampled and result != "not_found":
        notes.append("仅比较抽样档位，未测容量可能更小。")
    if valid and result == "unreachable" and grouped(report):
        load, ceiling = report["workload"], r["ceiling"]
        if not load.get("prefix_test") and not load.get("trace_source"):
            notes.append("未预热时每组首条请求冷起。")
        elif load.get("prefix_test") and not opts["hbm_enabled"] and ceiling["stable"]:
            blocks = report["demand"]["shared_blocks"]
            recover = blocks * report["layout"]["block_size"]
            if recover * load["data_num"] == ceiling["hit_tokens"]:
                notes.append(f'预热后每条最多复用 {blocks:,} 个完整共享块，即 {recover:,} / {load["input_len"]:,} token。')
    warn = " dv-alert" if not valid or result in ("unreachable", "not_found") else ""
    compatibility = (f'<p class="dv-compat">{escape(pp_lookup_note(lookup))}</p>' if lookup else "")
    explanation = f'<p class="rp-verdict">{"".join(notes)}</p>' if notes else ""
    backend = escape(r.get("backend", {}).get("name", "MemCache"))
    n = dist.get("services", 1)
    config = "单实例 DRAM 估算" if n == 1 else f"{n} 实例均分"
    mode = escape(report.get("pool_deployment", {}).get("mode", "standalone"))
    return f"""<div class="dv-result{warn}">
      <div class="row"><h2>{status}</h2><span class="index">{backend} · {mode} · {config} · {count}</span></div>
      <p class="dv-scenario">{_scenario(report)}</p>
      <div class="dv-summary">
        <div><span>{caption}</span>{capacity}<small>{delta}</small></div>
        <div><span>{rate_label}</span><b>{pct(rate)}</b><small>{subtitle}</small></div>
        <div><span>{current_label}</span><b>{current_rate}</b><small>{current_note}</small></div>
      </div>
      {_tier_contribution(r)}{explanation}{_split(report)}{compatibility}{_targets(summary, target, sampled, interactive)}
    </div>"""
