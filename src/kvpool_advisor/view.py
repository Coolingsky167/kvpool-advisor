"""Shared server-rendered HTML and portable report. No client-side calculation."""

from html import escape
from pathlib import Path

from .capacity_view import (
    assumptions, derivation, number, trace_note, trace_source, workload_name, workload_summary,
)
from .catalog_view import catalog_evidence
from . import __version__
from .editor import editor, objectives, waiting
from .planner import MODES
from .parallel_view import group_name, parallel_panel
from .topology_view import topology_panel
from .replay_view import is_reference, replay_panels, uses_hbm

_GIB = 1 << 30
_MIB = 1 << 20
_STYLE = "\n".join(Path(__file__).with_name(name).read_text(encoding="utf-8")
                   for name in ("style.css", "schedule.css"))
_ICONS = {
    "settings": '<path d="M3 7h6m4 0h8M3 17h11m4 0h3"/><circle cx="11" cy="7" r="2.3"/><circle cx="16" cy="17" r="2.3"/>',
    "save": '<path d="M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5"/>',
    "arrow": '<path d="M4 12h16m-6-6 6 6-6 6"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-9v.3"/>',
    "box": '<path d="m12 2 10 5-10 5L2 7zM2 12l10 5 10-5M2 17l10 5 10-5"/>',
    "chart": '<path d="M4 3v17h17M8 15V9m5 6V4m5 11v-4"/>',
    "table": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M3 15h18M10 10v10"/>',
}


def icon(name):
    return (f'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
            f'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{_ICONS[name]}</svg>')


def _label(i, result):
    w = result.get("workload")
    prefix = result["model"]["name"] + " · " if result["source"] == "catalog" else ""
    return prefix + workload_name(result) if w else f"对象清单 {i + 1}"


def _card(i, report):
    c = report["capacity"]
    r, other = report["placements"]["selected"], report["placements"]["concentrated"]
    multiple = c["services"] > 1
    h = r["headroom_gib"]
    current = r["current_total_gib"]
    margin_only = (r["current_valid"] and not r["fits_current"]
                   and current >= r["calculation"]["without_reserve_gib"])
    if not r["feasible"]:
        status, tone = "超出约束", "red"
    elif not r["current_valid"]:
        status, tone = "核对当前配置", "red"
    elif margin_only:
        status, tone = "计入预留后超线", "amber"
    elif not r["fits_current"]:
        status, tone = "需要扩容", "red"
    elif r["max_busy_pct"] is None:
        status, tone = "无新增分配", "muted"
    elif h < c["step_gib"]:
        status, tone = "余量不足一档", "amber"
    else:
        status, tone = "当前容量充足", "green"
    pressure = r["pressure_gib"]
    percent = 100 * pressure / c["current_gib"] if c["current_gib"] else (100 if pressure else 0)
    addition = (f'外池需增加 {number(r["extra_total_gib"])} GiB' if r["extra_total_gib"] else
                f'比当前少 {number(current - r["total_gib"])} GiB'
                if current > r["total_gib"] else "与当前总容量相同")
    if not r["feasible"]:
        addition = "目标档位超出已知限制"
    elif margin_only:
        addition = f'保留 {number(c["overhead_pct"])}% 时，{addition}'
    description = (f'{c["services"]} 个实例 × {number(r["required_gib"])} GiB / 实例' if multiple
                   else '1 个 LocalService 实例')
    if report["source"] == "catalog":
        description += " · 目录条件估算，未实测"
    stress = ""
    if multiple and r["busy_pct"] < 100:
        stress = f"""<div class="row stress"><span>若新增数据集中到一个实例，外池共需</span>
            <b>{number(other["total_gib"])} GiB{'' if other["feasible"] else ' · 超限'}</b></div>"""
    meter = f'最忙实例规划需求（份额 {number(r["busy_pct"])}%）' if multiple else '外池规划需求'
    bar_width = min(100, percent)
    tag = report["model"]["name"] if report.get("model") else _label(i, report)
    heading = "建议外池 DRAM 总容量"
    if report.get("workload", {}).get("context_warning"):
        heading = "整批保留 DRAM 估算"
        status, tone = "超出上下文上限", "amber"
    return f"""<article class="panel card {tone}">
    <div class="row"><h2>{heading}<span class="index">{escape(tag)}</span></h2>
        <span class="badge">{icon('check' if tone == 'green' else 'info')}{status}</span></div>
    {workload_summary(report)}
    <div class="row baseline"><div class="big">{number(r["total_gib"])} <small>GiB</small></div>
      <div class="aggregate">当前总容量 {number(current)} GiB</div></div>
    <div class="row hint"><span>{description}</span><span>{addition}</span></div>
    {topology_panel(report)}
    <div class="row meterlabel"><span>{meter}</span>
        <span><b>{pressure:,.2f}</b> / {number(r["current_budget_gib"])} GiB 规划额度</span></div>
    <div class="rail" title="全长为当前单实例容量，竖线为规划水线">
        <i style="width:{bar_width:.5f}%"></i><em style="left:{c['waterline_pct']}%"></em></div>
    <div class="row meta"><span>水线内{'余量' if h >= 0 else '缺口'} <strong>{abs(h):,.3f} GiB</strong></span>
        <span>水线 {number(c["waterline_pct"])}%</span></div>
    {stress}
    {parallel_panel(report)}
    </article>"""


def _capacity_chart(reports):
    charts = "".join(derivation(r, _label(i, r) if len(reports) > 1 else "")
                     for i, r in enumerate(reports))
    return f"""<section class="panel block">
      <div class="row"><h2>{icon("chart")}容量推导</h2>
        <span class="index">静态估算 · 未回放</span></div>
      {charts}{assumptions()}</section>"""


def _comparison(reports):
    rows = []
    compare = any(r["capacity"]["services"] > 1 for r in reports)
    extra_header = "<td>全集中时</td><td>最忙实例份额上限</td>" if compare else ""
    for i, report in enumerate(reports):
        d, rev = report.get("demand", {}), report["reverse"]
        r = report["placements"]["selected"]
        def count(key):
            if key not in rev:
                return "—"
            return ("≥" if rev[key] == rev["limit"] else "") + number(rev[key])
        extra = ""
        if compare:
            multi = report["capacity"]["services"] > 1
            share = number(r["max_busy_pct"]) + "%" if multi and r["max_busy_pct"] is not None else "—"
            extra = f'<td>{count("concentrated") if multi else "—"}</td><td>{share}</td>'
        rows.append(f"""<tr><th>{escape(_label(i, report))}</th><td>{number(d['full_keys']) if d else '—'}</td>
        <td>{number(report['allocation']['key_count'])}</td><td>{count("selected")}</td>
        {extra}</tr>""")
    note = ("按固定长度和相同前缀顺序反查。轨迹仅统计本批键数，不推算可留请求数。"
            if any(trace_source(r) != "synthetic" for r in reports)
            else "可留请求数按当前容量和相同前缀顺序估算。")
    return f"""<section class="panel table"><h2>{icon("table")}当前容量反查</h2>
    <div class="scroll"><table><thead><tr><th>场景</th><td>{"前缀键数" if any(r["source"] == "catalog" for r in reports) else "Full 键数"}</td><td>外池总键数</td>
    <td>可留请求数</td>{extra_header}</tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
    <p>{note}破折号表示该项不适用。</p></section>"""


def _state_explanation(report):
    w, d, layout = report["workload"], report["demand"], report["layout"]
    sizes = layout["state_group_bytes"]
    if "parallel" in layout:
        sizes = [piece["key_bytes"] for group in layout["parallel"]["groups"][1:]
                 for piece in group["pieces"] for _ in range(piece["writers"])]
    dep = report["deployment"]
    state_name = "模型" if report["source"] == "catalog" else "线性注意力（GDN）"
    text = (f'{state_name}在特定前缀位置保存状态，以便后续请求从该位置继续计算。'
            f'此模型每份完整状态分为 {len(sizes)} 个键，合计 {number(sum(sizes)/_MIB)} MiB。')
    if report["source"] == "model":
        text += f'卷积状态为 {dep["conv_dtype"].upper()}，递归状态为 {dep["ssm_dtype"].upper()}。'
    recorded = trace_source(report) != "synthetic"
    if recorded:
        label = "份数上界" if d["mode"] == "bounded" else "去重后估算"
        text += f'按{MODES[d["mode"]]}，逐条统计保存位置，{label}为 <b>{d["checkpoints"]:,} 份</b>。'
    elif d["endpoints"]:
        points = "、".join(map(str, d["endpoints"]))
        subject = "预热及续算合计" if w.get("prefix_test") else "各组首条请求"
        text += f'按{MODES[d["mode"]]}，{subject}在第 {points} 块末尾保存状态。'
    if not recorded and d["mode"] == "fixed":
        shared = sum(point <= d["shared_blocks"] for point in d["endpoints"])
        private = len(d["endpoints"]) - shared
        text += (f'每组共享 {shared} 个位置，每条请求另有 {private} 个独立位置。'
                 f'去重后共 {d["key_groups"]:,} × {shared} + {w["data_num"]:,} × {private} = '
                 f'<b>{d["checkpoints"]:,} 份</b>。')
    elif not recorded:
        suffix = "估算" if d["mode"] == "junction" else "上界"
        text += f'按{MODES[d["mode"]]}，状态份数{suffix}为 <b>{d["checkpoints"]:,} 份</b>。'
    heading = "检查点如何计数" if report["source"] == "catalog" else "线性注意力状态如何计数"
    return f'<h3>{heading}</h3><p>{text}</p>'


def _details(i, report, expanded):
    a, c = report["allocation"], report["capacity"]
    r = report["placements"]["selected"]
    lines = []
    if report["source"] != "histogram":
        w, d, l = report["workload"], report["demand"], report["layout"]
        if trace_source(report) != "synthetic":
            lines.append(f"""<p>{_model_summary(report)} · {escape(trace_note(report))}</p>
              <p>按每块 {l["block_size"]:,} token、哈希前瞻 {l["hash_lookahead"]} token 统计。
              全批共 {d["no_sharing_full_keys"]:,} 个完整块，去重后保留 {d["full_keys"]:,} 个前缀块。
              各请求未满一块的尾部不发布。</p>""")
        else:
            lines.append(f"""<p>{_model_summary(report)} ·
        每条 {w["input_len"]:,} 输入 + {w["output_len"]:,} 输出，{w["data_num"]:,} 条，
        并发 {w["concurrency"]:,}，目标重复率 {w["repeat_rate"]:.2%}。</p>
        <p>块长 {l["block_size"]:,}，哈希前瞻 {l["hash_lookahead"]} token。
        每条 {d["full_blocks"]} 个完整块，尾部 {d["tail_tokens"]} token 不发布。
        同组共享 {w["shared_tokens"]:,} token，对应 {d["shared_blocks"]} 块。</p>
        <p>{"前缀块" if report["source"] == "catalog" else "Full"} {"去重块数" if "parallel" in l else "唯一键"} = {d["key_groups"]} × {d["shared_blocks"]} + {w["data_num"]} ×
        ({d["full_blocks"]} − {d["shared_blocks"]}) = {d["full_keys"]:,}。</p>""")
        if l["state_group_bytes"]:
            lines.append(_state_explanation(report))
    lines.append('<div class="scroll"><table><thead><tr><th>对象组</th><td>唯一键数</td><td>每键 MiB</td>'
                 '<td>有效 GiB</td><td>对齐后 GiB</td></tr></thead><tbody>')
    for o in a["objects"]:
        label = group_name(o["kind"]) if report.get("layout", {}).get("state_layer_ids") else o["kind"]
        lines.append(f"""<tr><th>{escape(label)}</th><td>{o["count"]:,}</td>
        <td>{o["key_bytes"]/_MIB:,.5f}</td><td>{o["payload_bytes"]/_GIB:,.6f}</td>
        <td>{o["allocated_bytes"]/_GIB:,.6f}</td></tr>""")
    multiple = c["services"] > 1
    placement = (f'最忙实例承担 {number(r["busy_pct"])}% 的新增分配，规划需求为 {r["pressure_gib"]:,.6f} GiB。'
                 if multiple else "")
    split = (f'每个实例需 {number(r["required_gib"])} GiB，{c["services"]} 个实例合计'
             if multiple else "外池共需")
    lines.append(f"""</tbody></table></div><h3>外池 DRAM 总容量如何计算</h3>
    <p>每键按 {a['alignment_bytes']:,} B 对齐，合计 {a['allocated_bytes']/_GIB:,.6f} GiB。
    加上 {number(c['overhead_pct'])}% 额外预留（{r['calculation']['reserve_gib']:,.6f} GiB），以及每个实例已有的 {number(c['occupied_gib'])} GiB
    和暂存的 {number(c['temporary_gib'])} GiB，外池规划需求为 {r['pool_pressure_gib']:,.6f} GiB。
    {placement}按 {number(c['waterline_pct'])}% 水线反推，向上取整到 {number(c['step_gib'])} GiB 的倍数。
    {split} <b>{number(r['total_gib'])} GiB</b>。</p>""")
    hybrid = bool(report.get("layout", {}).get("state_group_bytes"))
    if hybrid and "sensitivity" in report:
        compare = multiple and r["busy_pct"] < 100
        column = "<td>全集中时总量 GiB</td>" if compare else ""
        lines.append('<h3>保存策略对比</h3><div class="scroll"><table><thead><tr><th>策略</th>'
                     f'<td>状态份数</td><td>分配 GiB</td><td>建议总量 GiB</td>{column}</tr></thead><tbody>')
        for key, row in report["sensitivity"].items():
            title = MODES[key]
            if key == "bounded":
                title += f' ≤ {report["policy"]["max_states"]}'
            if "unavailable" in row:
                lines.append(f'<tr><th>{title}</th><td colspan="{4 if compare else 3}">{escape(row["unavailable"])}</td></tr>')
            else:
                extra = f'<td>{number(row["concentrated_total_gib"])}</td>' if compare else ""
                lines.append(f"""<tr><th>{title}</th><td>{row['checkpoints']:,}</td>
                    <td>{row['allocated_bytes']/_GIB:,.4f}</td><td>{number(row['total_gib'])}
                    {'' if row['feasible'] else '超限'}</td>{extra}</tr>""")
        lines.append(f"""</tbody></table></div><p>若取消前缀共享且每个公开块都保留完整状态，
        该键域分配上界为 {report["unshared_dense_bytes"]/_GIB:,.3f} GiB。</p>""")
    elif "unshared_dense_bytes" in report:
        lines.append(f'<p>若取消前缀共享，外池分配量为 {report["unshared_dense_bytes"]/_GIB:,.3f} GiB。</p>')
    warnings = report.get("demand", {}).get("warnings", []) + r["warnings"]
    if "reason" in report["reverse"]:
        warnings = warnings + [report["reverse"]["reason"]]
    if warnings:
        lines.append("<ul>" + "".join(f"<li>{escape(w)}</li>" for w in warnings) + "</ul>")
    return f"""<details class="panel breakdown" {"open" if expanded else ""}>
        <summary>{escape(_label(i, report))} · 计算明细{'与策略对比' if hybrid and 'sensitivity' in report else ''}</summary><div>{''.join(lines)}</div></details>"""


def _model_summary(report):
    model = report["model"]
    parts = [escape(model["name"])]
    if report["source"] == "model":
        if model.get("weight_format"):
            parts.append("权重 " + escape(model["weight_format"]))
        parts.append("KV " + report["deployment"]["kv_dtype"].upper())
    elif report["source"] == "catalog":
        labels = model["precision_labels"]
        if "replay" in report and is_reference(report["replay"]):
            if model.get("weight_format"):
                parts.append("权重 " + escape(model["weight_format"]))
            parts.extend(name + " " + escape(labels[key]) for key, name in
                         (("kv", "KV"), ("index", "索引"), ("recurrent", "递归")) if key in labels)
        else:
            parts.append("KV " + escape(labels["kv"]))
        parts.append("目录估算 · 未实测")
    return " · ".join(parts)


def _evidence(report):
    text = catalog_evidence(report)
    w = report.get("workload", {})
    if text and w.get("min_input") != w.get("max_input"):
        return '<p>下方单请求构成按最长输入展示。整批净量按轨迹中各条请求的实际长度去重。</p>' + text
    return text


def _results(reports, interactive):
    if any("replay" in r for r in reports):
        blocks = []
        for i, report in enumerate(reports):
            if "replay" not in report:
                blocks.append(_results([report], interactive))
                continue
            blocks.append(replay_panels(report, _model_summary(report), interactive))
            if is_reference(report["replay"]):
                continue
            blocks.append(_evidence(report))
            static = report["placements"]["selected"]
            blocks.append(f"""<details class="panel breakdown">
                <summary>静态对照 · 整批保留 {number(static['total_gib'])} GiB{'' if static['feasible'] else ' · 超限'}</summary>
                <div>{derivation(report)}{assumptions()}</div></details>""")
        return '<div class="results">' + "".join(blocks) + '</div>'
    cards = "".join(_card(i, r) for i, r in enumerate(reports))
    details = "".join(_details(i, r, not interactive) for i, r in enumerate(reports))
    notes = list(dict.fromkeys(x for r in reports for x in r["assumptions"]))
    if any(r["capacity"]["host_gib"] is None for r in reports):
        notes.insert(0, "未提供主机净预算的场景仅作条件试配，请核对可注册内存。")
    for i, report in enumerate(reports):
        selected = report["placements"]["selected"]
        if selected["host_fits"] is False:
            notes.insert(0, f'{_label(i, report)}的目标档位超过主机净预算 {number(selected["host_shortfall_gib"])} GiB。')
        if selected["limit_fits"] is False:
            notes.insert(0, f'{_label(i, report)}的目标档位超过单服务上限。')
    foot = "".join(f"<li>{escape(n)}</li>" for n in notes)
    evidence = "".join(_evidence(r) for r in reports)
    return f"""<div class="results"><div class="cards">{cards}</div>{evidence}{_capacity_chart(reports)}
        {_comparison(reports)}<div class="detailgroup">{details}</div>
        <section class="notes"><h3>{icon('info')} 估算条件</h3><ul>{foot}</ul></section></div>"""


def results_html(reports):
    return _results(reports, interactive=True)


def page(reports, fields=None, error=""):
    interactive = fields is not None
    tools, script = "", ""
    if interactive:
        disabled = "disabled" if not reports else ""
        tools = f"""<div class="tools">
          <button form="planner" type="submit" hidden data-calculate>计算容量</button>
          <button form="planner" formaction="/report.json" data-export {disabled}>结果 JSON</button>
          <button class="dark" form="planner" formaction="/report.html" data-export {disabled}>{icon("save")}导出报告</button>
        </div>"""
        subtitle = "切换配置只更新参数，点击计算后生成容量建议。"
        alert = f'<div class="error panel" role="alert"><h2>{icon("info")}请核对输入</h2><p>{escape(error)}</p></div>'
        live = _results(reports, True) if reports else alert if error else ""
        kind = "replay" if reports and "replay" in reports[0] else "static" if reports else ""
        body = f"""<form method="post" id="planner" action="/" class="workspace" data-computed="{kind}">
          {editor(fields, icon)}
          <div class="rightcol">{objectives(fields, icon)}
            <div class="output" id="results">
              <div id="notice" role="status" aria-live="polite" hidden></div>
              <div id="standby" {"hidden" if live else ""}>{waiting(icon)}</div>
              <div id="report">{live}</div>
            </div>
          </div>
        </form>"""
        title = ""
        script = '<script src="/planner.js" defer></script>'
    else:
        replay = any("replay" in r for r in reports)
        single = any("replay" in r and is_reference(r["replay"]) for r in reports)
        subtitle = "按输入顺序逐条回放 · 每档独立冷起" if replay else "共享外池 · 整批保留 · 静态估算"
        if single:
            subtitle = "按输入顺序统计前缀复用"
        if reports and "model" in reports[0] and all(
                "model" in r and _model_summary(r) == _model_summary(reports[0]) for r in reports):
            subtitle = _model_summary(reports[0])
        label = "顺序回放" if replay else "整批保留 · 静态估算"
        if any("schedule" in r.get("replay", {}) for r in reports):
            label = ("单 P 并发回放" if all("schedule" in r.get("replay", {}) for r in reports)
                     else "回放对照")
            if subtitle.startswith("按输入顺序逐条"):
                subtitle = "按轮调度 · 每档独立冷起"
            js = Path(__file__).with_name("schedule.js").read_text(encoding="utf-8")
            script = f"<script>{js}</script>"
        if single and all("replay" in r and is_reference(r["replay"]) for r in reports):
            label = ("前缀 LRU 回放" if any(uses_hbm(r["replay"]) for r in reports) else "单层外池回放")
        title = f'<small>{label}</small>'
        body = f'<div class="snapshot"><div id="results">{_results(reports, False)}</div></div>'
    return f"""<!doctype html><html lang="zh-CN"><head>
    <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
    <title>KV Pool · DRAM 容量规划</title><style>{_STYLE}</style>{script}</head><body>
    <header><div class="wrap row"><div class="brand"><span class="logo">{icon('box')}</span>KV Pool
      <span class="version">V{__version__}</span></div><span class="offline"><i></i>本地计算　·　纯 DRAM</span></div></header>
    <main class="wrap"><div class="row head"><div><div class="mode-title"><h1>DRAM 容量规划</h1>{title}</div>
    <p>{subtitle}</p></div>{tools}</div>{body}</main></body></html>"""
