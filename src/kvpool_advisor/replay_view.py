"""Present replay decisions, measured counts and evidence from the planner."""

from html import escape

from .capacity_view import grouped, number, trace_note, trace_source, workload_summary
from .planner import MODES
from .ceiling import pct as _pct
from .decision_view import decision
from .parallel_view import parallel_panel
from .schedule_view import render_schedule

_GIB = 1 << 30


def is_reference(replay):
    """The reference report schema predates the independent accounting switch."""
    return "single" in replay


def uses_hbm(replay):
    return replay["settings"].get("hbm_enabled", True)


def _gib(value):
    return "无限容量参照" if value is None else f"{number(value)} GiB"


def _summary(report, model, interactive=False):
    r, load = report["replay"], report["workload"]
    ref = r["reference"]
    selected = r["selected_gib"]
    current = r["current"]
    if selected is not None:
        p = next(item for item in r["points"] if item["gib"] == selected)
        heading = "抽样中最小达标 DRAM 总量" if r.get("sampled") else "扫描内最小达标 DRAM 总量"
        context = f'当前外池 {_gib(report["capacity"]["current_gib"])}'
        if current:
            context += f' · 外池命中 {_pct(current["external_rate"])}'
    elif current is not None:
        p = current
        heading = "当前外池 DRAM 总量"
        context = "当前档模拟" if p["feasible"] else "当前档不可选"
    else:
        p = r["reference"]
        heading, context = "无限容量参照", "当前档未评估"
    if not is_reference(r):
        return _pool_summary(report, model, p, interactive)
    value = (f'{number(p["gib"])} <small>GiB</small>' if p["gib"] is not None
             else f'{number(p["external_tokens"])} <small>外池复用 token</small>')
    local = uses_hbm(r)
    index = "前缀 LRU 扩展 · HBM + DRAM" if local else "网站对照 · 单层外池"
    if current and current.get("underfilled"):
        context += " · 当前档预热未满"
    header = f"""<article class="card panel rp-panel">
      <div class="row"><h2>{heading}</h2><span class="index">{index} · 单实例</span></div>
      {workload_summary(report)}
      <div class="row baseline"><div class="big">{value}</div><div class="aggregate">{context}</div></div>
      <p class="rp-verdict">{escape(r['reason'])}</p>"""
    if report["model"].get("id") == "qwen3.8-flash-next":
        header += '<p class="rp-caution">网站未提供 Flash-Next 选项。此处仅按主干 KV 和索引推算，未计 GDN、PLE 等状态。</p>'
    return header + _single_metrics(r, p, model) + "</article>"


def _pool_summary(report, model, p, interactive):
    r, load = report["replay"], report["workload"]
    current, ref, local = r["current"], r["reference"], uses_hbm(r)
    cards = _metrics(r, p)
    caution = ""
    if not p["external_tokens"] and ref["external_tokens"] and p.get("causes", {}).get("evicted"):
        caution = (f'<p class="rp-caution">本档有 {p["causes"]["evicted"]:,} 条请求因所需缓存键已被驱逐而未命中。'
                   '扩大外池后，命中率仍受共享前缀和可恢复位置限制。</p>')
    if p["hbm_tokens"] != ref["hbm_tokens"]:
        caution += (f'<p class="rp-caution">HBM 命中量也发生了变化。无限容量时综合复用率为 {_pct(ref["reuse_rate"])}，'
                   f'该档为 {_pct(p["reuse_rate"])}。</p>')
    warm = p.get("warmup")
    segment = "不预热，全部计分"
    if warm:
        segment = f'额外预热 {warm["requests"]:,} 条，{load["data_num"]:,} 条正式请求全部计分'
        caution += (f'<p>预热写入 {warm["writes"]:,} 键，驱逐 {warm["evictions"]:,} 键，'
                    f'写入失败 {warm["failures"]:,} 次，正式请求开始前占用 {warm["used_bytes"]/_GIB:,.3f} GiB。</p>')
    concurrency = (f'原始并发 {load["concurrency"]:,}，'
                   if load.get("concurrency_known", trace_source(report) == "synthetic") else "")
    flow = concurrency + "按输入顺序逐条回放"
    if "schedule" in r:
        flow = f'单 P 并发 {r["schedule"]["concurrency"]:,}，正式调度 {p["steps"]:,} 轮'
        caution += (f'<p>外池探测 {p["probes"]:,} 次，准入时匹配 {p["matched_tokens"]:,} token。'
                    '重复探测不重复计分。</p>')
        if current and "serial" in current:
            old = current["serial"]
            caution += (f'<p class="rp-compare"><b>当前 {_gib(current["gib"])} · 外池命中率</b>　'
                        f'串行 {_pct(old["external_rate"])}　单 P {_pct(current["external_rate"])}'
                        f'　<span>正式驱逐 {old["evictions"]:,} → {current["evictions"]:,} 键</span></p>')
    split = f'HBM 复用 {p["hbm_tokens"]:,}，外池额外复用' if local else "HBM 跨请求复用已关闭，外池复用"
    return f"""<article class="card panel rp-panel">
      {decision(report, interactive)}
      {parallel_panel(report)}
      <details class="rp-audit dv-details"><summary>查看回放明细 · {_gib(p["gib"])} · 请求、净量与读写</summary>
      {workload_summary(report)}
      <div class="rp-kpis">{cards}</div>{caution}
      <p>{model} · {flow}，{segment}。</p>
      <p>输入 {p['tokens']:,} token，{split} {p['external_tokens']:,}（占输入
        {_pct(p["external_share"])}），需计算 {p["computed_tokens"]:,}。</p>
      <p>计分期间外池读取 {p["reads"]:,} 键，写入 {p["writes"]:,} 键，驱逐 {p["evictions"]:,} 键，
        写入失败 {p["failures"]:,} 次，全程峰值占用 {p["peak_bytes"]/_GIB:,.3f} GiB。</p>
        </details></article>"""


def _metrics(r, p):
    local = uses_hbm(r)
    ceiling = r["ceiling"]
    metrics = []
    if local:
        metrics.append(("HBM 命中率", p["hbm_rate"], "本地 / 计分输入"))
    metrics.append(("外池命中率", p["external_rate"], "外池 / 本地未中" if local else "外池 / 计分输入"))
    if local:
        metrics.append(("综合复用率", p["reuse_rate"], "两级复用 / 计分输入"))
    metrics.append((ceiling["label"], ceiling["rate"], "外池容量无限 · 同一计分区间"))
    return "".join(f'<div><span>{k}</span><b>{_pct(v)}</b><small>{note}</small></div>'
                   for k, v, note in metrics)


def _ceiling(report):
    r = report["replay"]
    c = r["ceiling"]
    items = "".join(f'<li><b>{escape(x["title"])}</b><span>{escape(x["text"])}</span></li>' for x in c["steps"])
    note = "按相同的请求顺序、预热方式和保存策略，将外池容量设为无限后再回放一次。"
    if uses_hbm(r):
        note += "本地预算保持不变。"
    if not c["stable"]:
        note += "不同容量可能改变命中路径，这个参照值不能作为硬上限。"
    return f"""<section class="panel block rp-panel">
      <div class="row"><h2>{c['label']}怎么算</h2><span class="index">外池 · 按 token 计</span></div>
      <p>{note}</p><ol class="rp-math">{items}</ol>
    </section>"""


def _single_metrics(r, p, model):
    info = r["single"]
    if info.get("prefix_warmup_requests"):
        segment = f'额外预热 {info["warmup_requests"]:,} 条，{info["measured_requests"]:,} 条正式请求全部计分'
    elif info["warmup_requests"]:
        segment = f'前 {info["warmup_requests"]:,} 条预热，后 {info["measured_requests"]:,} 条计分'
    else:
        segment = "不预热，全部计分"
    blocks = (f'此档可容纳 {p["capacity_blocks"]:,} 块。' if p.get("capacity_blocks") is not None else "")
    cards = _metrics(r, p)
    local = f'HBM 复用 {p["hbm_tokens"]:,}，' if uses_hbm(r) else ""
    return f"""<div class="rp-kpis">{cards}</div>
      <p>{model} · {segment}。</p>
      <p>计分输入 {p['tokens']:,} token，{local}外池命中 {p['external_tokens']:,}，
        需计算 {p['computed_tokens']:,}。{blocks}计分期间读取 {p['reads']:,} 块，写入 {p['writes']:,} 块，
        驱逐 {p['evictions']:,} 块。</p>"""


def _curve(r):
    """Draw actual scan samples. The chart does not interpolate a passing budget."""
    points = r["points"]
    if not points:
        return "<p>没有可展示的扫描档位。</p>"
    settings = r["settings"]
    single = is_reference(r)
    series = [("external_rate", "外池命中率", "teal", settings["external_target_pct"])]
    if uses_hbm(r):
        series.append(("hbm_rate", "HBM 命中率", "purple", None))
    ceiling = max(1, *(p[key] or 0 for p in points for key, *_ in series))
    lo, hi = points[0]["gib"], points[-1]["gib"]

    def x(point):
        return 1000 * (point["gib"] - lo) / (hi - lo) if hi != lo else 500

    def y(rate):
        return 160 * (1 - rate / ceiling)

    legend, paths, labels = [], [], []
    for i in range(5):
        pos = 40 * i
        paths.append(f'<path d="M0 {pos}H1000" class="rp-grid"/>')
        labels.append(f'<span style="top:{25*i}%">{ceiling*(1-i/4):.0%}</span>')
    limit = r["ceiling"]
    overview = r.get("capacity_overview", {})
    recommendation = overview.get("recommendation")
    suggested = (recommendation["gib"] if recommendation and
                 recommendation["gib"] != recommendation["first_gib"] else None)
    marked, marker_label = r["trace_gib"], "当前"
    if overview.get("layout_ok", True):
        if r["selected_gib"] is not None:
            marked = r["selected_gib"]
            marker_label = "样本内最小达标" if r.get("sampled") else "最小达标"
        elif overview.get("focus_gib") is not None:
            marked = overview["focus_gib"]
            scope = "样本内" if r.get("sampled") else "扫描内"
            marker_label = scope + ("上限首档" if overview["at_bound"] else "最高命中率首档")
    elif r["current"]:
        marked = r["current"]["gib"]
    for key, title, color, target in series:
        legend.append(f'<span class="rp-{color}">{title}</span>')
        if target is not None:
            paths.append(f'<path class="rp-target rp-{color}" d="M0 {y(target/100):.4f}H1000"/>')
            legend[-1] += f'<small>虚线目标 {number(target)}%</small>'
        pen, coords = "M", []
        for p in points:
            if p[key] is None:
                pen = "M"
            else:
                coords.append(f'{pen}{x(p):.3f} {y(p[key]):.4f}')
                pen = "L"
        if coords:
            paths.append(f'<path d="{" ".join(coords)}" class="rp-{color} rp-line"/>')
    if limit["rate"] is not None:
        legend.append(f'<span class="rp-limit">{limit["label"]} {_pct(limit["rate"])}</span>')
        paths.append(f'<path class="rp-limit" d="M0 {y(limit["rate"]):.4f}H1000"/>')
    # One hover target per capacity, with keyboard-accessible equivalents below.
    for idx, p in enumerate(points):
        pos = x(p)
        if p["gib"] == marked:
            paths.append(f'<path d="M{pos:.3f} 0V160" class="rp-mark"/>')
            legend.append(f'<b>{marker_label} {_gib(marked)}</b>')
        if p["gib"] == suggested:
            paths.append(f'<path d="M{pos:.3f} 0V160" class="rp-mark rp-try"/>')
            legend.append(f'<b class="rp-try-label">建议试配 {_gib(suggested)}</b>')
        if len(points) <= 32 or p["gib"] in (marked, suggested):
            for key, _, color, _ in series:
                if p[key] is not None:
                    paths.append(f'<circle class="rp-{color}" cx="{pos:.3f}" cy="{y(p[key]):.4f}" r="4"/>')
        tooltip = " · ".join(f"{title} {_pct(p[key])}" for key, title, *_ in series)
        if p.get("underfilled"):
            tooltip += " · 预热未满，仅供观察"
        left = (pos + x(points[idx - 1])) / 2 if idx else 0
        right = (pos + x(points[idx + 1])) / 2 if idx + 1 < len(points) else 1000
        fill = "#edb15233" if p.get("underfilled") else "transparent"
        paths.append(f'<rect x="{left:.3f}" width="{right-left:.3f}" height="160" fill="{fill}">'
                     f'<title>{_gib(p["gib"])} · {tooltip} · 驱逐 {p["evictions"]:,} {"块" if single else "键"}</title></rect>')
    if single and any(p.get("underfilled") for p in points):
        legend.append('<span style="--series:#edb152">预热未满 · 仅展示</span>')
    ticks = sorted({round(i * (len(points)-1) / 4) for i in range(5)})
    if r.get("display_sampled"):
        # Adjacent capacities around the recommendation can be much closer
        # than the other displayed points. Avoid overlapping tick labels.
        ticks = [0]
        for i in range(1, len(points) - 1):
            if x(points[ticks[-1]]) + 200 <= x(points[i]) <= 800:
                ticks.append(i)
        if len(points) > 1:
            ticks.append(len(points) - 1)
    ticks = "".join(f'<span style="left:{x(points[i])/10:.3f}%">{number(points[i]["gib"])}</span>' for i in ticks)
    return f"""<div class="rp-legend">{''.join(legend)}</div>
        <div class="rp-plot">
          <div class="rp-y">{''.join(labels)}</div>
          <svg viewBox="0 0 1000 160" preserveAspectRatio="none" role="img" aria-label="容量与命中率，数值见下方明细">
            {''.join(paths)}
          </svg>
          <div class="rp-x">{ticks}</div>
        </div>
        <div class="rp-caption">外池 DRAM 总量（GiB）</div>"""


def _audit(r):
    single = is_reference(r)
    rec = r.get("capacity_overview", {}).get("recommendation")

    def row(p, name):
        chosen = p["gib"] is not None and p["gib"] == r["selected_gib"]
        if p["gib"] is None:
            status = "参照"
        elif not r.get("capacity_overview", {}).get("layout_ok", True):
            chosen, status = False, "仅作对照"
        elif p.get("underfilled"):
            status = "预热未满"
        elif not p.get("aligned", True):
            status = "非注册步长"
        elif not p.get("key_fits", True):
            status = "单实例放不下整键"
        elif not p["legal"]:
            status = "超出约束"
        elif p.get("warmup", {}).get("failures"):
            status = "预热写入失败"
        elif not single and (p["failures"] or p["blocked"]):
            status = "写入失败" if p["failures"] else "固定占用超过高水位"
        else:
            status = {True: "达标", False: "未达标", None: "—"}[p["meets"]]
            if rec and rec["gib"] != rec["first_gib"]:
                if p["gib"] == rec["gib"]:
                    status, chosen = "建议试配", True
                elif p["gib"] == rec["first_gib"]:
                    status = "达标首档" if p["meets"] else "最高命中首档"
        delta = f'{p["delta_tokens"]:+,}' if p.get("delta_tokens") is not None else "—"
        if single:
            local = f'<td>{_pct(p["hbm_rate"])}</td><td>{_pct(p["reuse_rate"])}</td>' if uses_hbm(r) else ""
            return f"""<tr class="{'rp-selected' if chosen else ''}"><th>{name}</th>
              <td>{status}</td>{local}<td>{_pct(p['external_rate'])}</td>
              <td>{p['external_tokens']:,}</td><td>{delta}</td>
              <td>{p['reads']:,}</td><td>{p['writes']:,}</td><td>{p['evictions']:,}</td>
              <td>{p['peak_bytes']/_GIB:,.3f}</td></tr>"""
        return f"""<tr class="{'rp-selected' if chosen else ''}"><th>{name}</th>
          <td>{status}</td><td>{_pct(p['hbm_rate'])}</td><td>{_pct(p['external_rate'])}</td>
          <td>{_pct(p['reuse_rate'])}</td>
          <td>{p['external_tokens']:,}</td><td>{delta}</td>
          <td>{p['reads']:,}</td><td>{p['writes']:,}</td><td>{p['evictions']:,}</td>
          <td>{p['failures']:,}</td><td>{p['peak_bytes']/_GIB:,.3f}</td></tr>"""

    rows = [row(r["reference"], "无限容量")]
    if r["current"] is not None:
        rows.append(row(r["current"], "当前 " + _gib(r["current"]["gib"])))
    rows.extend(row(p, _gib(p["gib"])) for p in r["points"])
    if single:
        local = "<td>HBM 命中率</td><td>综合复用率</td>" if uses_hbm(r) else ""
        return f"""<details class="rp-audit"><summary>容量明细 · 命中变化、读写与驱逐</summary>
          <div class="scroll"><table><thead><tr><th>外池容量</th><td>结果</td>{local}<td>外池命中率</td>
          <td>外池命中 token</td><td>较前一展示点增加</td>
          <td>读块</td><td>写块</td><td>驱逐块</td><td>峰值 GiB</td></tr></thead>
          <tbody>{''.join(rows)}</tbody></table></div>
          <p>读写与驱逐只统计计分请求。破折号表示该值不适用。</p>
        </details>"""
    return f"""<details class="rp-audit"><summary>逐档明细 · 命中变化、驱逐和写入失败</summary>
      <div class="scroll"><table><thead><tr><th>外池容量</th><td>结果</td><td>HBM 命中</td>
      <td>外池命中</td><td>综合复用</td><td>外池 token</td><td>较前档增加</td>
      <td>读键</td><td>写键</td><td>驱逐</td><td>写失败</td><td>峰值 GiB</td></tr></thead>
      <tbody>{''.join(rows)}</tbody></table></div>
      <p>读写与驱逐只统计计分请求，峰值覆盖全程。破折号表示该值不适用。命中率按 token 统计，读写和驱逐按键计数。</p>
    </details>"""


def _scan(report, interactive=False):
    r = report["replay"]
    ref = r["reference"]
    single = is_reference(r)
    text = f'无限容量时外池命中 <b>{ref["external_tokens"]:,} token</b>。'
    first_match = r["ceiling"].get("first_match_gib")
    applicable = r.get("capacity_overview", {}).get("layout_ok", True)
    if not applicable:
        text += " 当前块长不满足部署要求，曲线仅供算法对照。"
    elif not single:
        positive = r["ceiling"].get("first_positive_gib")
        equivalent = r["ceiling"].get("first_reference_gib")
        if positive is not None and positive != equivalent:
            text += f' 已测可用档中，<b>{_gib(positive)}</b> 首次出现外池命中。'
        if first_match is None and equivalent is not None:
            text += f' 已测可用档中，<b>{_gib(equivalent)}</b> 首次达到无限容量参考命中率。'
    if applicable and first_match is not None:
        scope = "抽样档位中" if r.get("sampled") else "本次扫描中"
        text += f' {scope}，<b>{_gib(first_match)}</b> 是达到理论最高命中率的首个可用档位。'
    selected = r["selected_gib"]
    refine = ""
    if applicable and selected is not None:
        rec = r.get("capacity_overview", {}).get("recommendation")
        if rec and rec["gib"] != selected:
            text += (f' 建议配置 <b>{_gib(rec["gib"])}</b>，外池命中率 {_pct(rec["external_rate"])}。'
                     f'下方按首个达标档 <b>{_gib(selected)}</b> 对比相邻容量并展示调度过程。')
        points = [point for point in r["points"] if point.get("aligned", True)]
        idx = next(i for i, p in enumerate(points) if p["gib"] == selected)
        if (interactive and report["source"] == "catalog" and r.get("sampled") and idx and
                selected - points[idx-1]["gib"] > r.get("distribution", {}).get("step_total_gib", report["capacity"]["step_gib"]) * 1.000001):
            lo = points[idx-1]["gib"]
            refine = (f'<button type="button" class="refine" data-refine data-lower="{lo}" data-upper="{selected}">'
                      f'填入 {number(lo)}–{number(selected)} GiB 逐档复算区间</button>')
        lower, upper = ("较低测点", "较高测点") if r.get("sampled") else ("低一档", "高一档")
        for side, index in ((lower, idx-1), (upper, idx+1)):
            if 0 <= index < len(points):
                other = points[index]
                delta = other["external_tokens"] - points[idx]["external_tokens"]
                metric = f'外池命中率 {_pct(other["external_rate"])}'
                if other.get("underfilled"):
                    metric += "，预热未满"
                elif not other["legal"]:
                    metric += "，超出资源约束"
                elif other.get("warmup", {}).get("failures"):
                    metric += "，预热写入失败"
                elif not single and other["failures"]:
                    metric += "，存在写入失败"
                elif not single and other["blocked"]:
                    metric += "，固定占用超过高水位"
                text += f' {side} {_gib(other["gib"])}，{metric}，外池复用量变化 {delta:+,} token。'
    caption = (f'抽样 {len(r["points"])} / {r["candidate_count"]} 档' if r.get("sampled")
               else f'{len(r["points"])} 档 · 步长 {_gib(report["capacity"]["step_gib"])}')
    if single:
        if r.get("display_sampled"):
            caption = (f'共 {r["candidate_count"]:,} 档 · 步长 {_gib(report["capacity"]["step_gib"])}'
                       f' · 展示 {len(r["points"]):,} 档')
            text += " 曲线和明细仅展示部分档位，选档覆盖整个扫描区间。"
        if any(p.get("underfilled") for p in [*r["points"], r["current"]] if p):
            text += " 标为<b>预热未满</b>的档位在预热期间未达到满容量，仅展示实算值，不参与推荐。"
    return f"""<section class="panel block rp-panel">
      <div class="row"><h2>容量与命中率</h2><span class="index">{caption}</span></div>
      {_curve(r)}<p>{text}</p>{refine}{_audit(r)}
    </section>"""


def _request_chart(rows, *, single=False):
    # Bound visual density while preserving every request in aggregate.
    step = (len(rows)+159)//160
    bars = []
    for i in range(0, len(rows), step):
        batch = rows[i:i+step]
        name = f'R{batch[0]["request"]}' + (f'–R{batch[-1]["request"]}' if len(batch) > 1 else "")
        e, c = (sum(item[key] for item in batch) for key in ("external_tokens", "computed_tokens"))
        h = 0 if single else sum(item["hbm_tokens"] for item in batch)
        total = h + e + c or 1
        tips = name + ("" if single else f" · HBM {h:,}") + f" · 外池 {e:,} · 计算 {c:,}"
        local = "" if single else f'<i style="height:{100*h/total:.4f}%"></i>'
        bars.append(f'<span title="{tips}">{local}<b style="height:{100*e/total:.4f}%"></b></span>')
    legend = ('<span class="rp-teal">外池命中</span>' if single else
              '<span class="rp-purple">HBM 命中</span><span class="rp-teal">外池补足</span>')
    return f"""<div class="rp-legend">
        {legend}<span class="rp-computed">需计算</span><small>每列最多 {step:,} 条请求</small>
      </div><div class="rp-bars" role="img" aria-label="按请求顺序显示各来源 token 占比">{''.join(bars)}</div>
      <div class="row rp-ends"><span>R{rows[0]["request"]}</span><span>请求顺序 →</span><span>R{rows[-1]["request"]}</span></div>"""


def _single_requests(r, show_groups):
    rows, info = r["trace"], r["single"]
    local = uses_hbm(r)
    records = []
    for item in rows:
        label = f'R{item["request"]}'
        if show_groups and item.get("group") is not None:
            label += f' · 组 {escape(str(item["group"]))}'
        total = item.get("hbm_tokens", 0) + item["external_tokens"] + item["computed_tokens"]
        local_cell = f'<td>{item["hbm_tokens"]:,}</td>' if local else ""
        records.append(f"""<tr><th>{label}</th><td>{total:,}</td>{local_cell}<td>{item['external_tokens']:,}</td>
          <td>{item['computed_tokens']:,}</td><td>{item['reads']:,}</td><td>{item['writes']:,}</td>
          <td>{item['evictions']:,}</td><td>{item['used_bytes']/_GIB:,.3f}</td></tr>""")
    shown = (f'图表和明细只展示前 {len(rows):,} 条计分请求，整体命中率按全部 {info["measured_requests"]:,} 条计分请求统计。'
             if len(rows) < info["measured_requests"] else "图表和明细覆盖全部计分请求。")
    return f"""<section class="panel block rp-panel">
      <div class="row"><h2>逐请求复用</h2><span class="index">{_gib(r['trace_gib'])} · 按输入 token</span></div>
      {_request_chart(rows, single=not local)}
      <p>{shown}请求编号沿用原始顺序。</p>
      <details class="rp-audit"><summary>请求明细 · 命中、读写、驱逐和池内占用</summary>
        <div class="scroll"><table><thead><tr><th>请求</th><td>输入 token</td>{'<td>HBM 命中</td>' if local else ''}<td>外池命中</td>
        <td>需计算</td><td>读块</td><td>写块</td><td>驱逐块</td><td>占用 GiB</td></tr></thead>
        <tbody>{''.join(records)}</tbody></table></div>
      </details></section>"""


def _request_table(rows, hybrid, show_groups, detailed=False):
    def record(item):
        state_cells = ""
        if hybrid:
            points = item["save_points"]
            checkpoints = "、".join(map(str, points[:5])) or "—"
            if len(points) > 5:
                checkpoints += f'…{points[-1]}（共 {len(points):,} 个）'
            state_cells = f'<td>{item["hbm_full_blocks"]:,}</td><td>{checkpoints}</td>'
        counts = ""
        if detailed:
            counts = (f'<td>{item["reads"]:,}</td><td>{item["writes"]:,}</td><td>{item["evictions"]:,}</td>'
                      f'<td>{item["failures"]:,}</td><td>{item["used_bytes"]/_GIB:,.3f}</td>')
        group = f' · 组 {escape(str(item["group"]))}' if show_groups else ""
        reason = escape(item["reason"])
        if gap := item.get("partial_shards"):
            kind = "前缀" if not gap["group"] else "状态"
            reason += f'<br>第 {gap["block"]} 块{kind}仅 {gap["ready"]}/{gap["total"]} 片可读'
        return f"""<tr><th>R{item['request']}{group}</th><td>{reason}</td>
          <td>{item['hbm_tokens']:,}</td><td>{item['external_tokens']:,}</td>
          <td>{item['computed_tokens']:,}</td>{state_cells}{counts}</tr>"""

    states = "<td>HBM 连续前缀块</td><td>保存状态位置</td>" if hybrid else ""
    counts = "<td>读键</td><td>写键</td><td>驱逐</td><td>写失败</td><td>占用 GiB</td>" if detailed else ""
    return f"""<div class="scroll"><table><thead><tr><th>请求</th><td>结果</td><td>HBM</td>
      <td>外池</td><td>计算</td>{states}{counts}</tr></thead>
      <tbody>{''.join(record(item) for item in rows)}</tbody></table></div>"""


def _requests(report):
    r = report["replay"]
    rows = r["trace"]
    if not rows:
        return ""
    show_groups = grouped(report)
    if is_reference(r):
        return _single_requests(r, show_groups)
    hybrid = bool(report["layout"]["state_group_bytes"])
    key_rows = [row for row in rows if row["group"] == rows[0]["group"]][:3] if show_groups else rows[:3]
    prefix = "同组前" if show_groups else "前"
    label = f"{prefix} {len(key_rows)} 条" if len(key_rows) > 1 else "首条请求"
    note = "混合模型需在连续前缀内找到齐全的检查点状态，才能从相应位置恢复。" if hybrid else ""
    split = "按 HBM、外池、计算三部分拆解每条输入" if uses_hbm(r) else "只统计外池命中与计算，本地复用列恒为零"
    shown = rows[:512]
    limit = " · 仅展示前 512 条，完整记录见结果 JSON" if len(shown) < len(rows) else ""
    return f"""<section class="panel block rp-panel">
      <div class="row"><h2>逐请求复用</h2><span class="index">{_gib(r['trace_gib'])} · 按输入 token</span></div>
      {_request_chart(rows, single=not uses_hbm(r))}
      <h3>{label}</h3>{_request_table(key_rows, hybrid, show_groups)}
      <p>{split}，同一 token 只计一次。{note}</p>
      <details class="rp-audit"><summary>请求明细 · 读写、驱逐和池内占用{limit}</summary>
        {_request_table(shown, hybrid, show_groups, True)}
      </details></section>"""


def _single_notes(report):
    info, load = report["replay"]["single"], report["workload"]
    if trace_source(report) != "synthetic":
        source = trace_note(report) + f'平均每条输入 {info["average_input"]:,.2f} token。'
        method = "请求的尾块也按一个块分配，命中只计实际输入 token。"
    else:
        source = (f'按合成顺序逐条回放，每条输入 {load["input_len"]:,} token，'
                  f'同组共享 {load["shared_tokens"]:,} token。原始并发 {load["concurrency"]:,} 仅作记录。')
        method = "合成请求只有在整条输入相同时才会复用尾块。"
    local = uses_hbm(report["replay"])
    basis = ("外池命中率按外池补足量除以本地未命中量计算。" if local else
             "命中率按计分段命中 token 总数除以输入 token 总数计算。")
    tree = (f'HBM 可用 {report["replay"]["hbm_slots"]:,} 块。两层按各自容量维护前缀树。' if local
            else "仅模拟一个 DRAM 前缀树。")
    return [
        source + "预热请求只更新缓存。" + basis,
        f'每块 {info["block_size"]:,} token，每 token 折合 {number(info["bytes_per_token"])} B，'
        f'每块占用 {number(info["block_bytes"])} B。预算除以每块字节数后向下取整。',
        tree + "容量满时逐个淘汰最久未使用的叶块。按复用距离计算命中量。" + method,
        "整批总净量取无限容量下全程的峰值。选档使用可缓存的净预算，未计额外预留、已有占用及暂存。实际部署还需核对可用内存和写入策略。",
    ]


def _conditions(report):
    r = report["replay"]
    if is_reference(r):
        return _notes(r["warnings"] + _single_notes(report))
    s, layout, load = r["settings"], report["layout"], report["workload"]
    unit = "等效槽" if report["source"] == "catalog" else "物理块"
    hbm = "关闭 HBM 跨请求复用。仅保留当前请求的临时工作空间。"
    if uses_hbm(r):
        hbm = (f'按 {number(s["hbm_blocks"])} 个{unit}' if s["hbm_blocks"] is not None
               else f'按单卡 KV 预算 {_gib(s["hbm_gib"])}')
        hbm += f'，扣除 1 个空块后有 {r["hbm_slots"]:,} 个可分配槽。单条请求最多需 {r["min_slots"]:,} 个槽。'
    if trace_source(report) != "synthetic":
        demand = report["demand"]
        workload = (f'{trace_note(report)}块长 {layout["block_size"]:,} token。'
                    f'整批 {demand["no_sharing_full_keys"]:,} 个完整块，去重后保留 {demand["full_keys"]:,} 个前缀块。')
    else:
        workload = (f'每条输入 {load["input_len"]:,} token，块长 {layout["block_size"]:,}，'
                    f'同组共享 {report["demand"]["shared_blocks"]:,} 个完整块。')
    if "schedule" in r:
        schedule = r["schedule"]
        return _notes(r["warnings"] + report["assumptions"] + [
            workload,
            f'HBM 共享工作空间为 {r["hbm_slots"]:,} 个可用槽，单条最多预留 {r["min_slots"]:,} 个槽。'
            f'实际分配与槽宽按模型配置近似，预算为每轮 {schedule["budget"]:,} token。',
            '调度图按执行轮次统计驱逐。请求明细归到触发驱逐的请求，阶段末补检归到最后申请空间的请求。预热和正式阶段共享缓存，分别计数。',
            '串行对照使用同一负载与容量，按请求顺序回放，每步提交后执行驱逐。两种模式的调度、查询和驱逐时序不同。',
        ])
    notes = [
        hbm,
        workload,
        f'每档独立冷起。MemCache 在批量分配前检查 DRAM 占用率，严格超过 {number(s["high_pct"])}% 才触发驱逐。'
        f'低水位 {number(s["low_pct"])}% 用于计算驱逐键数，驱逐后不保证降至低水位。',
        '此处为顺序模拟。实际并发、异步提交与分配碎片可能改变命中和驱逐，建议用实机记录校准。',
    ]
    if layout["state_group_bytes"]:
        policy = report["policy"]
        gap = f'，假设分块预算 {policy["chunk_budget"]:,} token' if policy.get("mode") == "fixed" else ""
        notes.append(f'检查点按{MODES[policy["mode"]]}模拟{gap}。保存位置按块编号展示，实际写入间隔需校准。')
    if s.get("backend") == "mooncake":
        notes[2] = f'每档独立冷起。Mooncake Store 高水位为 {number(s["high_pct"])}%。'
        notes.extend(report["assumptions"][3:])
    else:
        notes.append("每步提交后按单队列 LRU 执行已触发的驱逐，阶段结束补检。")
    notes.append("已有和暂存量视为固定占用。静态规划水线与预留不影响回放选档。")
    return _notes(r["warnings"] + notes)


def _notes(notes):
    lines = "".join(f"<li>{escape(note)}</li>" for note in dict.fromkeys(notes))
    return f'<section class="notes"><h3>回放条件与限制</h3><ul>{lines}</ul></section>'


def replay_panels(report, model, interactive=False):
    """Render one scenario without recalculating hits or selecting a different point."""
    return (_summary(report, model, interactive) + _scan(report, interactive) + _ceiling(report)
            + render_schedule(report["replay"], groups=grouped(report)) + _requests(report) + _conditions(report))
