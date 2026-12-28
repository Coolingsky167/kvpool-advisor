"""Compare the frozen V1.2 PC90 sweep to the regenerated V1.3 files offline."""

import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "examples" / "qwen38-pc90"
V12 = OUT / "v1.2"
TOTAL = 128 * 131072
FOCUS = ("concurrent", 32, True)
CASES = [(1, False), (1, True), (32, False), (32, True)]
PROMOTIONS = {"no_probe_refresh": "不刷新", "full_only": "仅 Full",
              "all_candidates": "Full 与状态（默认）"}


def load(folder, promotion=False):
    result = {}
    name = "concurrent-promotion.csv" if promotion else "concurrent.csv"
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            gib = int(row["dram_gib"])
            key = row["promotion"] if promotion else (
                row["scheduler"], int(row["prefix_num"]), row["prefix_test"] == "True")
            points = result.setdefault(key, {})
            assert gib == len(points) + 1, (name, key, gib)
            assert row["feasible"] in ("True", "False")
            assert int(row["external_tokens"]) / TOTAL == float(row["external_rate"])
            if not promotion:
                assert int(row["measured_tokens"]) == TOTAL
                assert row["prefix_test"] in ("True", "False")
            points[gib] = row
    expected = set(PROMOTIONS) if promotion else {
        (mode, g, w) for mode in ("serial", "concurrent") for g, w in CASES}
    assert result.keys() == expected
    return result


def compare(old, new):
    for (mode, groups, warm), before in old.items():
        after = new[mode, groups, warm]
        assert before.keys() == after.keys()
        for g, a in before.items():
            b = after[g]
            assert a["reference_tokens"] == b["reference_tokens"] == before[1]["reference_tokens"]
            delta = int(b["external_tokens"]) - int(a["external_tokens"])
            row = dict(scheduler=mode, prefix_num=groups, prefix_test=warm, dram_gib=g,
                       measured_tokens=TOTAL, reference_tokens=a["reference_tokens"],
                       delta_tokens=delta, delta_pp=100 * delta / TOTAL)
            for key in ("external_tokens", "external_rate", "feasible", "warmup_evictions",
                        "warmup_writes", "warmup_failures", "warmup_used_bytes", "reads",
                        "writes", "evictions", "failures", "steps", "probes"):
                row["v12_" + key] = a[key]
                row["v13_" + key] = b[key]
            yield row


def crossing(points, tokens):
    """First feasible point and start of the uninterrupted suffix, in GiB."""
    first = sustained = None
    for g, row in points.items():
        if row["feasible"] == "True" and int(row["external_tokens"]) >= tokens:
            first = first or g
            sustained = sustained or g
        else:
            sustained = None
    return first, sustained


def goal(points, pct):
    return crossing(points, (TOTAL * pct + 99) // 100)


def rate(point):
    return 100 * int(point["external_tokens"]) / TOTAL


def values(a, b):
    a, b = (str(v) if v is not None else "—" for v in (a, b))
    return a if a == b else f'<span class="change">{a} → <b>{b}</b></span>'


def summary(old, new, mode):
    rows = []
    for groups, warm in CASES:
        pair = old[mode, groups, warm], new[mode, groups, warm]
        ref = int(pair[0][1]["reference_tokens"])
        # V1.2 stores the sweep only. For the one-group cases 128 GiB is
        # beyond the eviction-free end of the grid. Both verifiers also
        # check the separate 128 GiB simulation against this reference.
        for p in pair:
            if groups == 1:
                assert len(p) < 128 and int(p[len(p)]["external_tokens"]) == ref
                assert int(p[len(p)]["evictions"]) == int(p[len(p)]["warmup_evictions"]) == 0
        current = values(*(f"{rate(p[128]) if 128 in p else 100*ref/TOTAL:.4f}%" for p in pair))
        positive = values(*(crossing(p, 1)[0] for p in pair))
        full = values(*(crossing(p, ref)[0] for p in pair))
        cells = [f"{groups} 组 · {'预热' if warm else '冷启'}", current, f"{100*ref/TOTAL:.4f}%",
                 positive, full]
        for target in (80, 85, 88):
            cells += [values(*v) for v in zip(*(goal(p, target) for p in pair))]
        rows.append("<tr>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
    return """<div class="scroll"><table class="summary"><thead>
    <tr><th rowspan="2">场景</th><th rowspan="2">128 GiB</th><th rowspan="2">无限容量</th>
    <th rowspan="2">首个命中</th><th rowspan="2">达到参考值</th>
    <th colspan="2">≥ 80%</th><th colspan="2">≥ 85%</th><th colspan="2">≥ 88%</th></tr>
    <tr>""" + "<th>首次</th><th>连续</th>" * 3 + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"


def ablation(old, new, reference):
    rows = []
    for label, caption in PROMOTIONS.items():
        pair = old[label], new[label]
        assert len(pair[0]) == len(pair[1]) == 205
        cells = [caption, values(*(f"{rate(p[169]):.3f}%" for p in pair)),
                 values(*(goal(p, 85)[0] for p in pair)),
                 values(*(crossing(p, reference)[0] for p in pair))]
        rows.append("<tr>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
    return """<div class="scroll"><table><thead><tr><th>查询时刷新</th><th>169 GiB</th>
    <th>首次 ≥ 85%</th><th>首次达上限</th></tr></thead>
    <tbody>""" + "".join(rows) + "</tbody></table></div>"


def chart(before, after, zoom=False):
    """Two fixed views of the same integer grid. Circles are actual samples."""
    if zoom:
        start, end, ticks = 192, 206, (72, 76, 80, 82, 85, 88, 90)
        width, stride, title = 440, 2, "局部放大 · 85% 附近"
    else:
        start, end, ticks = 160, 210, (0, 20, 40, 60, 80, 90)
        width, stride, title = 604, 5, "外池命中率 · 160–210 GiB"
    assert all(p[g]["feasible"] == "True" and ticks[0] <= rate(p[g]) <= ticks[-1]
               for p in (before, after) for g in range(start, end + 1))

    def x(g):
        return 43 + (width - 64) * (g - start) / (end - start)

    def y(pct):
        return 198 - 178 * (pct - ticks[0]) / (ticks[-1] - ticks[0])

    svg = [f'<svg viewBox="0 0 {width} 232" role="img" aria-label="{title}" '
           f'data-start="{start}" data-end="{end}" data-width="{width}" data-floor="{ticks[0]}">']
    for pct in ticks:
        color = ' class="target"' if pct == 85 else ""
        svg.append(f'<g{color}><text x="35" y="{y(pct)+4:.1f}" text-anchor="end">{pct}%</text>'
                   f'<path d="M43 {y(pct):.1f}H{width-21}"/></g>')
    for g in range(start, end + 1, stride):
        svg.append(f'<text x="{x(g):.1f}" y="220" text-anchor="middle">{g}</text>')
    for points, style in ((after, "new"), (before, "old")):
        coords = [(x(g), y(rate(points[g]))) for g in range(start, end + 1)]
        line = " ".join(f"{a:.1f},{b:.1f}" for a, b in coords)
        svg.append(f'<polyline class="{style}" points="{line}"/>')
        if zoom:
            for a, b in coords:
                svg.append(f'<circle class="{style}" cx="{a:.1f}" cy="{b:.1f}" r="3"/>')
    svg.append('<path class="cursor"/><circle class="new pin" r="5"/><circle class="old pin" r="4"/></svg>')
    return f'<figure><figcaption>{title}</figcaption>{"".join(svg)}</figure>'


def keypoints(before, after):
    rows = []
    for g in (128, 169, 185, 192, 198, 199, 200, 205):
        a, b = rate(before[g]), rate(after[g])
        delta = f"{b-a:+.3f}" if a != b else "0"
        rows.append(f'<tr><th>{g}</th><td>{a:.3f}%</td><td>{b:.3f}%</td><td>{delta}</td>'
                    f'<td>{int(before[g]["evictions"]):,} → {int(after[g]["evictions"]):,}</td></tr>')
    return """<div class="scroll"><table><thead><tr><th>GiB</th><th>V1.2</th><th>V1.3</th>
    <th>变化 / 百分点</th><th>正式驱逐键数</th></tr></thead><tbody>""" + "".join(rows) + "</tbody></table></div>"


CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f3f6f9;color:#142e43;font:14px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1150px,96%);margin:24px auto}header,.split,.legend,nav,.readout{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
header,.split{justify-content:space-between}h1,h2,h3,p,figure{margin:0}h1{font-size:26px}h2{font-size:18px}h3,figcaption{font-size:14px;font-weight:600}
small,p,footer,figcaption{color:#50687a;font-size:13px}p,footer{margin-top:8px}a{color:#076d68;text-underline-offset:3px}
section{margin:15px 0;background:white;border:1px solid #d7e2ea;border-radius:13px;padding:17px 22px}
.charts,.lower{display:grid;gap:16px;grid-template-columns:604fr 440fr;align-items:center;margin:12px 0}
.lower{grid-template-columns:1fr 1fr;align-items:start;margin:0}.lower section{margin:0;min-width:0}
figure{min-width:0}svg{width:100%;display:block;cursor:crosshair;touch-action:pan-y}
svg text{fill:#526c7e;font-size:12px}path{stroke:#e3e9ee;stroke-width:1.1}.target path{stroke:#93611e;stroke-dasharray:3 4}
.target text{fill:#88510b;font-weight:700}.old,.new{stroke:#bb5a1d;fill:white;stroke-width:1.8}.new{stroke:#047775}
polyline{fill:none!important;stroke-linejoin:round}polyline.new{stroke-width:3.6}polyline.old{stroke-width:2;stroke-dasharray:5 3}
.pin{stroke-width:2.5}.cursor{stroke:#70849a;stroke-dasharray:3 2}
.legend{font-size:13px}.legend span:before{content:"";display:inline-block;vertical-align:middle;margin-right:6px;width:24px;border-top:2px dashed currentColor}
.legend span:last-child:before{border-top-style:solid;border-width:3px}.before{color:#aa4e13}.after,b{color:#006d6d}
.readout{background:#edf6f5;border-radius:7px;padding:9px 14px;gap:12px}
output{font-weight:600;min-width:58px}input{accent-color:#047775;flex:1;min-width:100px}
.scroll{overflow:auto;margin-top:12px}table{border-collapse:collapse;font-size:13px;width:100%;text-align:right;white-space:nowrap}
th,td{padding:6px 9px;border-bottom:1px solid #e2e9ee}thead th{background:#f1f5f8;color:#455e71;font-weight:600}
tr>:first-child{text-align:left}.summary thead tr:nth-child(2)>:first-child{text-align:right}.summary [colspan]{text-align:center;border-left:2px solid white}
.summary td:is(:nth-child(6),:nth-child(8),:nth-child(10)),.summary thead tr:nth-child(2) th:nth-child(odd){border-left:1px solid #dce5eb}
tbody tr:last-child{background:#f1f9f8}tbody tr:hover{background:#fff5e7}.change{color:#9a481d;font-weight:600}
details{margin-top:12px;border-top:1px solid #dce5eb;padding-top:10px}summary{cursor:pointer;font-weight:600}
@media(max-width:1110px){.lower{grid-template-columns:1fr}}
@media(max-width:990px){.charts{grid-template-columns:1fr;justify-items:center}figure{width:100%;max-width:650px}
section{padding:14px}h1{font-size:21px}h2{font-size:16px}main{margin:12px auto}.readout input{order:5;flex-basis:100%}.readout{gap:8px;font-size:12px}th,td{padding:6px}}
@media print{body{background:white}main{margin:0;width:100%}section{break-inside:avoid}nav,input{display:none}.charts{grid-template-columns:604fr 440fr}.lower{grid-template-columns:1fr 1fr}th,td{padding:3px;font-size:10px}}
"""
SCRIPT = """
const slider=document.querySelector('input'), plots=document.querySelectorAll('svg');
function update(value){
    slider.value=value;
    const g=Number(slider.value),[a,b]=rates[g-160];
    document.querySelector('output').textContent=g+' GiB';
    document.querySelector('#before').textContent='V1.2  '+a.toFixed(4)+'%';
    document.querySelector('#after').textContent='V1.3  '+b.toFixed(4)+'%';
    document.querySelector('#delta').textContent=(b>a?'+':'')+(b-a).toFixed(4)+' 个百分点';
    plots.forEach(svg=>{
        const {start,end,width,floor}=svg.dataset;
        const x=43+(width-64)*(g-start)/(end-start);
        const visible=g>=start&&g<=end;
        const cursor=svg.querySelector('.cursor');
        cursor.setAttribute('d',visible?'M'+x+' 20V198':'');
        svg.querySelectorAll('.pin').forEach((pin,i)=>{
            pin.style.display=visible?'':'none';
            pin.setAttribute('cx',x);
            pin.setAttribute('cy',20+178*(90-(i?a:b))/(90-floor));
        });
    });
}
plots.forEach(svg=>{
    function hover(e){
        const {start,end,width}=svg.dataset, r=svg.getBoundingClientRect();
        const fraction=((e.clientX-r.left)*width/r.width-43)/(width-64);
        update(Math.round(+start+(end-start)*Math.max(0,Math.min(1,fraction))));
    }
    svg.addEventListener('pointermove',hover);
    svg.addEventListener('click',hover);
});
slider.addEventListener('input',()=>update(slider.value));
update(198);
"""


def page(old, new, controls):
    a, b = old[FOCUS], new[FOCUS]
    ref = int(b[1]["reference_tokens"])
    rates = [[rate(a[g]), rate(b[g])] for g in range(160, 211)]
    first, sustained = (values(*v) for v in zip(goal(a, 85), goal(b, 85)))
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <title>PC90 命中率与容量 · V1.2 和 V1.3 对照</title><style>{CSS}</style>
    <main><header><div><small>KV POOL　/　Qwen3.8-Flash-Next　/　离线模拟</small>
    <h1>PC90 命中率与容量 · V1.2 → V1.3</h1></div>
    <nav><a href="concurrent-32.html">32 组调度</a><a href="concurrent-1.html">1 组调度</a>
    <a href="compare.csv" download>下载逐档对照 CSV ↓</a></nav></header>
    <section><div class="split"><h2>32 组预热达到 85%　首次 {first} GiB，连续达标从 {sustained} GiB 起</h2>
    <div class="legend"><span class="before">V1.2 按字节回收</span><span class="after">V1.3 按键数回收</span></div></div>
    <p>单 P 并发 32，关闭 HBM 跨请求复用。每档从空池独立回放，扩容后命中率可能回落。横轴为外池 DRAM 容量（GiB），移动光标或拖动滑块可对照两版数值。</p>
    <div class="charts">{chart(a,b)}{chart(a,b,True)}</div>
    <div class="readout"><output for="capacity"></output><input id="capacity" type="range" min="160" max="210"
    value="198" step="1" aria-label="逐档查看外池容量（GiB）">
    <strong class="before" id="before"></strong><strong class="after" id="after"></strong><span id="delta"></span></div>
    <p>V1.2 从 198 到 199 GiB 回落（{rate(a[198]):.4f}% → {rate(a[199]):.4f}%），跌破 85%。
    V1.3 从 194 到 195 GiB 略有回落（{rate(b[194]):.4f}% → {rate(b[195]):.4f}%），仍高于 80%。</p>
    </section>
    <section><div class="split"><h2>四组单 P 回放</h2><small>容量单位为 GiB　·　变化项显示 V1.2 → V1.3，相同值只列一次</small></div>
    {summary(old,new,'concurrent')}
    <p>首次取最小可用达标档，连续取从该档到扫描末档全部达标的起点。横线表示扫描内无符合条件的档位。
    无限容量为同调度下的参考命中率，未预热时恢复位置可能随调度变化。1 组的 128 GiB 超出扫描末档，单独回放无驱逐，结果与无限容量相同。</p>
    <details><summary>展开串行回放对照</summary>{summary(old,new,'serial')}</details></section>
    <div class="lower"><section><h2>32 组预热的关键档位</h2>{keypoints(a,b)}
    <p>正式驱逐只统计计分阶段，预热期的驱逐另见逐档 CSV。命中率变化按 V1.3 减 V1.2 计算。</p></section>
    <section><h2>查询刷新策略对容量的影响</h2>{ablation(*controls,ref)}
    <p>固定单 P、32 组预热，逐档模拟 1–205 GiB。只改变查询候选键时是否刷新 LRU 顺序，实际读取和重复写入查重仍刷新。首次达标档的单位为 GiB。</p>
    <details open><summary>两版怎样决定驱逐量</summary>
    <p>V1.2 逐键回收到低水位。V1.3 在分配前用量严格超过 90% 时记录向下取整的占用百分比 p，下一轮根据当时注册键数 N，按
    ⌊N × (p − 80%) / 90%⌋ 估算驱逐键数。N 为正时取 1 至 N 个，按全局 LRU 跳过受保护的键。</p>
    <p>不同键大小有差异，同样的键数可能释放不同的空间。后台执行时机和分片 LRU 采用近似，尚未用实机校准。</p></details>
    </section></div>
    <footer>正式输入 128 × 131,072 token，预热不计分。共享比例 90%，每步预算 8,192 token，每块 1,792 token。
    预热后每条最多恢复 65 个完整共享块，命中率上限为 88.8671875%，按原始计数判断时 88.87% 已超出上限。<br>
    <a href="concurrent.json">输入</a>　<a href="v1.2/concurrent.csv">V1.2 逐档值</a>　<a href="concurrent.csv">V1.3 逐档值</a>　
    <a href="v1.2/concurrent-promotion.csv">V1.2 查询对照</a>　<a href="concurrent-promotion.csv">V1.3 查询对照</a></footer>
    </main><script>const rates={json.dumps(rates)};{SCRIPT}</script></html>"""


def inputs(folder, filename):
    items = json.loads((folder / filename).read_text("utf8"))
    for item in items:
        # The V1.2 serial preset omitted both defaults. Only normalize in memory.
        item["replay"].setdefault("backend", "memcache")
        item["replay"].setdefault("scheduler", "serial")
    return items


def main():
    for filename in ("concurrent.json", "prefix-test.json"):
        assert inputs(V12, filename) == inputs(OUT, filename), filename
    old, new = load(V12), load(OUT)
    assert goal(old[FOCUS], 85) == (198, 200) and goal(new[FOCUS], 85) == (200, 200)
    assert rate(old[FOCUS][198]) >= 85 > rate(old[FOCUS][199])
    assert rate(new[FOCUS][194]) > rate(new[FOCUS][195]) > 80
    controls = load(V12, True), load(OUT, True)
    for data, sweep in zip(controls, (old, new)):
        for g, row in data["all_candidates"].items():
            assert all(row[k] == sweep[FOCUS][g][k] for k in ("external_tokens", "feasible"))
    rows = list(compare(old, new))
    html = page(old, new, controls)
    with (OUT / "compare.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "compare.html").write_text(html, encoding="utf8")
    print(f"{len(rows)} matched points, {sum(bool(r['delta_tokens']) for r in rows)} hit counts changed")
    for case in old:
        for points in (old[case], new[case]):
            print(case, len(points), "first hit", crossing(points, 1)[0],
                  "reference", crossing(points, int(points[1]["reference_tokens"]))[0],
                  {target: goal(points, target) for target in (80, 85, 88)})


if __name__ == "__main__":
    main()
