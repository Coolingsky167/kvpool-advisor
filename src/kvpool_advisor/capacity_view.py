"""Render the planner's exact sizing steps, without reimplementing capacity policy."""

from html import escape

from .parallel_view import group_name

_GIB = 1 << 30
_MIB = 1 << 20


def number(n):
    return f"{n:,}" if isinstance(n, int) else f"{n:,.8f}".rstrip("0").rstrip(".")


def _gib(value):
    if 0 < value < 0.01:
        return "&lt; 0.01 GiB"
    return f"{value:,.2f} GiB"


def trace_source(report):
    """Return the source even for older single-tier Mooncake exports."""
    info = report.get("replay", {}).get("single", {})
    return report.get("workload", {}).get("trace_source") or info.get("trace_source", "synthetic")


def grouped(report):
    load = report.get("workload", {})
    return load.get("groups_known", trace_source(report) == "synthetic") and "prefix_num" in load


def workload_name(report):
    """Return plain text. Embedded trace labels must be escaped when rendered."""
    load = report["workload"]
    source = trace_source(report)
    if source == "synthetic":
        name = "AISBench 合成请求"
        if load.get("shared_source") == "override":
            name += f' · 指定共享 {load["shared_tokens"]:,} token'
        else:
            name += f' · 目标重复率 {load["repeat_rate"]:.2%}'
    else:
        default = "Mooncake FAST25" if source == "mooncake_fast25" else "导入轨迹"
        name = load.get("trace_label") or default
        # Picker labels append "N 条 / block_size". The card already shows
        # count and effective block size, which can differ from source blocks.
        name, suffix, _ = name.partition(f' · {load["data_num"]:,} 条 / ')
        if suffix and source.startswith("upload_"):
            name += f' · {source[7:15]}'
        if source.startswith("r1_"):
            name = "分词轨迹 · " + name
    if grouped(report) and f'{load["prefix_num"]:,} 组' not in name:
        name += f' · {load["prefix_num"]:,} 组前缀'
    if load.get("seed") is not None:
        name += f' · seed {load["seed"]}'
    if load.get("prefix_test"):
        name += f' · 额外预热 {load["prefix_num"] * load.get("dp", 1):,} 条'
    return name


def workload_summary(report):
    """Keep the full input and the net batch footprint separate from the score."""
    if report["source"] == "histogram":
        return ""
    load = report["workload"]
    single = report.get("replay", {}).get("single")
    n = load["data_num"]
    if trace_source(report) == "synthetic":
        total = n * load["input_len"]
        lengths = f'每条 {load["input_len"]:,} token'
    else:
        total = load.get("tokens")
        if total is None and single:
            total = round(single["average_input"] * n)
        lo, hi = load.get("min_input"), load.get("max_input")
        lengths = ""
        if lo is not None and hi is not None:
            lengths = f'每条 {lo:,}–{hi:,} token' if lo != hi else f'每条 {lo:,} token'
    parts = [f"{n:,} 条请求", lengths, f"总输入 {total:,} token" if total is not None else ""]
    if load.get("prefix_test"):
        parts[0] = f"{n:,} 条正式请求"
        parts[2] = f"正式总输入 {total:,} token"
    if "schedule" in report.get("replay", {}):
        ref = report["replay"]["reference"]
        net = ref["write_bytes"] + ref.get("warmup", {}).get("write_bytes", 0)
        scope = "单 P 无限容量回放写入，含预热" if load.get("prefix_test") else "单 P 无限容量回放写入"
    elif single:
        net = report["replay"]["reference"]["peak_bytes"]
        scope = "唯一前缀块，尾块按整块计"
        if single["warmup_requests"]:
            scope += "，含预热请求"
    else:
        net = report["allocation"]["allocated_bytes"]
        scope = "完整块及状态逐键去重、对齐" if report["layout"]["state_group_bytes"] else "完整块逐键去重、对齐"
        if load.get("prefix_test"):
            scope += "，含预热请求"
    parts.append(f'{report["layout"]["block_size"]:,} token / 块')
    size = f"{net/_GIB:,.3f} GiB" if net >= 1 << 20 else f"{number(net)} B"
    caution = f'<p class="rp-caution">{escape(load["context_warning"])}</p>' if load.get("context_warning") else ""
    return f"""<p class="keycount"><b>{escape(workload_name(report))}</b><br>{' · '.join(filter(None, parts))}</p>
      <div class="row meta"><span>整批总净量 · {scope}</span><strong title="{number(net)} B">{size}</strong></div>
      {caution}"""


def trace_note(report):
    """Provenance for imported inputs; a token trace supplies no runtime counters."""
    load = report["workload"]
    label = load.get("trace_label") or workload_name(report)
    fingerprint = f'（SHA-256 前 12 位 {load["sha256"][:12]}）' if load.get("sha256") else ""
    return f"{label}{fingerprint}。沿用轨迹中的输入顺序与前缀标识，未按所选模型重新分词。"


def _objects(report):
    """Show the aggregation of independent key buckets, never a hit rate."""
    a = report["allocation"]
    if report["source"] == "histogram":
        return f'<p>导入 {a["key_count"]:,} 个已去重的键，按每键 {a["alignment_bytes"]:,} B 对齐。</p>'
    d, w = report["demand"], report["workload"]
    full, *states = a["objects"]
    catalog = report["source"] == "catalog"
    if trace_source(report) != "synthetic":
        formula = f'逐条取完整块，共 {d["no_sharing_full_keys"]:,} 块，按前缀去重后保留'
    else:
        shared, private = d["shared_blocks"], d["full_blocks"] - d["shared_blocks"]
        groups, n = d["key_groups"], w["data_num"]
        formula = (f'{shared:,} 个共享块 × {groups:,} 组 + {private:,} 个独立块 × {n:,} 条请求'
                   if shared else f'{private:,} 个完整块 × {n:,} 条请求') + " ="
    parallel = report["layout"].get("parallel")
    unit = "逻辑块" if parallel else "前缀键" if catalog else " Full 键"
    lines = [f'<p class="keycount">{formula} <b>{d["full_keys"]:,} 个{unit}</b></p>']

    def component(title, amount, each, total, color):
        return (f'<div class="component {color}"><span>{title}</span>'
                f'<small>{amount} × {number(each/_MIB)} MiB</small>'
                f'<b>{_gib(total/_GIB)}</b></div>')

    label = "前缀 KV + 索引" if catalog and report["layout"]["block_index_bytes"] else ("前缀 KV" if catalog else "Full Attention")
    if parallel:
        for g, obj in zip(parallel["groups"], d["objects"], strict=True):
            main = g["kind"] == "full"
            name = label if main else group_name(g["kind"])
            if g["kind"] == "ple" and parallel.get("pp_lookup"):
                name = "PLE 状态及占位"
            lines.append(component(f'{name} · {g["key_count"]} 片', f'{obj["count"]:,} {"块" if main else "份"}',
                                   g["allocated_bytes"], obj["count"] * g["allocated_bytes"],
                                   "fullkv" if main else "linear"))
    else:
        lines.append(component(label, f'{full["count"]:,} 键', full["aligned_key_bytes"],
                               full["allocated_bytes"], "fullkv"))
    if catalog and not parallel:
        for o in states:
            label = "滑窗快照" if o["kind"] == "window" else "延续状态"
            lines.append(component(label, f'{o["count"]:,} 键', o["aligned_key_bytes"], o["allocated_bytes"], "linear"))
    elif states and not parallel:
        lines.append(component("线性注意力状态", f'{d["checkpoints"]:,} 份',
                               sum(o["aligned_key_bytes"] for o in states),
                               sum(o["allocated_bytes"] for o in states), "linear"))
    padding = a["allocated_bytes"] - a["payload_bytes"]
    if padding:
        lines.append(f'<p>以上按对齐后的大小计，共含 {padding:,} B 对齐补齐。</p>')
    return "".join(lines)


def _sizing(report):
    c, r = report["capacity"], report["placements"]["selected"]
    t = r["calculation"]
    total = r["total_gib"]
    lines = []

    def stage(label, operation, value, color, parts=(), final=False):
        # Each row uses the same total as its scale. The lengths are illustrative,
        # while the labels and the comparison are supplied by the planning engine.
        fill = []
        for amount, style in (parts or [(value, color)]):
            if amount and total:
                fill.append(f'<i class="{style}" style="width:{100*amount/total:.7f}%"></i>')
        figure = f'{number(value)} GiB' if final else _gib(value)
        lines.append(f"""<div class="stage"><span>{label}</span><small>{operation}</small>
          <div class="measure" aria-hidden="true">{''.join(fill)}</div><b>{figure}</b></div>""")

    a = report["allocation"]
    full = sum(o["allocated_bytes"] for o in a["objects"] if o["kind"] == "full")
    allocated = t["allocation_gib"]
    stage("外池分配量", "去重并对齐", allocated, "fullkv",
          [(full/_GIB, "fullkv"), ((a["allocated_bytes"] - full)/_GIB, "linear")])
    stage("额外预留", f'+ {number(c["overhead_pct"])}%', allocated + t["reserve_gib"], "reserve",
          [(allocated, "prior"), (t["reserve_gib"], "reserve")])
    if t["background_gib"]:
        stage("已有与暂存", f'+ {_gib(t["background_gib"])}', r["pool_pressure_gib"], "reserve",
              [(allocated + t["reserve_gib"], "prior"), (t["background_gib"], "reserve")])
    if c["services"] > 1:
        stage("等容量配置", f'{c["services"]} × {_gib(r["pressure_gib"])}', t["before_waterline_gib"], "reserve",
              [(r["pool_pressure_gib"], "prior"), (t["equalization_gib"], "reserve")])
    stage("规划水线", f'÷ {number(c["waterline_pct"])}%', t["before_rounding_gib"], "water",
          [(t["before_waterline_gib"], "prior"), (t["waterline_allowance_gib"], "water")])
    step = f'{number(c["step_gib"])} GiB'
    stage("向上取整", f'每实例 {step}' if c["services"] > 1 else f'步长 {step}', total, "whole", final=True)
    return '<div class="stages">' + "".join(lines) + '</div>'


def _checks(report):
    c, r = report["capacity"], report["placements"]["selected"]
    t = r["calculation"]
    checks = []
    if c["overhead_pct"]:
        baseline = number(t["without_reserve_gib"])
        checks.append(f'额外预留 {_gib(t["reserve_gib"])}。保持 {number(c["waterline_pct"])}% 规划水线，'
                      f'预留改为 0% 时共需 <b>{baseline} GiB</b>。')
    if t["previous_total_gib"] is not None:
        gap = t["previous_gap_per_instance_gib"]
        scope = "最忙实例" if c["services"] > 1 else "外池"
        short = f"{gap:,.3f} GiB" if gap >= 0.001 else "&lt; 0.001 GiB"
        checks.append(f'若总容量降一档至 {number(t["previous_total_gib"])} GiB，{scope}水线内还差 <b>{short}</b>。')
    return '<div class="checks">' + "".join(f'<p>{x}</p>' for x in checks) + '</div>' if checks else ''


def derivation(report, label=""):
    """Build a readable HTML figure for a single result, including batch exports."""
    title = f'<h3>{escape(label)}</h3>' if label else ''
    return f"""<div class="derivation">{title}
       {_objects(report)}{_sizing(report)}{_checks(report)}
    </div>"""


def assumptions():
    return """<details class="basis"><summary>计算依据 · 额外预留、规划水线与实际驱逐</summary>
      <p><b>静态估算</b>　假设整批目标键都能写入并同时保留。未逐请求回放 HBM 命中、写入顺序或驱逐，
      因此无法从这张图读出命中率。图中数值经显示舍入，实际按未舍入值计算。</p>
      <p><b>额外预留</b>　只对新增且已对齐的分配量上浮。默认 10% 是试算假设，尚未用实测数据校准。
      已单列的已有占用与暂存不再乘此比例。填 0 可查看基准。</p>
      <p><b>规划水线</b>　限制每个实例的规划占用比例。工具没有读取或改写实际配置。
      MemCache 参考版本的常规驱逐按同一介质的池总量判断，已分配比例严格超过高水位才触发。
      高、低水位默认分别为 90% 和 80%，低水位用于估算驱逐键数。碎片也可能触发其他回收路径。</p>
      <p class="source">参考 MemCache 938f1b2d · mmc_config_const.h 第 33–34 行 ·
      mmc_global_allocator.h 的 GetNeedEvictList · mmc_meta_container_sharded_lru.cpp 的 EvictMedia。</p>
    </details>"""
