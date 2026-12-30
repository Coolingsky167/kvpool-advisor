"""A client-side, read-only timeline for a measured single-P capacity point."""

import json
from html import escape

from .capacity_view import number

# Don't copy potentially long checkpoint lists, prompt data or internal identities.
_FIELDS = ("request", "group", "arrive_step", "probe_step", "admit_step", "finish_step",
           "probes", "lost_step", "lost_phase", "reason", "external_tokens", "hbm_tokens",
           "computed_tokens", "partial_shards")


def _rows(rows, groups):
    return [{field: row.get(field) for field in _FIELDS if groups or field != "group"}
            for row in rows]


def _size(value):
    """Keep small releases visible and exact bytes inspectable."""
    for shift, unit in ((30, "GiB"), (20, "MiB"), (10, "KiB")):
        if value >= 1 << shift:
            amount = f"{value / (1 << shift):,.3f}".rstrip("0").rstrip(".")
            return f'<span title="{value:,} B">{amount} {unit}</span>'
    return f"{value:,} B"


def _eviction_audit(schedule, opts, capacity, backend):
    # Older reports only have the per-step totals. Never infer tasks from them.
    if "eviction_events" not in schedule:
        return ""
    events = schedule["eviction_events"]
    total = schedule.get("eviction_event_count", len(events))
    count = f"共 {total:,} 次" if total else "本档无驱逐任务"
    if total > len(events):
        count += f" · 仅展示前 {len(events):,} 次"
    table = ""
    if events:
        rows = []
        for event in events:
            phase = "W" if event["phase"] == "W" else "R"
            label = "预热" if phase == "W" else "正式"
            final = " · 补检" if event.get("idle") else ""
            step = event["step"]
            rows.append(f"""<tr data-sc-eviction="{phase}{step:d}">
                <th scope="row">{label} S{step:d}{final}</th><td>{number(event["trigger_pct"])}%</td>
                <td>{event["keys"]:,}</td><td>{event["target"]:,}</td><td>{event["evicted"]:,}</td>
                <td>{event["skipped"]:,}</td><td>{_size(event["freed_bytes"])}</td>
                <td>{_size(event["before_bytes"])} → {_size(event["after_bytes"])}</td></tr>""")
        table = f"""<div class="scroll"><table aria-label="本档 {backend} 驱逐记录">
          <thead><tr><th>执行轮次</th><th>触发占用率 p</th><th>注册键数 N</th><th>目标键数</th>
          <th>实际驱逐</th><th>跳过保护键</th><th>释放量</th><th>占用量 · 驱逐前 → 驱逐后</th></tr></thead>
          <tbody>{''.join(rows)}</tbody></table></div>
          <p>每行一次驱逐，阶段末补检也记入末轮。图中轮末占用还包含本轮新分配。</p>"""
    high = number(opts["high_pct"])
    if opts.get("backend") == "mooncake":
        return f"""<details class="rp-audit sc-evictions">
          <summary>{backend} 驱逐过程 · {capacity} · {count}</summary>
          <p>发布后占用率 p 超过 {high}% 或分配失败时，按已发布键数 N 计算目标，
          <b>⌈N × ({number(opts['mooncake_eviction_pct'])}% + max(0, p − {high}%))⌉</b>，最多 N 个键。</p>
          <p>按近似租约到期顺序回收。本轮续租或仍被读取的键受到保护，实际回收量可能少于目标。</p>
          {table}</details>"""
    low = number(opts["low_pct"])
    rounding = ""
    if any(event["trigger_pct"] == opts["high_pct"] for event in events):
        rounding = f'表中 p = {high}% 表示触发时占用率大于 {high}% 且小于 {number(opts["high_pct"] + 1)}%。'
    return f"""<details class="rp-audit sc-evictions">
      <summary>{backend} 驱逐过程 · {capacity} · {count}</summary>
      <p>批量分配前，占用率严格超过高水位 {high}% 才触发，然后向下取整得到 p。{rounding}通常在下一轮执行。</p>
      <p>执行时注册键数 N &gt; 0 且 p &gt; 低水位 {low}% 时，目标键数为 <b>⌊N × (p − {low}%) ÷ {high}%⌋</b>，限制在 1 到 N 之间。
      单队列 LRU 跳过受保护的键，驱逐后不保证降至低水位。</p>
      {table}
    </details>"""


def render_schedule(replay, *, groups=True):
    """Render one independent panel. Both page and HTML export use the same data."""
    schedule = replay.get("schedule")
    if not schedule or not replay.get("trace"):
        return ""
    gib = replay["trace_gib"]
    capacity = "无限容量参照" if gib is None else f"{number(gib)} GiB"
    backend = escape(replay.get("backend", {}).get("name", "MemCache"))
    opts = replay["settings"]
    warm = schedule.get("warmup_rows", [])
    steps = schedule.get("steps", [])
    if not groups:
        steps = [[*row[:4], [], *row[5:]] for row in steps]
    data = dict(R=_rows(replay["trace"], groups), W=_rows(warm, groups), steps=steps,
                budget=schedule["budget"],
                capacity=gib, high=opts["high_pct"], low=None if opts.get("backend") == "mooncake" else opts["low_pct"])
    payload = escape(json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
                     quote=False)
    warm_label = (f'<button type="button" data-phase="W">预热 · {len(warm):,}</button>'
                  if warm else "")
    warm_window = (f'预热并发 {schedule["warm_concurrency"]:,}，'
                   if warm and schedule.get("warm_concurrency") else "")
    peak = schedule.get("peak_scheduled")
    observed = (f'并发窗口包含排队和运行中的请求。本档正式回放每轮最多推进 <b>{peak:,}</b> 条请求。'
                if peak is not None else "")
    truncated = ('<p class="sc-warning">逐轮记录仅展示部分轮次，命中率仍按全部正式请求统计。</p>'
                 if schedule.get("truncated") else "")
    first = replay["trace"][0]
    fallback = (f'R{first["request"]} 在第 {first["arrive_step"]:,} 轮入队，'
                f'第 {first["probe_step"]:,} 轮首次查询，'
                f'第 {first["admit_step"]:,} 轮准入，第 {first["finish_step"]:,} 轮完成。')
    return f"""<section class="panel block rp-panel sc-panel" data-schedule aria-label="单 P 调度过程">
      <div class="row"><h2>单 P 调度过程</h2><span class="index">{capacity} · 模拟轨迹</span></div>
      <p>{warm_window}正式并发 {schedule["concurrency"]:,}，每轮预算 {schedule["budget"]:,} token。
        {observed}
        S 表示调度轮次，{'预热与正式分别从 S1 开始。' if warm else '从 S1 开始。'}</p>
      {truncated}
      <template data-sc-data>{payload}</template>
      <p data-sc-fallback>{fallback}</p>
      <div data-sc-body hidden>
        <div class="sc-toolbar">
          <div class="sc-phases" role="group" aria-label="回放阶段">
            {warm_label}<button type="button" data-phase="R">正式 · {len(replay["trace"]):,}</button>
          </div>
          <div class="sc-selector">
            <button type="button" data-request-shift="-1" aria-label="上一条请求">‹</button>
            <select aria-label="选择调度请求" data-sc-request></select>
            <button type="button" data-request-shift="1" aria-label="下一条请求">›</button>
          </div>
        </div>
        <div class="sc-result" aria-live="polite">
          <strong data-sc-reason></strong><p data-sc-counts></p>
        </div>
        <div class="sc-stages" role="group" aria-label="按事件定位调度轮次"></div>
        <div class="sc-graph" hidden>
          <div class="sc-head">
            <h3 data-sc-title></h3>
            <button type="button" data-sc-zoom></button>
          </div>
          <div class="rp-legend">
            <span class="rp-teal">轮末 DRAM 占用</span>
            <span class="sc-loss">发生驱逐</span>
            <span class="sc-high"></span><span class="sc-low"></span>
          </div>
          <div class="sc-plot">
            <svg aria-hidden="true" viewBox="0 0 1000 140" preserveAspectRatio="none">
              <path class="sc-area"/><path class="sc-line"/>
              <path class="sc-high"/><path class="sc-low"/><path class="sc-loss"/>
            </svg>
            <span class="sc-top"></span><span class="sc-bottom"></span>
            <i class="sc-cursor"><i></i></i>
            <input type="range" min="0" step="1" aria-label="调度轮次" data-sc-scrub>
          </div>
          <div class="sc-axis"></div>
          <div class="sc-stat">
            <div class="sc-step">
              <button type="button" data-step-shift="-1" aria-label="上一轮">‹</button>
              <b data-sc-step></b>
              <button type="button" data-step-shift="1" aria-label="下一轮">›</button>
            </div>
            <div>外池占用<b data-sc-used></b></div>
            <div>调度 token<b data-sc-tokens></b></div>
            <div>等待 / 运行<b data-sc-queues></b></div>
            <div>本轮驱逐<b data-sc-evicted></b></div>
          </div>
          <div class="sc-activity" hidden>
            <div class="sc-dispatch">
              <div>本轮查询<b data-sc-probed></b></div>
              <div>计算分配<b data-sc-scheduled></b></div>
              <div>剩余预算<b data-sc-spare></b></div>
            </div>
            <div class="sc-io">
              <span>外池读取<b data-sc-read></b></span>
              <span>新分配<b data-sc-reserve></b></span>
              <span>发布可读<b data-sc-publish></b></span>
              <span>写入失败<b data-sc-fail></b></span>
            </div>
            <p>新分配的键通常在下一轮开始时发布。每个阶段的末轮还包含收尾发布。</p>
          </div>
          <p data-sc-groups></p>
          <p class="sc-caption">点击上方事件或拖动图表查看每轮数据。等待与运行按分配预算后、计算前的请求数统计。</p>
        </div>
        <p data-sc-empty hidden>该请求所在轮次未保留逐轮记录，仍可查看上方请求事件。</p>
      </div>
      {_eviction_audit(schedule, opts, capacity, backend)}
    </section>"""
