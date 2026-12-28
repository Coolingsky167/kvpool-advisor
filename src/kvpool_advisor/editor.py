"""Server-rendered configuration controls. Switching a draft never runs a simulation."""

from html import escape
import json

from .catalog import CatalogProfile, DIRECTORY
from .catalog_view import picker, precision_controls, layout_controls
from .catalog_layout import minimum_qsa_block
from .deployment import LOCAL_SERVICE_MODES
from .dataset_import import BLOCK_SIZES
from .dataset_trace import dataset_choices
from .planner import MODES
from .presets import PRECISIONS, REPLAY_EXAMPLES, Q38_BLOCK, Q38_BUDGET, preset
from .workload import PC90_WORKLOAD


def _controls(fields):
    def entry(label, key, placeholder="", wide=False):
        attr = 'class="wide"' if wide else ""
        numeric = "numeric" if key in {"prefix_num", "dp", "hbm_blocks", "data_num", "concurrency", "services"} else "decimal"
        return (f'<label {attr}>{label}<input inputmode="{numeric}" name="{key}" value="{escape(fields[key])}" '
                f'placeholder="{placeholder}" autocomplete="off"></label>')

    def select(label, key, options, wide=False):
        choices = "".join(
            f'<option value="{escape(k)}" {"selected" if fields[key] == k else ""}>{escape(v)}</option>'
            for k, v in options.items()
        )
        return f'<label class="{"wide" if wide else ""}">{label}<select name="{key}">{choices}</select></label>'
    return entry, select


def _workload(fields, entry, select, context):
    sources = {"synthetic": "AISBench 合成负载", **dataset_choices()}
    if fields["trace_source"] not in sources:
        sources[fields["trace_source"]] = "轨迹不可用，请重新选择"
    # The two shortcuts load the scored requests. Keep the warmup switch
    # and its DP value unchanged when comparing one and 32 prefix groups.
    pc90 = {key: value for key, value in PC90_WORKLOAD.items()
            if key in fields and key not in ("prefix_test", "dp")}
    locked = " disabled" if fields["command"].strip() else ""
    blocks = "".join(f'<option value="{n}" {"selected" if n == 512 else ""}>{n}</option>' for n in BLOCK_SIZES)
    return f"""<div class="group workload" data-context="{context}">
      <div class="row load-title"><h3>请求负载</h3>
        <button type="submit" class="trace-export" formaction="/trace.jsonl">导出请求轨迹</button>
      </div>
      {select("负载来源", "trace_source", sources)}
      <p class="dataset-only">按轨迹的顺序、长度和块长回放。切换模型时不重新分词，已有轨迹不额外插入 AISBench 预热请求。</p>
      <div class="manual-load">
        <div class="load-shortcuts" data-pc90="{escape(json.dumps(pc90))}">
          <button type="button" data-groups="1"{locked}>PC90 · 1 组</button>
          <button type="button" data-groups="32"{locked}>PC90 · 32 组</button>
        </div>
        <div class="inputs" data-manual>
          {entry("前缀组数", "prefix_num")}{entry("重复率 · 0–1", "repeat_rate")}
          {entry("输入长度", "input_len")}{entry("输出长度", "output_len")}
          {entry("请求数", "data_num")}{entry("并发数", "concurrency")}
          <div class="wide" data-prefix-controls>
            {select("AISBench 前缀预热 · --prefix_test", "prefix_test",
                    {"false": "关闭 · 不额外发送请求", "true": "开启 · 先发送共享前缀"})}
            <div class="prefix-only">{entry("每组预热请求数 · --dp", "dp")}
              <p>每组重复发送的短前缀条数。填 1 时每组预热一次，服务端仍按单 P 模拟。</p></div>
          </div>
        </div>
        <p class="prefix-only replay-only">每组先发送 DP 条仅含共享前缀的请求。预热更新缓存，不计入命中率。正式请求全部计分。</p>
        <p class="prefix-only static-only">预热只发送共享前缀。整批保留按缓存键去重，预热不会减少正式请求数。</p>
        <p class="load-warning" data-context-warning hidden></p>
        <details {"open" if fields["command"] else ""}><summary>AISBench 命令</summary>
          <p>命令优先。加 --prefix_test 开启预热，省略时关闭。清空命令后可手填或切换 PC90 快捷配置。</p>
          <textarea aria-label="AISBench 命令" name="command" rows="5"
            placeholder="python3 aisbench_test.py …">{escape(fields["command"])}</textarea>
        </details>
        <details {"open" if fields["shared_tokens"] else ""}><summary>共享长度与速率</summary>
          <div class="inputs" data-manual>{entry("共享 token 数", "shared_tokens", "按重复率")}{entry("请求速率", "request_rate")}</div>
        </details>
      </div>
      <details id="dataset-loader">
        <summary>导入本地 JSONL</summary>
        <p>每行使用 question、token_ids 或 hash_ids。hash_ids 需同时提供 input_length。仅对 question 使用本机 DeepSeek-R1 分词器。</p>
        <label>本地文件<input id="dataset-file" type="file" accept=".jsonl,.ndjson"></label>
        <div class="inputs">
          <label>正文处理<select id="dataset-mode"><option value="chat">聊天模板</option><option value="raw">原始正文</option></select></label>
          <label>块长 · token<select id="dataset-block">{blocks}</select></label>
        </div>
        <p>上限 192 MiB、25,000 条请求、500,000 块。仅在本机保存派生的块路径与轨迹信息，不保存正文。</p>
        <button type="button" id="dataset-import">导入并选中</button>
        <p id="dataset-status" role="status" aria-live="polite" hidden></p>
      </details>
    </div>"""


def editor(fields, icon):
    entry, select = _controls(fields)
    profile = preset(fields["model_id"])
    demos = "".join(f'<a href="{path}">{label}</a>' for path, (label, _, _) in REPLAY_EXAMPLES.items())
    demos += ('<a href="/replay/r1-1">R1 · PC90 · 1 组</a>'
              '<a href="/replay/r1-32">R1 · PC90 · 32 组</a>'
              '<a href="/replay/q38-1" title="Qwen3.8-Flash-Next · PC90 · 1 组 · 单 P 并发 32 · 不预热">Qwen3.8 · 1 组不预热</a>'
              '<a href="/replay/q38-32" title="Qwen3.8-Flash-Next · PC90 · 32 组 · 单 P 并发 32 · 不预热">Qwen3.8 · 32 组不预热</a>'
              '<a href="/replay/q38-1-warm" title="Qwen3.8-Flash-Next · PC90 · 1 组 · 单 P 并发 32 · 预热">Qwen3.8 · 1 组预热</a>'
              '<a href="/replay/q38-32-warm" title="Qwen3.8-Flash-Next · PC90 · 32 组 · 单 P 并发 32 · 预热">Qwen3.8 · 32 组预热</a>')
    types = {dtype: dtype.upper() for dtype in PRECISIONS}
    library = isinstance(profile, CatalogProfile)
    context = profile.record["max_position_embeddings"] if library else profile.deployment["max_model_len"]
    if library:
        controls = precision_controls(profile, select)
        description = (f'{profile.description} · 上下文 {profile.record["max_position_embeddings"]:,}')
        block_controls = f'<div class="inputs layout-fields">{layout_controls(profile, fields, entry, select)}</div>'
        if profile.hybrid:
            block_controls += '<p>单步预算需覆盖至少一个完整块。仅向外池发布整块。</p>'
        hbm_note = "按前缀块折算等效槽，快照另计。物理布局不同的机器需先换算。"
    else:
        controls = select("权重量化", "weight_format", {key: key for key in profile.weights})
        controls += select("KV Cache 精度", "kv_dtype", {**types, "fp32": "FP32（仅估算）"})
        description = profile.description
        block_controls = ""
        hbm_note = ("按共享物理槽或已折算的 KV 预算估计。逐层独立分配时请使用实际物理块总数。"
                    if profile.hybrid else "只填分给 KV Cache 的显存，优先使用实际物理块总数。")
    state_controls = ""
    if not profile.hybrid:
        block_controls += ('<div class="replay-only concurrent-only">' +
                           entry("单步 token 预算", "step_budget") + '</div>')
    if profile.hybrid:
        state_options = {"boundaries": "末尾与已识别的分叉点", "all": "所有已保存的状态点"}
        expand = fields["mode"] != "fixed" or fields["local_states"] == "all"
        extra = ""
        if not library:
            extra = (entry("单步 token 预算", "chunk_budget") +
                     select("卷积状态精度", "conv_dtype", types) +
                     select("递归状态精度", "ssm_dtype", types))
        state_controls = f"""
        <p>固定切分按每步 <span data-checkpoint-budget>{escape(fields["chunk_budget"])}</span> token 的预算估算检查点间隔，并向下对齐到整块。这是建模假设，连接器实际保存频率待验证。</p>
        <details class="hybrid" {"open" if expand else ""}><summary>{"检查点设置" if library else "线性注意力设置"}</summary>
          <div class="inputs">
            {select("状态保存策略", "mode", {**MODES, "dense": "每个完整前缀块均保存"} if library else MODES, True)}
            {extra}
            <div class="bounded">{entry("每请求状态上限", "max_states")}</div>
            <div class="wide replay-only hbm-on">{select("HBM 保留的状态" if library else "HBM 保留的线性注意力状态", "local_states", state_options)}</div>
          </div>
          <p class="replay-only"><span class="hbm-on">HBM 保留的状态与外池发布的状态可以不同。</span>限制状态数仅支持整批保留。</p>
        </details>"""
    return f"""
    <aside class="panel">
      <div class="row section"><h2>{icon("settings")}场景参数</h2><a href="/">重置</a></div>
      <div class="rp-examples"><span>载入示例 · 仅填入参数</span><div>{demos}</div></div>
      <div class="group">
        <div class="row"><h3>模型与精度</h3><span class="catalog-count">{len(DIRECTORY)} 个型号</span></div>
        <input type="hidden" name="model_id" value="{escape(fields["model_id"])}">
        {picker(fields["model_id"], profile)}
        <p class="modelnote">{escape(description)}</p>
        <div class="inputs">{controls}</div>
        {"<p>主干解码器 · 不含草稿层。权重标记独立于缓存精度。</p>" if library else ""}
        {'<p class="load-warning">官方提供 MemCache 部署示例。当前为逻辑容量估算，块长、状态、分片与写入需按实际配置校准。</p>' if library and profile.id == "qwen3.8-flash-next" else ''}
      </div>
      {_workload(fields, entry, select, context)}
      <div class="group inference">
        <h3>推理部署</h3>
        {'<p class="dataset-only load-warning">此 A5 部署需要额外的前瞻 token，已分块轨迹不包含该信息。请改用 AISBench 合成负载。</p>' if not library and profile.hybrid else ''}
        {block_controls}
        <p class="static-only">整批保留按全部目标键计算，无需 HBM 预算。</p>
        <p class="replay-only hbm-off">已关闭 HBM 跨请求复用。检查点、部署配置和外池驱逐水位仍生效。</p>
        <p class="replay-only hbm-off concurrent-only">并发时，正在计算的请求仍共享以下 HBM 工作空间。</p>
        <div class="replay-only hbm-capacity">
          <div class="inputs">
            {select("HBM 容量依据", "hbm_source", {"budget":"单卡 KV 预算","blocks":"等效总槽数" if library else "物理块总数"})}
            <div class="by-budget">{entry("KV 预算 · GiB", "hbm_gib")}</div>
            <div class="by-blocks">{entry("总槽数 · 含空槽" if library else "总块数 · 含空块", "hbm_blocks", "含空槽" if library else "按启动日志")}</div>
          </div>
          <p class="by-budget">{hbm_note}</p>
          <p class="by-blocks">{hbm_note if library else "填入启动日志中的物理总块数，回放会扣除一个永久空块。"}</p>
        </div>
        {state_controls}
      </div>
      <div class="group pool">
        <h3>外池 DRAM 配置</h3>
        {select("内存提供方式", "local_service_mode", LOCAL_SERVICE_MODES)}
        <p class="mem-only"><span class="standalone">只统计独立提供 DRAM 的 LocalService，排除零容量代理。</span><span class="inprocess">只统计贡献 DRAM 的 Worker。P 和 D 进程均按实际配置计入。</span></p>
        <p class="moon-only"><span class="standalone">统计独立的内存提供进程（Holder）。</span><span class="inprocess">只统计 global_segment_size 大于 0 的客户端进程。</span>不含本地传输缓冲区。</p>
        <div class="inputs">
          {entry("贡献实例数", "services")}
          {entry('<span data-amount-label>当前每实例</span> · GiB', "current_gib")}
        </div>
        <div class="pool-total"><span>当前外池总量</span><strong data-pool-total aria-live="polite"></strong></div>
        <p data-pool-hint class="replay-only">按单副本、等容量共享池估算。调整实例数会保留每实例容量。</p>
        <details {"open" if fields["host_gib"] or fields["limit_gib"] or fields["high_pct"] != "90" or fields["low_pct"] != "80" else ""}>
          <summary>高级配置 · 水位与资源上限</summary>
          <div class="static-only">
            <div class="inputs">{entry("最忙实例份额 · %", "busy_pct", "默认均分", True)}</div>
            <p>仅用于多实例整批保留。留空按 1 / 实例数均分，100 表示全部集中。</p>
            <div class="inputs">
              {entry("规划水线 · %", "waterline_pct")}{entry("额外预留 · %", "overhead_pct")}
            </div>
            <p>两项仅影响静态估算。预留可填 0。</p>
          </div>
          <div class="replay-only">
            <div class="inputs">{entry("驱逐高水位 · %", "high_pct")}
              <div class="mem-only">{entry("驱逐低水位 · %", "low_pct")}</div>
              <div class="moon-only">{entry("基础驱逐比例 · %", "mooncake_eviction_pct")}</div>
            </div>
            <p class="mem-only">批量分配前，占用率严格超过高水位才触发驱逐。低水位用于计算驱逐键数，不保证回落到该比例。</p>
            <p class="moon-only">超过高水位或分配失败时触发驱逐。源码默认 5%，若启动参数 eviction_ratio 为 0.1，请填 10。</p>
          </div>
          <div class="inputs">
            {entry("已有 / 实例 · GiB", "occupied_gib")}{entry("暂存 / 实例 · GiB", "temporary_gib")}
            {entry("单实例上限 · GiB", "limit_gib", "可选")}{entry("主机净预算 · GiB", "host_gib", "仅同机时填写")}
          </div>
          <p>整机净预算由所有实例共用。跨机请留空，部署时逐机核实。</p>
        </details>
      </div>
      <div class="actions"><button class="primary" data-calculate>计算容量 {icon("arrow")}</button>
        <button class="link" formaction="/scenario.json">保存输入 JSON</button>
      </div>
    </aside>"""


def _layout_hint(fields):
    profile = preset(fields["model_id"])
    if not isinstance(profile, CatalogProfile) or profile.id != "qwen3.8-flash-next":
        return ""
    minimum = {key: minimum_qsa_block(profile, key) for key in profile.options("recurrent")}
    return f"""<div class="manual-load replay-layout" data-deploy-hint
                 data-minimum="{escape(json.dumps(minimum))}" data-block="{Q38_BLOCK}" data-budget="{Q38_BUDGET}">
          <span data-deploy-info></span>
          <button type="button" data-restore-layout hidden>使用 {Q38_BLOCK:,} 块长和 {Q38_BUDGET:,} 预算</button>
        </div>"""


def objectives(fields, icon):
    entry, select = _controls(fields)
    choices = (
        ("static", "整批完整保留", "全部目标键同时留在 DRAM"),
        ("external", '<span class="mem-only">MemCache 部署估算</span><span class="moon-only">Mooncake 部署估算</span>', "回放请求，按外池命中率选容量"),
    )
    options = "".join(
        f'<label class="choice"><input type="radio" name="analysis" value="{key}" '
        f'{"checked" if fields["analysis"] == key else ""}><span><b>{title}</b><small>{hint}</small></span></label>'
        for key, title, hint in choices
    )
    expanded = fields["max_gib"] or fields.get("min_gib") or fields["step_gib"] not in ("1", "1.0")
    extra, grid_note = "", ""
    if "grid_mode" in fields:
        extra = ('<div class="replay-only">' + entry("扫描下限 · GiB", "min_gib", "自动") + '</div>'
                 '<div class="replay-only">' +
                 select("扫描方式", "grid_mode", {"auto": "超限时抽样", "exact": "区间逐档"}) + '</div>')
        grid_note = '<p class="replay-only grid-note">超限时会标明抽样结果，可指定区间逐档复算。</p>'
    return f"""<section class="panel goal">
      <div class="row"><h2>{icon("chart")}容量规划目标</h2>
        <span class="index static-only">静态估算</span><span class="index replay-only" data-pool-scope>回放 · 共享池</span></div>
      <input type="hidden" name="accounting" value="pool">
      <div role="radiogroup" aria-label="容量规划目标" class="choices">{options}</div>
      <p class="load-summary" data-load-summary aria-live="polite"></p>
      <div class="replay-only replay-setup">
        <div class="mode-fields">
          {select("外池后端", "backend", {"memcache": "MemCache", "mooncake": "Mooncake Store"})}
          {select('回放方式 <span class="concurrent-only window-hint" data-window aria-live="polite"></span>',
                  "scheduler", {"concurrent": "单 P · 跟随负载", "serial": "串行回放 · 仅作对照"})}
          {select("HBM 跨请求复用", "hbm_enabled", {"true": "开启 · 先查本地 HBM", "false": "关闭 · 直接查外池"})}
        </div>
        <p class="moon-only load-warning">Mooncake Store 按同一组逻辑 KV 对象估算。租约按调度轮次近似，实际回收时机与请求时长有关。</p>
        {_layout_hint(fields)}
        <p><span class="serial-only">串行对照按顺序逐条回放，忽略负载中的并发数和请求速率。</span>
          <span class="concurrent-only" data-window-note></span>
          <span class="hbm-on">外池命中率 = 外池复用量 ÷ HBM 未命中的输入量。</span>
          <span class="hbm-off">外池命中率 = 外池复用量 ÷ 全部计分输入量。</span></p>
      </div>
      <div class="goal-action">
        <div class="target replay-only">{entry("外池命中目标 · %","external_target_pct","可选，如 85")}</div>
        <div class="goal-text">
          <p class="static-only">按规划水线和额外预留估算整池容量。</p>
          <p class="replay-only">填目标，看达标所需容量。留空，看本次最高命中率对应的首档。</p>
          <div class="replay-only scan-scope" hidden><span></span>
            <button type="button" data-clear-range>恢复自动范围</button>
          </div>
          <details {"open" if expanded else ""}><summary>计算高级设置</summary>
            <div class="inputs">{entry("每实例步长 · GiB","step_gib")}
              <div class="replay-only">{entry("扫描上限 · GiB","max_gib","自动")}</div>
              {extra}
            </div>
            <p class="replay-only">扫描范围按全池总量填写，最终按每实例步长选档。</p>{grid_note}
          </details>
        </div>
        <button class="primary" data-calculate>计算容量 {icon("arrow")}</button>
      </div>
    </section>"""


def waiting(icon):
    return f"""<section class="panel waiting">
      <div class="wait-icon">{icon("box")}</div>
      <h2>等待计算</h2>
      <p>确认场景参数和规划目标后，点击「计算容量」。</p>
      <div class="replay-only hbm-on"><div class="flow">
        <span>HBM 本地复用</span>{icon("arrow")}<span>DRAM 补足</span>{icon("arrow")}<span>剩余计算</span>
      </div><p>外池命中率以本地 HBM 未命中的输入为基数。</p></div>
      <div class="replay-only hbm-off"><div class="flow">
        <span>直接查外池</span>{icon("arrow")}<span>按可恢复前缀命中</span>{icon("arrow")}<span>水位驱逐</span>
      </div><p>按成功恢复的 token 数计算外池命中率，预热请求不计分。</p></div>
      <div class="static-only"><div class="flow">
        <span>目标键去重</span>{icon("arrow")}<span>按键对齐</span>{icon("arrow")}<span>整池容量</span>
      </div><p>如需评估允许驱逐后的容量，请选择部署估算。</p></div>
    </section>"""
