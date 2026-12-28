"""Presentation for the offline decoder catalog and its conditional pool estimates."""
from __future__ import annotations

from collections import defaultdict
from html import escape

from .catalog import CatalogProfile, DIRECTORY, PREFIX, WEIGHTS
from .capacity_view import number
from .deployment import BLOCK_SIZES
from .presets import CATALOG


def picker(model_id, profile):
    groups = defaultdict(list)
    for p in DIRECTORY.values():
        groups[p.record["family"]].append((PREFIX + p.id, p.label))

    def section(title, entries):
        buttons = []
        for key, text in entries:
            active = key == model_id
            attrs = 'aria-pressed="true" disabled' if active else 'aria-pressed="false"'
            buttons.append(f'<button type="submit" name="switch_to" value="{escape(key)}" {attrs}>'
                           f'{escape(text)}</button>')
        return f'<section data-family="{escape(title)}"><h4>{escape(title)}</h4>{"".join(buttons)}</section>'

    local = [(key, p.label + (" · A5" if p.hybrid else " · 纯 Full")) for key, p in CATALOG.items()]
    sections = [section("部署示例", local)]
    sections.extend(section(family, sorted(entries, key=lambda x: x[1].casefold()))
                    for family, entries in sorted(groups.items()))
    name = profile.label
    if model_id in CATALOG:
        name += " · A5" if profile.hybrid else " · 纯 Full"
    return f"""<details class="directory" id="directory">
      <summary><span>{escape(name)}</span><span>切换 ▾</span></summary>
      <div class="menu">
        <div id="filters"></div>
        <p class="keep-note">切换模型时保留当前负载和命令。</p>
        <div class="model-list" role="group" aria-label="选择模型">{"".join(sections)}</div>
        <p class="empty-search" hidden>没有匹配的型号，请更换关键词或系列。</p>
      </div>
    </details>"""


def precision_controls(profile, select):
    if not isinstance(profile, CatalogProfile):
        raise ValueError("仅目录模型使用精度清单")
    fields = [select("权重量化标记", "weight_format", {k: k for k in WEIGHTS}),
              select("KV Cache 精度", "kv_dtype", profile.options("kv"))]
    for key, label in (("index", "索引精度"), ("recurrent", "递归状态精度")):
        choices = profile.options(key)
        if choices:
            fields.append(select(label, key, choices, True))
    return "".join(fields)


def block_options(profile):
    minimum = 128 if profile.formula in ("deepseek_v4_hybrid", "minimax_msa") else 16
    return {str(n): str(n) for n in BLOCK_SIZES if n >= minimum}


def layout_controls(profile, fields, entry, select):
    main = '<div class="manual-load">' + select("外池块长 · token", "block_size", block_options(profile)) + '</div>'
    if not profile.hybrid:
        return main
    main += entry("单步 token 预算", "chunk_budget")
    if profile.window:
        main += select("滑窗保存方式", "window_policy", {
            "snapshot": "每个保存点存一份快照", "omit": "不计滑窗 · 仅静态估算"
        }, True)
    return main


def catalog_evidence(report):
    if report["source"] != "catalog":
        return ""
    model = report["model"]
    layout = report["layout"]
    values = model["decoder_bytes"]
    fields = [("主干 KV", "kv"), ("索引", "index"), ("滑窗", "window"), ("延续状态", "state")]
    total = sum(values.values())
    lines = []
    for title, key in fields:
        if not values[key]:
            continue
        raw = values[key]
        lines.append(f'<div><span>{title}</span><b>{number(raw / 2**20)} MiB</b>'
                     f'<small>{raw:,} B</small></div>')
    options = [f'{name} {escape(model["precision_labels"][key])}' for key, name in
               (("kv", "KV"), ("index", "索引"), ("recurrent", "递归")) if key in model]
    sizes = f'每 {layout["block_size"]:,} 个 token 合为一个前缀键，含 {layout["block_kv_bytes"]:,} B 主干 KV'
    if layout["block_index_bytes"]:
        sizes += f' 和 {layout["block_index_bytes"]:,} B 索引'
    sizes += "。"
    for label, size, slots in zip(layout["state_labels"], layout["state_group_bytes"],
                                  layout["state_slot_widths"]):
        component = "延续状态" if label == "state" else "滑窗快照"
        sizes += f"每个保存位置另计一个{component}键，{size:,} B，折合 {slots} 个 HBM 槽。"
    if model.get("window_policy") == "omit":
        sizes += "外池仅保留非滑窗部分，无法据此保证完整恢复。"
    if layout.get("published_state"):
        parts = layout["published_state"]
        sizes += (f'其中 GDN 卷积及递归状态 {parts["gdn"]:,} B，PLE 短卷积 {parts["ple"]:,} B。'
                  '已排除原始索引环形缓冲和历史 token ID。按同一位置合并估算，未复现物理分组。')
    return f"""<section class="panel block decoder">
      <div class="row"><h2>单请求缓存构成</h2><span class="index">{number(total / 2**20)} MiB</span></div>
      <p>{escape(model['name'])} · {escape(model['description'])} · {report["workload"]["input_len"]:,} 个输入位置</p>
      <div class="decoder-items">{"".join(lines)}</div>
      <p>按主干解码器末端一份状态计算，包含适用的滑窗和索引。{" · ".join(options)}。</p>
      <h3>如何计入外池</h3><p>{sizes}只发布完整块，逐键去重并按 {report["allocation"]["alignment_bytes"]:,} B 对齐。</p>
      <p>权重量化标记为 {escape(model["weight_format"])}，不改变 KV 精度。未计入编码器、草稿层和多副本。</p>
      <a target="_blank" rel="noopener noreferrer" href="{escape(model['source_url'])}">查看模型参数 ↗</a>
    </section>"""
