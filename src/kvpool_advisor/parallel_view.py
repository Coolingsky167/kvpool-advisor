"""Explain the same shard manifest in HTML and plain text."""
from html import escape


def _mib(size):
    return f"{size / 2**20:,.5f}".rstrip("0").rstrip(".")


def group_name(kind):
    names = {"full": "前缀块", "state": "延续状态", "window": "滑窗快照", "ple": "PLE 短卷积"}
    return names.get(kind, kind.replace("gdn_", "GDN 组 "))


def pp_lookup_note(lookup):
    if not lookup:
        return ""
    return (f'MemCache 每个 PLE 保存点按 {lookup["state_keys"]} 个状态键和 '
            f'{lookup["placeholder_keys"]} 个空阶段占位键估算，共需 {lookup["required_keys"]} 个键可读。'
            '请核对部署版本能否跨阶段发布和恢复。若始终缺键，扩容无法解决。')


def _units(parallel):
    main, *states = parallel["groups"]
    for name, groups in (("每个前缀块", [main]), ("每份状态快照", states)):
        if groups:
            count = sum(g["key_count"] for g in groups)
            size = sum(g["allocated_bytes"] for g in groups)
            yield f"{name} {count} 键，合计 {_mib(size)} MiB"


def _layer_cell(layout, kind, stage):
    ids = layout.get("full_layer_ids") if kind == "full" else layout.get("state_layer_ids", {}).get(kind)
    pp = stage["pp_rank"]
    if ids is None:
        return f'<td>PP{pp} · 层 {stage["start"]}–{stage["end"] - 1}</td>'
    local = [n for n in ids if stage["start"] <= n < stage["end"]]
    if not local:
        return f'<td>PP{pp} · 无本组层</td>'
    exact = "、".join(map(str, local))
    summary = exact if len(local) <= 4 else f"{local[0]}、{local[1]}、…、{local[-1]}（{len(local)} 层）"
    return f'<td title="层 {exact}">PP{pp} · 层 {summary}</td>'


def parallel_text(report):
    layout = report.get("layout", {})
    p = layout.get("parallel")
    if not p:
        return []
    name = "等效分片估算" if p["equivalent"] else "分片估算"
    lines = [f'TP{p["tp"]} × PP{p["pp"]} · {name} · ' + " · ".join(_units(p))]
    main = p["groups"][0]
    if "index_copies" in main:
        lines.append(f'主 KV {_mib(layout["block_kv_bytes"])} MiB。压缩索引按每层 {main["index_copies"]} 份，'
                     f'每块共 {_mib(main["index_payload_bytes"])} MiB，随主 KV 一起写入，不单独计键。')
        def state_text(group):
            if group["kind"] == "ple" and (lookup := p.get("pp_lookup")):
                return f'PLE 短卷积（{lookup["state_keys"]} 个状态键，另有 {lookup["placeholder_keys"]} 个占位键）'
            return f'{group_name(group["kind"])}（{group["key_count"]} 键）'
        groups = "、".join(state_text(g) for g in p["groups"][1:])
        lines.append(f"每个状态保存点包含 {groups}。恢复时需要同一位置的全部状态组和连续的主 KV。")
    r = report.get("replay")
    if lookup := p.get("pp_lookup"):
        lines.append(f'空阶段按单层单卡主 K/V 页估算，每个保存点多计 {lookup["placeholder_keys"]} × '
                     f'{_mib(lookup["aligned_key_bytes"])} MiB = {_mib(lookup["placeholder_bytes"])} MiB。'
                     '占位键参与外池查找和驱逐，不增加 PLE 张量或 HBM 槽。实际页大小取决于注册顺序。')
        if r:
            ref = r["reference"]
            lines.append(f'无限容量回放共 {ref["placeholder_keys"]:,} 个去重占位键，'
                         f'合计 {ref["placeholder_bytes"] / 2**30:,.3f} GiB，已计入整批净量。')
        else:
            lines.append(pp_lookup_note(lookup))
    if "index_copies" in main and r and not r["settings"]["hbm_enabled"]:
        lines.append("此处仅跳过模拟中的 HBM 跨请求复用。已核对的 AscendStore 路径仍要求引擎开启前缀缓存，"
                     "使状态组使用 align 模式。")
    if r and r["hbm_slots"]:
        slots = r["hbm_slots"]
        source = (f'指定 {slots + 1:,} 个总槽' if r["settings"]["hbm_blocks"] is not None else
                  f'单卡 {r["settings"]["hbm_gib"]:g} GiB ÷ 最大单卡槽 {_mib(layout["slot_bytes"])} MiB，向下取整')
        lines.append(f'{source}，扣除 1 个空槽，剩余 {slots:,} 个可用槽。')
    return lines


def parallel_panel(report):
    lines = parallel_text(report)
    if not lines:
        return ""
    layout = report["layout"]
    p = layout["parallel"]
    rows = []
    for group in p["groups"]:
        name = group_name(group["kind"])
        for piece in group["pieces"]:
            stage = p["stages"][piece["pp_rank"]]
            ranks = range(0, p["tp"], piece["tp_stride"])
            rank_text = "、".join(map(str, ranks)) if len(ranks) <= 8 else f'{len(ranks)} 个写入者'
            label = "PLE 占位估算" if piece.get("placeholder") else name
            rows.append(f"""<tr><th>{escape(label)}</th>
                {_layer_cell(layout, group['kind'], stage)}
                <td>{rank_text}</td><td>{piece['writers']} × {_mib(piece['aligned_key_bytes'])}</td>
                <td>{_mib(piece['writers'] * piece['aligned_key_bytes'])}</td></tr>""")
    notes = list(lines[1:])
    main = p["groups"][0]
    if layout.get("block_index_bytes") and "index_copies" not in main:
        notes.append(f'主 KV {_mib(layout["block_kv_bytes"])} MiB，索引按每个不同主分片带一份估算，'
                     f'合计 {_mib(main["payload_bytes"] - layout["block_kv_bytes"])} MiB。')
    if layout.get("state_layer_ids"):
        notes.append("按 AscendStore 逐层传输、align 模式推演，未启用草稿、上下文并行和 KVPP。"
                     "GDN 按 TP 切分，PLE 仅在所属阶段的各 TP 写入者上保存。原始索引环不进外池。")
    if report.get("replay"):
        notes.append("同一块的必要分片须全部可读。按单 P 同步发布，尚未模拟流水线时延。")
        affected = [r for r in report["replay"]["trace"] if r.get("partial_shards")]
        if affected:
            first = affected[0]
            gap = first["partial_shards"]
            kind = "前缀" if not gap["group"] else group_name(p["groups"][gap["group"]]["kind"])
            capacity = report["replay"]["trace_gib"]
            label = f"{capacity:g} GiB" if capacity is not None else "无限容量"
            notes.append(f'{label} 回放中有 {len(affected)} 条正式请求遇到分片不全。例如 R{first["request"]} 的第 {gap["block"]} 块'
                         f'{kind}只有 {gap["ready"]}/{gap["total"]} 片可读。')
    notes.append(f'表中阶段、层号与 TP 序号从 0 开始，每键按 {report["allocation"]["alignment_bytes"]:,} B 对齐。'
                 "物理键数量按布局推演，实际分配及成功写入量需实机核对。")
    return f"""<details class="pv-detail rp-audit dv-details">
        <summary>{escape(lines[0])}</summary>
        <div class="pv-shards"><table><thead><tr><th>对象</th><th>阶段及主干层</th><th>TP 写入序号</th>
          <th>键数 × 每键 MiB</th><th>小计 MiB</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
        {''.join(f'<p>{escape(line)}</p>' for line in notes)}</details>"""
