"""Project logical prefix groups onto distinct TP writers and PP stages.

One stage may own several equal-sized shards. The order of pieces, then
writer within a piece, is also the deterministic order used by both stores.
Keep this independent of scheduling, eviction and the number of suppliers.
"""
from __future__ import annotations

from .storage import aligned_bytes


def validate_heads(tp, query_heads, kv_heads, value_heads=None, key_heads=None):
    for name, heads in (("查询", query_heads), ("线性注意力 V", value_heads),
                        ("线性注意力 K", key_heads)):
        if heads and heads % tp:
            raise ValueError(f"{name}头数 {heads} 不能被 TP{tp} 整除，请调整 TP")
    if kv_heads % tp and tp % kv_heads:
        raise ValueError(f"TP{tp} 与 KV 头数 {kv_heads} 不能均分或等倍复制")


def stage_ranges(layers, pp):
    """vLLM default get_pp_indices. A custom layer partition is not implied."""
    if pp > layers:
        raise ValueError(f"PP{pp} 超过主干层数 {layers}")
    width, extra = divmod(layers, pp)
    sizes = [width] * pp
    for i in range(2, extra + 2):
        sizes[-i] += 1
    start = 0
    for size in sizes:
        yield start, start + size
        start += size


def _share(total, first, last, count):
    """Partition the aggregate without losing integer rounding remainders."""
    return total * last // count - total * first // count if count else 0


def _native(layout, model, dep, stages, writers):
    linear = 0
    groups = len(layout["state_group_bytes"])
    for stage in stages:
        counts = [0] * groups
        full = 0
        for layer in model["layer_types"][stage["start"]:stage["end"]]:
            if layer == "full_attention":
                full += 1
            else:
                counts[linear % groups] += 1
                linear += 1
        draft = dep["mtp_full_layers"] if stage is stages[-1] else 0
        page = layout["page_bytes"] // writers
        stage.update(full_layers=full, state_layers=sum(counts), draft_layers=draft,
                     slot_bytes=max([full + draft, *counts]) * page)
        yield [((full + draft) * page, writers),
               *((n * layout["state_layer_bytes"] // dep["tp"], dep["tp"]) for n in counts)]


_LATENT = {"mla", "dsa_mla", "kimi_kda_mla_hybrid", "kimi_kda_dsa_mla_hybrid",
           "deepseek_v4_hybrid", "deepseek_v41_shared", "dots3_note_hybrid"}


def _catalog(layout, model, fields, tp, stages, writers):
    layers = fields["num_hidden_layers"]
    full = fields.get("full_attention_layers", layers)
    if model["formula"] == "minimax_msa":
        full = layers  # Both sparse and dense layers store KV.
    sliding = fields.get("sliding_attention_layers", layers)
    rolling = min(tp, fields.get("swa_num_key_value_heads", writers))
    linear = fields.get("linear_attention_layers", fields.get("kda_layers", 0))
    state_layers = layout.get("state_layer_ids")
    for stage in stages:
        start, end = stage["start"], stage["end"]
        lo, hi = start * full // layers, end * full // layers
        # Use the explicit layer interval where known. For interleaved
        # catalog entries without layer IDs, distribute counts proportionally.
        if "full_attention_interval" in fields:
            lo, hi = start // fields["full_attention_interval"], end // fields["full_attention_interval"]
        kv = _share(layout["block_kv_bytes"], lo, hi, full)
        index = _share(layout["block_index_bytes"], lo, hi, full)
        if model["formula"] == "deepseek_v4_hybrid":
            ratios = fields["compress_ratios"][:layers]
            weights = [128 // r if r else 0 for r in ratios]
            kv = _share(layout["block_kv_bytes"], sum(weights[:start]), sum(weights[:end]), sum(weights))
            index = _share(layout["block_index_bytes"], ratios[:start].count(4),
                           ratios[:end].count(4), ratios.count(4))
        elif model["formula"] == "deepseek_v41_shared":
            # Both entries live on the K source layer. Re-selection layers
            # refer to the same bank and do not introduce new index storage.
            ratios = fields["compress_ratios"]
            counts = [(i, layout["block_size"] // ratios[i]) for i in fields["kv_source_layer_ids"]]
            left = sum(n for i, n in counts if i < start)
            right = sum(n for i, n in counts if i < end)
            total = sum(n for _, n in counts)
            kv = _share(layout["block_kv_bytes"], left, right, total)
            index = _share(layout["block_index_bytes"], left, right, total)
        # Replicate the associated index in each unique main shard.
        main = (kv + writers - 1) // writers + index
        if not main:
            raise ValueError("该 PP 切分含无主 KV / 索引的阶段，暂不支持仅状态阶段，请减小 PP")
        parts = [(main, writers)]
        a, b = (start - lo, end - hi) if linear else (start, end)
        stage.update(full_layers=hi - lo, state_layers=b - a if linear else 0,
                     slot_bytes=main, kv_bytes=main - index, index_bytes=index)
        if state_layers:
            stage.update(gdn_bytes=0, ple_bytes=0, index_writers=writers)
        for label, size in zip(layout["state_labels"], layout["state_group_bytes"]):
            if label == "window":
                if sliding + full == layers:
                    local = _share(size, start - lo, end - hi, sliding)
                else:
                    local = _share(size, start, end, layers)
                parts.append(((local + rolling - 1) // rolling, rolling))
            elif state_layers:
                # GDN 的每个 rank 只持有一片。PLE 在所属阶段按 TP 复制，
                # AscendStore align 状态仍以 TP_RANK 作键，不能套主 KV 的 put_step。
                layers_in_group = state_layers[label]
                n = sum(start <= layer < end for layer in layers_in_group)
                local = size * n // len(layers_in_group)
                if label == "ple":
                    stage["ple_bytes"] += local
                else:
                    local //= tp
                    stage["gdn_bytes"] += local
                parts.append((local, tp))
            else:
                local = _share(size, a, b, linear or layers)
                parts.append(((local + tp - 1) // tp, tp))
        yield parts


def project_layout(layout: dict, model: dict, dep: dict, alignment: int) -> list[str]:
    """Attach the per-block and per-checkpoint shard manifest to a fresh layout."""
    tp, pp = dep["tp"], dep["pp"]
    if tp == pp == 1 and not layout.get("state_layer_ids"):
        return []
    catalog = "formula" in model
    if catalog:
        from .catalog import get_profile

        f = get_profile(model["id"]).record["fields"]
        layers = f["num_hidden_layers"]
        heads = 1 if model["formula"] in _LATENT else f["num_key_value_heads"]
        validate_heads(tp, f.get("num_attention_heads"), heads,
                       f.get("linear_num_value_heads", f.get("kda_num_value_heads")),
                       f.get("linear_num_key_heads", f.get("kda_num_key_heads")))
        if "swa_num_key_value_heads" in f:
            validate_heads(tp, f.get("swa_num_attention_heads"), f["swa_num_key_value_heads"])
    else:
        layers, heads = len(model["layer_types"]), model["kv_heads"]
    writers = min(tp, heads)
    stages = [dict(pp_rank=i, start=a, end=b) for i, (a, b) in enumerate(stage_ranges(layers, pp))]
    labels = layout.get("state_labels") or [f"gdn_{i}" for i in range(len(layout["state_group_bytes"]))]
    groups = [dict(kind=kind, pieces=[], key_count=0, payload_bytes=0, allocated_bytes=0)
              for kind in ["full", *labels]]
    rows = (_catalog(layout, model, f, tp, stages, writers) if catalog
            else _native(layout, model, dep, stages, writers))
    widths = [0] * len(labels)
    tails = [0] * len(labels)
    for stage, parts in zip(stages, rows, strict=True):
        for i, (group, (size, count)) in enumerate(zip(groups, parts, strict=True)):
            if not size:
                continue
            allocated = aligned_bytes(size, alignment)
            group["pieces"].append(dict(pp_rank=stage["pp_rank"], writers=count,
                                        tp_stride=tp // count, key_bytes=size, aligned_key_bytes=allocated))
            group["key_count"] += count
            group["payload_bytes"] += count * size
            group["allocated_bytes"] += count * allocated
            if i and catalog:
                width = (size + stage["slot_bytes"] - 1) // stage["slot_bytes"]
                widths[i - 1] = max(widths[i - 1], width)
                # A pending raw index ring / tail window is local-only. Count
                # its excess once on the rank rather than in every public key.
                if layout.get("state_layer_ids"):
                    extra = layout["unpublished_state_bytes"] if i == 1 else 0
                else:
                    extra = max(0, model["decoder_bytes"][group["kind"]] - layout["state_group_bytes"][i - 1])
                tail = (size + extra + stage["slot_bytes"] - 1) // stage["slot_bytes"]
                tails[i - 1] = max(tails[i - 1], tail)
    if any(not g["key_count"] for g in groups):
        raise ValueError("缺少必要的缓存组分片，请核对模型布局")
    # A common block table is constrained by the rank with least capacity.
    layout["slot_bytes"] = max(s["slot_bytes"] for s in stages)
    if catalog:
        layout["state_slot_widths"] = widths
        layout["tail_slot_widths"] = tails
    equivalent = catalog and model["formula"] not in ("standard_gqa", "mla") and not layout.get("published_state")
    layout["parallel"] = dict(tp=tp, pp=pp, kv_heads=heads, writers_per_stage=writers,
                              stages=stages, groups=groups, equivalent=equivalent)
    notes = [
        f"TP{tp} × PP{pp} 按单 P 同步推进，按阶段、写入者顺序分片申请，步末统一发布。"
        "恢复时要求所需分片齐全。未模拟流水线时延、异步乱序或分布式路由。",
        "各卡 KV 预算按相同值估算，使用最紧张卡的槽数。TP、PP 不会增加外池贡献实例数。",
    ]
    if tp > heads:
        notes.append(f"主 KV 按每阶段 {heads} 个不同分片写入，卡上复制的头不额外写入外池。")
    if layout.get("state_layer_ids"):
        # Each owner allocates the full local main + compressed payload in
        # one object. PP partitions layers; it does not copy the whole index.
        full = groups[0]
        full["index_copies"] = writers
        full["index_payload_bytes"] = sum(s["index_writers"] * s["index_bytes"] for s in stages)
        notes.append(f"按 AscendStore 逐层、无上下文并行和 KVPP 的路径，每层压缩索引由 {writers} 个"
                     "主 KV 写入者各保存一份，与主 KV 共用键。GDN 各组按 TP 均分，PLE 在所属阶段各 TP 各存一份。")
    elif layout.get("block_index_bytes") and writers > 1:
        notes.append("索引按每个主 KV 分片附带一份估算，实际写入范围与去重方式需用连接器日志校准。")
    if dep["mtp_full_layers"]:
        notes.append("已注册的 MTP 层按最后一个 PP 阶段估算。")
    if equivalent:
        notes.append("目录缺少完整的逐层分组或分片记录，按已知层数、存储头和合并键等效估算，需实机核对。")
    return notes
