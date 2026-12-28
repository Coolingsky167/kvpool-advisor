"""Convert a decoder footprint to an explicit, conditional publication layout.

The original A5 adapter handles its measured-tensor assumptions separately.
A catalog entry alone never establishes connector support, sharding or order.
"""
from __future__ import annotations

from . import attention_bytes, hybrid_bytes
from .catalog import REFERENCE, parse_profile
from .deployment import BLOCK_SIZES


def decoder_bytes(profile, selection, tokens):
    """Unaligned main decoder, one rolling window, one final state, no draft."""
    if profile.formula in attention_bytes.FORMULAS:
        components = attention_bytes.components
    elif profile.formula in hybrid_bytes.FORMULAS:
        components = hybrid_bytes.components
    else:
        raise ValueError("该模型缺少已验证的解码器布局")
    return components(profile.record, tokens, selection["kv"],
                      selection.get("index"), selection.get("recurrent"))


def minimum_qsa_block(profile, recurrent):
    """Minimum 128-aligned BF16 KV page for one TP1 recurrent tensor."""
    fields = profile.record["fields"]
    ssm = fields["linear_num_value_heads"] * fields["linear_key_head_dim"] * fields["linear_value_head_dim"]
    ssm *= 4 if recurrent == "fp32" else 2
    page = 128 * 2 * fields["num_key_value_heads"] * fields["head_dim"] * 2
    return (ssm + page - 1) // page * 128


def resolve_layout(scenario, dep, load, replaying):
    profile, selection = parse_profile(scenario["catalog"])
    if {"kv_dtype", "conv_dtype", "ssm_dtype"} & scenario["deployment"].keys():
        raise ValueError("目录模型的缓存精度由 catalog 参数指定，请勿重复设置 deployment 精度")
    if dep["mtp_steps"] or dep["mtp_full_layers"]:
        raise ValueError("目录模型按主干计算，含 MTP 的 A5 部署请直接使用 A5 示例")
    if dep["max_model_len"] > profile.record["max_position_embeddings"]:
        raise ValueError("max_model_len 超过当前目录所列上下文上限")
    if selection.get("window_policy") == "omit" and replaying:
        raise ValueError("未保存滑窗时无法仅凭外池判断可恢复位置。回放请启用滑窗快照。")
    block = dep["block_alignment"]
    if block not in BLOCK_SIZES:
        raise ValueError("外池块长需为 16 至 8192 的二次幂、1536 或 1792")
    if block < 128 and profile.formula in ("deepseek_v4_hybrid", "minimax_msa"):
        raise ValueError("当前压缩或索引布局需要块长至少 128")
    # Keep catalog precisions explicit even in JSON reports. They need not
    # correspond to an accepted vLLM command line for the user's hardware.
    dep.update(kv_dtype=selection["kv"], ssm_dtype=selection.get("recurrent"))
    dep.pop("conv_dtype", None)
    per_block = decoder_bytes(profile, selection, block)
    prompt = decoder_bytes(profile, selection, load["input_len"])
    blocks = max(0, (load["input_len"] - dep["hash_lookahead"]) // block)
    public = decoder_bytes(profile, selection, block * max(1, blocks))
    for key in ("kv", "index"):
        if public[key] != per_block[key] * max(1, blocks):
            raise ValueError("压缩记录未在块边界闭合，请使用 128 的整数倍块长")
    main = per_block["kv"] + per_block["index"]
    if main <= 0:
        raise ValueError("当前模型无可独立发布的前缀块")
    labels, sizes = [], []
    published = {}
    if prompt["state"]:
        labels.append("state")
        if profile.id == "qwen3.8-flash-next":
            published = hybrid_bytes.flash_next_public_state(profile.record["fields"], selection["recurrent"])
        sizes.append(sum(published.values()) if published else prompt["state"])
    if public["window"] and selection["window_policy"] == "snapshot":
        labels.append("window")
        sizes.append(public["window"])
    if not sizes and scenario.get("policy", {}) and isinstance(scenario["policy"], dict):
        if scenario["policy"].get("mode", "fixed") != "fixed":
            raise ValueError("无独立状态或窗口键时仅适用固定切分")
    widths = [(size + main - 1) // main for size in sizes]
    # E.g. an unfinished pooled index can require a staging row larger
    # than the unused part of the last KV slot. It is never published.
    live_pages = (load["input_len"] + block - 1) // block
    overflow = max(0, prompt["kv"] + prompt["index"] - live_pages * main)
    tail_extra = (overflow + main - 1) // main
    model = {**selection, "name": profile.label, "family": profile.record["family"],
             "formula": profile.formula, "description": profile.description,
             "source_url": profile.record["source_url"], "revision": REFERENCE,
             "preset_id": profile.record["preset_id"], "decoder_bytes": prompt,
             "precision_labels": {k: profile.options(k)[selection[k]] for k in
                                  ("kv", "index", "recurrent") if k in selection},
             "reference_simulator": profile.record["hit_rate_supported"]}
    layout = {
        "name": profile.label, "block_size": block, "hash_lookahead": dep["hash_lookahead"],
        "full_key_bytes": main, "block_kv_bytes": per_block["kv"],
        "block_index_bytes": per_block["index"], "state_group_bytes": sizes,
        "state_labels": labels, "slot_bytes": main, "state_slot_widths": widths,
        "tail_slot_widths": [(prompt[name] + main - 1) // main for name in labels],
        "tail_extra_slots": tail_extra,
    }
    notes = [
        "目录估算按主干解码器、单副本、无草稿层，排除权重与编码器。多模态输入应包含解码器接收的全部位置。",
        "每个完整前缀块将 KV 与所需索引合并为一键。实际分组、精度和写入范围需按连接器核实。",
    ]
    if published:
        layout["published_state"] = published
        layout["unpublished_state_bytes"] = prompt["state"] - sum(published.values())
        notes.append("Flash-Next 按 TP1、无草稿的 GDN 与 PLE 有效张量估算，排除原始索引环形缓冲和历史 token ID。"
                     "状态按模拟端点合并，实际分组、页填充、掩码和写入次数需实机校准。")
        if selection["kv"] == "bf16_fp16":
            # Ordinary Ascend QSA requires each K/V page to fit one SSM
            # tensor at TP=1. Special quantized pages use other strides.
            minimum = minimum_qsa_block(profile, selection["recurrent"])
            layout["minimum_qsa_block"] = minimum
            layout["qsa_alignment_ok"] = block >= minimum and block % 128 == 0
            if not layout["qsa_alignment_ok"]:
                notes.append(f"普通 BF16 KV 的该 TP1 布局要求块长至少 {minimum} 且为 128 的倍数。"
                             "当前仅用逻辑块做对照，不满足上述 Ascend 页对齐要求。")
    if tail_extra:
        notes.append(f"未闭合的尾部索引还需 {tail_extra} 个 HBM 等效槽，仅用作暂存，不向外池发布。")
    if "state" in labels:
        notes.append("同一位置的递归、卷积等延续状态合并为一个快照键。")
    if "window" in labels:
        notes.append("每个保存点另存一个滑窗键，固定预留到该请求可发布范围的最大窗口。短检查点也按相同分配量计。")
    elif profile.window:
        notes.append("已按选择排除滑窗键。该容量只覆盖所选组件，不能保证前缀可完整恢复。")
    if replaying:
        notes.append("HBM 按合并前缀块折算等效槽，快照分别向上取整。真实分组与压缩工作区可能改变准入和淘汰。")
    return model, layout, notes
