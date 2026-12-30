"""Convert a decoder footprint to an explicit, conditional publication layout.

The original A5 adapter handles its measured-tensor assumptions separately.
A catalog entry alone never establishes connector support, sharding or order.
"""
from __future__ import annotations

from . import attention_bytes, hybrid_bytes
from .catalog import REFERENCE, parse_profile
from .deployment import BLOCK_HINT, BLOCK_SIZES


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


def minimum_qsa_block(profile, recurrent, tp=1):
    """Ascend QSA, regular BF16 KV, no draft, private PLE, no ReplaySSM."""
    fields = profile.record["fields"]
    # vLLM 的 MambaSpec.page_size_bytes 包含一层的卷积和递归张量。
    # Ascend 过滤掉独立存储的 PLE。主 KV 的 head 在 TP 超过 KV 头数后会复制。
    gdn = hybrid_bytes.flash_next_public_state(fields, recurrent)["gdn"]
    per_rank = gdn // fields["linear_attention_layers"] // tp
    page = 128 * 2 * max(1, fields["num_key_value_heads"] // tp) * fields["head_dim"] * 2
    return (per_rank + page - 1) // page * 128


def infer_qsa_block(profile, selection, tp):
    """Resolve an omitted engine block size only on the supported QSA path."""
    if profile.id != "qwen3.8-flash-next" or selection.get("kv") != "bf16_fp16":
        raise ValueError("自动块长仅支持 Flash-Next 普通 BF16 / FP16 KV。其他布局请填实际生效的块长。")
    if selection.get("recurrent") not in profile.options("recurrent"):
        raise ValueError("不支持的递归状态精度")
    if type(tp) is not int or tp < 1 or any(profile.record["fields"][key] % tp for key in (
            "num_attention_heads", "linear_num_key_heads", "linear_num_value_heads")):
        raise ValueError("当前模型的注意力头无法按此 TP 均分")
    return minimum_qsa_block(profile, selection["recurrent"], tp)


def flash_next_state_groups(fields, published):
    """无草稿、同规格 GDN，先按全局层号交错分组，再由 PP 投影到各阶段。"""
    interval = fields["full_attention_interval"]
    gdn = [i for i in range(fields["num_hidden_layers"]) if (i + 1) % interval]
    slots = fields["num_hidden_layers"] - len(gdn)
    ple = sorted(fields["ple_layer_ids"])
    if (not slots or slots != fields["full_attention_layers"] or not gdn
            or len(gdn) != fields["linear_attention_layers"] or not ple or len(ple) > slots):
        raise ValueError("Flash-Next 的主层数、线性层数或 PLE 层配置不符合当前分组条件")
    # Ascend _merge_mamba_state_groups 按 MambaSpec 分桶，桶内按组数跨步取层。
    # PLE 只有短卷积，和同层 GDN 的卷积、递归两段位于不同的键。
    count = (len(gdn) + slots - 1) // slots
    layer_ids = {f"gdn_{i + 1}": gdn[i::count] for i in range(count)}
    sizes = [len(ids) * (published["gdn"] // len(gdn)) for ids in layer_ids.values()]
    layer_ids["ple"] = ple
    sizes.append(published["ple"])
    return layer_ids, sizes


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
        raise ValueError("外池" + BLOCK_HINT)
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
        if profile.id == "qwen3.8-flash-next":
            published = hybrid_bytes.flash_next_public_state(profile.record["fields"], selection["recurrent"])
            layer_ids, sizes = flash_next_state_groups(profile.record["fields"], published)
            labels = list(layer_ids)
        else:
            labels.append("state")
            sizes.append(prompt["state"])
    if public["window"] and selection["window_policy"] == "snapshot":
        labels.append("window")
        sizes.append(public["window"])
    if not sizes and scenario.get("policy", {}) and isinstance(scenario["policy"], dict):
        if scenario["policy"].get("mode", "fixed") != "fixed":
            raise ValueError("无独立状态或窗口键时仅适用固定切分")
    widths = [(size + main - 1) // main for size in sizes]
    if published:
        # 原始索引环和历史 ID 只影响本地尾部，不能在每个保存组重复计费。
        tail_sizes = sizes.copy()
        tail_sizes[0] += prompt["state"] - sum(published.values())
    else:
        tail_sizes = [prompt[name] for name in labels]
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
        "tail_slot_widths": [(size + main - 1) // main for size in tail_sizes],
        "tail_extra_slots": tail_extra,
    }
    notes = [
        "目录估算按主干解码器、单副本、无草稿层，排除权重与编码器。多模态输入应包含解码器接收的全部位置。",
        "每个完整前缀块将 KV 与所需索引计为一组。实际分组、精度和写入范围需按连接器核实。",
    ]
    if published:
        layout["published_state"] = published
        fields = profile.record["fields"]
        layout["full_layer_ids"] = list(range(fields["full_attention_interval"] - 1,
                                              fields["num_hidden_layers"], fields["full_attention_interval"]))
        layout["state_layer_ids"] = layer_ids
        layout["unpublished_state_bytes"] = prompt["state"] - sum(published.values())
        notes.append(f"Flash-Next 按无草稿、align 模式，GDN 交错分为 {len(layer_ids) - 1} 组，PLE 单列。"
                     "仅对保存端点计费，不发布原始索引环和历史 token ID。实际端点和分配量需实机校准。")
        if selection["kv"] == "bf16_fp16":
            # 特殊量化页使用其他步长，此处只按普通 QSA 规则对齐。
            minimum = minimum_qsa_block(profile, selection["recurrent"], dep["tp"])
            layout["minimum_qsa_block"] = minimum
            layout["qsa_alignment_ok"] = block >= minimum and block % 128 == 0
            if not layout["qsa_alignment_ok"]:
                notes.append(f'普通 BF16 KV 的该 TP{dep["tp"]} 布局要求块长至少 {minimum} 且为 128 的倍数。'
                             "当前仅用逻辑块做对照，不满足上述 Ascend 页对齐要求。")
    if tail_extra:
        notes.append(f"未闭合的尾部索引还需 {tail_extra} 个 HBM 等效槽，仅用作暂存，不向外池发布。")
    if "state" in labels:
        notes.append("同一位置的递归、卷积等延续状态合并为一组快照。")
    if "window" in labels:
        notes.append("每个保存点另存一组滑窗，固定预留到该请求可发布范围的最大窗口。短检查点也按相同分配量计。")
    elif profile.window:
        notes.append("已按选择排除滑窗键。该容量只覆盖所选组件，不能保证前缀可完整恢复。")
    if replaying:
        notes.append("HBM 按合并前缀块折算等效槽，快照分别向上取整。真实分组与压缩工作区可能改变准入和淘汰。")
    return model, layout, notes
