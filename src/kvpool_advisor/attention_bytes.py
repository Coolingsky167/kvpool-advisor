"""Single-sequence decoder payloads, without draft layers or allocator padding.

Formula reference: kvcache-ai/kvcache-blog@910ff5cfc6937b79d199124a41dab2a396c920d4
assets/js/kv-cache-calculator.js, calculateElementsPerSequence and calculateCacheGroups.
Returns distinct persistent KV, index key and rolling window bytes. A rolling
window is a single snapshot. Placement, checkpoint frequency and sharing are
separate policy decisions.
"""

from __future__ import annotations


FORMULAS = frozenset({
    "standard_gqa", "mixed_full_sliding_gqa", "mla", "dsa_mla",
    "minimax_msa", "deepseek_v4_hybrid", "deepseek_v41_shared",
})

_STANDARD = ("bf16_fp16", "fp8_int8", "fp4_int4")
_V4_INDEX = ("bf16_fp16", "fp4_int4_g32_s1", "fp8_int8_g128_s4")
# Number of payload bits per scalar, dimensions per scale, bytes per scale.
_ENCODING = {
    "bf16_fp16": (16, 0, 0),
    "fp8_int8": (8, 0, 0),
    "fp4_int4": (4, 0, 0),
    "nvfp4_g16_s1": (4, 16, 1),
    "fp4_int4_g32_s1": (4, 32, 1),
    "fp8_int8_g128_s4": (8, 128, 4),
}


def _int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} 应为不小于 {minimum} 的整数")
    return value


def _row(width, precision):
    """Round scales within a vector, before multiplying by head or token count."""
    bits, group, scale = _ENCODING[precision]
    size = (width * bits + 7) // 8
    return size + ((width + group - 1) // group) * scale if group else size


def _check_options(model, kv, index, recurrent):
    fields = model["fields"]
    formula = model["formula"]
    v4 = formula == "deepseek_v4_hybrid"
    has_index = formula in {"dsa_mla", "minimax_msa", "deepseek_v4_hybrid", "deepseek_v41_shared"}
    allowed_kv = ("bf16_fp16", "fp8_int8", "fp8_sglang_packed") if v4 else _STANDARD
    allowed_index = _V4_INDEX if v4 else _STANDARD
    if formula == "minimax_msa":
        allowed_kv = allowed_index = (*_STANDARD, "nvfp4_g16_s1")
    for name, choice, allowed in (("kv", kv, allowed_kv), ("indexer", index, allowed_index)):
        if name == "indexer" and not has_index:
            if choice is not None:
                raise ValueError("当前模型没有独立的索引缓存")
            continue
        fixed = fields.get(name + "_fixed_precision_id")
        if formula == "deepseek_v41_shared":
            fixed = "fp4_int4"
        selected_options = model.get("kv_options" if name == "kv" else "index_options", allowed)
        if (choice not in allowed or choice not in selected_options
                or choice not in fields.get(name + "_precision_ids", allowed)
                or fixed is not None and choice != fixed):
            raise ValueError(f"当前模型不支持 {name} 精度 {choice}")
    if recurrent is not None:
        raise ValueError("当前模型没有递归状态精度设置")


def _sliding(fields, tokens, kv):
    """Count stored global and window layers. KV-sharing layers add no rows."""
    layers = fields["num_hidden_layers"]
    full = fields["full_attention_layers"]
    local = fields["sliding_attention_layers"]
    if (full + local != layers - fields.get("num_kv_shared_layers", 0)
            or fields.get("stored_layers", full + local) != full + local):
        raise ValueError("全局、滑窗与共享层数不一致")
    heads = fields["num_key_value_heads"]
    width = fields["head_dim"]
    full_heads = fields.get("num_global_key_value_heads", heads)
    full_k = fields.get("global_head_dim", width)
    full_v = fields.get("global_v_head_dim", fields.get("v_head_dim", full_k))
    local_heads = fields.get("swa_num_key_value_heads", fields.get("sliding_num_key_value_heads", heads))
    local_k = fields.get("swa_head_dim", fields.get("sliding_head_dim", width))
    local_v = fields.get("swa_v_head_dim", fields.get("sliding_v_head_dim", fields.get("v_head_dim", local_k)))
    window = min(tokens, fields["sliding_window"])
    return (tokens * full * full_heads * _row(full_k + full_v, kv),
            window * local * local_heads * _row(local_k + local_v, kv))


def _compressed(fields, tokens, kv, index, shared):
    layers = fields["num_hidden_layers"]
    ratios = fields["compress_ratios"]
    if not isinstance(ratios, list) or len(ratios) < layers:
        raise ValueError("压缩比例必须覆盖所有主干层")
    width, dim = fields["head_dim"], fields["index_head_dim"]
    window = fields["sliding_window"]
    if shared:
        # V4.1 index re-selection layers consume an existing K bank.
        # The physical source ids determine BOTH global and index storage.
        owners = fields["kv_source_layer_ids"]
        if (not isinstance(owners, list) or not owners
                or any(type(i) is not int or not 0 <= i < layers for i in owners)
                or len(set(owners)) != len(owners)):
            raise ValueError("共享 KV 来源层须在主干层范围内且不能重复")
        compressed = sum(tokens // _int(ratios[i], "共享来源压缩比例") for i in owners)

        def scaled(size, body, role):
            group = fields[role + "_quant_group_size"]
            return body + ((size + group - 1) // group) * fields[role + "_scale_bytes"]

        value = compressed * scaled(width, _row(width, kv), "kv")
        keys = compressed * scaled(dim, _row(dim, index), "indexer")
        swa = scaled(width, width * fields["swa_bytes_per_element"], "swa")
        return value, keys, layers * min(tokens, window) * swa

    # V4 reserves the full ring even for a short prompt. Trailing draft
    # ratios have no effect. A zero-ratio layer uses only its ring.
    main = ratios[:layers]
    if any(type(r) is not int or r not in (0, 4, 128) for r in main):
        raise ValueError("DeepSeek V4 主干层压缩比例应为 0、4 或 128")
    if kv == "fp8_sglang_packed":
        if width != 512:
            raise ValueError("SGLang packed KV 要求 512 维条目")
        value_size = fields.get("kv_entry_bytes_fp8_sglang_packed", 584)
    else:
        value_size = _row(width, kv)
    compressed = sum(tokens // ratio for ratio in main if ratio)
    index_rows = main.count(4) * (tokens // 4)
    return compressed * value_size, index_rows * _row(dim, index), layers * window * value_size


def components(model: dict, tokens: int, kv: str, index: str | None,
               recurrent: str | None) -> dict[str, int]:
    """Evaluate one validated catalog profile in bytes for exactly tokens positions."""
    _int(tokens, "tokens", 0)
    if (not isinstance(model, dict) or not isinstance(model.get("formula"), str)
            or model["formula"] not in FORMULAS or not isinstance(model.get("fields"), dict)):
        raise ValueError("未知注意力布局或缺少模型字段")
    formula, f = model["formula"], model["fields"]
    _check_options(model, kv, index, recurrent)
    for name, value in f.items():
        if name.endswith(("_dim", "_heads", "_group_size", "_scale_bytes")) or name in {
                "sliding_window", "loop_swa_window", "swa_bytes_per_element", "kv_lora_rank",
                "kv_entry_bytes_fp8_sglang_packed", "loop_cycles", "loop_layers"}:
            _int(value, name)
        elif name in {"full_attention_layers", "sparse_attention_layers", "sliding_attention_layers",
                      "indexer_full_layers", "indexer_shared_layers", "num_kv_shared_layers"}:
            _int(value, name, 0)
    keys = window = 0
    try:
        layers = _int(f["num_hidden_layers"], "num_hidden_layers")
        if formula in ("standard_gqa", "minimax_msa"):
            value = tokens * layers * 2 * f["num_key_value_heads"] * _row(f["head_dim"], kv)
            if formula == "minimax_msa":
                sparse = f["sparse_attention_layers"]
                if sparse + f["full_attention_layers"] != layers:
                    raise ValueError("MiniMax 稀疏层和全局层之和与主干层数不一致")
                keys = tokens * sparse * _row(f["index_head_dim"], index)
        elif formula in ("mla", "dsa_mla"):
            # One shared latent vector and decoupled RoPE per layer and token.
            latent = _row(f["kv_lora_rank"] + f["qk_rope_head_dim"], kv)
            value = tokens * layers * latent
            if formula == "dsa_mla":
                stored = f.get("indexer_full_layers", layers)
                if not 0 < stored <= layers or stored + f.get("indexer_shared_layers", layers - stored) != layers:
                    raise ValueError("索引写入层和共享索引层之和与主干层数不一致")
                keys = tokens * stored * _row(f["index_head_dim"], index)
                if f.get("loop_cycles", 1) > 1:
                    repeated = f["loop_layers"] * (f["loop_cycles"] - 1)
                    window = min(tokens, f["loop_swa_window"]) * repeated * latent
        elif formula == "mixed_full_sliding_gqa":
            value, window = _sliding(f, tokens, kv)
        else:
            value, keys, window = _compressed(f, tokens, kv, index, formula == "deepseek_v41_shared")
    except KeyError as exc:
        raise ValueError(f"注意力布局缺少字段 {exc.args[0]}") from None
    return {"kv": value, "index": keys, "window": window, "state": 0}
