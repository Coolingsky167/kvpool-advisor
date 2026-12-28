"""Decoder payload in bytes for a single sequence, without draft layers.

Geometry and precision fields follow KVCache.AI's 910ff5cfc6937b79d199124a41dab2a396c920d4
catalog. The result separates token-linear storage, index storage, the live
sliding window and a single continuation checkpoint. Publication, replication,
allocation and checkpoint frequency are separate concerns.
"""

from __future__ import annotations


_PLAIN = {"bf16_fp16": 16, "fp8_int8": 8, "fp4_int4": 4}
_GROUPS = {"fp8_int8_g128_s4": (8, 128, 4), "fp4_int4_g32_s1": (4, 32, 1)}
_RECURRENT = {"bf16_fp16": 2, "fp32": 4}
_QWEN = ("qwen_linear_full_hybrid", "qwen4_exp_hybrid")
_KDA = ("kimi_kda_mla_hybrid", "kimi_kda_dsa_mla_hybrid")
_DOTS = "dots3_note_hybrid"
_INKLING = "inkling_hybrid"
FORMULAS = frozenset((*_QWEN, *_KDA, _DOTS, _INKLING))


def _plain(count: int, precision: str) -> int:
    return (count * _PLAIN[precision] + 7) // 8


def _check_options(model, kv, index, recurrent):
    f, family = model["fields"], model["formula"]
    if family not in FORMULAS:
        raise ValueError("未支持的混合注意力布局")
    if (not isinstance(kv, str) or kv not in f.get("kv_precision_ids", _PLAIN)
            or kv not in (*_PLAIN, "fp8_sglang_packed")):
        raise ValueError("该模型不支持指定的 KV 精度")
    if family in (_DOTS, "kimi_kda_dsa_mla_hybrid", "qwen4_exp_hybrid"):
        fixed = f.get("indexer_fixed_precision_id")
        if index is None:
            index = fixed or f["default_indexer_precision_id"]
        if (not isinstance(index, str) or index not in (*_PLAIN, *_GROUPS)
                or index not in f.get("indexer_precision_ids", _PLAIN)
                or (fixed and index != fixed)):
            raise ValueError("该模型不支持指定的索引精度")
    elif index is not None:
        raise ValueError("该模型没有独立索引")
    if family in (*_QWEN, *_KDA):
        if recurrent is None:
            fallback = "bf16_fp16" if f.get("kda_recurrent_state_bytes_per_element") == 2 else "fp32"
            recurrent = f.get("default_recurrent_state_precision_id", fallback)
        if not isinstance(recurrent, str) or recurrent not in _RECURRENT:
            raise ValueError("递归状态精度应为 BF16 / FP16 或 FP32")
    elif recurrent is not None:
        raise ValueError("该模型没有可调精度的递归状态")
    return index, _RECURRENT.get(recurrent, 0)


def _validate_fields(f):
    # GLM uses a zero-width RoPE segment. Absent MTP/draft layers are valid.
    for name, value in f.items():
        if name in {"qk_rope_head_dim", "indexer_shared_layers"}:
            minimum = 0
        elif name.endswith(("_heads", "_dim", "_kernel_size", "_bytes_per_element")) or name in {
            "num_hidden_layers", "full_attention_layers", "linear_attention_layers", "kda_layers",
            "sliding_attention_layers", "sliding_window", "kv_lora_rank", "swa_kv_lora_rank",
            "index_kpool", "indexer_compress_ratio", "indexer_full_layers", "indexer_scale_bytes",
            "hidden_size", "hc_count", "ngram_size", "kv_entry_bytes_fp8_sglang_packed",
        }:
            minimum = 1
        else:
            continue
        if type(value) is not int or value < minimum:
            raise ValueError(f"{name} 必须是大于等于 {minimum} 的整数")
    if "indexer_full_layers" in f:
        full = f["full_attention_layers"]
        stored = f["indexer_full_layers"]
        if stored > full or stored + f.get("indexer_shared_layers", full - stored) != full:
            raise ValueError("独立和共享索引层数与全注意力层数不一致")


def _kda_checkpoint(f, width):
    """KDA convolution retains Q, K and V history with potentially different widths."""
    qh, qd = f["kda_num_heads"], f["kda_head_dim"]
    kh = f.get("kda_num_key_heads", qh)
    kd = f.get("kda_key_head_dim", qd)
    vh = f.get("kda_num_value_heads", qh)
    vd = f.get("kda_value_head_dim", qd)
    history = (f["kda_conv_kernel_size"] - 1) * (qh * qd + kh * kd + vh * vd)
    convolution = history * f.get("kda_conv_state_bytes_per_element", 2)
    return f["kda_layers"] * (convolution + vh * vd * kd * width)


def _pooled_index(f, tokens, precision):
    """Only completed pools emit index rows. An incomplete pool needs a staging buffer."""
    layers = f.get("indexer_full_layers", f["full_attention_layers"])
    group = f.get("index_kpool", 1)
    rows, remainder = divmod(tokens, group)
    dim = f["index_head_dim"]
    if precision in _GROUPS:
        bits, block, scale = _GROUPS[precision]
        per_row = (bits * dim + 7) // 8 + ((dim + block - 1) // block) * scale
    else:
        per_row = _plain(dim, precision)
        # GLM-5.3-Flash describes scale storage directly in its model fields.
        prefix = {"fp8_int8": "indexer_fp8", "fp4_int4": "indexer_mxfp4"}.get(precision)
        if prefix:
            block = f.get(prefix + "_quant_block_size", 0)
            if block:
                per_row += (dim // block) * f[prefix + "_scale_bytes_per_element"]
    tail = 2 * group * dim * f.get("index_tail_bytes_per_element", 2) if remainder else 0
    return layers * (rows * per_row + tail)


def _qwen_checkpoint(f, width):
    """Gated delta memory keeps BF16 convolution and separately typed recurrent state."""
    k, v = f["linear_key_head_dim"], f["linear_value_head_dim"]
    kh, vh = f["linear_num_key_heads"], f["linear_num_value_heads"]
    conv = (f["linear_conv_kernel_dim"] - 1) * (2 * kh * k + vh * v)
    return f["linear_attention_layers"] * (2 * conv + vh * k * v * width)


def _ple_history(f):
    ple = len(f["ple_layer_ids"]) if "ple_layer_ids" in f else f.get("ple_num_layers", 0)
    history = ple * f["hidden_size"] * f["hc_count"] * (f["ple_conv_kernel_size"] - 1)
    return 2 * history * f["ngram_size"]


def flash_next_public_state(fields, recurrent):
    """TP1, no draft. Useful tensor bytes before grouping and page padding.

    The raw index ring is not prefix-cacheable. N-gram token history comes
    from the request. Keep the full catalog decoder estimate separate.
    See docs/review/qwen38-memcache.md.
    """
    return {"gdn": _qwen_checkpoint(fields, _RECURRENT[recurrent]),
            "ple": _ple_history(fields)}


def _qsa(f, tokens, precision):
    """Return compressed index bytes and an independent QSA/PLE continuation state."""
    ratio = f["indexer_compress_ratio"]
    row = f["full_attention_layers"] * f["indexer_kv_heads"] * f["indexer_head_dim"]
    index = _plain((tokens // ratio) * row, precision)
    # One pending BF16 group, plus three int64 position coordinates per token.
    pending = ratio * (2 * row + 3 * 8)
    return index, pending + _ple_history(f) + 8 * (f["ngram_size"] - 1)


def _calculate(model, tokens, kv, index, recurrent):
    family, f = model["formula"], model["fields"]
    if not isinstance(f, dict):
        raise ValueError("缺少混合模型几何字段")
    index, width = _check_options(model, kv, index, recurrent)
    _validate_fields(f)
    main = f["full_attention_layers"]
    extra = ("linear_attention_layers" if family in _QWEN else
             "kda_layers" if family in _KDA else "sliding_attention_layers")
    if main + f[extra] != f["num_hidden_layers"]:
        raise ValueError("混合模型的分组层数与解码层数不一致")
    if tokens == 0:
        return dict(kv=0, index=0, window=0, state=0)

    window = state = indexes = 0
    if family in _KDA or family == _DOTS:
        latent = f["kv_lora_rank"] + f["qk_rope_head_dim"]
        # Packed MLA has its own per-row scale and RoPE encoding.
        row = f["kv_entry_bytes_fp8_sglang_packed"] if kv == "fp8_sglang_packed" else _plain(latent, kv)
        payload = tokens * main * row
        if family == _DOTS:
            slide = f["swa_kv_lora_rank"] + f["swa_qk_rope_head_dim"]
            window = _plain(min(tokens, f["sliding_window"]) * f["sliding_attention_layers"] * slide, kv)
            indexes = tokens * main * (_plain(f["index_head_dim"], index) + f.get("indexer_scale_bytes", 4))
        else:
            state = _kda_checkpoint(f, width)
            if index is not None:
                indexes = _pooled_index(f, tokens, index)
    else:
        full = main * 2 * f["num_key_value_heads"] * f["head_dim"]
        payload = _plain(tokens * full, kv)
        if family == _INKLING:
            slide = f["sliding_attention_layers"] * 2 * f["swa_num_key_value_heads"] * f["swa_head_dim"]
            window = _plain(min(tokens, f["sliding_window"]) * slide, kv)
            history = full + slide + 2 * f["hidden_size"] * f["num_hidden_layers"]
            state = history * (f["sconv_kernel_size"] - 1) * f.get("sconv_state_bytes_per_element", 2)
        else:
            state = _qwen_checkpoint(f, width)
            if index is not None:
                indexes, extra_state = _qsa(f, tokens, index)
                state += extra_state
    return dict(kv=payload, index=indexes, window=window, state=state)


def components(model: dict, tokens: int, kv: str, index: str | None, recurrent: str | None) -> dict[str, int]:
    """Compute unaligned logical bytes for one decoder sequence and one final checkpoint."""
    if type(tokens) is not int or tokens < 0:
        raise ValueError("缓存长度必须是非负整数")
    try:
        parts = _calculate(model, tokens, kv, index, recurrent)
    except (KeyError, TypeError, ZeroDivisionError) as exc:
        raise ValueError("混合注意力所需的模型几何参数缺失或无效") from exc
    if any(type(value) is not int or value < 0 for value in parts.values()):
        raise ValueError("混合注意力缓存大小必须是非负整数字节")
    return parts
