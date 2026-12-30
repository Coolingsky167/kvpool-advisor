"""02: read logical model geometry, without allocating weights or importing vLLM."""

from __future__ import annotations

# Relevant text fields of the A5 W8A8 MXFP8 model. Weight quantization does
# not tell us the dtype of cached K, V, convolution or recurrent state.
A5_MODEL = {
    "name": "Eco-Tech/Qwen3.6-35B-A3B-w8a8-mxfp8",
    "weight_format": "W8A8 MXFP8",
    "model_type": "qwen3_5_moe",
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "text_config": {
        "model_type": "qwen3_5_moe_text",
        "num_hidden_layers": 40,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 10,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "mtp_num_hidden_layers": 1,
    },
}

QWEN3_8B_MODEL = {
    "name": "Qwen/Qwen3-8B",
    "weight_format": "BF16",
    "model_type": "qwen3",
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
}

_FULL = "full_attention"
_GDN = "linear_attention"
_GDN_MODELS = {"qwen3_5_moe_text", "qwen3_5_text", "qwen3_5_moe", "qwen3_5"}
_FULL_MODELS = {"qwen3", "llama", "gqa"}


def _positive(config: dict, key: str) -> int:
    value = config.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"模型字段 {key} 必须为正整数")
    return value


def _layer_types(config: dict, hybrid: bool) -> list[str]:
    count = _positive(config, "num_hidden_layers")
    if count > 4096:
        raise ValueError("离线解析暂不支持超过 4096 层的主干")
    explicit = config.get("layer_types")
    if explicit is None:
        if not hybrid:
            return [_FULL] * count
        interval = _positive(config, "full_attention_interval")
        return [_FULL if (i + 1) % interval == 0 else _GDN for i in range(count)]
    if not isinstance(explicit, list) or len(explicit) != count:
        raise ValueError("layer_types 长度应与 num_hidden_layers 一致")
    allowed = (_FULL, _GDN) if hybrid else (_FULL,)
    if any(layer not in allowed for layer in explicit):
        raise ValueError("layer_types 包含未支持的缓存类型")
    return list(explicit)


def _linear_spec(config: dict) -> dict:
    k_heads = _positive(config, "linear_num_key_heads")
    v_heads = _positive(config, "linear_num_value_heads")
    k_dim = _positive(config, "linear_key_head_dim")
    v_dim = _positive(config, "linear_value_head_dim")
    kernel = _positive(config, "linear_conv_kernel_dim")
    if v_heads % k_heads:
        raise ValueError("GDN 的 Value 头数须为 Key 头数的整数倍")
    return {
        "key_heads": k_heads,
        "value_heads": v_heads,
        "key_dim": k_dim,
        "value_dim": v_dim,
        "conv_rows": kernel - 1,
        "conv_width": 2 * k_heads * k_dim + v_heads * v_dim,
        "recurrent_elements": v_heads * v_dim * k_dim,
    }


def parse_model(raw: dict) -> dict:
    """Convert a supported HF config (or its relevant subset) to ModelSpec."""
    if not isinstance(raw, dict) or not isinstance(raw.get("text_config", raw), dict):
        raise ValueError("模型配置和 text_config 必须为 JSON 对象")
    text = raw.get("text_config", raw)
    kind = text.get("model_type", raw.get("model_type"))
    if not isinstance(kind, str) or kind not in _GDN_MODELS | _FULL_MODELS:
        raise ValueError(f"未支持的 model_type {kind!r}，无法推断完整外池布局")
    if text is not raw and "model_type" in raw:
        if raw["model_type"] not in (kind, kind.removesuffix("_text")):
            raise ValueError("模型与 text_config 声明的 model_type 不一致")
    if any(text.get(k) for k in (
        "kv_lora_rank", "index_n_heads", "num_kv_shared_layers",
        "kv_shared_layer_index", "use_sliding_window",
    )) or (text.get("sliding_window") and text.get("use_sliding_window") is not False):
        raise ValueError("暂不支持 MLA、Indexer、跨层共享或滑动窗口的外池估算")

    if kind in _FULL_MODELS and text.get("linear_num_key_heads"):
        raise ValueError("纯 Full 模型包含未识别的 Linear Attention 配置")
    layers = _layer_types(text, kind in _GDN_MODELS)
    full_count = layers.count(_FULL)
    if not full_count:
        raise ValueError("模型缺少 Full Attention 层")
    kv_heads = _positive(text, "num_key_value_heads")
    q_heads = text.get("num_attention_heads")
    if q_heads is not None and _positive(text, "num_attention_heads") % kv_heads:
        raise ValueError("查询头数必须是 KV 头数的整数倍")
    if text.get("head_dim") is None:
        dim, remainder = divmod(_positive(text, "hidden_size"), _positive(text, "num_attention_heads"))
        if remainder:
            raise ValueError("无法从 hidden_size 整除查询头数得到 head_dim")
    else:
        dim = _positive(text, "head_dim")

    mtp = text.get("mtp_num_hidden_layers", 0)
    if type(mtp) is not int or mtp < 0:
        raise ValueError("mtp_num_hidden_layers 必须为非负整数")
    name = raw.get("name") or raw.get("_name_or_path") or kind
    if not isinstance(name, str):
        raise ValueError("模型名称必须为字符串")
    weight_format = raw.get("weight_format")
    if weight_format is not None and (not isinstance(weight_format, str) or not weight_format.strip()):
        raise ValueError("模型 weight_format 必须为非空字符串或 null")
    return {
        "name": name,
        "weight_format": weight_format,
        "model_type": kind,
        "layer_types": layers,
        "full_layers": full_count,
        "state_layers": len(layers) - full_count,
        "kv_heads": kv_heads,
        "query_heads": q_heads,
        "head_dim": dim,
        "full_elements_per_token_per_layer": 2 * kv_heads * dim,
        "linear": _linear_spec(text) if _GDN in layers else None,
        "mtp_layers": mtp,
    }
