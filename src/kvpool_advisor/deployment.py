"""03: validate the static prefill writer and its effective cache settings."""

from __future__ import annotations

# Include the aligned QSA geometries used in the Flash-Next source audit.
BLOCK_SIZES = (16, 32, 64, 128, 256, 512, 896, 1024, 1536, 1664, 1792, 2048, 4096, 8192)
BLOCK_HINT = "支持的块长为 16 至 8192 的二次幂及 896、1536、1664、1792"

_PARALLEL = ("tp", "pp", "pcp", "dcp", "dp")
_DISABLED = ("replay_ssm", "decode_write", "ssd")
_SIZES = ("block_alignment", "max_model_len", "max_batched_tokens")
_DRAFT = ("mtp_steps", "mtp_full_layers", "hash_lookahead")
_DTYPES = ("kv_dtype", "conv_dtype", "ssm_dtype")
LOCAL_SERVICE_MODES = {
    "standalone": "独立部署（standalone）",
    "in_process": "融合部署（in_process）",
}
_DEFAULTS = {
    **dict.fromkeys(_PARALLEL, 1),
    **dict.fromkeys(_DISABLED, False),
    **dict.fromkeys(_DRAFT, 0),
    "kv_dtype": "bf16", "conv_dtype": "bf16", "ssm_dtype": "fp32",
}

# 只有 P 写入。贡献 DRAM 的进程由独立的外池部署配置推导。
A5_DEPLOYMENT = {
    **_DEFAULTS,
    "max_model_len": 262144,
    "max_batched_tokens": 65535,
    "mtp_steps": 3,
    "mtp_full_layers": 1,
    "block_alignment": 128,
    "hash_lookahead": 1,
}


def parse_deployment(raw: dict) -> dict:
    """Resolve a structured deployment. Do not guess missing MTP registrations."""
    if not isinstance(raw, dict):
        raise ValueError("部署配置必须为 JSON 对象")
    unknown = raw.keys() - _DEFAULTS.keys() - set(_SIZES) - {"local_service_mode", "nodes"}
    if unknown:
        raise ValueError(f"不支持的部署字段 {', '.join(sorted(map(str, unknown)))}")
    config = {**_DEFAULTS, **raw}
    if "local_service_mode" in raw:
        mode = raw["local_service_mode"]
        if not isinstance(mode, str) or mode not in LOCAL_SERVICE_MODES:
            raise ValueError("外池部署模式应为 standalone 或 in_process")
    for key in ("tp", "pp"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key.upper()} 必须为正整数")
    if "nodes" in config and (type(config["nodes"]) is not int or config["nodes"] < 1):
        raise ValueError("物理节点数 nodes 必须为正整数")
    for key in ("pcp", "dcp", "dp"):
        if type(config[key]) is not int or config[key] != 1:
            raise ValueError(f"当前布局只支持 {key}=1")
    for key in _DISABLED:
        if config[key] is not False:
            raise ValueError(f"当前纯 DRAM 预填充场景要求关闭 {key}")
    for key in _SIZES:
        if type(config.get(key)) is not int or config[key] <= 0:
            raise ValueError(f"{key} 必须为正整数")
    for key in _DRAFT:
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError(f"{key} 必须为非负整数")
    if bool(config["mtp_steps"]) != bool(config["mtp_full_layers"]):
        raise ValueError("MTP 预测步数和实际注册的 Full 层数必须同时启用或同时为零")
    if config["hash_lookahead"] not in (0, 1):
        raise ValueError("hash_lookahead 只支持 0 或 1 个 token")
    for key in _DTYPES:
        if config[key] not in ("bf16", "fp16", "fp32"):
            raise ValueError(f"{key} 只支持 bf16、fp16 或 fp32")
    return config


def pool_deployment(backend, mode):
    """Describe who owns the memory. Writer count is independent of this."""
    mode = mode or "standalone"
    if backend == "mooncake":
        owner = "独立 Holder" if mode == "standalone" else "贡献内存的客户端进程"
        parameter = "--global_segment_size" if mode == "standalone" else "global_segment_size"
    else:
        owner = "独立 Provider" if mode == "standalone" else "贡献内存的 Worker"
        parameter = "ock.mmc.local_service.dram.size"
    return {"mode": mode, "owner": owner, "parameter": parameter}
