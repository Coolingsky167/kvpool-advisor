"""04: logical payloads and equal-page geometry of the native model presets."""

from __future__ import annotations

_ELEMENT_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4}


def _ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


def _state_widths(full: int, state: int) -> list[int]:
    if not state:
        return []
    # vLLM kv_cache_planning: near-equal buckets use the larger group
    # width. Otherwise round-robin layers across groups of the smaller size.
    small, large = sorted((full, state))
    target = large if 2 * large < 3 * small else small
    if target < full:
        raise ValueError("该布局将拆分 Full 组，需提供多组 Full 的成键规则")
    count = _ceil_div(state, target)
    size, extra = divmod(state, count)
    return [size + (i < extra) for i in range(count)]


def build_layout(model: dict, deployment: dict) -> dict:
    """Build the logical CacheLayout before projecting it onto pipeline stages.

    Logical key bytes exclude state padding and missing layer slots.
    The shared device pool is sized by the widest group of physical pages.
    """
    draft = deployment["mtp_full_layers"]
    if draft > model["mtp_layers"]:
        raise ValueError("注册的 MTP Full 层数超过模型声明，需核对草稿分支")
    full = model["full_layers"] + draft
    widths = [full, *_state_widths(full, model["state_layers"])]
    full_unit = model["full_elements_per_token_per_layer"] * _ELEMENT_BYTES[deployment["kv_dtype"]]
    conv = recurrent = 0
    linear = model["linear"]
    if linear:
        rows = linear["conv_rows"] + deployment["mtp_steps"]
        conv = rows * linear["conv_width"] * _ELEMENT_BYTES[deployment["conv_dtype"]]
        recurrent = linear["recurrent_elements"] * _ELEMENT_BYTES[deployment["ssm_dtype"]]
    state = conv + recurrent

    # block_alignment is the effective common kernel/checkpoint alignment.
    # Without GDN it is simply the configured Full block length.
    alignment = deployment["block_alignment"]
    tp = deployment["tp"]
    if tp > 1:
        from .parallel import validate_heads
        validate_heads(tp, model["query_heads"], model["kv_heads"],
                       linear["value_heads"] if linear else None,
                       linear["key_heads"] if linear else None)
    # KV heads can replicate after TP exceeds the head count. GDN continues
    # to shrink per rank; use local bytes for page alignment, global for KV.
    writers = min(tp, model["kv_heads"])
    block_size = alignment * max(1, _ceil_div(state // tp, alignment * (full_unit // writers)))
    page = block_size * full_unit
    return {
        "block_size": block_size,
        "hash_lookahead": deployment["hash_lookahead"],
        "full_layers": full,
        "full_bytes_per_token": full * full_unit,
        "full_key_bytes": full * page,
        "state_layer_bytes": state,
        "state_group_bytes": [width * state for width in widths[1:]],
        "slot_bytes": max(widths) * page,
        "group_widths": widths,
        "page_bytes": page,
        "state_padding_bytes": page // writers - state // tp if linear else 0,
        "conv_layer_bytes": conv,
        "recurrent_layer_bytes": recurrent,
    }


def import_layout(raw: dict, deployment: dict) -> dict:
    """Use verified external object sizes for a single public block domain.

    The writer still has to follow the same one-Full and synchronous
    checkpoint-group semantics as the static policy. HBM geometry is optional.
    """
    fields = {"name", "block_size", "full_key_bytes", "state_group_bytes"}
    if not isinstance(raw, dict) or raw.keys() != fields:
        raise ValueError("导入布局需要且仅接受 name、block_size、full_key_bytes 和 state_group_bytes")
    if not isinstance(raw["name"], str) or not raw["name"].strip():
        raise ValueError("需要提供导入布局的名称与来源")
    groups = raw["state_group_bytes"]
    if not isinstance(groups, list) or len(groups) > 4096:
        raise ValueError("state_group_bytes 应为每组有效字节数组，纯 Full 请传空数组")
    if any(type(n) is not int or n <= 0 for n in [raw["block_size"], raw["full_key_bytes"], *groups]):
        raise ValueError("块长及每键有效字节数必须为正整数")
    if raw["block_size"] % deployment["block_alignment"]:
        raise ValueError("导入的块长未满足部署对齐要求")
    return {**raw, "state_group_bytes": list(groups), "hash_lookahead": deployment["hash_lookahead"]}
