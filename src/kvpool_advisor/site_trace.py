"""Export the ordered prefix structure without original text or identifiers."""
from __future__ import annotations

import json

from .dataset_trace import dataset_info, dataset_requests
from .deployment import parse_deployment
from .single_trace import trace_info, load_single_trace


def export_jsonl(scenario: dict) -> str:
    """Preserve order and prefix identities, including partial final blocks.

    Number paths in first-occurrence order. Never serialize the original
    hashes, request ids, text, model, machine settings or prompt token ids.
    """
    if not isinstance(scenario, dict) or not isinstance(scenario.get("replay", {}), dict):
        raise ValueError("轨迹导出需要有效的场景和回放参数")
    opts = scenario.get("replay", {})
    ref = scenario.get("dataset_trace")
    if ref:
        if "workload" in scenario:
            raise ValueError("真实轨迹与合成 workload 不能同时指定")
        source = dataset_info(ref)["block_size"]
        # Use the same coarser block size as the reference engine when
        # requested explicitly. Already hashed paths cannot be subdivided.
        block = opts.get("single_block_size", source)
        if "catalog" in scenario and "single_block_size" not in opts:
            block = parse_deployment(scenario.get("deployment"))["block_alignment"]
        if ref == "mooncake_fast25":
            block = source
        rows = dataset_requests(ref, block, include_tail=True)
    else:
        dep = parse_deployment(scenario.get("deployment"))
        source = opts.get("trace_source", "synthetic")
        if source not in ("synthetic", "mooncake_fast25"):
            raise ValueError("不支持的导出轨迹来源")
        if source == "synthetic" and "workload" not in scenario:
            raise ValueError("导出合成轨迹需要 workload")
        # AISBench prepends short prompts. The site's percentage warm-up
        # instead skips scoring rows already present in the exported file.
        info = trace_info(source, scenario.get("workload"), dep,
                          warmup_pct=opts.get("warmup_pct", 0))
        default = dep["block_alignment"] if "catalog" in scenario else scenario.get("layout", {}).get("block_size", 512)
        block = 512 if source == "mooncake_fast25" else opts.get("single_block_size", default)
        if type(block) is not int or not 1 <= block <= 8192:
            raise ValueError("导出块长须为 1 至 8192 的整数")
        rows = load_single_trace(info, block)
    numbers = {}
    lines = []
    for row in rows:
        if len(row.keys) != (row.tokens + block - 1) // block:
            raise ValueError("轨迹的块数与输入长度不匹配，无法无损导出")
        ids = [numbers.setdefault(k, len(numbers) + 1) for k in row.keys]
        lines.append(json.dumps(dict(input_length=row.tokens, block_size=block, hash_ids=ids),
                                separators=(",", ":")))
    return "\n".join(lines) + "\n"
