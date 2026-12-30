"""Validate the boundary between a recorded dataset and the planning engines."""

from __future__ import annotations


def resolve_dataset(scenario, deployment):
    """A named recording always supplies the lengths, prefix identities and order."""
    from .dataset_trace import dataset_info

    ref = scenario["dataset_trace"]
    if not isinstance(ref, str) or not ref:
        raise ValueError("dataset_trace 需要有效的轨迹标识")
    if "workload" in scenario:
        raise ValueError("真实轨迹与合成 workload 不能同时指定")
    info = dict(dataset_info(ref), dataset_trace=ref)
    load = info["workload"]
    if (not info["total_requests"] or info["total_requests"] != load["data_num"]
            or info["max_input"] != load["input_len"] or info["min_input"] < 1
            or load["trace_source"] != ref or not load["sha256"]):
        raise ValueError("轨迹摘要与工作负载不一致，请重新导入")
    context = info["max_input"] + load["output_len"]
    info["context_warning"] = None
    if context > deployment["max_model_len"]:
        info["context_warning"] = (
            f'最长输入加输出共 {context:,} token，超过 max_model_len {deployment["max_model_len"]:,}。'
            "保留原轨迹，不做截断，结果仅供算法对照，无法据此确认部署可运行。"
        )
        info["workload"] = dict(load, context_warning=info["context_warning"])
    return info


def recorded_requests(info, block, lookahead=0, *, include_tail):
    """Validate the rows at the exact block granularity an engine will consume."""
    from .dataset_trace import dataset_requests

    rows = dataset_requests(info["dataset_trace"], block, lookahead, include_tail=include_tail)
    if len(rows) != info["total_requests"]:
        raise ValueError("实际请求数与轨迹摘要不一致，请重新导入")
    total = 0
    for i, row in enumerate(rows, 1):
        expected = ((row.tokens + block - 1) // block if include_tail
                    else max(0, row.tokens - lookahead) // block)
        if not 0 < row.tokens or len(row.keys) != expected:
            raise ValueError(f"轨迹第 {i} 条的前缀块数与输入长度不符")
        total += row.tokens
    if (total != info["workload"]["tokens"] or max(r.tokens for r in rows) != info["max_input"]
            or min(r.tokens for r in rows) != info["min_input"]):
        raise ValueError("实际输入长度与轨迹摘要不一致，请重新导入")
    return rows


def check_catalog_rows(scenario, deployment, layout, trace, replaying):
    """A single policy can represent rows of different lengths only at fixed costs."""
    if not (layout["state_group_bytes"] or layout["block_index_bytes"]):
        return
    from .catalog_layout import resolve_layout

    lengths = {row.tokens for row in trace}
    lengths.remove(max(lengths))
    for length in lengths:
        model, other, _ = resolve_layout(scenario, dict(deployment), {"input_len": length}, replaying)
        if "parallel" in layout:
            from .backends import project_pool_layout
            project_pool_layout(other, model, deployment, scenario)
        if layout != other:
            raise ValueError("该变长轨迹所需的快照大小或索引工作空间随请求变化，请使用等长输入轨迹或合成负载")
