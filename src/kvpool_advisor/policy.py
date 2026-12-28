"""06: aggregate public prefill keys for one cold, single-writer namespace."""

from __future__ import annotations


def _check_int(name: str, value: object, minimum: int = 1) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} 必须为不小于 {minimum} 的整数")
    return value


def _checkpoints(
    policy: dict, block_size: int, full: int, shared: int, keys: int,
    n: int, groups: int, repeated: int, recoverable: int, warm_requests: int = 0,
) -> tuple[int, list[int], str]:
    """Count positions per checkpoint group without enumerating requests or hashes."""
    mode = policy["mode"]
    if mode == "dense":
        return keys, [], "密集上界假设每个公开块都保存全部检查点状态。"
    if mode == "bounded":
        limit = _check_int("max_states", policy.get("max_states"), 0)
        return min(keys, (n + warm_requests) * limit), [], f"条件上界假设每请求每个状态组至多保存 {limit} 个不同端点。"

    step = _check_int("chunk_budget", policy.get("chunk_budget")) // block_size
    if not step:
        raise ValueError("固定切分或分叉补存要求单步预算至少能覆盖一个完整块")
    # Initial request follows fixed, block-aligned splits, with a final
    # checkpoint on the last publishable block. Lookahead was applied once.
    if (full + step - 1) // step > 4096:
        raise ValueError("固定端点超过 4096 个，请增大单步预算或改用状态上界")
    if warm_requests and shared and recoverable == shared:
        # A short prompt publishes its terminal state. In the no-eviction
        # inventory all formal prompts can then resume at that boundary.
        prefix = [*range(step, shared, step), shared]
        suffix = [*range(shared + step, full, step), full] if full > shared else []
        count = len(prefix) * groups + len(suffix) * n
        return count, prefix + suffix, (f"预热末次保存第 {shared} 块状态，正式请求从该处继续切分。"
                                         "整批对照假设预热写入成功，期间没有驱逐。")
    points = list(range(step, full, step))
    if full:
        points.append(full)
    common = sum(point <= shared for point in points)
    if mode == "fixed":
        count = common * groups + (len(points) - common) * n
        return count, points, "假设每条请求独占单步预算，末次保留最后可发布的整块。"

    # First request in each group saves the fixed points. Only groups with
    # a second member gain a bridge. All later suffixes start at the bridge.
    if 0 < recoverable < shared and recoverable not in points:
        # Identical, block-aligned inputs still need the last token for
        # logits. The last full key and its state already belong to the
        # group, so only the next-to-last checkpoint can be additional.
        count = groups * len(points) + repeated
        return count, points, f"末块需重算以取得 logits，每个重复组在第 {recoverable} 块补存一次，末块按共享键去重。"
    if not shared or shared in points:
        if policy.get("allow_no_branch"):
            count = common * groups + (len(points) - common) * n
            return count, points, "没有共享整块或共享边界已有状态，整批对照沿用固定端点。"
        raise ValueError("无共享整块或共享边界已在固定端点，无需额外补存")
    suffix_points = (full - shared + step - 1) // step
    count = groups * len(points) + repeated + (n - groups) * suffix_points
    return count, points, f"假设各组第二条可识别分叉并在第 {shared} 块补存，固定端点仅描述首条。"


def prefix_geometry(length: int, shared_tokens: int, block: int, lookahead: int) -> tuple[int, int]:
    """Publishable and shared block counts, common to both execution modes."""
    full = max(0, length - lookahead) // block
    shared = min(full, max(0, shared_tokens - lookahead) // block)
    return full, shared


def plan_trace_objects(layout: dict, workload: dict, policy: dict, trace: tuple) -> dict:
    """Count actual public prefix identities, never infer them from a group ratio."""
    block = layout["block_size"]
    mode = policy["mode"]
    states = layout["state_group_bytes"]
    if mode == "junction":
        raise ValueError("真实轨迹暂不支持分叉补存的整批对照，请选固定切分")
    longest = max(trace, key=lambda row: row.tokens)
    full = len(longest.keys)
    # A shorter prompt's final checkpoint can shift a longer prompt's chunk
    # boundaries. Merely differing within the same partial page is harmless.
    if states and mode == "fixed" and any(len(row.keys) != full for row in trace):
        raise ValueError("变长轨迹存在不同末次保存位置，暂不支持固定切分的检查点推导，请使用等长输入轨迹或合成负载")

    unique = len({key for row in trace for key in row.keys})
    total = sum(len(row.keys) for row in trace)
    objects = [{"kind": "full", "count": unique, "key_bytes": layout["full_key_bytes"]}]
    warnings = ["按轨迹中完整前缀块的实际标识去重，未发布尾块不计入外池。"]
    if not unique:
        warnings.append("这条轨迹没有可发布的完整前缀块。")
    if workload.get("output_len", 1) != 1:
        warnings.append("只估算 Prefill 输入整块，不含 Decode 增量。")
    checkpoints, endpoints = 0, []
    if states:
        if mode == "dense":
            checkpoints = unique
            warnings.append("密集上界假设每个公开块都保存全部检查点状态。")
        elif mode == "bounded":
            checkpoints = min(unique, len(trace) * policy["max_states"])
            warnings.append("按每条请求允许的最大状态数给出上界。")
        else:
            step = policy["chunk_budget"] // block
            if not step:
                raise ValueError("固定切分要求单步预算至少能覆盖一个完整块")
            endpoints = list(range(step, full, step))
            if full:
                endpoints.append(full)
            checkpoints = len({row.keys[end - 1] for row in trace for end in endpoints})
            warnings.append("按固定切分及最后一个可发布块的实际前缀标识去重检查点。")
        for i, size in enumerate(states):
            label = layout["state_labels"][i] if "state_labels" in layout else f"gdn_{i}"
            objects.append({"kind": label, "count": checkpoints, "key_bytes": size})

    return dict(mode=mode, full_blocks=full, shared_blocks=None,
                tail_tokens=longest.tokens - full * block, full_keys=unique,
                no_sharing_full_keys=total, checkpoints=checkpoints, endpoints=endpoints,
                objects=objects, warnings=warnings)


def plan_objects(layout: dict, workload: dict, policy: dict) -> dict:
    """Build disjoint key histograms. Backend allocation and replicas belong to 07."""
    if not all(isinstance(spec, dict) for spec in (layout, workload, policy)):
        raise ValueError("布局、规范化负载和保存策略必须为 JSON 对象")
    mode = policy.get("mode")
    if mode not in ("fixed", "junction", "bounded", "dense"):
        raise ValueError("mode 应为 fixed、junction、bounded 或 dense")
    block = _check_int("block_size", layout.get("block_size"))
    lookahead = _check_int("hash_lookahead", layout.get("hash_lookahead"), 0)
    full_size = _check_int("full_key_bytes", layout.get("full_key_bytes"))
    states = layout.get("state_group_bytes")
    if not isinstance(states, list):
        raise ValueError("state_group_bytes 应列出每个状态组的字节，无检查点请填空列表")

    length = _check_int("input_len", workload.get("input_len"))
    shared_tokens = _check_int("shared_tokens", workload.get("shared_tokens"), 0)
    n = _check_int("data_num", workload.get("data_num"), 0)
    groups = _check_int("prefix_groups", workload.get("prefix_groups"), 0)
    repeated = _check_int("repeated_groups", workload.get("repeated_groups"), 0)
    if (shared_tokens > length or groups > n or (n > 0 and groups == 0)
            or repeated != min(groups, n - groups)):
        raise ValueError("共享前缀或组数与输入不一致，请重新解析负载")

    full, shared = prefix_geometry(length, shared_tokens, block, lookahead)
    warm_requests = 0
    if workload.get("prefix_test") and n:
        groups = workload["prefix_num"]
        warm_requests = groups * workload.get("dp", 1)
        repeated = groups if workload.get("dp", 1) > 1 else min(n, groups)
    keys = groups * shared + n * (full - shared)
    objects = [{"kind": "full", "count": keys, "key_bytes": full_size}]
    warnings = []
    if shared and repeated:
        warnings.append("共享折扣以同组前缀哈希和键域一致为前提，实际输入需核对。")
    if not full:
        warnings.append("当前长度和哈希前瞻下无可发布整块。")
    if workload.get("output_len", 1) != 1:
        warnings.append("只估算 Prefill 输入整块，不含 Decode 增量。")

    checkpoints, endpoints = 0, []
    if states:
        checkpoints, endpoints, assumption = _checkpoints(
            policy, block, full, shared, keys, n, groups, repeated, min(shared, (length - 1) // block),
            warm_requests
        )
        if (warm_requests > groups and mode == "junction" and shared_tokens == shared * block
                and shared_tokens < length and shared > 1 and shared - 1 not in endpoints):
            # Duplicate aligned short prompts may branch one block before
            # the end to leave a token for logits, even before scoring.
            checkpoints += groups
            assumption += f"组内重复预热时，另在第 {shared - 1} 块补存状态。"
        warnings.append(assumption)
        for index, size in enumerate(states):
            objects.append({
                "kind": layout["state_labels"][index] if "state_labels" in layout else f"gdn_{index}",
                "count": checkpoints,
                "key_bytes": _check_int("state_group_bytes", size),
            })
    elif mode == "junction":
        raise ValueError("当前布局没有可补存的检查点状态")

    return {
        "mode": mode,
        "full_blocks": full,
        "shared_blocks": shared,
        "tail_tokens": length - full * block,
        "full_keys": keys,
        "no_sharing_full_keys": n * full + warm_requests * shared,
        "key_groups": groups,
        "checkpoints": checkpoints,
        "endpoints": endpoints,
        "objects": objects,
        "warnings": warnings,
    }
