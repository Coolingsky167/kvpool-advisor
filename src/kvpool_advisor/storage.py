"""07: single-copy DRAM allocation for a histogram of unique, disjoint keys."""


def aligned_bytes(size: int, alignment_bytes: int) -> int:
    if type(alignment_bytes) is not int or alignment_bytes <= 0:
        raise ValueError("每键分配粒度 alignment_bytes 必须为正整数字节")
    return ((size + alignment_bytes - 1) // alignment_bytes) * alignment_bytes


def _expand(objects, parallel):
    """Group same-size physical shards in a histogram for the static planner."""
    for obj, group in zip(objects, parallel["groups"], strict=True):
        if obj["kind"] != group["kind"]:
            raise ValueError("发布对象与分片组不匹配")
        counts = {}
        for piece in group["pieces"]:
            key = piece["key_bytes"], piece.get("placeholder", False)
            counts[key] = counts.get(key, 0) + piece["writers"]
        for (size, placeholder), count in counts.items():
            yield dict(obj, count=obj["count"] * count, key_bytes=size, shards=count,
                       **({"placeholder": True} if placeholder else {}))


def allocate(objects: list[dict], alignment_bytes: int = 4096, *, layout=None) -> dict:
    """Align each new key independently. Existing occupancy is accounted for by 08."""
    if type(alignment_bytes) is not int or alignment_bytes <= 0:
        raise ValueError("每键分配粒度 alignment_bytes 必须为正整数字节")
    if not isinstance(objects, list):
        raise ValueError("objects 必须是已去重的分组清单")
    if layout and "parallel" in layout:
        objects = list(_expand(objects, layout["parallel"]))

    rows = []
    largest = 0
    for index, obj in enumerate(objects):
        if not isinstance(obj, dict):
            raise ValueError(f"objects[{index}] 应为单个对象桶")
        kind, count, size = (obj.get(k) for k in ("kind", "count", "key_bytes"))
        if not isinstance(kind, str) or not kind.strip():
            raise ValueError(f"objects[{index}].kind 应为非空字符串")
        if type(count) is not int or count < 0:
            raise ValueError(f"objects[{index}].count 应为非负整数")
        if type(size) is not int or size <= 0:
            raise ValueError(f"objects[{index}].key_bytes 应为正整数字节")

        aligned = aligned_bytes(size, alignment_bytes)
        if count:
            largest = max(largest, aligned)
        rows.append({
            **obj,
            "aligned_key_bytes": aligned,
            "payload_bytes": size * count,
            "allocated_bytes": aligned * count,
        })

    return {
        "alignment_bytes": alignment_bytes,
        "payload_bytes": sum(row["payload_bytes"] for row in rows),
        "allocated_bytes": sum(row["allocated_bytes"] for row in rows),
        "largest_key_bytes": largest,
        "key_count": sum(row["count"] for row in rows),
        "objects": rows,
    }
