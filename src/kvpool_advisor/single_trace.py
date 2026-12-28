"""Input adapters for single-level comparison. The public preset never uses the network."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from functools import lru_cache
from pathlib import Path

from .capacity_config import number as parse_number
from .trace import Request, prefix_warmup, prefix_warmup_count, synthetic_trace
from .workload import parse_aisbench, parse_workload

# FAST25-release/arxiv-trace/mooncake_trace.jsonl. Pin the file behind the
# simulator's "Mooncake FAST25 Tool&Agent" preset, not a request text corpus.
SHA = "b434f1816a707f4bac697235588184ebc374c9907cb981bb65fb0643471fe711"
COUNT = 23608
INPUT = 202791701
LONGEST = 125546


def mooncake_path():
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache")
    local = base / "kvpool-advisor" / "mooncake-fast25.jsonl"
    audit = Path(tempfile.gettempdir()) / "kvpool-ref-iter" / "r1mc.jsonl"
    return audit if not local.exists() and audit.exists() else local


def trace_info(source, raw, dep, *, warmup_pct=0):
    if source == "mooncake_fast25":
        path = mooncake_path()
        if not path.is_file():
            raise ValueError(f"缺少 Mooncake FAST25 轨迹。请将官方 mooncake_trace.jsonl 保存到 {path}，"
                             "或切换到合成负载。")
        return dict(trace_source=source, sha256=SHA, total_requests=COUNT, average_input=INPUT/COUNT,
                    max_input=LONGEST, workload={"data_num": COUNT, "trace_source": source})
    load = parse_workload(parse_aisbench(raw) if isinstance(raw, str) else raw)
    if not load["data_num"]:
        raise ValueError("计算场景至少需要 1 条请求")
    if load["input_len"] + load["output_len"] > dep["max_model_len"]:
        raise ValueError("输入与输出的总长度超过 max_model_len，请调整长度")
    if load["prefix_test"] and parse_number("warmup_pct", warmup_pct):
        raise ValueError("AISBench --prefix_test 与网站百分比预热互斥，请将 warmup_pct 设为 0")
    extra = prefix_warmup_count(load)
    return dict(trace_source=source, total_requests=load["data_num"] + extra,
                prefix_warmup_requests=extra, average_input=load["input_len"],
                max_input=load["input_len"], workload=load)


@lru_cache(maxsize=1)
def _mooncake(path, mtime_ns):
    try:
        with path.open("rb") as stream:
            raw = stream.read(5_000_000)
    except OSError as exc:
        raise ValueError("读取本机 Mooncake FAST25 轨迹失败") from exc
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Mooncake FAST25 轨迹版本与参考样本不同，请检查本地文件。")
    nodes, requests = {}, []
    for i, line in enumerate(raw.splitlines(), 1):
        sample = json.loads(line)
        path_keys, parent = [], 0
        for label in sample["hash_ids"]:
            parent = nodes.setdefault((parent, label), len(nodes)+1)
            path_keys.append(parent)
        requests.append(Request(i, sample["input_length"], tuple(path_keys)))
    return tuple(requests)


def load_single_trace(info, block):
    if info["trace_source"] == "mooncake_fast25":
        path = mooncake_path()
        try:
            return _mooncake(path, path.stat().st_mtime_ns)
        except OSError as exc:
            raise ValueError("无法读取 Mooncake FAST25 本机缓存") from exc
    load = info["workload"]
    length = load["input_len"]
    blocks = (length + block-1)//block
    warm_count = info["prefix_warmup_requests"]
    warm_blocks = (load["shared_tokens"] + block - 1) // block
    if (info["total_requests"] > 10_000
            or blocks * load["data_num"] + warm_count * warm_blocks > 1_000_000):
        raise ValueError("单次回放规模过大，请减少请求条数、块数或临时槽数")
    # Partial blocks share an identity only if the entire prompt is identical.
    shared = blocks if load["shared_tokens"] == length else load["shared_tokens"]//block
    return prefix_warmup(load, block, include_tail=True) + synthetic_trace(load, blocks, shared)
