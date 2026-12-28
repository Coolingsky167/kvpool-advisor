"""Local immutable, ordered prefix paths. Only derived block IDs are stored."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

from .single_trace import COUNT, SHA, load_single_trace
from .trace import Request
from .workload import PC90_WORKLOAD, parse_workload

_BUILTINS = {
    f"r1_{mode}_{groups}": f"R1 · PC90 · {groups} 组 · {name} · 128 条 / 512"
    for mode, name in (("chat", "聊天模板"), ("raw", "原始正文"))
    for groups in (1, 32)
}
_MOON = "mooncake_fast25"
_UPLOAD = re.compile(r"upload_[a-f0-9]{64}")
_MAX_RECORD = 32 * 1024**2
_LABELS = {"raw": "R1 原始正文", "chat": "R1 聊天模板",
           "token_ids": "Token ID", "hash_ids": "块轨迹"}


def local_base():
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".cache") / "kvpool-advisor"


def _uploads():
    return local_base() / "datasets"


def _path(ref):
    if not isinstance(ref, str):
        raise ValueError("数据集编号应为字符串")
    if ref in _BUILTINS:
        return Path(__file__).with_name("data") / (ref + ".jsonl.gz")
    if _UPLOAD.fullmatch(ref):
        return _uploads() / (ref + ".jsonl.gz")
    raise ValueError("未知数据集，请重新选择或导入 JSONL")


def _label(ref, meta):
    if ref in _BUILTINS:
        return _BUILTINS[ref]
    if ref == _MOON:
        return "Mooncake FAST25 · 23,608 条 / 512"
    return f'导入 · {_LABELS[meta["kind"]]} · {meta["count"]:,} 条 / {meta["block_size"]} · {ref[7:15]}'


def dataset_choices():
    choices = dict(_BUILTINS)
    choices[_MOON] = _label(_MOON, {})
    for path in sorted(_uploads().glob("upload_*.jsonl.gz")):
        ref = path.name.split(".")[0]
        if not _UPLOAD.fullmatch(ref):
            continue
        try:
            with gzip.open(path, "rb") as f:
                meta = json.loads(f.readline(1024))
            choices[ref] = _label(ref, meta)
        except (OSError, EOFError, ValueError, KeyError, TypeError):
            continue
    return choices


def persist(kind, block, requests, groups_known):
    """Publish a compressed record atomically, identified by its canonical bytes."""
    meta = dict(kind=kind, block_size=block, count=len(requests), groups_known=groups_known)
    folder = _uploads()
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as tmp:
        staging = Path(tmp.name)
    try:
        with gzip.open(staging, "wb", compresslevel=4) as dest:
            def emit(row):
                chunk = (json.dumps(row, separators=(",", ":")) + "\n").encode()
                digest.update(chunk)
                dest.write(chunk)
            emit(meta)
            for req in requests:
                emit(dict(group=req.group, input_length=req.tokens, hash_ids=req.keys))
        ref = "upload_" + digest.hexdigest()
        target = _path(ref)
        # Identical uploads share an immutable record. A reader (or Windows
        # file indexer) can still hold the existing file open for reading.
        if target.is_file():
            try:
                with gzip.open(target, "rb") as previous:
                    if hashlib.sha256(previous.read(_MAX_RECORD + 1)).digest() == digest.digest():
                        return ref
            except (OSError, EOFError):
                pass
        os.replace(staging, target)
        return ref
    finally:
        staging.unlink(missing_ok=True)


@lru_cache(maxsize=6)
def _read_file(ref, path, modified, size):
    with gzip.open(path, "rb") as stream:
        data = stream.read(_MAX_RECORD + 1)
    if len(data) > _MAX_RECORD:
        raise ValueError("轨迹解压后超过 32 MiB")
    digest = hashlib.sha256(data).hexdigest()
    lines = data.splitlines()
    if ref in _BUILTINS:
        meta = dict(count=128, block_size=512, groups_known=True)
    else:
        if ref != "upload_" + digest:
            raise ValueError("已存轨迹内容发生变化，请重新导入")
        meta = json.loads(lines.pop(0))
    records = tuple(Request(r["group"], r["input_length"], tuple(r["hash_ids"]))
                    for r in map(json.loads, lines))
    if not records or len(records) != meta["count"]:
        raise ValueError("轨迹条数不完整，请重新导入")
    return records, meta, digest


def _read(ref):
    if ref == _MOON:
        return (load_single_trace({"trace_source": ref}, 512),
                dict(count=COUNT, block_size=512, groups_known=False), SHA)
    path = _path(ref)
    try:
        stat = path.stat()
        return _read_file(ref, path, stat.st_mtime_ns, stat.st_size)
    except (OSError, EOFError, KeyError, IndexError, TypeError) as exc:
        raise ValueError("本机找不到可用的数据集，请重新选择或导入 JSONL") from exc


def dataset_info(ref):
    rows, meta, sha = _read(ref)
    n = len(rows)
    lengths = [r.tokens for r in rows]
    low, high, total = min(lengths), max(lengths), sum(lengths)
    groups = Counter(r.group for r in rows)
    label = _label(ref, meta)
    load = parse_workload(dict(PC90_WORKLOAD, input_len=high, prefix_num=len(groups), data_num=n,
                               concurrency=32 if ref in _BUILTINS else 1, shared_tokens=0,
                               repeat_rate=0.9 if ref in _BUILTINS else 0))
    load.update(trace_source=ref, trace_label=label, tokens=total, min_input=low, max_input=high,
                average_input=total/n, sha256=sha, groups_known=meta["groups_known"],
                repeated_groups=sum(count>1 for count in groups.values()),
                shared_source="trace", concurrency_known=ref in _BUILTINS)
    if ref in _BUILTINS:
        load["seed"] = 1024
    return dict(trace_source=ref, trace_label=label, block_size=meta["block_size"],
                total_requests=n, tokens=total, average_input=total/n, min_input=low, max_input=high,
                workload=load, sha256=sha)


def dataset_requests(ref, block_size, lookahead=0, *, include_tail=False):
    """An end node identifies its complete path, so coarser aligned blocks are exact."""
    rows, meta, _ = _read(ref)
    source = meta["block_size"]
    if type(block_size) is not int or block_size <= 0 or block_size % source or lookahead:
        raise ValueError(f"所选轨迹固定为 {source} token 的块，无法拆小或还原哈希前瞻。"
                         "请使用相同块长或整数倍且无前瞻的部署配置，或改用合成负载。")
    if block_size == source and include_tail:
        return rows
    step = block_size // source
    result = []
    for r in rows:
        keys = r.keys[step-1::step]
        count, tail = divmod(r.tokens, block_size)
        keys = keys[:count]
        if include_tail and tail:
            keys += (r.keys[-1],)
        result.append(Request(r.group, r.tokens, keys))
    return tuple(result)
