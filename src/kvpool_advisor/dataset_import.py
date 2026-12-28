"""Streaming importer. Uploaded content is never interpreted as a path or command."""
from __future__ import annotations

from array import array
from functools import lru_cache
from hashlib import sha256
import json
import sys

from .dataset_trace import local_base, persist
from .deployment import BLOCK_SIZES
from .trace import Request

MAX_BYTES = 192 * 1024**2
MAX_LINE = 12 * 1024**2
MAX_ROWS = 25_000
MAX_BLOCKS = 500_000
TOKENIZER_SHA = "ecb6f9fc369894346f0511f4074ca75cee5cd5f3b06d02f1ba35fcd39f8e121d"


@lru_cache(maxsize=1)
def _r1_tokenizer():
    path = local_base() / "r1"
    try:
        raw = (path / "tokenizer.json").read_bytes()
        if sha256(raw).hexdigest() != TOKENIZER_SHA:
            raise ValueError("R1 分词器版本不匹配，请重新运行 tools/setup_r1_tokenizer.py")
        # Optional native package is installed separately from the stdlib planner.
        lib = str(path / "lib")
        if lib not in sys.path and (path / "lib").is_dir():
            sys.path.append(lib)
        from tokenizers import Tokenizer
        return Tokenizer.from_str(raw.decode("utf-8"))
    except (ImportError, OSError) as exc:
        raise ValueError("缺少本机 R1 分词器，请运行 tools/setup_r1_tokenizer.py，"
                         "或导入 token_ids / hash_ids 轨迹。") from exc


def _encode(text, mode):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("question 应为非空字符串")
    if len(text) > 2_000_000:
        raise ValueError("单条 question 不能超过 200 万字符")
    if mode == "chat":
        # DeepSeek-R1@56d4cbbb: exactly one user message, no system prompt,
        # add_generation_prompt=True. No external template execution.
        text = "<｜begin▁of▁sentence｜><｜User｜>" + text + "<｜Assistant｜><think>\n"
    return _r1_tokenizer().encode(text, add_special_tokens=False).ids


def _rows(stream, size):
    if not 0 < size <= MAX_BYTES:
        raise ValueError("请提供非空的 JSONL 文件，最大 192 MiB")
    line_no = 0
    while size:
        line_no += 1
        line = stream.readline(min(size, MAX_LINE + 1))
        if not line:
            raise ValueError("文件传输中断，接收长度不足")
        if len(line) > MAX_LINE:
            raise ValueError(f"第 {line_no} 行超过 12 MiB")
        size -= len(line)
        if not line.strip():
            continue
        try:
            row = json.loads(line.decode("utf-8-sig"))
        except (ValueError, RecursionError):
            raise ValueError(f"第 {line_no} 行不是有效的 UTF-8 JSON") from None
        if not isinstance(row, dict):
            raise ValueError(f"第 {line_no} 行需要一个 JSON 对象")
        yield line_no, row


def _hash_label(value):
    if type(value) is int and value.bit_length() <= 256:
        return value
    if isinstance(value, str) and 0 < len(value) <= 256:
        return value
    raise ValueError("hash_ids 仅接受整数或非空短字符串")


def _record(row, kind, mode, block):
    if "block_size" in row and (type(row["block_size"]) is not int or row["block_size"] != block):
        raise ValueError("文件记录的 block_size 与所选块长不一致")
    if kind == "hash_ids":
        size = row.get("input_length")
        ids = row["hash_ids"]
        if type(size) is not int or size < 1 or not isinstance(ids, list) or len(ids) != (size+block-1)//block:
            raise ValueError("hash_ids 必须覆盖 input_length 对应的全部块，包含最后的不足一块")
        return size, (_hash_label(v) for v in ids)
    if kind == "question":
        ids = _encode(row["question"], mode)
    else:
        ids = row[kind]
        if not isinstance(ids, list) or any(type(v) is not int or not 0 <= v < 2**32 for v in ids):
            raise ValueError("token_ids 应为非负整数数组")
    size = len(ids)
    if not size:
        raise ValueError("输入 token 序列不能为空")
    if kind != "question" and "input_length" in row and (
            type(row["input_length"]) is not int or row["input_length"] != size):
        raise ValueError("input_length 与 token_ids 长度不一致")
    return size, (sha256(array("I", ids[i:i+block])).digest() for i in range(0, size, block))


def import_jsonl(stream, size, *, mode="chat", block_size=512):
    """Normalize each observed parent + block edge, including short terminal blocks."""
    if mode not in ("raw", "chat"):
        raise ValueError("正文模式需为 chat 或 raw")
    if type(block_size) is not int or block_size not in BLOCK_SIZES:
        raise ValueError("请选择支持的轨迹块长（16 至 8192 的二次幂、1536 或 1792）")
    kind = known = None
    count, nodes, requests = 0, {}, []
    for line_no, row in _rows(stream, size):
        try:
            types = set(row).intersection(("question", "token_ids", "hash_ids"))
            if len(types) != 1:
                raise ValueError("每行仅指定一种输入，支持 question、token_ids 或 hash_ids")
            if not requests:
                kind = types.pop()
                known = "group" in row
            elif kind not in types or known != ("group" in row):
                raise ValueError("各行的输入类型及 group 字段需保持一致")
            group = row.get("group", len(requests)+1)
            if type(group) is not int or not 0 <= group < 2**31:
                raise ValueError("group 需为非负整数")
            length, labels = _record(row, kind, mode, block_size)
            blocks = (length+block_size-1)//block_size
            count += blocks
            if len(requests) >= MAX_ROWS or count > MAX_BLOCKS or blocks > 8192:
                raise ValueError("最多 25,000 条、500,000 块，单条上限 8,192 块")
            path, parent = [], 0
            for i, label in enumerate(labels):
                width = min(block_size, length-i*block_size)
                parent = nodes.setdefault((parent, width, label), len(nodes)+1)
                path.append(parent)
            requests.append(Request(group, length, tuple(path)))
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"第 {line_no} 行 · {exc}") from None
    if not requests:
        raise ValueError("轨迹没有请求")
    return persist(mode if kind == "question" else kind, block_size, requests, known)
