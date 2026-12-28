"""05: normalize equal-length, round-robin prefix workloads without executing a command."""

from __future__ import annotations

from collections import deque
from decimal import Decimal, InvalidOperation
import math
import re
import shlex


PC90_WORKLOAD = {
    "input_len": 131072,
    "output_len": 1,
    "data_num": 128,
    "concurrency": 32,
    "request_rate": 0,
    "dataset_type": "prefix_cache",
    "repeat_rate": 0.9,
    "prefix_num": 1,
    "prefix_test": False,
}

_INTEGER_FIELDS = ("input_len", "output_len", "data_num", "concurrency", "prefix_num")
_ALIASES = {"input": "input_len", "datat_num": "data_num", "request": "request_rate",
            "prefix__num": "prefix_num"}
_DEFAULTS = {"prefix_num": 1, "prefix_test": False, "dataset_type": "prefix_cache"}


def _integer(name: str, value: object, minimum: int) -> int:
    if type(value) is not int or not minimum <= value <= 2**31 - 1:
        raise ValueError(f"{name} 必须为 {minimum} 到 2147483647 之间的整数")
    return value


def _rate(name: str, value: object) -> Decimal:
    try:
        rate = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"{name} 必须为数值") from exc
    if not rate.is_finite() or not math.isfinite(float(rate)) or rate < 0:
        raise ValueError(f"{name} 必须是非负有限数")
    if Decimal(str(float(rate))) != rate:
        raise ValueError(f"{name} 精度过高，请缩短数值")
    return rate


def parse_workload(raw: dict) -> dict:
    """Describe the generated sequence, without interpreting token or KV block identity."""
    if not isinstance(raw, dict):
        raise ValueError("工作负载必须为 JSON 对象")
    unknown = raw.keys() - PC90_WORKLOAD.keys() - {
        "shared_tokens", "shared_source", "prefix_groups", "repeated_groups", "effective_concurrency", "seed", "dp"
    }
    if unknown:
        raise ValueError("不支持的负载字段 " + "、".join(sorted(map(str, unknown))))
    spec = {**_DEFAULTS, **raw}
    if spec["dataset_type"] != "prefix_cache":
        raise ValueError("仅支持固定长度的 prefix_cache 数据集")
    if type(spec["prefix_test"]) is not bool:
        raise ValueError("prefix_test 必须为布尔值")
    if "dp" in spec:
        _integer("dp", spec["dp"], 1)
    for name in _INTEGER_FIELDS:
        _integer(name, spec.get(name), 0 if name == "data_num" else 1)
    if "seed" in spec:
        _integer("seed", spec["seed"], 0)

    repeat = _rate("repeat_rate", spec.get("repeat_rate"))
    if repeat > 1:
        raise ValueError("repeat_rate 必须在 0 到 1 之间")
    request_rate = _rate("request_rate", spec.get("request_rate"))

    # Integer division avoids e.g. int(100 * 0.29) returning 28.
    numerator, denominator = repeat.as_integer_ratio()
    target = spec["input_len"] * numerator // denominator
    # Recomputing a normalized workload must not turn a generated target
    # into an assertion about actual input tokens.
    override = None if spec.get("shared_source") == "target" else spec.get("shared_tokens")
    shared = target if override is None else _integer("shared_tokens", override, 0)
    if shared > spec["input_len"]:
        raise ValueError("shared_tokens 不能超过 input_len")
    if spec["prefix_test"] and not shared:
        raise ValueError("前缀预热至少需要 1 个共享 token，请检查重复率或关闭 --prefix_test")

    n = spec["data_num"]
    groups = min(n, spec["prefix_num"])
    return {
        **spec,
        "request_rate": float(request_rate),
        "repeat_rate": float(repeat),
        "effective_concurrency": min(n, spec["concurrency"]),
        "shared_tokens": shared,
        "shared_source": "target" if override is None else "override",
        "prefix_groups": groups,
        "repeated_groups": min(groups, n - groups),
    }


def parse_aisbench(command: str) -> dict:
    """Read an AISBench prefix script invocation or option fragment as inert text.

    Return the raw workload fields so a caller may edit the generated inputs
    before deriving shared lengths and group counts with parse_workload.
    """
    if not isinstance(command, str) or not command.strip():
        raise ValueError("请输入 AISBench 命令或参数片段")
    if len(command) > 16384:
        raise ValueError("AISBench 参数片段过长，请只保留前缀测试参数")
    try:
        parts = shlex.split(re.sub(r"\\\r?\n", " ", command))
    except ValueError as exc:
        raise ValueError("AISBench 命令引号或转义不完整") from exc

    if parts and not parts[0].startswith("-"):
        if re.fullmatch(r"(?:.*/)?python(?:3(?:\.\d+)?)?(?:\.exe)?", parts[0]):
            parts = parts[1:]
        if not parts or parts[0].rsplit("/", 1)[-1] != "aisbench_test.py":
            raise ValueError("仅支持 aisbench_test.py 或从参数开始的命令片段")
        parts = parts[1:]

    values = {}
    args = deque(parts)
    while args:
        arg = args.popleft()
        option, equals, value = arg.partition("=")
        if not re.fullmatch(r"--?[a-z_][a-z_-]*", option):
            raise ValueError(f"无法识别参数 {arg!r}")
        name = option.lstrip("-").replace("-", "_")
        name = _ALIASES.get(name, name)
        if name not in PC90_WORKLOAD and name not in ("seed", "dataset", "dp"):
            raise ValueError(f"暂不支持参数 {option}")
        if name in values:
            raise ValueError(f"参数 {name} 重复或与别名冲突")
        if not equals:
            if name == "prefix_test" and (not args or args[0].startswith("-")):
                value = "true"
            else:
                value = args.popleft() if args else ""
        if not value or value.startswith("--"):
            raise ValueError(f"参数 {option} 缺少值")
        if name == "dataset":
            if value.lower() not in ("xx", "none"):
                raise ValueError("--dataset 指定了已有文件。请在请求负载中导入 JSONL，快速估算不能读取命令中的文件路径。")
        elif name == "prefix_num" and re.fullmatch(r"[0-9]+[/,][0-9]+", value):
            raise ValueError("一次仅计算一个前缀组数。请分别选择 PC90 的 1 组或 32 组。")
        elif name in _INTEGER_FIELDS or name in ("seed", "dp"):
            if not re.fullmatch(r"[0-9]+", value):
                raise ValueError(f"{option} 需要整数")
            value = int(value)
        elif name == "repeat_rate" and value.endswith("%"):
            value = float(_rate(name, value[:-1]) / 100)
        elif name in ("request_rate", "repeat_rate"):
            value = float(_rate(name, value))
        elif name == "prefix_test":
            if value.lower() not in ("false", "0", "true", "1"):
                raise ValueError("请使用 --prefix_test 或显式指定 true / false")
            value = value.lower() in ("true", "1")
        values[name] = value

    missing = PC90_WORKLOAD.keys() - values.keys() - _DEFAULTS.keys()
    if missing:
        raise ValueError("缺少 AISBench 参数 " + "、".join(sorted(missing)))
    values.pop("dataset", None)
    raw = {**_DEFAULTS, **values}
    parse_workload(raw)
    return raw
