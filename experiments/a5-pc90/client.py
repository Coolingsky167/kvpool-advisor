"""Qwen3-8B PC90 精确 token ID 对照。独立于 AISBench 文本生成及聊天模板。

先用 --check 离线校验。实际调用须指定本机端口、输出目录，服务端已配置
TP1、关闭 HBM 跨请求复用，且没有其他流量。每个场景使用独立冷池。
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection, HTTPException
import json
import math
from pathlib import Path
import random
import sys
import time


SEED = 1024
INPUT = 8192
PREFIX = INPUT * 9 // 10
COUNT = 128
CONCURRENCY = 32


def workload(groups, smoke=False):
    """Use ordinary Qwen3 vocabulary IDs. Explicit markers guarantee exact LCPs."""
    rng = random.Random(SEED)
    # Different leading IDs also keep smoke and both measured scenarios disjoint.
    base = 1000 if smoke else 1100 if groups == 1 else 1200

    def sequence(marker, size):
        return [marker] + [rng.randrange(2048, 32000) for _ in range(size - 1)]

    warmup = [sequence(base + g, PREFIX) for g in range(groups)]
    formal = [warmup[i % groups] + sequence(1500 + i, INPUT - PREFIX)
              for i in range(1 if smoke else COUNT)]
    return warmup, formal


def validate(warmup, formal, groups, smoke):
    if len(warmup) != groups or len(formal) != (1 if smoke else COUNT):
        raise ValueError("请求数量不正确")
    if any(len(p) != PREFIX for p in warmup) or len({p[0] for p in warmup}) != groups:
        raise ValueError("预热长度或组间首 token 不正确")
    for i, ids in enumerate(formal):
        if len(ids) != INPUT or ids[:PREFIX] != warmup[i % groups]:
            raise ValueError(f"请求 {i} 的长度、分组或共享前缀不正确")
        if any(type(t) is not int or not 1000 <= t < 32000 for t in ids):
            raise ValueError(f"请求 {i} 存在范围外 token ID")
    if len({ids[PREFIX] for ids in formal}) != len(formal):
        raise ValueError("后缀首 token 重复")


def export_jsonl(path, formal, groups):
    # The advisor counts all imported rows. Do not mix in unscored warmup rows.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        for i, ids in enumerate(formal):
            row = dict(group=i % groups + 1, input_length=len(ids), token_ids=ids)
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def http(port, path, timeout, payload=None):
    """Loopback only. No proxy, redirects or retries that could change cache state."""
    conn = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(payload).encode(),
                         {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"127.0.0.1:{port}{path} HTTP {response.status}")
        return response.read()
    finally:
        conn.close()


def complete(args, phase, index, ids):
    row = dict(phase=phase, index=index, group=index % args.groups + 1, ok=False,
               prompt_tokens=None, completion_tokens=None, cached_tokens=None, error=None)
    body = dict(model=args.model, prompt=ids, max_tokens=1, temperature=0, seed=SEED,
                stream=False, add_special_tokens=False, ignore_eos=True)
    started = time.perf_counter()
    row["started_unix_ms"] = time.time_ns() // 1_000_000
    try:
        data = json.loads(http(args.port, "/v1/completions", args.timeout, body))
        if not isinstance(data, dict) or data.get("error"):
            raise ValueError("响应包含错误或格式无效")
        choices = data.get("choices")
        if (not isinstance(choices, list) or len(choices) != 1
                or not isinstance(choices[0], dict)
                or choices[0].get("finish_reason") not in ("stop", "length")):
            raise ValueError("响应没有一条正常结束的输出")
        usage = data.get("usage")
        if not isinstance(usage, dict):
            raise ValueError("响应缺少 usage")
        for key, expected in (("prompt_tokens", len(ids)), ("completion_tokens", 1)):
            value = usage.get(key)
            if type(value) is not int:
                raise ValueError(f"usage.{key} 缺失或类型错误")
            row[key] = value
            if value != expected:
                raise ValueError(f"usage.{key}={value}，应为 {expected}")
        details = usage.get("prompt_tokens_details")
        if isinstance(details, dict) and type(details.get("cached_tokens")) is int:
            row["cached_tokens"] = details["cached_tokens"]
        row["ok"] = True
    except (OSError, HTTPException, ValueError) as exc:
        row["error"] = f"{type(exc).__name__} {exc}"[:240]
    row["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return row


def snapshot(args, label, summary):
    for prefix, port in (("", args.port), ("mmc_", args.mmc_port)):
        if port is None:
            continue
        name = f"{prefix}{label}.prom"
        data = http(port, "/metrics", args.timeout)
        if not data.strip() or data.lstrip().startswith(b"<"):
            raise ValueError(f"{name} 的 /metrics 为空或返回 HTML")
        with (args.out / name).open("xb") as f:
            f.write(data)
        summary["metrics_unix_ms"][name] = time.time_ns() // 1_000_000


def run_phase(args, phase, prompts, workers, log):
    start = time.perf_counter()
    # Refill the window as each worker finishes. Log in submission order even
    # when the server accepts requests or replies in another order.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(complete, args, phase, i, ids) for i, ids in enumerate(prompts)]
        succeeded = 0
        for future in futures:
            row = future.result()
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            succeeded += row["ok"]
    log.flush()
    return dict(count=len(prompts), succeeded=succeeded, failed=len(prompts) - succeeded,
                elapsed_s=round(time.perf_counter() - start, 6))


def measure(args, warmup, formal, config):
    args.out.mkdir(parents=True, exist_ok=True)
    names = ["requests.jsonl", "summary.json"]
    names += [f"{p}{s}.prom" for p in ("", "mmc_") for s in ("before", "warm", "after")]
    if any((args.out / name).exists() for name in names):
        raise ValueError("目录已有实验文件，请为本次运行选择新目录")
    empty = dict(count=0, succeeded=0, failed=0, elapsed_s=0)
    summary = dict(config, status="error", error=None, warmup=empty, formal=empty,
                   settle_seconds=args.settle_seconds, metrics_unix_ms={},
                   port=args.port, mmc_port=args.mmc_port, timeout=args.timeout)
    with (args.out / "requests.jsonl").open("x", encoding="utf-8") as log:
        try:
            snapshot(args, "before", summary)
            for phase, prompts, workers, label in (
                ("warmup", warmup, args.groups, "warm"),
                ("formal", formal, config["concurrency"], "after"),
            ):
                counts = run_phase(args, phase, prompts, workers, log)
                summary[phase] = counts
                print(f"{phase} 收到 {counts['succeeded']}/{counts['count']} 条有效响应，"
                      f"等待 {args.settle_seconds:g} 秒后采集 {label} 指标", flush=True)
                time.sleep(args.settle_seconds)
                snapshot(args, label, summary)
                if counts["failed"]:
                    raise ValueError(f"{phase} 存在失败或长度异常，详见 requests.jsonl")
            summary["status"] = "ok"
        except (OSError, HTTPException, ValueError, KeyboardInterrupt) as exc:
            summary["error"] = f"{type(exc).__name__} {exc}"[:240]
            raise
        finally:
            with (args.out / "summary.json").open("x", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="仅生成并校验输入，不发请求")
    parser.add_argument("--groups", type=int, choices=(1, 32), default=1)
    parser.add_argument("--model", default="qwen3-8b-pc90")
    parser.add_argument("--port", type=int, help="本机 vLLM 服务端口")
    parser.add_argument("--mmc-port", type=int, help="可选的本机 MemCache /metrics 端口")
    parser.add_argument("--out", type=Path, help="本次采集专用目录")
    parser.add_argument("--smoke", action="store_true", help="单组冷写和复用探针，各一次")
    parser.add_argument("--export", type=Path, help="另存正式阶段 token_ids JSONL，不含预热")
    parser.add_argument("--timeout", type=float, default=600, help="HTTP 套接字超时秒数")
    parser.add_argument("--settle-seconds", type=float,
                        help="每阶段结束至抓取指标的秒数，默认 10，指定 --mmc-port 时默认 35")
    args = parser.parse_args(argv)
    if not args.check and (args.port is None or args.out is None):
        parser.error("请指定 --port 和 --out，离线检查请用 --check")
    if args.smoke and args.groups != 1:
        parser.error("--smoke 仅支持 --groups 1")
    if any(p is not None and not 1 <= p <= 65535 for p in (args.port, args.mmc_port)):
        parser.error("端口范围为 1 至 65535")
    if args.settle_seconds is None:
        args.settle_seconds = 35 if args.mmc_port else 10
    if not math.isfinite(args.settle_seconds) or args.settle_seconds < 0:
        parser.error("--settle-seconds 应为非负有限数")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout 应为正有限数")
    return args


def main(argv=None):
    args = parse_args(argv)
    warmup, formal = workload(args.groups, args.smoke)
    validate(warmup, formal, args.groups, args.smoke)
    config = dict(model=args.model, groups=args.groups, smoke=args.smoke, seed=SEED,
                  input_len=INPUT, prefix_len=PREFIX, output_len=1, data_num=len(formal),
                  warm_concurrency=args.groups, concurrency=1 if args.smoke else CONCURRENCY)
    print(json.dumps(config), flush=True)
    if args.export:
        export_jsonl(args.export, formal, args.groups)
    if args.check:
        print("离线输入校验通过，未发送请求。")
        return
    if args.mmc_port and args.settle_seconds < 30:
        print("等待不足 30 秒，MemCache 可能尚未更新客户端上报指标。", file=sys.stderr)
    print("等待时间不能证明异步写入完成，请结合日志和 warm、after 指标核对复用。", flush=True)
    measure(args, warmup, formal, config)


if __name__ == "__main__":
    try:
        main()
    except (OSError, HTTPException, ValueError) as error:
        sys.exit(f"采集失败，{error}")
