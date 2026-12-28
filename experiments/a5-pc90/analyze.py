"""Inspect completed A5 PC90 captures offline. No network, vLLM or planner imports."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


POINT = re.compile(r"g(\d+)-(\d+)GiB")
TARGET = 0.88
PREDICTIONS = ("predicted_hits", "predicted_queries", "predicted_rate",
               "predicted_writes", "predicted_evictions", "predicted_failures")
EXTERNAL = "vllm:external_prefix_cache_"
LOCAL = "vllm:prefix_cache_hits"
SOURCE = "vllm:prompt_tokens_by_source"
MMC = ("alloc_successes", "evict_operations", "get_successes", "get_not_found",
       "get_failures", "alloc_failures", "update_state_failures", "query_failures",
       "exist_key_failures", "get_hits_ssd")
FIELDS = (
    "groups", "capacity_gib", "status", "warmup_succeeded", "warmup_failed",
    "formal_succeeded", "formal_failed", "latency_p50_ms", "latency_p95_ms",
    "input_tokens", "warmup_hits", "warmup_queries", "local_hits", "transfer_tokens",
    "measured_hits", "measured_queries", "measured_rate", *PREDICTIONS, "error_pp", "target_met",
    "mmc_capacity_gib", "mmc_allocated_gib", "mmc_stored_keys",
    *("mmc_" + key for key in MMC),
    "log_need_to_load", "log_failures", "notes",
)
# Parse only the samples used below. Preserve label sets across snapshots, including
# engine, and reject duplicate series even when labels appear in a different order.
SAMPLE = re.compile(r'([\w:]+)(?:\{(.*)\})?\s+(\S+)(?:\s+[+-]?\d+)?')
LABEL = re.compile(r'\s*(\w+)\s*=\s*("(?:[^"\\]|\\.)*")\s*(?:,|$)')
WATCH = {
    EXTERNAL + "queries", EXTERNAL + "hits", EXTERNAL + "queries_created",
    EXTERNAL + "hits_created", LOCAL, SOURCE, "process_start_time_seconds",
    "memcache_total_capacity_bytes", "memcache_allocated_bytes", "memcache_stored_keys",
    *("memcache_" + name for name in MMC),
}


def snapshot(path: Path) -> dict:
    result = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        name = re.split(r"[{\s]", line, maxsplit=1)[0].removesuffix("_total")
        if name not in WATCH:
            continue
        match = SAMPLE.fullmatch(line)
        if not match:
            raise ValueError(f"{path.name} 的 {name} 格式错误")
        raw = match[2] or ""
        labels, pos = {}, 0
        while pos < len(raw):
            label = LABEL.match(raw, pos)
            if not label or label[1] in labels:
                raise ValueError(f"{path.name} 的 {name} 标签错误")
            labels[label[1]] = json.loads(label[2])
            pos = label.end()
        key = tuple(sorted(labels.items()))
        series = result.setdefault(name, {})
        if key in series:
            raise ValueError(f"{path.name} 的 {name} 序列重复")
        try:
            value = Decimal(match[3])
        except InvalidOperation:
            raise ValueError(f"{path.name} 的 {name} 数值错误") from None
        if not value.is_finite() or not 0 <= value < 2**64:
            raise ValueError(f"{path.name} 的 {name} 数值异常")
        if name.endswith(("_created", "_seconds")):
            series[key] = value
        elif value == int(value):
            series[key] = int(value)
        else:
            raise ValueError(f"{path.name} 的 {name} 计数非整数")
    return result


def delta(start, end, name, *, required=False):
    if not required and not (start or end):
        return None
    if not start or not end:
        raise ValueError(f"缺少 {name}，请核对两端快照和 vLLM/后端版本")
    if start.keys() != end.keys():
        raise ValueError(f"{name} 标签变化")
    if any(end[k] < start[k] for k in start):
        raise ValueError(f"{name} 计数重置")
    return sum(end.values()) - sum(start.values())


def check_external(start, end, model):
    for name in ("process_start_time_seconds", EXTERNAL + "queries_created", EXTERNAL + "hits_created"):
        if start.get(name) != end.get(name):
            raise ValueError(f"{name} 变化，疑似服务重启")
    hits, queries = EXTERNAL + "hits", EXTERNAL + "queries"
    h = delta(start.get(hits), end.get(hits), hits, required=True)
    q = delta(start.get(queries), end.get(queries), queries, required=True)
    if end[hits].keys() != end[queries].keys():
        raise ValueError("外池 hits 和 queries 标签不匹配")
    for key in end[hits]:
        if dict(key).get("model_name", model) != model:
            raise ValueError("快照中的 model_name 与客户端不符")
        if end[hits][key] - start[hits][key] > end[queries][key] - start[queries][key]:
            raise ValueError("外池命中增量高于查询增量")
    if q == 0:
        raise ValueError("外池查询增量为零，命中率无定义")
    return h, q


def predictions(path: Path | None) -> dict:
    plans = {}
    if path:
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"groups", "capacity_gib", *PREDICTIONS}.issubset(reader.fieldnames or ()):
                raise ValueError("预测 CSV 列名不完整")
            for item in reader:
                key = int(item["groups"]), int(item["capacity_gib"])
                plan = {k: (float if k == "predicted_rate" else int)(item[k]) for k in PREDICTIONS}
                h, q, rate = (plan[k] for k in PREDICTIONS[:3])
                if key in plans or min(key) <= 0 or any(v < 0 for v in plan.values()):
                    raise ValueError(f"预测 CSV 档位重复或数值异常 {key}")
                if not q or h > q or not math.isclose(rate, h / q, abs_tol=1e-6):
                    raise ValueError(f"预测 CSV 的 token 数与命中率不一致 {key}")
                plans[key] = plan
    return plans


def client_checks(root, summary, row):
    smoke = summary["smoke"]
    groups = row["groups"]
    if type(smoke) is not bool or summary["groups"] != groups or groups not in (1, 32):
        raise ValueError("目录和客户端分组不一致或无效")
    expected = dict(input_len=8192, prefix_len=7372, output_len=1, seed=1024,
                    warm_concurrency=groups, concurrency=1 if smoke else 32)
    if (smoke and groups != 1) or any(summary.get(k) != v for k, v in expected.items()):
        raise ValueError("客户端参数与本实验不符")
    row["input_tokens"] = summary["input_len"] * (1 if smoke else 128)
    for phase in ("warmup", "formal"):
        for key in ("succeeded", "failed"):
            row[f"{phase}_{key}"] = summary[phase][key]
    if summary["status"] != "ok" or summary.get("error"):
        raise ValueError("客户端未完成，请检查 clients/summary.json 和 requests.jsonl")
    lines = (root / "requests.jsonl").read_text(encoding="utf-8").splitlines()
    requests = [json.loads(line) for line in lines]
    if len(requests) != groups + (1 if smoke else 128):
        raise ValueError("客户端请求明细数量不符")
    for phase, count, length in (("warmup", groups, 7372), ("formal", 1 if smoke else 128, 8192)):
        info = summary[phase]
        samples = [s for s in requests if s["phase"] == phase]
        if (info["failed"] or info["succeeded"] != count or info["count"] != count
                or sorted(s["index"] for s in samples) != list(range(count))):
            raise ValueError(f"{phase} 请求失败、缺失或重复")
        for s in samples:
            if (s["ok"] is not True or s["group"] != s["index"] % groups + 1
                    or s["prompt_tokens"] != length or s["completion_tokens"] != 1):
                raise ValueError(f"{phase} 请求失败或分组、输入输出长度不符")
    times = sorted(float(s["latency_ms"]) for s in requests if s["phase"] == "formal")
    if not all(math.isfinite(t) and t >= 0 for t in times):
        raise ValueError("正式请求耗时无效")
    for p in (50, 95):
        row[f"latency_p{p}_ms"] = round(times[math.ceil(len(times) * p / 100) - 1], 3)


def external_checks(root, summary, row, problems):
    warm, after = (snapshot(root / file) for file in ("warm.prom", "after.prom"))
    row["local_hits"] = delta(warm.get(LOCAL), after.get(LOCAL), LOCAL)
    by_source = [{k: v for k, v in snap.get(SOURCE, {}).items()
                  if dict(k).get("source") == "external_kv_transfer"} for snap in (warm, after)]
    row["transfer_tokens"] = delta(*by_source, SOURCE)
    h, q = check_external(warm, after, summary["model"])
    row.update(measured_hits=h, measured_queries=q)
    if row["local_hits"]:
        problems.append("存在本地 HBM 命中")
    if row["transfer_tokens"] is not None and row["transfer_tokens"] != h:
        problems.append("external_kv_transfer 与外池命中增量不符")
    if q != row.get("input_tokens"):
        problems.append("外池 queries 与正式输入量不符，请检查本地复用、并发流量和采样时点")
    max_hits = (summary["prefix_len"] // 128 * 128) * summary["formal"]["count"]
    if h > max_hits:
        problems.append("命中超出 PC90 共享前缀的完整块上限，核对块长及共享范围")
    before = snapshot(root / "before.prom")
    wh, wq = check_external(before, warm, summary["model"])
    row.update(warmup_hits=wh, warmup_queries=wq)
    if wh or wq != summary["prefix_len"] * row["groups"] or delta(before.get(LOCAL), warm.get(LOCAL), LOCAL):
        problems.append("预热非冷起或预热查询量异常")


def mmc_checks(root, row, problems, notes):
    paths = [root / f"mmc_{t}.prom" for t in ("before", "warm", "after")]
    if not any(p.exists() for p in paths):
        notes.append("无 MemCache 快照，容量与后端行为待核实")
        return
    before, warm, after = (snapshot(p) for p in paths)
    dram = (("medium", "dram"),)
    for phase, snap in (("before", before), ("warm", warm), ("after", after)):
        capacity = snap.get("memcache_total_capacity_bytes", {}).get(dram)
        if capacity != row["capacity_gib"] * 2**30:
            problems.append(f"{phase} DRAM 容量缺失或与档位不符")
        if phase == "after" and capacity is not None:
            row["mmc_capacity_gib"] = capacity / 2**30
    if before.get("memcache_stored_keys", {}).get(()) or before.get("memcache_allocated_bytes", {}).get(dram):
        problems.append("预热前外池非空")
    row["mmc_stored_keys"] = after.get("memcache_stored_keys", {}).get(())
    used = after.get("memcache_allocated_bytes", {}).get(dram)
    if used is not None:
        row["mmc_allocated_gib"] = round(used / 2**30, 6)
    for field in MMC:
        name = "memcache_" + field
        # MetaService exports aggregate values AND optional overlapping rank series.
        values = [{(): snap[name][()]} if () in snap.get(name, {}) else {} for snap in (before, warm, after)]
        inc = row["mmc_" + field] = delta(*values[1:], name)
        warm_inc = delta(*values[:2], name)
        if (inc or warm_inc) and field.endswith(("_failures", "_hits_ssd")):
            problems.append(f"MemCache 预热或正式阶段出现 {field}")


NEED = re.compile(r"Reqid:\s*([^,]+), Total tokens 8192, kvpool hit tokens: \d+, need to load: (\d+)")
FAILURE = re.compile(
    r"MemCache.*\b(?:failed|error)\b|KV (?:store|pool|transfer).*\b(?:failed|malformed|error|mismatch)\b"
    r"|failed to load blocks|KV GET count mismatch|Invalid KV GET results|Error in KVCacheTransferThread"
    r"|Remote connection failed in lookup|out of memory|Traceback \(most recent call last\)", re.I)


def log_checks(path, row, problems, notes):
    if not path.is_file():
        notes.append("无 vllm.log，无法核查传输错误")
        return
    loads, failures = {}, 0
    with path.open(encoding="utf-8", errors="replace") as log:
        for line in log:
            if match := NEED.search(line):
                loads[match[1]] = int(match[2])
            if FAILURE.search(line):
                failures += 1
    if loads:
        row["log_need_to_load"] = sum(loads.values())
    row["log_failures"] = failures
    if failures:
        problems.append(f"vllm.log 发现 {failures} 行疑似传输或运行异常，请复核")


def inspect_point(folder, key, plan, expect_plan):
    row = dict(groups=key[0], capacity_gib=key[1])
    root = folder / "clients"
    errors, problems, notes = [], [], []
    smoke = False
    action = None
    status = folder / "status.json"
    if status.exists():
        try:
            manifest = json.loads(status.read_text(encoding="utf-8-sig"))
            result = manifest["exit_code"]
            action = manifest.get("action")
            if type(result) is not int or result != 0 or manifest.get("error"):
                errors.append("执行未完成或退出异常，请检查 status.json")
            if (manifest.get("groups", key[0]), manifest.get("capacity_gib", key[1])) != key:
                errors.append("status.json 的档位与目录不符")
        except (OSError, ValueError, TypeError, KeyError):
            errors.append("无法读取 status.json 的退出码")
    else:
        notes.append("无 status.json，请自行核对进程退出状态")
    try:
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        smoke = summary["smoke"]
        if action and (action == "smoke") != smoke:
            errors.append("探针标志与运行方式不一致")
        client_checks(root, summary, row)
        external_checks(root, summary, row, problems)
        if smoke and not row["measured_hits"]:
            problems.append("探针未检测到外池复用，请核对写入完成时间和连接器配置")
        if not smoke and key[1] == 56 and not problems:
            rate = row["measured_hits"] / row["measured_queries"]
            if rate < TARGET:
                problems.append(f"56 GiB 基线观测率 {rate:.4%} 低于 {TARGET:.0%}，请先核对外池复用")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        errors.append(str(exc))
    if not smoke:
        if plan:
            row.update(plan)
            if row.get("input_tokens") != plan["predicted_queries"]:
                problems.append("预测分母与本次正式输入量不符")
            if plan["predicted_failures"]:
                problems.append("规划值含失败，需核查规划口径")
        elif expect_plan:
            problems.append("预测 CSV 缺少本档")
    try:
        mmc_checks(root, row, problems, notes)
    except (OSError, ValueError) as exc:
        problems.append(str(exc))
    try:
        log_checks(folder / "vllm.log", row, problems, notes)
    except OSError as exc:
        problems.append(str(exc))
    if not errors and not problems:
        row["measured_rate"] = row["measured_hits"] / row["measured_queries"]
        if not smoke:
            row["target_met"] = "是" if row["measured_rate"] >= TARGET else "否"
        if plan and not smoke:
            row["error_pp"] = (row["measured_rate"] - plan["predicted_rate"]) * 100
    row["status"] = "invalid" if errors else "review" if problems else "smoke" if smoke else "ok"
    row["notes"] = "。".join(errors + problems + notes)
    return row


def report(run, rows):
    with (run / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Qwen3-8B PC90 外池复用对照", "",
        "命中率取正式阶段 vLLM 外池命中 token 增量除以外池查询 token 增量。"
        "按相同标签逐项核对 warm.prom 与 after.prom，预热单列。"
        "本实验关闭 HBM 跨请求复用，正式分母应等于全部输入 token 数。", "",
        f"| 组数 | GiB | 状态 | 正式成功/失败 | 实测命中/查询 | 实测率 | 规划命中/查询 | 规划率 | 实测−规划（百分点） | 达到 {TARGET:.0%} |",
        "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        def fmt(k, spec=""):
            return format(r[k], spec) if r.get(k) is not None else "—"

        lines.append(
            f"| {r['groups']} | {r['capacity_gib']} | {r['status']} | "
            f"{fmt('formal_succeeded')}/{fmt('formal_failed')} | "
            f"{fmt('measured_hits')}/{fmt('measured_queries')} | {fmt('measured_rate', '.4%')} | "
            f"{fmt('predicted_hits')}/{fmt('predicted_queries')} | {fmt('predicted_rate', '.4%')} | "
            f"{fmt('error_pp', '+.4f')} | {fmt('target_met')} |"
        )
    lines += [
        "", "## 读表与排查", "",
        "- ok 表示计数可用，smoke 仅为复用探针。review 需复核，invalid 为失败或数据不完整。"
        "破折号和 CSV 空字段表示证据缺失或不可比较。达标只针对本次正式窗口的外池命中率。",
        "- CSV 另列预热、本地命中、external_kv_transfer 和正式请求端到端延迟（毫秒，最近秩）。"
        "外池计数来自调度统计，不能单独证明各键读取成功。",
        "- MemCache 列取正式阶段无 rank 标签的全局增量。容量、已分配 GiB 及存量键取结束快照。"
        "分配成功、驱逐操作和失败计数可能包含重复键或批量子项，与规划写入和驱逐键数口径不同。",
        "- 若外池指标不可用，可查 vllm.log。log_need_to_load 仅汇总各 8192 token 请求最后一条匹配的"
        "待加载量，可能漏报重试或未获调度的请求。日志和后端调用次数仅用于排查。", "",
    ]
    for r in rows:
        if r["notes"]:
            lines.append(f"- {r['groups']} 组 {r['capacity_gib']} GiB，{r['notes']}")
    (run / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="包含 g1-056GiB 等档位目录的单次运行目录")
    parser.add_argument("--predictions", type=Path, help="可选的同口径预测 CSV")
    args = parser.parse_args(argv)
    try:
        plans = predictions(args.predictions)
        points = {}
        for folder in args.run.iterdir():
            if folder.is_dir() and (match := POINT.fullmatch(folder.name)):
                key = tuple(map(int, match.groups()))
                if key in points or min(key) <= 0:
                    raise ValueError(f"档位重复或无效 {folder.name}")
                points[key] = folder
        if not points:
            raise ValueError("运行目录中未找到 g<组数>-<容量>GiB 档位")
        rows = [inspect_point(points[k], k, plans.get(k), args.predictions is not None)
                for k in sorted(points)]
        report(args.run, rows)
    except (OSError, ValueError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"已汇总 {len(rows)} 个档位，见 {args.run / 'comparison.md'} 和 comparison.csv")
    return int(any(row["status"] in ("invalid", "review") for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
