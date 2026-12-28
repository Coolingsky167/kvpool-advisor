"""Run both long PC90 workloads locally, once per directory model and prefix count.

python -B tools/export_pc90_replay.py --workers 8
python -B tools/export_pc90_replay.py --check   # fast audit of the saved rows
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kvpool_advisor.catalog import DIRECTORY
from kvpool_advisor.catalog_layout import decoder_bytes
from kvpool_advisor.planner import plan
from kvpool_advisor.workload import PC90_WORKLOAD

OUTPUT = ROOT / "examples" / "catalog-pc90-replay.csv"
HEADER = (
    "系列", "型号", "目录 ID", "上下文上限（token）", "PC90 前缀组数",
    "离线顺序回放结果（未实测）", "自动扫描方式", "实算档数", "候选档数（从 1 GiB 起）",
    "已测最小达标档（GiB，目标 95%）", "外池收益保留率", "入选 HBM 命中率",
    "入选外池命中率", "入选综合复用率", "无限外池参照 HBM 命中率", "参照外池命中率",
    "参照 HBM 命中 token", "参照外池命中 token", "入选 HBM 命中 token",
    "入选外池命中 token", "入选写入次数", "入选驱逐次数", "说明", "负载与假设", "比率口径",
)
SETUP = (
    "输入 131072，输出 1，128 条，重复率 0.9，冷起，组间轮转，并发 32 仅记录，"
    "仅主干默认精度，无草稿和前瞻，128 token 块，4096 固定切分，4 KiB 对齐，"
    "单实例 HBM 等效 KV 预算 44 GiB，本地状态保留末尾与已识别分叉，"
    "DRAM 高低水线 90% / 80%，步长 1 GiB，未限制主机余量，逐场景独立运行"
)
RATES = "按 token 计，HBM 与综合复用率分母为全部输入，外池命中率分母为 HBM 未命中量，收益保留率分母为无限外池参照命中量"
TOKENS = 131072 * 128


def pct(n, d):
    return f"{100*n/d:.6f}%" if d else ""


def evaluate(task):
    model_id, groups = task
    profile = DIRECTORY[model_id]
    limit = profile.record["max_position_embeddings"]
    start = [profile.record["family"], profile.label, model_id, limit, groups]
    scenario = profile.scenario()
    scenario.update(
        workload={**PC90_WORKLOAD, "prefix_num": groups},
        policy={"mode": "fixed"},
        replay={"grid_mode": "auto", "target_pct": 95, "hbm_gib": 44,
                "high_pct": 90, "low_pct": 80, "local_states": "boundaries"},
    )
    try:
        report = plan(scenario)
    except ValueError as exc:
        if limit < 131073 and "总长度超过" in str(exc):
            state = "上下文超限"
            reason = f"输入与输出合计 131073，超过上限 {limit}，未截断"
        elif limit >= 131073 and str(exc).startswith("HBM 扣除"):
            state, reason = "HBM 预算不足", str(exc)
        else:
            raise
        return start + [state, "未扫描", 0, 0] + [""] * 13 + [reason, SETUP, RATES]
    result = report["replay"]
    layout, capacity = report["layout"], report["capacity"]
    if (report["policy"]["chunk_budget"] != 4096 or report["deployment"]["mtp_steps"]
            or layout["block_size"] != 128 or layout["hash_lookahead"] or scenario["alignment_bytes"] != 4096
            or capacity["services"] != 1 or capacity["step_gib"] != 1 or capacity["current_gib"] != 128
            or capacity["host_gib"] is not None or capacity["limit_gib"] is not None
            or capacity["temporary_gib"] or capacity["occupied_gib"]):
        raise ValueError(f"{task} 目录默认值与预设不符")
    ref = result["reference"]
    candidates = result["points"]
    baseline = ref["external_tokens"]
    first = None
    if [p["gib"] for p in candidates] != sorted({p["gib"] for p in candidates}):
        raise ValueError(f"{task} 实算档位顺序或去重有误")
    for point in candidates:
        e, h = point["external_tokens"], point["hbm_tokens"]
        if (point["tokens"] != TOKENS or e + h + point["computed_tokens"] != TOKENS
                or min(e, h, point["computed_tokens"]) < 0):
            raise ValueError(f"{task} token 不守恒")
        passes = baseline and e * 100 >= baseline * 95 and not (point["failures"] or point["blocked"])
        if passes and first is None:
            first = point
    if result["selected_gib"] != (first and first["gib"]):
        raise ValueError(f"{task} 推荐档不一致")
    selected = [""] * 5
    counters = [""] * 4
    status = "参照外池收益为零" if not baseline else "已测档未达标"
    if first:
        status = "达标"
        h, e = first["hbm_tokens"], first["external_tokens"]
        selected = [first["gib"], pct(e, baseline), pct(h, TOKENS), pct(e, TOKENS-h), pct(e+h, TOKENS)]
        counters = [h, e, first["writes"], first["evictions"]]
    local = ref["hbm_tokens"]
    return start + [
        status, "抽样" if result["sampled"] else "逐档", len(candidates), result["candidate_count"],
        *selected, pct(local, TOKENS), pct(baseline, TOKENS-local), local, baseline,
        *counters, result["reason"], SETUP, RATES,
    ]


def tasks():
    return [(p.id, groups) for p in sorted(DIRECTORY.values(), key=lambda p: (p.record["family"], p.label.casefold()))
            for groups in (1, 32)]


def verify_row(row):
    """Check admission, infinite recovery, scan end and ratios without rerunning the simulator."""
    profile = DIRECTORY[row[2]]
    groups = int(row[4])
    limit = profile.record["max_position_embeddings"]
    if (len(row) != len(HEADER) or row[:2] != [profile.record["family"], profile.label]
            or int(row[3]) != limit or not row[22] or row[23:] != [SETUP, RATES]):
        raise ValueError("目录、假设或列数有误")
    status = row[5]
    invalid = "上下文超限" if limit < 131073 else None
    if not invalid:
        scenario = profile.scenario()
        precision = scenario["catalog"]
        block = decoder_bytes(profile, precision, 128)
        prompt = decoder_bytes(profile, precision, 131072)
        unit = block["kv"] + block["index"]
        states = [prompt["state"], prompt["window"]]
        # The next checkpoint is published while the previous one is still live.
        minimum = 1024 + 2 * sum((n + unit - 1) // unit for n in states)
        slots = (44 << 30) // unit - 1
        if slots < minimum:
            invalid = "HBM 预算不足"
    if invalid:
        if row[5:9] != [invalid, "未扫描", "0", "0"] or any(row[9:22]):
            raise ValueError("未准入场景应注明原因并留空所有测量值")
        return
    # 117964 shared tokens form 921 blocks or 28 recoverable chunks.
    def pages(size):
        return (size + 4095) // 4096

    total_pages = ((921 * groups + 103 * 128) * pages(unit)
                   + (28 * groups + 4 * 128) * sum(map(pages, states)))
    last_gib = -(-total_pages * 10 // (9 * 262144))
    checked, count = map(int, row[7:9])
    if (count != last_gib or not 1 <= checked <= count
            or row[6] != ("抽样" if checked < count else "逐档")):
        raise ValueError("扫描上限或实算档数有误")
    local, baseline = map(int, row[16:18])
    recovered = (28 * 4096 if any(states) else 921 * 128) * (128 - groups)
    # Each intervening group touches 1024 distinct blocks. Reverse release
    # keeps the initial blocks longest. Fixed checkpoints are not retained
    # locally at intermediate positions, and the final states are private.
    surviving = min(921, max(0, slots - 1024 * (groups - 1)))
    expected_local = 0 if any(states) else surviving * 128 * (128 - groups)
    if (local != expected_local or baseline != recovered - expected_local
            or row[14:16] != [pct(local, TOKENS), pct(baseline, TOKENS-local)]):
        raise ValueError("无限外池基准或命中率有误")
    if status != "达标":
        if (status != ("参照外池收益为零" if not baseline else "已测档未达标")
                or any(row[9:14] + row[18:22])):
            raise ValueError("未选档结果有误")
        return
    h, e, writes, evictions = map(int, row[18:22])
    if (not 1 <= int(row[9]) <= count or min(h, e, writes, evictions) < 0
            or h != expected_local or h + e > recovered
            or not baseline or e * 100 < baseline * 95
            or row[10:14] != [pct(e, baseline), pct(h, TOKENS), pct(e, TOKENS-h), pct(e+h, TOKENS)]):
        raise ValueError("入选档或收益有误")


def audit():
    if not OUTPUT.read_bytes().startswith(b"\xef\xbb\xbf"):
        raise ValueError("缺失 UTF-8 BOM")
    with OUTPUT.open(encoding="utf-8-sig", newline="") as stream:
        header, *rows = csv.reader(stream)
    if header != list(HEADER) or len(rows) != 174 or [(r[2], int(r[4])) for r in rows] != tasks():
        raise ValueError("表头或目录覆盖有误")
    for row in rows:
        try:
            verify_row(row)
        except ValueError as exc:
            raise ValueError(f"{row[:5]} {exc}") from exc
    print(f"已校验 {len(rows)} 行，实算 {sum(int(r[7]) for r in rows)} 档")
    print(dict(Counter(r[5] for r in rows)), dict(Counter(r[6] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--check", action="store_true", help="只校验现有结果，不重复回放")
    args = parser.parse_args()
    if PC90_WORKLOAD != {
        "input_len": 131072, "output_len": 1, "data_num": 128, "concurrency": 32, "request_rate": 0,
        "dataset_type": "prefix_cache", "repeat_rate": 0.9, "prefix_num": 1, "prefix_test": False,
    }:
        raise ValueError("PC90 原始负载已更改，请重新核对预设与计算口径")
    if not args.check:
        pending = tasks()
        results = {}
        print(datetime.now(), "启动回放", len(pending), flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {pool.submit(evaluate, task): task for task in pending}
            for job in as_completed(jobs):
                task = jobs[job]
                result = results[task] = job.result()
                print(datetime.now(), len(results), task, result[5:10], flush=True)
        with OUTPUT.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(HEADER)
            writer.writerows(results[task] for task in pending)
    audit()


if __name__ == "__main__":
    main()
