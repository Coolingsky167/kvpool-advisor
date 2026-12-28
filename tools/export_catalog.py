"""Regenerate the Excel-compatible static decoder inventory with no network access.

From the repository root run python tools/export_catalog.py or add --check
to validate the committed CSV without changing it.
"""
from __future__ import annotations

import argparse
import csv
import io
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvpool_advisor.catalog import DIRECTORY, PRECISION_NAMES
from kvpool_advisor.planner import plan
from kvpool_advisor.workload import PC90_WORKLOAD

OUTPUT = ROOT / "examples" / "catalog-coverage.csv"
HEADER = (
    "系列", "型号", "目录 ID", "上下文上限（token）", "主干缓存架构", "默认 KV 精度",
    "默认索引精度", "默认递归精度", "参考站命中率模拟器收录", "128 token 键内 KV（B）",
    "128 token 键内索引（B）", "每个检查点延续状态（B）", "每个检查点滑窗快照（B）",
    "默认输入长度（token）", "默认单请求主干逻辑缓存（B）",
    "默认 32 条 4 组静态整池（GiB，未实测）",
    "PC90 1 组静态整池（GiB，未实测）", "PC90 32 组静态整池（GiB，未实测）",
    "PC90 适用性", "PC90 负载", "静态整批保留假设", "模型参数来源", "参数快照版本",
)
ASSUMPTIONS = (
    "仅主干，不含草稿层，前瞻 0，128 token 块，4096 token 固定切分，"
    "逐键 4 KiB 对齐，单实例，额外预留 10%，规划水线 90%，整 GiB 进位，"
    "目录默认负载为 32 条 4 组，并发 8，输出 1，重复率 0.9，冷起"
)


def pool_size(item):
    """Recount full blocks and periodic snapshots independently of policy.py."""
    report = plan(item)
    w = report["workload"]
    layout = report["layout"]
    length = w["input_len"]
    if (length % 4096 or w["repeat_rate"] != 0.9 or w["output_len"] != 1
            or item["alignment_bytes"] != 4096 or w["shared_source"] != "target"
            or report["model"].get("window_policy", "snapshot") != "snapshot"
            or w["request_rate"] or w["prefix_test"] or layout["block_size"] != 128
            or layout["hash_lookahead"] or report["deployment"]["mtp_steps"]
            or report["policy"]["chunk_budget"] != 4096 or report["policy"]["mode"] != "fixed"):
        raise ValueError(f"导出假设与当前预设不一致，请检查 {item['catalog']['id']}")

    def aligned(size):
        return (size + 4095) // 4096 * 4096

    def copies(interval):
        common = length * 9 // (10 * interval)
        return common * w["prefix_num"] + (length // interval - common) * w["data_num"]

    raw = report["model"]["decoder_bytes"]
    main, remainder = divmod(raw["kv"] + raw["index"], length // 128)
    allocated = copies(128) * aligned(main)
    # Flash-Next exports GDN and PLE tensor payloads. The raw index ring
    # and request token history are part of the decoder estimate only.
    state = raw["state"]
    if item["catalog"]["id"] == "qwen3.8-flash-next":
        state = 36 * (61440 + 48 * 128 * 128 * 4) + 2560 * 4 * 9 * 2
    allocated += copies(4096) * (aligned(state) + aligned(raw["window"]))
    gib = (allocated * 11 + 9 * 2**30 - 1) // (9 * 2**30)
    if (remainder or main != layout["full_key_bytes"] or allocated != report["allocation"]["allocated_bytes"]
            or gib != report["placements"]["selected"]["total_gib"]):
        raise ValueError(f"外池容量独立核算失败，型号 {item['catalog']['id']}")
    return report, gib


def row(profile):
    item = profile.scenario()
    w = item["workload"]
    if (w["data_num"], w["prefix_num"], w["concurrency"]) != (32, 4, 8):
        raise ValueError(f"{profile.id} 默认负载有变，请更新对应表头和负载说明")
    report, default_gib = pool_size(item)
    m, layout = report["model"], report["layout"]
    raw = m["decoder_bytes"]
    limit = profile.record["max_position_embeddings"]
    precision = [PRECISION_NAMES[m[k]] if k in m else "不适用" for k in ("kv", "index", "recurrent")]
    status = "可估算"
    if limit < 131073:
        pc90 = ["不可用", "不可用"]
        status = f"输入与输出合计 131073，超过上下文上限 {limit}，未截断"
    else:
        pc90 = []
        for groups in (1, 32):
            scenario = {**item, "workload": {**PC90_WORKLOAD, "prefix_num": groups}}
            _, gib = pool_size(scenario)
            pc90.append(gib)
        if pc90[0] > pc90[1]:
            raise ValueError(f"{profile.id} 前缀组增多后静态保留量异常下降")
    return [
        m["family"], profile.label, profile.id, limit, m["description"], *precision,
        "是" if m["reference_simulator"] else "否", layout["block_kv_bytes"], layout["block_index_bytes"],
        raw["state"], raw["window"], report["workload"]["input_len"], sum(raw.values()),
        default_gib, *pc90, status, "输入 131072，输出 1，128 条，并发 32，重复率 0.9，冷起",
        ASSUMPTIONS, m["source_url"], m["revision"],
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="核对已有文件，不写入")
    args = parser.parse_args()
    if (PC90_WORKLOAD["input_len"], PC90_WORKLOAD["data_num"], PC90_WORKLOAD["concurrency"]) != (131072, 128, 32):
        raise ValueError("PC90 预设有变，请重新核对上下文和负载说明")
    profiles = sorted(DIRECTORY.values(), key=lambda p: (p.record["family"], p.label.casefold()))
    rows = [row(profile) for profile in profiles]
    available = sum(r[18] == "可估算" for r in rows)
    if (len(rows) != 87 or len({r[2] for r in rows}) != len(rows) or available != 61
            or any(len(r) != len(HEADER) for r in rows)):
        raise ValueError("目录覆盖或列数已变化，请重新核对模型和 PC90 上下文限制")
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(HEADER)
    writer.writerows(rows)
    expected = buffer.getvalue().encode("utf-8-sig")
    if not args.check:
        OUTPUT.write_bytes(expected)
    if OUTPUT.read_bytes() != expected:
        raise ValueError("当前 CSV 与模型目录计算结果不一致")
    print(f"{OUTPUT.name} · {len(rows)} 个型号 · PC90 可估算 {available} 个，超出上下文 {len(rows)-available} 个")


if __name__ == "__main__":
    main()
