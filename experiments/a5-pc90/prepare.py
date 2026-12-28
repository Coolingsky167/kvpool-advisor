"""Freeze offline Advisor estimates for comparison. No model, HTTP or SSH access."""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def prepare(source):
    if not (source / "kvpool_advisor" / "planner.py").is_file():
        raise SystemExit("请在工具项目内执行，或用 --src 指定 kvpool-advisor/src")
    sys.path.insert(0, str(source))
    from kvpool_advisor.planner import plan
    from kvpool_advisor.web import defaults, scenario_from_form

    files = {}
    rows = []
    for groups in (1, 32):
        fields = defaults("qwen3-8b")
        fields.update(weight_format="BF16", kv_dtype="bf16", input_len="8192", output_len="1",
                      data_num="128", concurrency="32", request_rate="0", repeat_rate="0.9",
                      prefix_num=str(groups), prefix_test="true", dp="1", accounting="pool",
                      backend="memcache", local_service_mode="in_process", services="1",
                      scheduler="concurrent", hbm_enabled="false", hbm_gib="44",
                      high_pct="90", low_pct="80", current_gib="56", step_gib="1",
                      max_gib="56", external_target_pct="88", step_budget="8192")
        config = scenario_from_form(fields)
        config["deployment"].update(max_model_len=16384)
        config["workload"].update(seed=1024, dp=1)
        config["replay"].update(grid_mode="exact", min_gib=24)
        report = plan(config)
        replay = report["replay"]
        points = {int(p["gib"]): p for p in replay["points"]}
        if not set(range(24, 57)) <= points.keys():
            raise ValueError("预计需要 24 到 56 GiB 的逐档数据")
        if replay["reference"]["external_tokens"] != 128 * 7296:
            raise ValueError("无限容量命中与 57 个共享块不符，请检查输入")
        for size in range(24, 57):
            point = points[size]
            if point["hbm_tokens"] or point["external_tokens"] > 128 * 7296:
                raise ValueError("命中口径异常")
            rows.append([groups, size, point["external_tokens"], 128 * 8192,
                         point["external_tokens"] / (128 * 8192), point["writes"],
                         point["evictions"], point["failures"]])
        files[f"scenario-g{groups}.json"] = config
    for name, config in files.items():
        (HERE / name).write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (HERE / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow("groups capacity_gib predicted_hits predicted_queries predicted_rate "
                        "predicted_writes predicted_evictions predicted_failures".split())
        writer.writerows(rows)
    print(f"Prepared {len(rows)} offline predictions in {HERE} (Advisor {report['version']})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, default=HERE.parents[1] / "src")
    prepare(parser.parse_args().src.resolve())
