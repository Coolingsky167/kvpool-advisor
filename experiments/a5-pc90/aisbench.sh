#!/usr/bin/env bash
# Optional native text workload. See AISBENCH.md. Never starts a server.
set -euo pipefail
umask 077
case "${1:-check}" in
    check|--check) [[ $# -le 1 ]] || exit 2 ;;
    run)
        if [[ $# -ne 2 || ! ${2:-} =~ ^(1|32)$ ]]; then
            echo 'Usage: PORT=<port> MMC_PORT=<port> bash aisbench.sh run 1|32' >&2
            exit 2
        fi
        if [[ ! ${PORT:-} =~ ^[1-9][0-9]{0,4}$ || ! ${MMC_PORT:-} =~ ^[1-9][0-9]{0,4}$ ]] ||
           (( PORT > 65535 || MMC_PORT > 65535 || PORT == MMC_PORT )); then
            echo 'Set PORT and MMC_PORT to distinct local service ports (1..65535).' >&2
            exit 2
        fi ;;
    *) echo 'Usage: bash aisbench.sh [check|run 1|run 32]' >&2; exit 2 ;;
esac

export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}"
export AISBENCH_TOOLS="${AISBENCH_TOOLS:-$here/text-tools}"
if [[ -n ${AISBENCH_ROOT:-} ]]; then
    core_root=$(cd "$AISBENCH_ROOT" && pwd -P)
    [[ -f $core_root/ais_bench/__init__.py ]] || { echo 'Invalid AISBENCH_ROOT' >&2; exit 2; }
    export PYTHONPATH="$core_root${PYTHONPATH:+:$PYTHONPATH}"
fi

python3 - "${1:-check}" "${2:-}" <<'PY'
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import analyze
from client import snapshot

mode, groups = sys.argv[1:]
tools = Path(os.environ["AISBENCH_TOOLS"]).resolve()
model = Path("/models/Qwen3-8B")
files = ("aisbench_test.py", "generate_dataset.py", "data_picker.py", "default_api.py",
         "save_file.py", "cal_prefix_hit_rate.py", "GSM8K.jsonl")
missing = [str(tools / f) for f in files if not (tools / f).is_file()]
missing += [p for p in ("ais_bench", "requests", "pandas", "torch", "transformers")
            if find_spec(p) is None]
if not (model / "tokenizer_config.json").is_file():
    missing.append(str(model / "tokenizer_config.json"))
if missing:
    sys.exit("缺少以下文件或 Python 包，请参见 AISBENCH.md\n" + "\n".join(missing))

import ais_bench
import pandas
import requests
import torch
from ais_bench.benchmark.cli.main import main
from ais_bench.benchmark.models import VLLMCustomAPIChatStream
from transformers import AutoTokenizer

core = Path(ais_bench.__file__).resolve().parent
configs = core / "benchmark/configs"
for path in (configs / "datasets/gsm8k/gsm8k_gen_0_shot_cot_str_perf.py",
             configs / "models/vllm_api", configs / "summarizers/perf/default_perf.py"):
    if not path.exists():
        sys.exit(f"AISBench 核心配置缺失 {path}")
parser = (core / "benchmark/cli/argument_parser.py").read_text(encoding="utf-8")
source = (tools / "aisbench_test.py").read_text(encoding="utf-8")
call = "subprocess.run(ais_bench_cmd, shell=True, check=True)"
if ("--num-warmups" not in parser or "--num-warmups 0" not in source or call not in source
        or "ais_bench --models vllm_api_chat_temp" not in source):
    sys.exit("AISBench 接口或自动工具版本不匹配，请参见 AISBENCH.md")
AutoTokenizer.from_pretrained(str(model), local_files_only=True)
print(f"本地依赖检查通过，核心包 {core}，前缀工具 {tools}。未访问推理服务。", flush=True)
if mode != "run":
    sys.exit(0)

# The tool replaces two symlinks. Keep the benchmark package and corpus state private.
out = Path(os.getenv("AISBENCH_OUT", "/case/aisbench")).resolve()
case = json.loads((out.parent / "status.json").read_text(encoding="utf-8"))
if case["action"] != "aisbench" or int(groups) != case["groups"]:
    sys.exit("本次工作目录不是指定的 AISBench 实验")
out.mkdir(parents=True, exist_ok=True)
work = Path(tempfile.mkdtemp(prefix=f"g{groups}-", dir=out))
print(f"本次目录 {work}", flush=True)
os.chdir(work)
clients = work / "clients"
clients.mkdir()
for f in files:
    if f != "aisbench_test.py":
        shutil.copyfile(tools / f, f)
for name in ("benchmark", "configs", "tools", "third_party"):
    if (core / name).is_dir():
        shutil.copytree(core / name, work / "ais_bench" / name,
                        ignore=shutil.ignore_patterns("__pycache__", "vllm_api_chat_temp.py"))
shutil.copyfile(core / "__init__.py", "ais_bench/__init__.py")
config = dict(DATASET_PATH=str(work / "data"), WORK_PATH=str(work), MODEL_NAME="qwen3-8b-pc90",
              MODEL_PATH=str(model), HOST_IP="127.0.0.1", HOST_PORT=os.environ["PORT"],
              URL="", API_KEY="", POD_INFO=[], DEFAULT_PERFORMANCE_TEST="default_perf",
              OUTPUT_DIR="./outputs/default")
Path("config.py").write_text("".join(f"{k} = {v!r}\n" for k, v in config.items()), encoding="utf-8")

# Keep the native tool's two independent runs. Only its private copy gets a CLI
# adapter for metric snapshots and pipefail so tee cannot mask an upstream failure.
checked = 'subprocess.run(["bash", "-o", "pipefail", "-c", ais_bench_cmd], check=True)'
source = source.replace(call, checked).replace("ais_bench --models", "python3 pc90_cli.py --models")
Path("aisbench_test.py").write_text(source, encoding="utf-8")
os.environ["PYTHONPATH"] = str(work) + os.pathsep + os.getenv("PYTHONPATH", "")
os.environ["PC90_GROUPS"] = groups
Path("pc90_cli.py").write_text('''
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from client import snapshot

args = SimpleNamespace(out=Path("clients"), timeout=15, port=int(os.environ["PORT"]),
                       mmc_port=int(os.environ["MMC_PORT"]))
times = {"metrics_unix_ms": {}}
dataset = Path("ais_bench/datasets/gsm8k/test.jsonl").resolve(strict=True)
warmup = dataset.name.startswith("prefix-")
expected = int(os.environ["PC90_GROUPS"]) if warmup else 128
with dataset.open(encoding="utf-8") as f:
    if sum(1 for line in f if line.strip()) != expected:
        sys.exit("AISBench 数据集条数不符")
if warmup:
    snapshot(args, "before", times)
elif not (args.out / "warm.prom").is_file() or (args.out / "after.prom").exists():
    sys.exit("AISBench 阶段顺序不符")
proc = subprocess.run([sys.executable, "-m", "ais_bench.benchmark.cli.main", *sys.argv[1:]])
time.sleep(35)
label = "warm" if warmup else "after"
snapshot(args, label, times)
(args.out / (label + "-times.json")).write_text(json.dumps(times["metrics_unix_ms"]))
sys.exit(proc.returncode)
''', encoding="utf-8")
subprocess.run([sys.executable, "aisbench_test.py", "--input_len", "8192", "--output_len", "1",
                "--data_num", "128", "--concurrency", "32", "--request_rate", "0",
                "--dataset_type", "prefix_cache", "--repeat_rate", "0.9", "--seed", "1024",
                "--prefix_num", groups, "--prefix_test", "--dp", "1"], check=True)

result = dict(workload="aisbench_text", groups=int(groups), model=config["MODEL_NAME"],
              capacity_gib=case["capacity_gib"], settle_seconds=35, notes=[])
reports = sorted(Path("outputs/default").glob("**/performances/*/gsm8k.json"))
try:
    if len(reports) != 2:
        raise ValueError("未找到两份独立的 AISBench 阶段报告，请核对 outputs/default")
    before, warm, after = (analyze.snapshot(clients / (t + ".prom")) for t in ("before", "warm", "after"))
    for phase, expected, report, start, end in (
        ("warmup", int(groups), reports[0], before, warm),
        ("formal", 128, reports[1], warm, after),
    ):
        metrics = json.loads(report.read_text(encoding="utf-8"))
        for key, count in (("Total Requests", expected), ("Success Requests", expected), ("Failed Requests", 0)):
            values = metrics.get(key)
            if not isinstance(values, dict) or list(values.values()) != [count]:
                raise ValueError(f"{report} 中 {key} 应为 {count}，实际为 {values}")
        hits, queries = analyze.check_external(start, end, result["model"])
        local = analyze.delta(start.get(analyze.LOCAL), end.get(analyze.LOCAL), analyze.LOCAL)
        result[phase] = dict(succeeded=expected, failed=0, external_hits=hits, external_queries=queries,
                             external_rate=hits / queries, local_hits=local,
                             aisbench_total_input_tokens=metrics.get("Total Input Tokens"))
        if local is None or local:
            result["notes"].append(f"{phase} 的本地 HBM 命中计数缺失或非零")
        if phase == "warmup" and hits:
            result["notes"].append("预热期存在外池命中，请复核冷池和数据集")
    analyze.mmc_checks(clients, result, result["notes"], result["notes"])
    result["status"] = "review" if result["notes"] else "ok"
except (OSError, ValueError, TypeError, KeyError) as exc:
    result["status"] = "invalid"
    result["notes"].append(str(exc))
report_file = work / "text-report.json"
report_file.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"AISBench 文本报告 {report_file}，状态 {result['status']}")
if result["status"] == "invalid":
    sys.exit("。".join(result["notes"]))
formal = result["formal"]
print(f"正式阶段外池命中/查询 {formal['external_hits']}/{formal['external_queries']}，"
      f"命中率 {formal['external_rate']:.4%}")
PY
