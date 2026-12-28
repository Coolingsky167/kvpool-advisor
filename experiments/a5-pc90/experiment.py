"""A5 / Qwen3-8B PC90. No arguments = print a plan without contacting Docker or any device."""
import argparse
import csv
import json
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = Path("/mnt/share/weight/Qwen3-8B")
# Existing A5 r290 includes AISBench and its dependencies as well as vLLM.
IMAGE = "sha256:ae32db32adab05f8daded90f30fbc8cdcb9346e918d7d15554c5c7b5da1bb06b"
MOUNTS = ("/usr/bin/urma_admin", "/lib/route.conf", "/etc/hccl_rootinfo.json", "/etc/hccn.conf",
          "/usr/local/sbin/npu-smi", "/usr/local/dcmi", "/usr/local/Ascend/driver")
MATRIX = [(1, 56), *((32, c) for c in (56, 48, 40, 36, 32, 24))]
BOUNDARY = [(32, c) for c in (46, 45, 44)]
GIB = 1024**3
DOCKER = ["docker", "--host", "unix:///var/run/docker.sock"]


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", nargs="?", default="plan",
                   choices=("plan", "preflight", "envcheck", "smoke", "matrix", "boundary", "case", "aisbench"))
    p.add_argument("--card", type=int, choices=range(8), help="已预约的物理 NPU ID")
    p.add_argument("--base-port", type=int, default=24660, help="连续五个本机端口的起点")
    p.add_argument("--groups", type=int, choices=(1, 32), help="case 或 aisbench 使用")
    p.add_argument("--gib", type=int, help="case 或 aisbench 使用，24 到 56 的整数")
    p.add_argument("--minutes", type=int, default=105, help="整次执行的时间上限，另留清理时间")
    p.add_argument("--execute", action="store_true", help="允许在已预约的卡上启动实验")
    a = p.parse_args(argv)
    if not 1025 <= a.base_port <= 65535 - 4 - 255 or a.minutes < 1:
        p.error("端口或时长超出范围")
    if a.action in ("case", "aisbench"):
        if not a.groups or a.gib is None or not 24 <= a.gib <= 56:
            p.error(f"{a.action} 需要 --groups 1|32 --gib 24..56")
    elif a.groups is not None or a.gib is not None:
        p.error("--groups 和 --gib 仅用于 case 或 aisbench")
    if a.execute and a.action in ("plan", "preflight"):
        p.error("计划和预检不接受 --execute")
    if (a.execute or a.action == "preflight") and a.card is None:
        p.error("请先预约，并明确指定 --card N")
    return a


def cases(a):
    if a.action in ("case", "aisbench"):
        return [(a.groups, a.gib)]
    if a.action in ("smoke", "envcheck"):
        return [(1, 56)]
    return BOUNDARY if a.action == "boundary" else MATRIX


def describe(a):
    with (ROOT / "predictions.csv").open(encoding="utf-8") as f:
        rates = {(int(r["groups"]), int(r["capacity_gib"])): float(r["predicted_rate"])
                 for r in csv.DictReader(f)}
    print("Qwen3-8B BF16 | MemCache in_process | 单卡 TP1 | 仅外池复用 | PC90 8192+1")
    print(f"端口 {a.base_port}..{a.base_port+4}，物理卡 {a.card if a.card is not None else '未指定'}")
    for g, c in cases(a):
        rate = {"envcheck": "官方容器环境检查，不启动模型", "smoke": "仅检查冷写和复用",
                "aisbench": "原生 AISBench 文本对照，单独统计"}.get(a.action, f"离线预测 {rates[g,c]:.4%}")
        print(f"  g{g}-{c:03d}GiB  {rate}")
    if not a.execute and a.action != "preflight":
        print("仅展示计划，未访问设备或启动服务。")


def output(*cmd):
    return subprocess.check_output(cmd, text=True, timeout=25).strip()


def assert_idle(smi, card):
    healthy = re.search(rf"(?m)^\|\s*{card}\s*(?:\|\s*)?Ascend950DT\s*\|\s*OK\s*\|", smi)
    idle = re.search(rf"No running processes found in NPU\s+{card}\b", smi)
    occupied = re.search(rf"(?m)^\|\s*{card}\s*\|\s*\d+\s*\|", smi)
    if not healthy or not idle or occupied:
        raise RuntimeError(f"NPU {card} 被占用、非健康状态或无法确认空闲，已停止。请核对 npu-smi info。")


def devices(card):
    paths = [Path(f"/dev/davinci{card}"), Path("/dev/davinci_manager"), Path("/dev/hisi_hdc")]
    for folder in ("/dev/uburma", "/dev/ummu"):
        chars = sorted(p for p in Path(folder).iterdir() if p.is_char_device())
        if not chars:
            raise RuntimeError(f"缺少通信设备 {folder}")
        paths.extend(chars)
    if not all(p.is_char_device() for p in paths):
        raise RuntimeError("缺少 NPU 设备节点")
    return list(map(str, paths))


def preflight(a):
    if os.environ.get("DOCKER_CONTEXT") or os.environ.get("DOCKER_HOST") not in (
            None, "", "unix:///var/run/docker.sock"):
        raise RuntimeError("请清除 Docker 远端或 context 覆盖，仅允许 A5 本机 Docker")
    files = ["inside.py", "client.py", "analyze.py", "predictions.csv"]
    if a.action == "aisbench":
        files += ["aisbench.sh", "text-tools/aisbench_test.py", "text-tools/GSM8K.jsonl"]
    for file in files:
        if not (ROOT/file).is_file():
            raise FileNotFoundError(file)
    if output(*DOCKER, "image", "inspect", "--format", "{{.Id}}", IMAGE) != IMAGE:
        raise RuntimeError("固定镜像未找到，不自动拉取")
    for path in MOUNTS:
        if not Path(path).exists():
            raise FileNotFoundError(path)
    expected = dict(model_type="qwen3", num_hidden_layers=36, num_key_value_heads=8,
                    head_dim=128, num_attention_heads=32)
    model = json.loads((MODEL / "config.json").read_text())
    if any(model.get(k) != v for k, v in expected.items()) or model["max_position_embeddings"] < 16384:
        raise RuntimeError("模型与 Qwen3-8B 场景不一致")
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    if not index or not all((MODEL / p).is_file() for p in {*index.values(), "tokenizer.json"}):
        raise RuntimeError("分片权重或 tokenizer 文件缺失")
    if shutil.disk_usage(ROOT).free < 2 * GIB:
        raise RuntimeError("实验目录可用空间低于 2 GiB")
    available_kib = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
    if available_kib < 80 * 1024**2:
        raise RuntimeError("主机当前可用内存低于计划预留的 80 GiB")
    for port in range(a.base_port, a.base_port + 5):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(("127.0.0.1", port))
    devs = devices(a.card)
    assert_idle(output("/usr/local/sbin/npu-smi", "info"), a.card)
    print(f"预检通过，NPU {a.card} 当前未列出运行中进程。预约状态需在平台确认。", flush=True)
    return devs


def write_configs(folder, port, size):
    common = f"ock.mmc.meta_service_url = tcp://127.0.0.1:{port}\nock.mmc.log_level = info\n"
    (folder / "mmc-meta.conf").write_text(common + (
        f"ock.mmc.meta_service.config_store_url = tcp://127.0.0.1:{port+1}\n"
        f"ock.mmc.meta_service.metrics_url = http://127.0.0.1:{port+2}\n"
        "ock.mmc.evict_threshold_high = 90\nock.mmc.evict_threshold_low = 80\n"))
    (folder / "mmc-local.conf").write_text(common + (
        f"ock.mmc.local_service.config_store_url = tcp://127.0.0.1:{port+1}\n"
        f"ock.mmc.local_service.hcom_url = tcp://127.0.0.1:{port+4}\n"
        "ock.mmc.local_service.world_size = 256\n"
        "ock.mmc.local_service.protocol = device_urma\n"
        "ock.mmc.local_service.deployment_mode = in_process\n"
        f"ock.mmc.local_service.dram.size = {size}GB\n"
        "ock.mmc.local_service.max.dram.size = 1TB\n"
        "ock.mmc.local_service.storage.enabled = false\n"))


def docker_command(a, folder, name, devs, groups):
    cmd = [*DOCKER, "run", "--rm", "--init", "--pull=never", "--name", name,
           "--label", f"pc90.run={name}", "--network=host", "--shm-size=8g",
           "--ulimit", "memlock=-1:-1", "--cap-add=IPC_LOCK", "--user", "0:0",
           "--log-driver=none", "--workdir", "/case"]
    for dev in devs:
        cmd += ["--device", dev]
    for path in MOUNTS:
        cmd += ["--mount", f"type=bind,src={path},dst={path},readonly"]
    files = ["inside.py", "client.py"]
    if a.action == "aisbench":
        files += ["aisbench.sh", "analyze.py", "text-tools"]
    for file in files:
        cmd += ["--mount", f"type=bind,src={ROOT/file},dst=/opt/pc90/{file},readonly"]
    cmd += ["--mount", f"type=bind,src={MODEL},dst=/models/Qwen3-8B,readonly",
            "--mount", f"type=bind,src={folder},dst=/case",
            IMAGE, "python3", "-B", "/opt/pc90/inside.py", str(a.base_port), str(groups)]
    if a.action in ("smoke", "aisbench", "envcheck"):
        cmd.append("--" + a.action)
    return cmd


def stop_own(name):
    # Only stop the container whose random name and label both match this run.
    ids = output(*DOCKER, "ps", "-q", "--no-trunc", "--filter", f"label=pc90.run={name}",
                 "--filter", f"name=^/{name}$").splitlines()
    if len(ids) == 1 and re.fullmatch("[a-f0-9]{64}", ids[0]):
        subprocess.run([*DOCKER, "stop", "-t", "12", ids[0]], check=True, timeout=35)


def run_one(a, run, groups, size, deadline):
    folder = run / f"g{groups}-{size:03d}GiB"
    folder.mkdir()
    write_configs(folder, a.base_port, size)
    name = f"kvpool-pc90-{secrets.token_hex(8)}"
    manifest = dict(name=name, card=a.card, groups=groups, capacity_gib=size,
                    capacity_bytes=size*GIB, action=a.action, command=None,
                    start=datetime.now().astimezone().isoformat(), exit_code=None)
    status = folder / "status.json"

    def record():
        status.write_text(json.dumps(manifest, indent=2) + "\n")

    record()
    started = False
    try:
        devs = preflight(a)
        cmd = docker_command(a, folder, name, devs, groups)
        manifest["command"] = cmd
        record()
        remain = deadline - time.monotonic()
        if remain <= 90:
            raise TimeoutError("剩余时间不足，不再启动新档位")
        with (folder / "container.log").open("x") as log:
            print(f"开始 {folder.name}，容器 {name}", flush=True)
            started = True
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=remain)
        manifest["exit_code"] = result.returncode
        result.check_returncode()
    except BaseException as exc:
        manifest["error"] = str(exc)
        if manifest["exit_code"] is None:
            manifest["exit_code"] = 124 if isinstance(exc, (subprocess.TimeoutExpired, TimeoutError)) else 1
        if started:
            stop_own(name)
        raise
    finally:
        manifest["end"] = datetime.now().astimezone().isoformat()
        record()


def execute(a):
    import fcntl
    os.umask(0o077)

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGHUP, interrupt)
    deadline = time.monotonic() + 60 * a.minutes
    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    with (runs / ".active.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run = runs / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{a.action}-{secrets.token_hex(3)}")
        run.mkdir()
        print(run, flush=True)
        for file in ("predictions.csv", "scenario-g1.json", "scenario-g32.json", "SHA256SUMS"):
            if (ROOT / file).is_file():
                shutil.copyfile(ROOT / file, run / file)
        (run / "plan.json").write_text(json.dumps(dict(arguments=vars(a), cases=cases(a)), indent=2))
        analyze = [sys.executable, "-B", str(ROOT/"analyze.py"), "--run", str(run),
                   "--predictions", str(run/"predictions.csv")]
        if a.action in ("aisbench", "envcheck"):
            run_one(a, run, *cases(a)[0], deadline)
            print(f"独立报告目录 {run}，未加入精确 token 的对照表。")
            return
        for i, (groups, size) in enumerate(cases(a)):
            if i:
                time.sleep(6)
            try:
                run_one(a, run, groups, size, deadline)
            except BaseException:
                subprocess.run(analyze, check=False)
                raise
            if subprocess.run(analyze).returncode:
                raise RuntimeError(f"本档指标未通过核对，已暂停后续档位，见 {run}/comparison.md")
        print(f"结果见 {run}/comparison.md")


def main(argv=None):
    a = parse(argv)
    describe(a)
    if a.action == "preflight":
        preflight(a)
    elif a.execute:
        execute(a)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("已中断，请查看本次目录的 status.json")
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        sys.exit(f"停止执行，{error}")
