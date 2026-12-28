"""Container entry point, called only by experiment.py inside a fresh case."""
from http.client import HTTPConnection, HTTPException
from importlib import metadata
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

NAME = "qwen3-8b-pc90"
MODEL = "/models/Qwen3-8B"
CASE = Path("/case")


def server(port):
    kv = dict(kv_connector="AscendStoreConnector", kv_role="kv_both",
              kv_connector_extra_config=dict(backend="memcache", lookup_rpc_port="0", use_layerwise=False))
    return ["vllm", "serve", MODEL, "--served-model-name", NAME,
            "--host", "127.0.0.1", "--port", str(port), "--dtype", "bfloat16",
            "--tensor-parallel-size", "1", "--data-parallel-size", "1",
            "--max-model-len", "16384", "--max-num-seqs", "32",
            "--max-num-batched-tokens", "8192", "--block-size", "128",
            "--kv-cache-memory-bytes", str(44 * 1024**3), "--no-enable-prefix-caching",
            "--enforce-eager", "--kv-transfer-config", json.dumps(kv)]


def environment():
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("MMC_"):
            del env[k]
    env.update(ASCEND_RT_VISIBLE_DEVICES="0", PYTHONHASHSEED="0",
               ASCEND_LOCAL_COMM_RES='{"version":"1.3"}',
               MMC_LOCAL_CONFIG_PATH="/case/mmc-local.conf", MMC_META_CONFIG_PATH="/case/mmc-meta.conf",
               VLLM_HOST_IP="127.0.0.1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1", PYTHONDONTWRITEBYTECODE="1",
               NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    return env


def check_alive(children):
    for name, child in children:
        if child.poll() is not None:
            raise RuntimeError(f"{name} 已退出 ({child.returncode})，请查 {name}.log")


def wait_service(port, path, timeout, children):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        check_alive(children)
        http = HTTPConnection("127.0.0.1", port, timeout=3)
        try:
            http.request("GET", path)
            response = http.getresponse()
            body = response.read()
            if response.status == 200:
                if path == "/v1/models" and NAME not in [m["id"] for m in json.loads(body)["data"]]:
                    raise RuntimeError("服务模型名与本实验不一致")
                check_alive(children)
                return
        except (OSError, HTTPException):
            pass
        finally:
            http.close()
        time.sleep(2)
    raise TimeoutError(f"等待 {port}{path} 超时，请查服务日志")


def main(argv):
    if Path.cwd() != CASE or not (CASE/"status.json").is_file():
        raise SystemExit("由 experiment.py 在独立容器中调用")
    status = json.loads((CASE/"status.json").read_text())
    port, groups = map(int, argv[:2])
    env = environment()
    children = []
    versions = {}
    for pkg in ("vllm", "vllm-ascend", "memcache-hybrid", "memfabric-hybrid", "torch", "torch-npu",
                "ais-bench-benchmark"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            versions[pkg] = None
    command = server(port+3)
    runtime = dict(packages=versions, server=command, requested_capacity_bytes=status["capacity_bytes"])
    (CASE/"runtime.json").write_text(json.dumps(runtime, indent=2))
    if "--envcheck" in argv:
        check = [sys.executable, "/vllm-workspace/vllm-ascend/examples/kvpool_envcheck/kvpool_envcheck.py",
                 "--hardware", "A5", "--backend", "memcache", "--managed-memory-mb",
                 str(status["capacity_gib"] * 1024), "--deployment-mode", "single-node",
                 "--link-type", "ub", "--output-dir", "/case/envcheck"]
        raise SystemExit(subprocess.run(check, env=env).returncode)
    native = "--aisbench" in argv
    text_env = dict(env, PORT=str(port+3), MMC_PORT=str(port+2),
                    AISBENCH_TOOLS="/opt/pc90/text-tools", AISBENCH_OUT="/case/aisbench",
                    AISBENCH_ROOT="/vllm-workspace/vllm-ascend/benchmark")
    wrapper = ["bash", "/opt/pc90/aisbench.sh"]
    if native:
        subprocess.run(wrapper + ["check"], env=text_env, check=True)

    def start(name, cmd):
        with (CASE/f"{name}.log").open("xb") as f:
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        children.append((name, proc))
        return proc

    def interrupt(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupt)
    try:
        start("metaservice", [sys.executable, "-u", "-c",
                              "from memcache_hybrid import MetaService; MetaService.main()"])
        wait_service(port+2, "/metrics", 90, children)
        start("vllm", command)
        wait_service(port+3, "/v1/models", 1200, children)
        # This mount message exists in some MMC versions. Avoid treating a
        # configured capacity as an observed mount on versions without it.
        logs = "\n".join((CASE/f"{name}.log").read_text(errors="replace") for name, _ in children)
        mounts = re.findall(r"Mount bm[^\n]*?\bcapacity\s*[:=]\s*(\d+)\b", logs, re.I)
        runtime["mount_bytes_seen"] = [int(x) for x in mounts]
        (CASE/"runtime.json").write_text(json.dumps(runtime, indent=2))
        if mounts and any(int(x) != status["capacity_bytes"] for x in mounts):
            raise RuntimeError("日志中的池挂载容量与预期不符，请核实 runtime.json 和服务日志")
        if not mounts:
            print("未解析到挂载容量，需核对 MetaService 日志和容量指标。", flush=True)
        client = [sys.executable, "-B", "/opt/pc90/client.py", "--port", str(port+3),
                  "--mmc-port", str(port+2), "--model", NAME, "--groups", str(groups),
                  "--out", "/case/clients", "--settle-seconds", "35"]
        if "--smoke" in argv:
            client.append("--smoke")
        check_alive(children)
        if native:
            subprocess.run(wrapper + ["run", str(groups)], env=text_env, check=True)
        else:
            subprocess.run(client, env=env, check=True)
        check_alive(children)
    finally:
        for _, child in reversed(children):
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
                except ProcessLookupError:
                    pass


if __name__ == "__main__":
    main(sys.argv[1:])
