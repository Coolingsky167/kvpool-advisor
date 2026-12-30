"""将部署拓扑和用户给定的全池容量换算成等容量进程的注册量。"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .capacity_config import capacity_defaults, number, public
from .deployment import pool_deployment


@dataclass(frozen=True)
class PoolTopology:
    nodes: int
    workers: int
    mode: str
    services: int
    source: str

    @property
    def automatic(self):
        return self.nodes if self.mode == "standalone" else self.workers

    @property
    def busiest(self):
        return (self.services + self.nodes - 1) // self.nodes

    def split(self, total):
        """进程尽量均匀分布。不能整除时分两组显示，不虚构平均节点。"""
        each = Fraction(str(total)) / self.services
        base, extra = divmod(self.services, self.nodes)
        groups = [
            dict(nodes=count, services_per_node=size, gib_per_node=public(size * each))
            for count, size in ((extra, base + 1), (self.nodes - extra, base)) if count
        ]
        return dict(total_gib=public(each * self.services), each_gib=public(each),
                    per_node_gib=None if extra else groups[0]["gib_per_node"],
                    node_groups=groups)

    def description(self, backend, capacity):
        current_gib = capacity["current_gib"]
        each = current_gib if isinstance(current_gib, Fraction) else number("current_gib", current_gib)
        current = self.split(each * self.services)
        step = number("step_gib", capacity["step_gib"])
        current["aligned"] = bool(step and each % step == 0)
        notes = []
        if self.services != self.automatic:
            notes.append(f"按指定的 {self.services} 个贡献进程估算，自动推算为 {self.automatic} 个。")
        if self.services % self.nodes:
            notes.append("按进程数尽量均分到各节点，预算按贡献进程最多的节点检查。")
        if self.mode == "in_process" and self.workers < self.nodes and self.source == "auto":
            notes.append("节点数超过单 P 的 Worker 数，部分节点没有贡献进程。")
        if capacity["host_gib"] is not None:
            # resolve_capacity 已将单机预算换算成等价全池上限，保留分数精度。
            current["per_node_budget_ok"] = each * self.services <= capacity["host_gib"]
            if not current["per_node_budget_ok"]:
                notes.append("当前配置超过单节点净预算，仅展示模拟值。")
        return {**pool_deployment(backend, self.mode), "nodes": self.nodes, "workers": self.workers,
                "services": self.services, "auto_services": self.automatic, "source": self.source,
                "current": current, "notes": notes}


def resolve_capacity(raw, deployment):
    """适配新旧输入。返回求解器参数、报告参数和物理拓扑，不改变场景原文。"""
    mode = deployment.get("local_service_mode", "standalone")
    nodes = deployment.get("nodes", 1)
    workers = deployment.get("tp", 1) * deployment.get("pp", 1)
    params = raw.copy()
    if "current_total_gib" in raw and "current_gib" in raw:
        raise ValueError("全池 current_total_gib 与每进程 current_gib 只能填写一个")
    # 老 JSON 的 current_gib 按每实例解释，缺省的实例数保持为 1。
    legacy = "current_gib" in raw and "nodes" not in deployment
    source = "manual" if "services" in raw else "legacy" if legacy else "auto"
    inferred = nodes if mode == "standalone" else workers
    n = params.setdefault("services", 1 if legacy else inferred)
    if type(n) is not int or n < 1:
        raise ValueError("贡献进程数（注册实例数 services）必须是正整数")
    topology = PoolTopology(nodes, workers, mode, n, source)
    if "current_total_gib" in params:
        params["current_gib"] = number("current_total_gib", params.pop("current_total_gib")) / n
    if "current_gib" not in params and (source == "auto" or "nodes" in deployment):
        params["current_gib"] = Fraction(capacity_defaults({})["current_gib"], n)
    params = capacity_defaults(params)
    # 兼容字段仍表示每进程容量。报告保留用户给的单节点预算。
    current = params["current_gib"]
    display = {**params, "current_gib": public(current) if isinstance(current, Fraction) else current}
    if params["host_gib"] is not None:
        # 同等注册时，最重节点的预算限制等价于下列全池上限。
        params["host_gib"] = number("host_gib", params["host_gib"]) * n / topology.busiest
    return params, display, topology


def attach_recommendation(report, topology):
    """只拆分选档器实际认可的推荐容量，不用首档或当前档替代推荐档。"""
    info = report["pool_deployment"]
    if topology.nodes > 1 and report["capacity"]["host_gib"] is not None:
        # 求解器按全池判断；对外给出单台主机的实际缺口。
        host = Fraction(str(report["capacity"]["host_gib"]))
        for placement in report["placements"].values():
            need = Fraction(str(placement["required_gib"])) * topology.busiest
            placement["host_shortfall_gib"] = public(max(Fraction(), need - host))
    info["recommendation"] = None
    if "replay" in report:
        summary = report["replay"]["capacity_overview"]
        if not summary["layout_ok"] or summary["verdict"] not in ("met", "explore"):
            return
        rec = summary.get("recommendation")
        total = rec["gib"] if rec else summary["focus_gib"]
    else:
        selected = report["placements"]["selected"]
        total = selected["total_gib"] if selected["feasible"] else None
    if total is not None:
        info["recommendation"] = topology.split(total)
