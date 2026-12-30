"""将同一份容量分配结果用于本地网页、离线报告和命令行。"""

from html import escape

from .capacity_view import number


def _role(info):
    if info["mode"] == "standalone":
        return "Holder" if info["parameter"].startswith("--") else "Provider"
    return "Worker"


def _nodes(split):
    if split["per_node_gib"] is not None:
        return f'{number(split["per_node_gib"])} GiB'
    return "，".join(f'{g["nodes"]} 台 × {number(g["gib_per_node"])} GiB'
                    for g in split["node_groups"])


def _process_config(info):
    """仅为建议档输出示例。未对齐的当前值和未达标的参考点不能直接下发。"""
    rec = info.get("recommendation")
    if rec is None or not rec["each_gib"]:
        return []
    size = rec["each_gib"]
    key = info["parameter"]
    if key.endswith("global_segment_size"):
        amount = size * (1 << 30)
        if amount != int(amount):
            return ["请按实际注册粒度核对每进程的分段字节数。"]
        setting = f'{key}={int(amount)}'
        return ([f'每个 Holder 使用 {setting} 字节，推理进程的 global_segment_size=0。']
                if info["mode"] == "standalone" else [f'每个贡献进程使用 {setting} 字节。'])
    if size != int(size):
        return ["每进程建议值含小数。请先按实际传输协议设置注册步长，再核对对齐后的容量。"]
    lines = [f'ock.mmc.local_service.deployment_mode = {info["mode"]}',
             f'每个 {_role(info)} 设置 {key} = {int(size)}GB']
    if info["mode"] == "standalone":
        lines.append(f'推理 Worker 设置 {key} = 0GB，或仅在推理进程设置 MMC_LOCAL_SERVICE_DRAM_SIZE=0。')
    else:
        lines.append("仅计入贡献 DRAM 的 Worker。请检查环境变量是否覆盖配置文件。")
    lines.append("同池各进程的 max.dram.size 需一致，并能容纳最大的单进程注册量。")
    return lines


def topology_text(report):
    info = report["pool_deployment"]
    lines = []
    for label, key in (("当前", "current"), ("建议", "recommendation")):
        split = info.get(key)
        if split:
            lines.append(f'{label}全池 {number(split["total_gib"])} GiB，'
                         f'{info["nodes"]} 台，每节点 {_nodes(split)}，'
                         f'{info["services"]} 个贡献进程，每 {_role(info)} {number(split["each_gib"])} GiB。')
    return lines + _process_config(info)


def topology_panel(report):
    info = report.get("pool_deployment")
    if not info or "current" not in info:
        return ""
    groups = info["current"]["node_groups"]
    role = _role(info)
    count = "，".join(f'{g["nodes"]} 台 × 每台 {g["services_per_node"]} 个 {role}' for g in groups)
    source = {"auto": "自动推算", "manual": "手动指定", "legacy": "旧配置"}[info["source"]]
    rows = []
    for label, key in (("当前", "current"), ("建议", "recommendation")):
        split = info.get(key)
        if split:
            rows.append(f'<tr><th scope="row">{label}</th><td>{number(split["total_gib"])} GiB</td>'
                        f'<td>{_nodes(split)}</td><td>{number(split["each_gib"])} GiB</td></tr>')
    lines = _process_config(info)
    detail = ""
    if lines:
        values = "".join(f'<p>{escape(line)}</p>' for line in lines)
        detail = f'<details><summary>查看建议档的进程配置</summary>{values}</details>'
    return f"""<div class="topology">
      <div>{count} · {source}</div>
      <table aria-label="全池、节点与进程的 DRAM 分配">
        <thead><tr><th>容量</th><th>全池</th><th>每节点</th><th>每 {role}</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>{detail}
    </div>"""
