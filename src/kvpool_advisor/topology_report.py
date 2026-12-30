"""只读的 PC90 拓扑对照。仅使用已核对的 CSV 和固定的复算入口。"""

import csv
from itertools import product
from pathlib import Path


def scenario_path(groups, pp, nodes, mode):
    return f"/replay/q38-{groups}-bf16/pp{pp}/{nodes}/{mode}"


SCENARIOS = {
    scenario_path(g, p, n, mode): (f"/replay/q38-{g}-bf16", dict(pp=p, nodes=n, local_service_mode=mode))
    for g, p, n, mode in product(("1", "32"), ("1", "2"), ("1", "2"), ("standalone", "in_process"))
}
PAGES = {"/reports/pc90-topology/": "32", "/reports/pc90-topology/1": "1"}
DATA = Path(__file__).resolve().parents[2] / "examples/qwen38-pc90/v1.7.0/topology.csv"

_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f3f7f9;color:#173346;font:14px/1.55 system-ui,"Microsoft YaHei",sans-serif}
main{width:min(1180px,94%);margin:25px auto}header,nav,.meta{display:flex;align-items:center;flex-wrap:wrap}
header{justify-content:space-between;gap:10px}h1{font-size:25px;margin:4px 0}
p{margin:6px 0 14px;color:#516879}b,a{color:#07685e}a{text-decoration:none;font-weight:600}
a:hover{text-decoration:underline}nav{gap:5px}nav a{padding:7px 15px;border:1px solid #cadadf;border-radius:7px;background:white}
nav a[aria-current]{color:white;background:#08685f;border-color:#08685f}
.box{background:white;border-radius:12px;border:1px solid #d8e4ea;overflow:hidden}
.meta{padding:12px 16px;gap:8px 35px;background:#effaf7;border-bottom:1px solid #d8e4ea}
.meta strong{font-size:19px;padding-left:6px;color:#07685e}
.scroll{overflow-x:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:10px 12px}th{font-size:12px;color:#537081;background:#f8fafc}
:is(th,td):nth-child(-n+2){text-align:left}td{border-top:1px solid #eaf0f2}
tr:nth-child(2n+1) td{border-top-color:#ccdbe3}tr:hover td{background:#f1faf7}
.rec{background:#f5fbf9;color:#07685e;font-weight:650}
small{font-size:12px;color:#587387}footer{margin:16px 4px}footer p{margin:6px 0}
@media(max-width:800px){h1{font-size:21px}.meta{gap:6px 14px}.meta span{flex:1 1 125px}td,th{padding:9px}}
"""


def _row(row):
    pp, nodes, mode = row["pp"], row["nodes"], row["mode"]
    link = scenario_path(row["groups"], pp, nodes, mode)
    if link not in SCENARIOS:
        raise ValueError("未识别的拓扑组合")
    total = int(row["scored_tokens"])
    previous = (f'{int(row["previous_gib"])} / {100 * int(row["previous_hits"]) / total:.2f}%'
                if row["previous_gib"] else "—")
    return f"""<tr><td>TP4 × PP{pp} · {nodes} 台</td><td>{mode}</td>
        <td>{int(row["contributors_per_node"])}</td><td>{int(row["current_process_gib"])}</td>
        <td>{previous}</td><td>{int(row["first_gib"])}</td>
        <td class="rec">{int(row["recommended_gib"])}</td><td class="rec">{int(row["node_gib"])}</td>
        <td class="rec">{int(row["process_gib"])}</td><td><a href="{link}">复算 →</a></td></tr>"""


def comparison_page(groups):
    with DATA.open(encoding="utf8", newline="") as fp:
        rows = [r for r in csv.DictReader(fp) if r["groups"] == groups]
    active = "".join(f'<a href="{path}"' + (' aria-current="page"' if g == groups else '')
                     + f'>{g} 组前缀</a>' for path, g in PAGES.items())
    # 仅当八种部署共享同一组测量值时才合并展示。
    (current, hits, proposed, scored), = {(int(r["current_total_gib"]), int(r["current_hits"]),
                                          int(r["recommended_hits"]), int(r["scored_tokens"])) for r in rows}
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>PC90 · 每节点与每进程容量对照</title><style>{_STYLE}</style></head>
    <body><main><b>KV Pool　/　V1.7.0　/　MemCache 离线回放</b>
    <header><h1>同一外池，单机和双机怎么分配</h1><nav>{active}</nav></header>
    <p>Qwen3.8-Flash-Next · TP4 · BF16 递归状态 · 512 token / 块 · 128 条 × 131,072 token ·
    并发 32 · 先预热 {groups} 条 · 关闭 HBM 跨请求复用</p>
    <section class="box"><div class="meta"><span>当前全池<strong>{current} GiB</strong></span>
    <span>当前命中率<strong>{100 * hits / scored:.2f}%</strong></span><span>目标<strong>88%</strong></span>
    <span>建议档命中率<strong>{100 * proposed / scored:.2f}%</strong></span></div>
    <div class="scroll"><table aria-label="{groups} 组前缀的部署对照，容量单位 GiB">
    <thead><tr><th>推理并行与节点</th><th>部署方式</th><th>进程 / 台</th><th>当前 / 进程</th>
    <th>前一档 / 命中率</th><th>首个达标档</th><th>建议全池</th><th>每节点</th><th>每进程</th><th></th></tr></thead>
    <tbody>{''.join(_row(r) for r in rows)}</tbody></table></div></section>
    <footer><p><b>容量均为 GiB。</b>每进程按 1 GiB 递增。前一档是比首个达标档小一个注册步长的全池容量，横线表示已是最小正容量。</p>
    <p>独立部署每台 1 个 Provider，推理 Worker 贡献 0。融合部署由单 P 的 TP × PP 个 Worker 提供内存，尽量均分到各节点。</p>
    <p>点击「复算」可带入该行参数，点击「计算容量」才开始回放。PP2 需要核对空阶段占位和跨阶段复用。</p>
    <small>同一共享池按全局 LRU 近似，未模拟分片偏载和跨机路由。此表为固定负载回归结果，尚未实机校准。</small>
    </footer></main></body></html>"""
