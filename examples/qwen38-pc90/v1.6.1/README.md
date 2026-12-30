# Flash-Next 物理键回归数据

输入取自 [concurrent.json](../concurrent.json)。[源码、公式和结果](../../../docs/review/v1.6.1-flash-next.md)说明版本、模型精度、边界与已知限制。全部为离线回放，容量单位 GiB。

打开[可交互的新旧版对照图](compare.html)，选择前缀组数、预热开关及 PP，移动容量滑块即可并排查看 TP1、TP2、TP4。图中内嵌以下两张配对表的计数，离线可用。

| 文件 | 如何读 |
| --- | --- |
| [v1.6.1-parallel.csv](../v1.6.1-parallel.csv) | 48 组后端、TP、PP、前缀组数和预热组合。`first_gib` 为首个模拟达标档，`sustained_gib` 为从该档至扫描结束均达标的最小值，空白表示没有达到 88%。`reference_hits` 与 `hits_*` 单位为 token。`index_copies` 指每层索引在所有主键中合计的份数。相比旧版 40 个组合，新增两种后端的 TP4 × PP2 |
| [memcache-before-after.csv](memcache-before-after.csv) | MemCache、PP1、TP1/2/4。`old_*` 为修改前 V1.6.0 源码快照的实际回放，`new_*` 为 V1.6.1。1 组每次独立扫描 1–12 GiB 并核对 128 GiB，32 组扫描 1–252 GiB。含预热开关，共 `(13 + 252) × 3 × 2 = 1590` 个配对测点 |
| [memcache-before-after-pp2.csv](memcache-before-after-pp2.csv) | PP2 下的相同 1,590 个配对测点。仅计算持层阶段的数据。TP1/2 需核对占位键，TP4 仅供模拟对照。详见[跨阶段查键条件](../../../docs/review/v1.6.1-flash-next.md#pp2-的补充对照) |
| [curves.csv](curves.csv) | TP1、PP1 双后端，1,332 个单实例容量测点。扫描终点按无限容量字节和高水位动态求得 |
| [deployments.csv](deployments.csv) | TP1、PP1 的 396 个部署结果，比较 1–4 个提供者、两种部署模式、目标与当前容量。`current_each_gib` 为单实例，`selected_total_gib` 为全池 |

配对表的 `tokens` 为正式输入，`hits` 为正式外池复用 token 数，`pct` 为百分数，`warmup_writes` 为预热写键数，`writes` 和 `evictions` 仅计正式阶段。`failures` 汇总两个阶段的失败次数，`meets_88` 取 1 表示满足模拟资源约束、没有写失败且按未舍入命中率达到 88%。`old_reference_bytes` 和 `new_reference_bytes` 分别记录新旧无限容量的峰值，TP4 × PP2 每键对齐使两者不同。

运行以下命令只做检查，不覆盖基线。第一条逐档重放 6,336 个测点，核对新版本的汇总、两张配对表的新列和两侧百分数。旧列及 [V1.6.0 汇总](../v1.6-parallel.csv)保留了修改前实算数据。第二条复算本目录的两张 TP1 部署表。指定 `--output` 可另存，新汇总传文件名，部署表传目录名。

```powershell
python -B -X utf8 tools/check_parallel.py --workers 4 --check
python -B -X utf8 tools/check_pc90_deployment.py --workers 4 --check
```
