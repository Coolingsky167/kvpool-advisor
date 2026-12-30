# KV Pool 容量规划工具

给定模型、负载、并行度和命中目标，估算 **整个共享池需要多少 DRAM、每台机器预留多少、每个进程注册多少**。V1.7.0 直接输入全池总量，切换 `standalone` 和 `in_process` 时这笔总量保持不变。支持 MemCache 和 Mooncake Store 纯 DRAM 回放，尚未完成 A5 实机校准。

[图解使用步骤](#图解使用步骤) · [使用说明](docs/usage.md) · [V1.7 两组 PC90 部署验证](examples/qwen38-pc90/v1.7.0/README.md) · [V1.6.2 两组 PC90 数据](examples/qwen38-pc90/v1.6.2/README.md) · [并行与块长核对](docs/review/v1.6.2-pp.md) · [双后端回归](examples/qwen38-pc90/v1.6.1/README.md) · [开发交接与回归检查](AGENTS.md) · [后续计划](docs/roadmap.md)

## 从仓库启动

使用有仓库读取权限的 GitHub 账号和 Python 3.10+。内置样本、合成负载和 token ID 轨迹只需标准库，无需模型权重或 NPU。导入问题正文另需本机 R1 分词器，见[导入说明](docs/usage.md#导入真实请求)。

```powershell
git clone https://github.com/Coolingsky167/kvpool-advisor.git
cd kvpool-advisor
python run.py web --port 61120 --open
```

浏览器访问 [本地页面](http://127.0.0.1:61120/)。如端口已占用，省略 `--port 61120` 可自动选择空闲端口。Windows 也可双击 [start.cmd](start.cmd)。停止本地服务按 Ctrl+C。

## 图解使用步骤

### 1. 选择负载和部署参数

启动服务后，打开 [32 组 PC90 预填场景](http://127.0.0.1:61120/replay/q38-32-bf16)。如果使用自动分配的端口，请把链接中的 `61120` 换成终端显示的端口。也可以从首页按下表填写。

| 页面位置 | 本例设置 |
| --- | --- |
| 模型与精度 | Qwen3.8-Flash-Next，KV、索引和递归状态都选 BF16 / FP16 |
| 请求负载 | AISBench 合成负载，PC90 · 32 组，输入 131,072，输出 1，128 条请求，并发 32。开启前缀预热，每组 1 条 |
| 推理部署 | TP4 × PP1，外池块长选自动推算，单步预算 8,192 token，单卡 HBM 工作预算 44 GiB |
| 容量规划目标下的外池配置 | 外池 DRAM 总量填 200 GiB，物理节点数填 1，独立部署 standalone，贡献进程数留空 |
| 容量规划目标 | MemCache 部署估算，单 P 跟随负载，关闭 HBM 跨请求复用，外池命中目标填 88 |

确认右侧「当前负载」显示 **32 组前缀、并发 32、额外预热 32 条**，点击 **计算容量**。修改模型或负载后需要重新点击。只改命中目标会复用已有测点。

![单机 TP4 × PP1 时直接在主计算区输入 200 GiB，总量由一个 Provider 提供](docs/images/v1.7.0/01-start.jpg)

### 2. 看单机需要配置多少

在 `standalone` 模式下，先看「当前 200 GiB」和「建议外池 DRAM 总量」。本例两档的外池命中率都是 **89.84%**。展开 **查看建议档的进程配置**。独立提供内存的进程（Provider）注册 168 GiB，推理进程（Worker）注册 0 GiB。这些数字只计入外池注册量，主机还需为系统和推理框架预留内存。

![单机 TP4 × PP1，当前 200 GiB，建议 168 GiB，独立 Provider 注册 168GB，推理 Worker 注册 0GB](docs/images/v1.7.0/06-standalone.jpg)

向下滚动到「容量与命中率」。图中首个达标样本为 **165 GiB**。工具按 8 GiB 向上取整，并重新回放了 **168 GiB**，确认命中率没有下降。展开 **逐档明细** 可检查驱逐和写入失败。

![V1.7 单机容量曲线，虚线标出 88% 目标和 89.84% 理论上限，右侧标出 165 GiB 和 168 GiB](docs/images/v1.7.0/05-curve.jpg)

网页默认抽样。要核对更小一档，展开「计算高级设置」，选择「区间逐档」，填 164–168 GiB、步长 1 GiB，保留当前容量 200 GiB 再计算。

| 对比项 | 外池 DRAM 总量 | 模拟命中率 |
| --- | ---: | ---: |
| 当前配置 | 200 GiB | 89.84% |
| 取整后重新回放的建议档 | **168 GiB** | 89.84% |
| 按 1 GiB 逐档扫描，首次达到 88% | 165 GiB | 89.84% |
| 再小一档 | 164 GiB | 87.74% |

PC90 表示共享前缀占输入的 90%。每条请求可恢复 230 个完整块，最多复用 230 × 512 ÷ 131,072 = **89.84375%**。实机反馈仅覆盖 TP4 × PP1 独立部署，200 G 时命中率接近 90%。更小容量的结果来自[离线回放](examples/qwen38-pc90/v1.7.0/README.md)，仍待实机验证。

### 3. 切换到双机，读懂每节点和每进程容量

打开 [TP4 × PP2 双机融合部署](http://127.0.0.1:61120/replay/q38-32-bf16/pp2/2/in_process)。在「内存提供方式」中切换 `standalone` 和 `in_process`。**200 GiB 始终是全池容量**，两台机器各分 100 GiB。独立部署时每台 1 个 Provider 贡献 100 GiB。融合部署时每台 4 个 Worker，每个贡献 25 GiB。

![双机 TP4 × PP2，当前 200 GiB 分给两台机器，每台 100 GiB，每个 Worker 25 GiB](docs/images/v1.7.0/02-pool.jpg)

选回 `in_process` 后点击 **计算容量**。在结果表中对照「当前」和「建议」，再展开 **查看建议档的进程配置**。本例中每个 Worker 设置 `ock.mmc.local_service.dram.size = 21GB`，每台 4 × 21 = 84 GiB，全池 2 × 84 = **168 GiB**。使用 PP2 前还需核对连接器能否跨阶段发布和恢复 PLE 状态及占位键。

![双机融合部署的当前容量和建议容量，建议每节点 84 GiB、每个 Worker 21 GiB](docs/images/v1.7.0/03-distribution.jpg)

### 4. 对比两组 PC90 和八种部署

打开 [V1.7 部署对照页](http://127.0.0.1:61120/reports/pc90-topology/)，在右上角切换 32 组或 1 组前缀。页面读取仓库中 [16 个组合的回归数据](examples/qwen38-pc90/v1.7.0/topology.csv)。点击一行的「复算」会带入参数，再点击「计算容量」即可重新回放。

![32 组预热时八种部署的前一档、首个达标档、建议总量和节点、进程分配](docs/images/v1.7.0/04-compare.jpg)

- **32 组**　目标 88% 时，标准顺序下八种部署的建议总量均为 **168 GiB**。TP4 × PP2 双机融合部署另测了 32 种请求顺序，168 GiB 命中 88.44%–89.84%，184 GiB 在这些顺序下均为 89.84%。
- **1 组**　单机 TP4 × PP1 独立部署建议 **5 GiB**。双机 TP4 × PP2 融合部署建议 **8 GiB**，每台 4 GiB、每个 Worker 1 GiB。[查看逐档结果和部署约束](examples/qwen38-pc90/v1.7.0/README.md)

需要比较 TP1、TP2、TP4 时，可打开 [V1.6.2 的 TP 与 PP 单实例对照页](http://127.0.0.1:61120/reports/pc90-pp/)，选择 **BF16 · 自动块长 → 32 组前缀 → 开启预热**。该页保留[历史基线](examples/qwen38-pc90/v1.6.2/README.md)。两个对照页都需要从仓库根目录启动服务。

## 换成四个贡献实例和固定块长

下例保留同一负载，改用 TP1 × PP1、FP32 递归状态和固定块长 1,792。这里手动指定四个贡献进程，模拟另有进程提供内存，每个进程各提供 32 GiB，目标为外池命中率 88%，在总容量 190–212 GiB 内逐档扫描。比较两个后端时只改 `--backend`。

```powershell
python run.py replay --model qwen3.8-flash-next --scheduler concurrent --no-hbm --hbm-gib 44 --prefix-num 32 --prefix-test --local-service-mode in_process --services 4 --current-total-gib 128 --backend memcache --external-target-pct 88 --min-gib 190 --max-gib 212 --grid-mode exact
```

| 后端 | 当前总量 | 达标总量 | 每实例 | 达标档外池命中率 |
| --- | ---: | ---: | ---: | ---: |
| MemCache，水位 90% / 80% | 128 GiB | **208 GiB** | 52 GiB | 88.87% |
| Mooncake Store，高水位 90%，基础驱逐比例 5% | 128 GiB | **196 GiB** | 49 GiB | 88.87% |

将 `--backend memcache` 改为 `--backend mooncake` 可复算第二行。这里的 90% 是共享前缀比例。按完整块恢复后，每条正式请求最多复用 65 × 1,792 个 token，除以 131,072 得到 88.8671875%。这组负载即使增加 DRAM 也达不到严格的 90% 命中。后端默认值会影响结果，详见[逐档对照](docs/review/v1.5-deployment.md)。

## 模型与适用范围

[静态容量表](examples/catalog-coverage.csv) · [V1.2 目录回放归档](examples/catalog-pc90-replay.csv) · [多模型计算口径](docs/model-catalog.md) · [目录验收](docs/review/v1.2-validation.md) · [DeepSeek-V3.2 长输入报告](examples/deepseek-v32-pc90.html)

目录覆盖参考站的 82 个主预设和 5 个别名，按 13 类主干缓存结构计算。评估实际 MemCache 部署前，请核对写入范围、检查点与 HBM 预算。原 A5 示例单独保留，含 MTP 和专用块长，和目录中的同名模型配置不同。

## 用两组 PC90 评估容量

[V1.7 部署对照页](http://127.0.0.1:61120/reports/pc90-topology/) · [单实例 TP 与 PP 历史对照页](http://127.0.0.1:61120/reports/pc90-pp/) · [历史离线版](examples/qwen38-pc90/v1.6.2/compare.html) · [自动块长逐档数据](examples/qwen38-pc90/v1.6.2/bf16-curve.csv) · [固定块长新旧结果](examples/qwen38-pc90/v1.6.2/parallel.csv)

**对比前缀组数**　分别打开 [1 组预热](http://127.0.0.1:61120/replay/q38-1-bf16) 和 [32 组预热](http://127.0.0.1:61120/replay/q38-32-bf16)。两组都用 TP4 × PP1、单机独立部署、BF16 自动块长和 200 GiB 当前总量。1 组的 128 条请求共享同一前缀，32 组时每个前缀只在正式请求中出现 4 次。两组命中上限相同，目标 88% 的建议总量分别为 **5 GiB** 和 **168 GiB**。

**覆盖范围**　在「推理部署」配置 TP 和 PP，默认均为 1。贡献进程数由部署方式推算，也可手动覆盖。展开「分片估算」可核对写入者、键字节和 HBM 槽。Flash-Next 每个检查点包含三组 GDN 和一组 PLE，压缩索引随主 KV 写入。

**PP2 兼容性**　PLE 只在第一阶段有张量。MemCache 逐层查键覆盖全部阶段。按支持全局分组的路径，为空阶段独立计入占位键、分配与驱逐。TP4 × PP2 每个检查点按 4 个 PLE 状态键和 4 个占位键计算。部署版本若无法提交或查回占位键，扩容无法修复缺键。[源码、条件与两组结果](docs/review/v1.6.2-pp.md)

**固定基线**　GDN 递归状态 FP32、块长 1,792。在同一份预热 PC90 负载、PP1、HBM 跨请求复用关闭、单个贡献实例、目标 88% 时，首个达标档如下。三种 TP 在达标档均命中 88.8671875%。

| 场景 | TP1 | TP2 | TP4 |
| --- | ---: | ---: | ---: |
| 1 组，MemCache 或 Mooncake | 6 GiB | 6 GiB | 6 GiB |
| 32 组，MemCache | 205 GiB | 208 GiB | 207 GiB |
| 32 组，Mooncake | 193 GiB | 197 GiB | 198 GiB |

选择外池后端 MemCache 或 Mooncake Store，填写外池 DRAM 总量、物理节点数和内存提供方式。贡献进程数默认自动推导，可在高级配置中覆盖。首屏区分首个达标档和建议试配量。MemCache 全池首档 ≥ 128 GiB 时按 8 GiB 向上取整，再对齐实例注册步长。只有已回放且命中率未下降的合法档才可替换首档。[逐档曲线](examples/qwen38-pc90/v1.6.1/curves.csv) · [396 组部署结果](examples/qwen38-pc90/v1.6.1/deployments.csv)

**首页、模型目录和预设默认采用「MemCache 部署估算」与「单 P · 跟随负载」。** 在请求负载中填一次并发数即可。若粘贴 AISBench 命令，命令中的 `--concurrency` 优先。正式请求的并发窗口为请求数和并发数中的较小值。填 32 时最多有 32 条请求在途，含排队中的请求。每轮能推进几条受调度预算和 HBM 工作空间限制。填 1 时也保留单 P 调度和写入时序。

点击 **计算容量** 后，调度图显示正式请求的并发窗口、每轮最多推进的请求条数和逐轮分配。展开「MemCache 驱逐过程」可查看每轮的触发占用率、注册键数、目标键数、实际释放量和剩余占用。要对比相同后端下的串行结果，请选「串行回放 · 仅作对照」。需要静态容量时可切换到「整批完整保留」。

**先看结果页第一行。** 左侧给出外池 DRAM 总量，中间是对应命中率，右侧对照当前容量。单实例 MemCache、TP1、步长 1 GiB 下，32 组预热示例在 128 GiB 时命中率为 0%，205 GiB 首次达到 88.8671875%，建议 208 GiB。四个等容量实例无法按整 GiB 均分 205 GiB，重新评估得到 4 × 52 GiB。目标填 90% 会提示不可达。逐档扫描时，单实例目标 85% 在 198 GiB 首次达标，命中 86.05%，从该档起至 244 GiB 连续达标。

[V1.6.1 交互对照图](examples/qwen38-pc90/v1.6.1/compare.html) · [逐档对照](examples/qwen38-pc90/v1.6.1/memcache-before-after.csv) · [历史单 P 报告](examples/qwen38-pc90/concurrent-32.html) · [V1.2 与 V1.3 交互对照](examples/qwen38-pc90/compare.html) · [驱逐算法](docs/review/v1.3-memcache.md)

从「场景参数」下的「模型与精度」选择模型，再到「请求负载」选 **PC90 · 1 组** 或 **PC90 · 32 组**。默认 128 条 × 131,072 输入 token，输出 1，并发 32，速率 0，重复率 0.9，关闭前缀预热。切换模型和规划目标保留命令、输入参数和所选轨迹。

- **快速估算**　选「AISBench 合成负载」，展开「AISBench 命令」粘贴参数。命令优先于手填值，保留原文，清空后可手动修改。命令只解析，不执行。`--seed` 只作记录，按组轮转、组内相同前缀和独立后缀估算。
- **真实数据集**　在「负载来源」选择 R1 两组 PC90 的原始正文或聊天模板轨迹、Mooncake 或本机导入的轨迹。展开「导入本地 JSONL」可以读入问题文本、逐条 token ID 或前缀块标识。导入与切换不会执行回放，点击 **计算容量** 后才会运行。

[R1 复核记录](docs/review/r1-pc90-aisbench.md) · [导入格式与本地存储](docs/usage.md#导入真实请求) · [逐档对比](examples/r1-pc90-aisbench/compare.csv)

**额外前缀预热**　手填时可打开「AISBench 前缀预热」，或在命令中加 `--prefix_test`。每组额外发送 `--dp` 条只含共享前缀的请求，默认为 1 条。缓存内容延续到正式请求，命中率只计正式请求。导入数据集时按原始顺序回放。

```powershell
python run.py replay --model deepseek-r1 --kv-dtype fp8_int8 --no-hbm --grid-mode auto --external-target-pct 50 --aisbench "--input_len 131072 --output_len 1 --data_num 128 --concurrency 32 --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.9 --seed 1024 --prefix_num 32"
python run.py replay --model deepseek-r1 --kv-dtype fp8_int8 --no-hbm --grid-mode auto --external-target-pct 50 --dataset-trace r1_chat_1
python run.py replay --model deepseek-r1 --kv-dtype fp8_int8 --no-hbm --grid-mode auto --external-target-pct 50 --dataset-trace r1_chat_32
```

## HBM 与外池回放

MemCache 部署估算考虑检查点、内存对齐和驱逐水位。开启「HBM 跨请求复用」时先查本地，外池命中率按本地未命中的 token 计算。关闭后直接查外池，分母为全部计分输入。单 P 并发回放仍需要 HBM 工作空间。命令行可用 `--no-hbm` 关闭跨请求复用。

在「请求负载」中点击 **导出请求轨迹** 可保存 JSONL。导出不触发回放，文件只保存在本机。

下表沿用固定基线，GDN 递归状态 FP32、块长 1,792、单步预算 8,192。复算下表时，选择「单 P · 跟随负载」，并发填 32，关闭 HBM 跨请求复用。分别切换前缀组数和「AISBench 前缀预热」来比较四组场景。历史 JSON 保留原参数，实际保存频率仍需校准。详见[写入路径](docs/review/qwen38-memcache.md)。

[历史交叉验证记录](docs/review/mooncake-capacity.md)使用简化的前缀缓存，供复核算法差异。上面的容量建议以 MemCache 部署估算为准。

## 允许淘汰时最少配多少

切换模型和编辑配置只更新表单。选好目标后点 **计算容量**。修改外池命中目标时，网页复用已有回放，更新推荐、曲线和对应请求明细。清空目标可查看本次最高命中率对应的首个可用档位。抽样扫描只比较已计算的档位。改动负载、HBM 或水位等参数后需要再次点击计算。

下表使用 Qwen3.8-Flash-Next 的固定基线，TP1 × PP1、FP32 递归状态、块长 1,792、单 P 并发 32。一个 LocalService，HBM 跨请求复用关闭，步长 1 GiB，驱逐水位 90% / 80%。首档表示本次扫描中首次达到该行最高命中率的容量，未预热的恢复位置会随调度变化。

| 前缀组数 | 预热 | 当前 128 GiB 命中率 | 扫描最高外池命中率 | 达到该值的首档 |
|---:|---|---:|---:|---:|
| 1 | 关 | 88.14% | 88.14% | 6 GiB |
| 1 | 开 | 88.87% | 88.87% | 6 GiB |
| 32 | 关 | 0% | 65.64% | 206 GiB |
| 32 | 开 | 0% | 88.87% | 205 GiB |

[并发计算过程和限制](docs/review/v1.6.1-flash-next.md) · [全部档位](examples/qwen38-pc90/v1.6.1/curves.csv) · [历史串行对照](examples/qwen38-pc90/prefix-test.html) · [回放指南](docs/replay.md)

## 整批保留的静态对照

工具估算整批 KV 同时留存时，**整个外池需要配置多少 DRAM**。默认按单机 1 个提供 DRAM 的 LocalService 实例计算。网页一次只算一个前缀组数，默认 1 组，可改为 32 组重新计算。批量对比请运行 `python run.py` 或 `.\start.cmd plan`。下表的两个 A5 PC90 场景各自冷起，同时保留两批时需先对物理键求并集。

| 独立场景 | Full 键 | 完整 GDN 状态 | 去重对齐后分配 | 额外预留 0% 时总容量 | 额外预留 10% 时总容量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 组前缀 | 1,510 | 257 | 52.26 GiB | 59 GiB | **64 GiB** |
| 32 组前缀 | 4,672 | 288 | 130.59 GiB | 146 GiB | **160 GiB** |

两列总容量都按 90% 规划水线、1 GiB 规划步长向上取整。默认额外预留 10% 是可调假设，未经实机校准。32 组时，从当前 128 GiB 调至 160 GiB 需增加 32 GiB。

**图表展示静态计算过程。** 假设同组共享 102 个完整块，每条请求在第 56、112、113 块保存状态，整批目标键同时留存。V1.0 不回放请求、命中或水位驱逐。参见[计算示例与水线说明](docs/usage.md#如何读容量图)。

网页默认选 `standalone`，每台机器有一个贡献内存的 Provider。`in_process` 默认单 P 的 TP × PP 个 Worker 贡献内存。只统计向同一池实际注册非零 DRAM 的进程。每进程容量相同，单机和双机均校验单节点预算。静态估算可单独修改最忙进程份额。早期双实例例子可用 `--services 2 --busy-pct 80` 复算，32 组时总量为 256 GiB，每实例 128 GiB。

## 更多命令行示例

在“模型与精度”点“切换”，可按系列筛选或搜索型号。切换时保留当前负载和轨迹，按目标模型重设精度。**权重量化标记与 KV Cache 精度独立**。索引、递归状态和滑窗只在对应结构中显示。超出上下文时不会自动缩短输入。大范围回放可能只抽样，可在高级设置中指定区间逐档复算。

在项目根目录运行下列命令。此电脑若系统 `python` 指向商店别名，PowerShell 可将 `python run.py` 替换为 `.\start.cmd`。本地网页只监听回环地址，按 Ctrl+C 停止。

```powershell
python run.py
python run.py web --open
python run.py models
python run.py plan --model deepseek-v3.2
python run.py template --model kimi-k3 -o kimi.json
python run.py replay --config examples/deepseek-v32-pc90.json
python run.py replay --config examples/qwen38-pc90/prefix-test.json --format html -o pc90.html
python run.py replay --config examples/qwen3-8b-replay.json
python run.py --prefix-num 32 --host-gib 256
python run.py --prefix-num 32 --services 2 --busy-pct 80
python run.py --config examples/a5-pc90.json --mode junction --format html -o junction.html
python run.py --aisbench "--input 131072 --output_len 1 --datat_num 128 --concurrency 32 --request 0 -repeat_rate 0.9 --prefix_num 32"
```

[使用说明与扩展方式](docs/usage.md) · [默认输入](examples/a5-pc90.json) · [详细结果 JSON](examples/a5-pc90.report.json) · [代码入口](src/kvpool_advisor/planner.py)

## 分阶段设计

当前版本覆盖至 V1.7.0。后续规划见[分阶段设计与决策](docs/roadmap.md)。

| 阶段 | 可回答的配置问题 |
| --- | --- |
| [V1.0 静态规划](docs/v1-proposal.md) | 整批保留时，外池共需多少 DRAM，多个实例怎样分配？ |
| [V1.1 纯 DRAM 回放](docs/replay.md) | 允许淘汰，满足目标复用量的最小 DRAM 档位是多少？ |
| [V1.2 多模型](docs/model-catalog.md) | 更换模型、精度或检查点策略后，单请求缓存、外池键和达标容量怎样变化？ |
| [V1.2 单 P 并发](docs/review/v1.2-concurrent.md) | 排队请求何时查到前缀、哪些键先被驱逐、首次达标后是否回落？ |
| [V1.3 存储后端](docs/review/v1.3-memcache.md) | MemCache 如何按键数计算回收批次，哪些容量档受影响？ |
| [V1.4 多实例部署](docs/review/v1.5-deployment.md) | standalone 和 in_process 中哪些实例贡献 DRAM，怎样换算实际可部署的容量？ |
| [V1.5 Mooncake Store](docs/review/v1.5-deployment.md) | 同样的访问顺序和容量下，两种后端的驱逐和命中率有何差别？ |
| [V1.6 TP 与 PP](docs/review/v1.6-parallel.md) | 多卡时单卡 HBM 如何换算，外池需要读齐几片，容量达标点会变多少？ |
| [V1.7 拓扑与全池总量](examples/qwen38-pc90/v1.7.0/README.md) | 同一笔全池 DRAM 如何分配到独立服务和推理进程？ |
| [V1.6.2 PP 占位与自动块长](docs/review/v1.6.2-pp.md) | TP4、BF16 递归状态和 200 GiB 如何对照？PP2 在哪里额外占空间？ |
| [V1.6.1 Flash-Next 物理键](docs/review/v1.6.1-flash-next.md) | GDN、PLE 和压缩索引如何发布，为什么净量不变而推荐容量变化？ |
| [V2 分层回放](docs/design/07-storage-backend.md) | 给定两层容量，外池有效命中的 KV 中，多少来自 DRAM、多少来自 SSD？ |
| [V3 联合反推](docs/design/08-capacity-advisor.md) | 哪些配置既能满足外池复用要求，又能构造 DRAM 80%、SSD 20% 的测试场景？ |

## 项目入口

- 复算 [A5 两组 PC90、纯 GQA、MLA 边界和容量反查样例](docs/cases/validation-cases.md)，再用 [十次访问手算与分层设计示例](docs/cases/replay-cases.md)。
- 评审 [总体架构](docs/architecture.md) 和 [跨模块数据契约](docs/contracts/data-contracts.md)。
- 了解 [交叉评审与修订](docs/review/cross-review.md) 和 [风险及实机验证清单](docs/review/technical-risks.md)。

## 七份详细设计

| 模块 | 核心问题 |
| --- | --- |
| [02 模型](docs/design/02-model.md) | 离线能算哪些逻辑张量？ |
| [03 部署](docs/design/03-deployment.md) | 哪些角色写入，哪些进程提供存储，主机能提供多少内存？ |
| [04 缓存布局](docs/design/04-cache-layout.md) | 如何得到组、块长、有效字节和设备占用？ |
| [05 请求负载](docs/design/05-workload.md) | 什么证据能证明共享前缀和请求顺序？ |
| [06 池化行为](docs/design/06-pooling-policy.md) | 哪些键会发布，哪些在 HBM 或外池能用于恢复？ |
| [07 存储后端](docs/design/07-storage-backend.md) | 如何核算分配、放置、提交和回收？ |
| [08 容量推荐](docs/design/08-capacity-advisor.md) | 如何筛选达标容量、解释更小一档为何失败？ |

## 验证

从仓库根目录执行以下命令。两个 `--check` 命令只读核对 [V1.7 部署数据](examples/qwen38-pc90/v1.7.0/README.md)。第一条回归覆盖两组 PC90 的 16 个组合，第二条覆盖 TP4 × PP2 双机融合部署的 32 种请求顺序。

```powershell
python -B -X utf8 -m unittest discover -s tests -t . -q
python -B -X utf8 tools/check_topology.py --workers 4 --check
python -B -X utf8 tools/check_topology.py --workers 4 --order --check
```

[完整回归命令](AGENTS.md#修改后怎样验证)还覆盖[并行和自动块长基线](examples/qwen38-pc90/v1.6.2/)与[多实例基线](examples/qwen38-pc90/v1.6.1/README.md)。[固定源码核对](docs/review/v1.6.2-pp.md#4-选档与复算)另需本机 vLLM、vLLM-Ascend 源码及 NumPy。`python tests/verify_pc90.py` 可另行复算早期三个预设。

后续开发先读 [AGENTS.md](AGENTS.md)，其中列出了模块入口、计算口径、回归步骤和协作分工。主程序及上述测试均可独立运行。[A5 校准](AGENTS.md#校准推荐容量)由单独的会话负责，主项目保留 Qwen3.8-Flash-Next 的 128K 离线回归。
