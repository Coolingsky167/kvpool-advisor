# KV Pool Advisor 开发交接

## 从这里开始

本仓库维护 Python 版 **V1.7.0**。用户关心的是目标外池命中率下整个共享池需要多少 DRAM、每台机器需要多少以及每个贡献进程如何配置、再小一档会怎样。结果需要能回溯到实际输入、复用的 token、写入的键和驱逐事件。界面和面向用户的说明使用中文。

**当前协作分工**　本文面向主工具开发。`experiments/a5-pc90/` 由另一个会话负责。除非用户重新分配任务，主工具开发时不修改、运行、暂存、提交或还原该目录。主项目可以独立启动、测试和回归。提交前按文件路径检查本次改动，避免全仓暂存带入其他会话的工作。

1. 在含 `run.py`、`pyproject.toml` 和 `src/kvpool_advisor/` 的根目录工作。先看 `git status -sb -- . ':(exclude)experiments/a5-pc90'`、`git log -3 --oneline`，保留其他会话的未提交修改。早期独立网页原型不参与本仓库运行。
2. 先读 [README 图解](README.md#图解使用步骤)、[V1.7 部署矩阵](examples/qwen38-pc90/v1.7.0/README.md)、[V1.6.2 两组 PC90 复算](examples/qwen38-pc90/v1.6.2/README.md)、[并行与块长](docs/review/v1.6.2-pp.md)、[V1.6.1 写入与回放](docs/review/v1.6.1-flash-next.md)和[多实例基线](examples/qwen38-pc90/v1.6.1/README.md)。[架构](docs/architecture.md) 和 [02–08 设计](README.md#七份详细设计) 记录长期设计，早期报告保留当时的假设。遇到差异时核对当前实现、对应输入和回归测试。
3. 主程序和常规测试只需 Python 3.10+ 标准库，不需要安装 vLLM、下载模型或连接 NPU。导入正文需要可选的本机分词器，见[使用说明](docs/usage.md#导入真实请求)。Windows 可用 `.\start.cmd` 启动，固定端口用 `.\start.cmd web --port 61120 --open`。

```powershell
python run.py --version
python -B -X utf8 -m unittest discover -s tests -t . -q
python run.py web --port 61120 --open
```

启动网页的命令会占用当前终端。停止服务按 Ctrl+C。下列离线命令可在另一个终端执行。

## 最小复现与验收

### V1.7 共享池分配

从[部署对照页](http://127.0.0.1:61120/reports/pc90-topology/)选择一行「复算」只会载入参数。点击「计算容量」才执行回放。先用 Qwen3.8-Flash-Next、MemCache、BF16 递归状态、自动块长 512、并发 32、每组预热 1 条、关闭 HBM 跨请求复用、目标 88% 验收。下表的容量依次为 **全池 / 每节点 / 每个贡献进程**，单位 GiB。

| 预填场景 | 当前 | 首个达标全池 | 建议 |
| --- | ---: | ---: | ---: |
| [32 组，TP4 × PP1 单机独立部署](http://127.0.0.1:61120/replay/q38-32-bf16) | 200 / 200 / 200 | 165 | 168 / 168 / 168 |
| [32 组，TP4 × PP2 双机融合部署](http://127.0.0.1:61120/replay/q38-32-bf16/pp2/2/in_process) | 200 / 100 / 25 | 168 | 168 / 84 / 21 |
| 同一双机场景切换为独立部署 | 200 / 100 / 100 | 166 | 168 / 84 / 84 |
| [1 组对照页](http://127.0.0.1:61120/reports/pc90-topology/1)中的 TP4 × PP2 双机融合部署 | 200 / 100 / 25 | 8 | 8 / 4 / 1 |

以上各行在标准顺序下的当前档和建议档均应复用 15,073,280 / 16,777,216 token，命中 89.84%。切换两种部署时检查总量仍为 200 GiB，保持贡献进程数自动推导，重新计算后再核对建议。独立部署的推理 Worker 注册量应为 0。实际注册进程的分布与默认推算不同时，在高级配置中覆盖贡献进程总数。

[顺序回归](examples/qwen38-pc90/v1.7.0/pp2-order.csv)在 32 组双机融合部署下重排每批请求。168 GiB 的 32 次回放都达到 88% 目标，范围为 88.44%–89.84%。184 GiB 的 32 次均达到 89.84%。不要把这些离线结果标成实机缩容结论。详见[复算命令与验证边界](examples/qwen38-pc90/v1.7.0/README.md)。

### 历史固定块长基线

下面的四实例例子使用固定 1,792 块长、TP1 × PP1 和 FP32 递归状态。对比结果前先确认选用的基线。

```powershell
python run.py replay --model qwen3.8-flash-next --scheduler concurrent --no-hbm --hbm-gib 44 --prefix-num 32 --prefix-test --local-service-mode in_process --services 4 --current-total-gib 128 --backend memcache --external-target-pct 88 --min-gib 190 --max-gib 212 --grid-mode exact
```

以上命令手动指定 4 个贡献进程，合计 128 GiB。旧输入 `--current-gib 32` 保留**每进程**含义。`--min-gib` 与 `--max-gib` 限定**全池**扫描区间。期望推荐 4 × 52 = 208 GiB，命中 14,909,440 / 16,777,216。只把后端改为 `mooncake`，按默认 5% 驱逐比例应得到 4 × 49 = 196 GiB。若使用 `--mooncake-eviction-pct 10`，应得到 4 × 51 = 204 GiB。

**长期离线基线**使用 Qwen3.8-Flash-Next，KV BF16，递归状态 FP32，128 条 × 131,072 输入 token，输出 1，并发 32，速率 0，重复率 0.9，按组轮转。单 P 预算 8,192，块长 1,792，HBM 工作空间 44 GiB，关闭跨请求复用。预热打开时每组额外 1 条，正式阶段才计分。以下为目标 88%、单实例、步长 1 GiB 的首个达标总量。

| 场景 | MemCache 90% / 80% | Mooncake 90% / 5% | 无限容量外池命中率 |
| --- | ---: | ---: | ---: |
| 1 组，不预热 | 6 GiB | 6 GiB | 88.1409% |
| 1 组，预热 | 6 GiB | 6 GiB | 88.8672% |
| 32 组，不预热 | 不可达 | 不可达 | 65.6357% |
| 32 组，预热 | 205 GiB | 193 GiB | 88.8672% |

上表使用 TP1、PP1。32 组预热、128 GiB 时两个后端均为 0%。若出现差异，先对照[原始输入](examples/qwen38-pc90/concurrent.json)和[逐档结果](examples/qwen38-pc90/v1.6.1/curves.csv)，再检查预热是否保留、前缀可见时刻、调度顺序和驱逐批次。不要直接把预期值写回算法。

## 代码入口与修改范围

下表文件均在 [src/kvpool_advisor](src/kvpool_advisor/) 下。`cli.py` 和 `web.py` 统一调用 [planner.plan](src/kvpool_advisor/planner.py)。静态路径计算整批对象，回放路径逐档重建缓存状态。页面只负责提交配置和展示结果。

| 要改什么 | 先读哪里 | 应保持的边界 |
| --- | --- | --- |
| 02 模型、04 布局 | `catalog.py`、`catalog_data.json`、`catalog_layout.py`、`layout.py` | 先确认结构、精度、每组键字节及物理槽大小。权重量化与 KV 精度独立。同结构型号优先补元数据 |
| 03 部署 | `deployment.py`、`pool_topology.py`、`capacity_config.py` | 解析全池总量、物理节点与贡献进程。独立部署按节点，融合部署按单 P 的 TP × PP 估算。允许手动指定贡献进程总数，排除零容量代理 |
| 05 负载 | `workload.py`、`trace.py`、`dataset_import.py`、`dataset_trace.py` | 命令只解析。合成轨迹按组轮转，种子只记录。真实轨迹保留输入顺序。区分预热和正式阶段 |
| 06 发布与恢复 | `policy.py`、`replay_policy.py`、`replay_planner.py`、`concurrent.py`、`replay.py`、`hbm.py` | 分清哪些 Full 键和状态能发布、何时可读、连续前缀能恢复到哪。不得在通用调度器里写死具体模型 |
| 07 分配与驱逐 | `storage.py`、`pool_backend.py`、`backends.py`、`scheduled_dram.py`、`mooncake_store.py` | 静态分配与运行时驱逐分开。每档独立创建后端。新增策略通过 ReplayPool 接口注册并检查缓存版本 |
| 08 选档 | `advisor.py`、`replay_advisor.py`、`recommendation.py`、`ceiling.py`、`replay_cache.py` | 对照无限容量和当前档，筛选满足预算、无写入失败、命中率达标的可部署档。抽样只能声称已测档中的最小值 |
| 交互与展示 | `editor.py`、`planner.js`、`decision_view.py`、`replay_view.py`、`schedule_view.py` | 切模型或目标要保留负载。编辑配置不触发回放，用户点计算才执行。只改命中目标时复用已有档位，缓存失效时提示重算 |

## 影响正确性的约定

- **界面**　场景参数从模型选择开始，PC90 快捷选项位于请求负载。保留已有 `/replay/` 直达链接兼容书签。若操作或结果布局有变化，检查 [README 图解](README.md#图解使用步骤)和 [V1.7 的六张截图](docs/images/v1.7.0/)。用以上预填场景重拍单机输入、进程配置、容量曲线、双机输入、分配表和部署对照页，避免带入实际请求、账号或机器信息。
- **并行度**　`catalog_layout.py` 建立状态组，`parallel.py` 从逻辑组生成 `layout.parallel.groups`，`storage.py` 按物理键汇总，`sharded_pool.py` 在发布、查询和驱逐期间展开物理键，`parallel_view.py` 负责展示。`demand.full_keys` 仍是逻辑块数，`allocation.key_count` 和存储读写是分片键数。组内缺一片就不能恢复。新增分片规则需同时检查静态、串行、单 P、两种后端和变长轨迹。
- **Flash-Next**　TP1 × PP1 也生成并行清单。主 KV 键包含压缩索引，每层索引按 min(TP, 2) 份。36 个 GDN 层交错拆成三组，第 2 层 PLE 单列，PP1 每个检查点 4 × TP 个键。原始索引环不发布。`--no-hbm` 只改变模拟复用，核对过的 AscendStore 分支仍要求引擎开启前缀缓存。非默认量化、MTP、PP 缺层和实际发布成功量需重新核实。
- **多卡验收**　固定块长 1,792、FP32 递归状态、32 组预热、目标 88% 与单实例时，TP1/2/4 的 MemCache 首档在 PP1 为 205/208/207 GiB，在 PP2 为 207/211/213 GiB。PP2 的建议试配量为 208/216/216 GiB。TP2 × PP2 固定 210 GiB，R66 首块仅剩 3/4 片。Mooncake 的 PP1 首档仍为 193/197/198 GiB。
- **自动块长**　[BF16 场景](http://127.0.0.1:61120/replay/q38-32-bf16)按普通 BF16 KV、无草稿和单卡卷积加递归状态推算。TP1/2/4 的块长为 896/896/512。TP4 × PP1 预热 32 组，200 GiB 应复用 15,073,280 token，164 GiB 丢 3 条，165 GiB 恢复全部 230 个共享块，试配 168 GiB。用户反馈的实测点仅为 200 G 接近 90%，不能据此把更小容量标成实测。
- **PP 占位**　`backends.project_pool_layout` 在 HBM 分片完成后才给 MemCache 的 PLE 空阶段补每个 TP rank 一个占位键。占位参与分配和驱逐，不占 HBM。用 `tools/check_flash_next_source.py --check-pp2 --check-auto-block` 核对分支，仓库参数见验证报告。历史 6/8 键结论仅适用于旧选举条件。
- **选档**　`selected_gib` 与明细保留首个合法达标档。`capacity_overview.recommendation` 才是取整后的建议。先按注册步长检查、回放、验证目标及命中率不回落，受限则保留首档。取整档采样不能依赖目标，以支持只改目标时复用缓存。
- **分母**　正式输入为 T，HBM 实际复用为 H，外池额外恢复为 E。外池命中率为 E / (T − H)，综合复用率为 (H + E) / T。分母为 0 时单独处理。预热只建缓存，重复探测不能重复计入 E。`--no-hbm` 令 H 为 0，单 P 仍需 HBM 工作空间，保持相同的外池写入及驱逐口径。
- **检查点**　PC90 表示共享前缀比例。可恢复长度还受完整块和状态检查点约束。固定 1,792 块长的 Flash-Next 预热前缀有 65 个完整块，单轮最多推进 4 个块，末轮可保留第 65 块的状态。不要假定所有模型每 4,096 个 token 都写状态。见[源码核对](docs/review/qwen38-memcache.md)。
- **V1.7 输入**　网页和新模板使用 `capacity.current_total_gib`、`deployment.nodes`。自动推导时输入中省略 `capacity.services`，保留自动语义。旧 `capacity.current_gib` 按每进程处理，两个容量字段互斥。不要把结果 JSON 的 `capacity` 用作新输入。CLI 显式 `--services auto` 重算进程数时先换算旧总量。
- **V1.7 拓扑**　用 `pool_deployment.current` 与 `pool_deployment.recommendation` 渲染分配表。节点非均分时使用 `node_groups`。`host_gib` 对用户始终按单台主机，内部等效总量上限为 `host_gib × services / ceil(services / nodes)`。切换模式不能重复乘 TP、PP 或节点数，零容量进程不计入注册。共享池回放不模拟节点局部驱逐。`topology_view.py` 展示配置，`topology_report.py` 仅服务已验证的固定场景和 CSV。
- **小池取整**　若较小的 PP2 参考档已成功写入并达到相同命中率，且当前可配置首档已含 2 GiB 预留，保留首档，记录 `reserve_base_gib`。没有证据时不抵扣。1 组 BF16 TP4 × PP2 融合部署，6 GiB 是参考点，8 GiB 为首个合法档和建议档。
- **容量**　N 个贡献进程、每进程步长 S，合法总量按 N × S 递增。相同后端与相同可用总量下，两种部署模式共用逻辑池。命中率可能随容量回落，禁止用单调二分或简单向上取整代替复算。例如 TP1 × PP1 下 MemCache 目标 35% 时，180 GiB 达标，181 GiB 失达，182 GiB 恢复。判定用未舍入比例。
- **解释范围**　87 个目录型号按 13 类结构估算。单 P 并发使用近似轮次，MemCache 用全局 LRU 近似分片，Mooncake 用轮次近似读租约。尚未覆盖真实分片偏载、碎片、端到端时延与 SSD 分层。静态规划的额外预留与驱逐水位分开。`single_planner.py` 属于历史参考对照路径。

## 修改后怎样验证

```powershell
python -B -X utf8 -m unittest -q tests.test_backends tests.test_mooncake_store tests.test_multi_replay
python -B -X utf8 -m unittest discover -s tests -t . -q
python -B -X utf8 tools/check_topology.py --workers 4 --check
python -B -X utf8 tools/check_topology.py --workers 4 --order --check
python -B -X utf8 tools/check_parallel.py --workers 4 --check
python -B -X utf8 tools/check_flash_next_bf16.py --workers 4 --check
python -B -X utf8 tools/check_flash_next_bf16.py --workers 4 --order --check
python -B -X utf8 tools/check_pc90_deployment.py --workers 4 --check
git diff -- examples/qwen38-pc90/v1.5
git diff --check -- . ':(exclude)experiments/a5-pc90'
```

V1.7.0 提交时共 400 项单元及集成测试。拓扑回归只读核对 16 个组合的 215 个自动测点和 192 个逐档测点。`--order` 额外比较 32 种顺序下的 TP4 × PP2 双机融合部署，每种顺序检查 5 档。运行 `tools/check_topology.py` 时保留 `--check`，去掉该选项会重写对应的 CSV。其余命令只读核对 48 个并行组合、6,336 个候选点和 3,180 个新旧配对测点，另含 BF16 自动块长 24 组、2,844 个测点，以及 1,332 个单卡测点和 396 组部署结果。历史基线保留。若需对照上游函数，见[源码核对命令](docs/review/v1.6.2-pp.md#4-选档与复算)，仅该脚本需要两份 Git 对象和 NumPy。改动 06–08 后核实差异产生的首个请求、键或驱逐批次，再决定是否更新基线。若调整页面，另检查切模型保持负载、手动计算、只改目标、不可达提示、当前档明细和 [PP2 跨阶段查键警示](docs/review/v1.6.2-pp.md)。

## 校准推荐容量

主工具的下一步是用实验会话提供的脱敏汇总，核对[推荐容量与实测的差异](docs/roadmap.md#a5-实机校准计划)。在收到结果前，维持现有离线基线和“未实测”标识。Qwen3-8B 的 8K 校准与 Flash-Next 的 128K 回归分别记录。

1. **对齐输入**　核对框架及后端版本、真实分词长度、共享完整块数、预热窗口、HBM 可用块数、实例注册量和水位。精确 token ID 与 AISBench 文本结果分别比较。
2. **核对命中**　按正式窗口的计数增量比较 T、H、E 和写入失败。Qwen3-8B 的 8,192 token 精确输入在 128 token 块长下有 57 个共享完整块，预热后理论上限 7,296 / 8,192 = 89.0625%。
3. **核对容量**　对照目标 88% 的首个达标档与相邻低一档。若有偏差，先检查 05 负载和 04 布局，再查 06 发布、07 驱逐和 08 选档。为能定位的差异补最小回归用例，记录变更前后命中率及容量，保留原始离线结果。

后续 SSD 占比的分母限定为外池有效命中量，详见[分阶段设计](docs/roadmap.md)。

提交前检查暂存内容，避免上传工号、内网地址、密钥、模型权重、原始请求及机器日志。保留 [第三方声明](THIRD_PARTY_NOTICES.md)。变更行为时同步更新测试、使用说明与本文的基线或已知限制，明确区分模拟结果和实测结果。
