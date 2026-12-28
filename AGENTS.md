# KV Pool Advisor 开发交接

## 从这里开始

本仓库维护 Python 版 **V1.5.0**。用户关心的是目标外池命中率下整个共享池需要多少 DRAM、每个贡献实例如何配置、再小一档会怎样。结果需要能回溯到实际输入、复用的 token、写入的键和驱逐事件。界面和面向用户的说明使用中文。

**当前协作分工**　本文面向主工具开发。`experiments/a5-pc90/` 由另一个会话负责。除非用户重新分配任务，主工具开发时不修改、运行、暂存、提交或还原该目录。主项目可以独立启动、测试和回归。提交前按文件路径检查本次改动，避免全仓暂存带入其他会话的工作。

1. 在含 `run.py`、`pyproject.toml` 和 `src/kvpool_advisor/` 的根目录工作。先看 `git status -sb`、`git log -3 --oneline`，保留其他会话的未提交修改。早期独立网页原型不参与本仓库运行。
2. 先读 [README](README.md) 的复算示例和 [V1.5 验收](docs/review/v1.5-deployment.md)。[架构](docs/architecture.md) 和 [02–08 设计](README.md#七份详细设计) 记录长期设计，早期报告保留当时的假设。遇到差异时核对当前实现、对应输入和回归测试。
3. 主程序和常规测试只需 Python 3.10+ 标准库，不需要安装 vLLM、下载模型或连接 NPU。导入正文需要可选的本机分词器，见[使用说明](docs/usage.md#导入真实请求)。Windows 可用 `.\start.cmd` 启动，固定端口用 `.\start.cmd web --port 61120 --open`。

```powershell
python run.py --version
python -B -X utf8 -m unittest -q
python run.py web --port 61120 --open
```

启动网页的命令会占用当前终端。停止服务按 Ctrl+C。下列离线命令可在另一个终端执行。

## 最小复现与验收

```powershell
python run.py replay --model qwen3.8-flash-next --scheduler concurrent --no-hbm --hbm-gib 44 --prefix-num 32 --prefix-test --local-service-mode in_process --services 4 --current-gib 32 --backend memcache --external-target-pct 88 --min-gib 190 --max-gib 212 --grid-mode exact
```

上例的 `--current-gib 32` 表示**每实例**当前容量，四实例合计 128 GiB。`--min-gib` 与 `--max-gib` 限定**全池**扫描区间。期望推荐 4 × 52 = 208 GiB，命中 14,909,440 / 16,777,216。只把后端改为 `mooncake`，按默认 5% 驱逐比例应得到 4 × 49 = 196 GiB。若使用 `--mooncake-eviction-pct 10`，应得到 4 × 51 = 204 GiB。

**长期离线基线**使用 Qwen3.8-Flash-Next，KV BF16，128 条 × 131,072 输入 token，输出 1，并发 32，速率 0，重复率 0.9，按组轮转。单 P 预算 8,192，块长 1,792，HBM 工作空间 44 GiB，关闭跨请求复用。预热打开时每组额外 1 条，正式阶段才计分。以下为目标 88%、单实例、步长 1 GiB 的首个达标总量。

| 场景 | MemCache 90% / 80% | Mooncake 90% / 5% | 无限容量外池命中率 |
| --- | ---: | ---: | ---: |
| 1 组，不预热 | 6 GiB | 6 GiB | 88.1409% |
| 1 组，预热 | 6 GiB | 6 GiB | 88.8672% |
| 32 组，不预热 | 不可达 | 不可达 | 65.6357% |
| 32 组，预热 | 205 GiB | 194 GiB | 88.8672% |

32 组预热、128 GiB 时两个后端均为 0%。若出现差异，先对照[原始输入](examples/qwen38-pc90/concurrent.json)和[逐档结果](examples/qwen38-pc90/v1.5/curves.csv)，再检查预热是否保留、前缀可见时刻、调度顺序和驱逐批次。不要直接把预期值写回算法。

## 代码入口与修改范围

下表文件均在 [src/kvpool_advisor](src/kvpool_advisor/) 下。`cli.py` 和 `web.py` 统一调用 [planner.plan](src/kvpool_advisor/planner.py)。静态路径计算整批对象，回放路径逐档重建缓存状态。页面只负责提交配置和展示结果。

| 要改什么 | 先读哪里 | 应保持的边界 |
| --- | --- | --- |
| 02 模型、04 布局 | `catalog.py`、`catalog_data.json`、`catalog_layout.py`、`layout.py` | 先确认结构、精度、每组键字节及物理槽大小。权重量化与 KV 精度独立。同结构型号优先补元数据 |
| 03 部署 | `deployment.py`、`capacity_config.py` | 只统计实际向同一池提供 DRAM 的实例。TP、P/D 数量和零容量代理不能直接充当实例数 |
| 05 负载 | `workload.py`、`trace.py`、`dataset_import.py`、`dataset_trace.py` | 命令只解析。合成轨迹按组轮转，种子只记录。真实轨迹保留输入顺序。区分预热和正式阶段 |
| 06 发布与恢复 | `policy.py`、`replay_policy.py`、`replay_planner.py`、`concurrent.py`、`replay.py`、`hbm.py` | 分清哪些 Full 键和状态能发布、何时可读、连续前缀能恢复到哪。不得在通用调度器里写死具体模型 |
| 07 分配与驱逐 | `storage.py`、`pool_backend.py`、`backends.py`、`scheduled_dram.py`、`mooncake_store.py` | 静态分配与运行时驱逐分开。每档独立创建后端。新增策略通过 ReplayPool 接口注册并检查缓存版本 |
| 08 选档 | `advisor.py`、`replay_advisor.py`、`ceiling.py`、`replay_cache.py` | 对照无限容量和当前档，筛选满足预算、无写入失败、命中率达标的可部署档。抽样只能声称已测档中的最小值 |
| 交互与展示 | `editor.py`、`planner.js`、`decision_view.py`、`replay_view.py`、`schedule_view.py` | 切模型或目标要保留负载。编辑配置不触发回放，用户点计算才执行。只改命中目标时复用已有档位，缓存失效时提示重算 |

## 影响正确性的约定

- **分母**　正式输入为 T，HBM 实际复用为 H，外池额外恢复为 E。外池命中率为 E / (T − H)，综合复用率为 (H + E) / T。分母为 0 时单独处理。预热只建缓存，重复探测不能重复计入 E。`--no-hbm` 令 H 为 0，单 P 仍需 HBM 工作空间，保持相同的外池写入及驱逐口径。
- **检查点**　PC90 表示共享前缀比例。可恢复长度还受完整块和状态检查点约束。Flash-Next 预热前缀有 65 个完整块，单轮最多推进 4 个块，末轮可保留第 65 块的状态。不要假定所有模型每 4,096 个 token 都写状态。见[源码核对](docs/review/qwen38-memcache.md)。
- **容量**　N 个实例、每实例步长 S，合法总量按 N × S 递增。相同后端与相同可用总量下，两种部署模式共用逻辑池。命中率可能随容量回落，禁止用单调二分或简单向上取整代替复算。例如 MemCache 目标 81.82% 时，194 GiB 达标，196 GiB 失达，四实例要选 200 GiB。判定用未舍入比例。
- **解释范围**　87 个目录型号按 13 类结构估算。单 P 并发使用近似轮次，MemCache 用全局 LRU 近似分片，Mooncake 用轮次近似读租约。尚未覆盖真实分片偏载、碎片、端到端时延与 SSD 分层。静态规划的额外预留与驱逐水位分开。`single_planner.py` 属于历史参考对照路径。

## 修改后怎样验证

```powershell
python -B -X utf8 -m unittest -q tests.test_backends tests.test_mooncake_store tests.test_multi_replay
python -B -X utf8 -m unittest -q
python -B -X utf8 tools/check_pc90_deployment.py --workers 4
git diff -- examples/qwen38-pc90/v1.5
git diff --check
```

最后一项 Python 脚本会重写 [curves.csv 和 deployments.csv](examples/qwen38-pc90/v1.5/README.md)，共 1,332 个测点和 396 组部署结果。建议在干净副本运行。改动 06–08 后核实差异产生的首个请求、键或驱逐批次，再决定是否更新基线。若调整页面，另检查切模型保持负载、手动计算、只改目标、不可达提示和当前档明细。

## 校准推荐容量

主工具的下一步是用实验会话提供的脱敏汇总，核对[推荐容量与实测的差异](docs/roadmap.md#a5-实机校准计划)。在收到结果前，维持现有离线基线和“未实测”标识。Qwen3-8B 的 8K 校准与 Flash-Next 的 128K 回归分别记录。

1. **对齐输入**　核对框架及后端版本、真实分词长度、共享完整块数、预热窗口、HBM 可用块数、实例注册量和水位。精确 token ID 与 AISBench 文本结果分别比较。
2. **核对命中**　按正式窗口的计数增量比较 T、H、E 和写入失败。Qwen3-8B 的 8,192 token 精确输入在 128 token 块长下有 57 个共享完整块，预热后理论上限 7,296 / 8,192 = 89.0625%。
3. **核对容量**　对照目标 88% 的首个达标档与相邻低一档。若有偏差，先检查 05 负载和 04 布局，再查 06 发布、07 驱逐和 08 选档。为能定位的差异补最小回归用例，记录变更前后命中率及容量，保留原始离线结果。

后续 SSD 占比的分母限定为外池有效命中量，详见[分阶段设计](docs/roadmap.md)。

提交前检查暂存内容，避免上传工号、内网地址、密钥、模型权重、原始请求及机器日志。保留 [第三方声明](THIRD_PARTY_NOTICES.md)。变更行为时同步更新测试、使用说明与本文的基线或已知限制，明确区分模拟结果和实测结果。
