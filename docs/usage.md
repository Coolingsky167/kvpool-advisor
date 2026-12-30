# V1.7.0 使用说明

[项目入口](../README.md) · [16 组拓扑验证](../examples/qwen38-pc90/v1.7.0/README.md) · [Flash-Next 两组 PC90](../examples/qwen38-pc90/v1.6.2/README.md) · [早期 A5 静态报告](../examples/a5-pc90.html) · [方案](v1-proposal.md) · [数据契约](contracts/data-contracts.md)

## 1. 网页单场景试算

左栏填写模型、请求负载和推理部署。主计算区填写全池总量、物理节点数、内存提供方式和目标。首页和模型目录默认选择「MemCache 部署估算」。在「请求负载」里切换 PC90 前缀组数，确认参数后点 **计算容量**。下文的规划水线、预留和反查用于整批完整保留。

| 目标 | 计算方式 |
| --- | --- |
| 整批完整保留 | 统计去重后需同时驻留的键，不模拟请求命中 |
| MemCache / Mooncake 部署估算 | 按外池命中目标反查 DRAM 总量，默认单 P 跟随负载，可切换串行对照 |

单 P 模式自动使用正式请求的并发数，最多为正式请求总数。AISBench 命令优先于手填值。内置 R1 的 PC90 轨迹并发为 32，未记录并发的导入轨迹和 Mooncake 轨迹按 1 估算。每轮实际推进条数还受 token 预算和 HBM 空间限制。预热请求单独调度。

部署估算结果页并列显示建议容量、该档命中率和当前配置。目标留空时，展示本次扫描达到最高正命中率的首个可用档位。输入目标后，先找出已测容量中的首个达标档，再检查取整建议。若目标超过可证明的上界，显示「不可达」和可供比较的结果。只在有限范围或抽样中未找到达标容量时，页面会注明范围。已有回放时只改命中目标会复用各档数据。改动场景后旧报告隐藏，导出按钮暂停使用。回放条件和假设见[回放指南](replay.md)。

Windows 双击项目根目录的 `start.cmd`。它优先查找项目虚拟环境、系统 Python 和本机已有的 Codex 运行时，不下载安装软件。也可使用 Python 3.10 或更高版本执行 `python run.py web --open`。默认分配空闲端口，只在本机运行。若浏览器没有自动打开，使用终端显示的本机地址。

在“模型与精度”中点击“切换”，可检索 [87 个目录型号](../examples/catalog-coverage.csv)和两个部署示例。切换时更新模型与精度，沿用输入、命令和数据集。若新模型上下文不足，合成输入会提示调整，已分词的轨迹仍可做算法对照并提示超限。物理块数不跨模型传递。切换后需要重新核对 KV 预算和扫描范围。

目录的适用范围、精度与复算步骤见[多模型指南](model-catalog.md)。下表仅介绍原有的两个部署示例。

| 模型 | 权重版本 | 默认负载 | 缓存结构 |
| --- | --- | --- | --- |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json) | W8A8 MXFP8、BF16 | 输入 131,072，128 条，重复率 0.9 | Full + GDN，MTP 预测 3 步，假设 P 注册 1 个 MTP Full 层 |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) | BF16、[FP8](https://huggingface.co/Qwen/Qwen3-8B-FP8/raw/main/config.json) | 输入 28,672，32 条，重复率 0 | 纯 Full GQA，无 MTP |

权重量化标识模型版本。KV Cache 精度单独指定，决定 K、V 的元素大小。例如 Qwen3-8B 在相同负载、相同 BF16 KV 下，将权重从 BF16 换成 FP8，整批有效载荷仍为 126 GiB。仅混合模型显示“线性注意力设置”，可分别指定卷积、递归状态精度和保存策略。这些选项用于缓存几何模拟，尚未逐一验证实机部署兼容性。界面选项参考 [KVCache.AI 容量计算器](https://kvcache.ai/tools/kv-cache-size-calculator/)。

默认 A5 PC90 使用首行 W8A8 MXFP8 版本，1P1D、TP1，P 写入整块，D 不回写。输出 1，并发 32，速率参数 0，`prefix_test=false`，另假定冷起、组内共享哈希、后缀独立。当前外池容量预设为 128 GiB。

**多卡推理**　在「推理部署」填写 TP 和 PP，或传入 `--tp 2 --pp 2`。完整参数名 `--tensor-parallel-size` 和 `--pipeline-parallel-size` 同样可用。JSON 字段为 `deployment.tp` 和 `deployment.pp`，默认均为 1。切换模型保留并行度和原负载。新模型头数或层数不满足切分条件时，按提示调整。

**HBM 按单卡填。** 使用权重、激活等开销扣除后分给 KV 的预算。各卡预算相同时，按占用最大的单卡槽折算。已知引擎统一后的总块数时，选择「HBM 容量依据」中的块数，包含 1 个永久空槽。目录模型使用等效槽，须先核对块长、分组和槽宽。关闭 HBM 跨请求复用后，单 P 并发仍使用工作空间。

**全池只输入一次总量。** 例如 TP2 × PP2 表示一个 P 使用 4 张卡。若仅一个独立服务贡献 DRAM，实例数仍为 1。展开结果的「分片估算」可以核对每个逻辑块和状态快照的分片数量、分片对齐后占用及写入者。逐请求明细会标出遇到的残缺分片。参见[源码推演](review/tp-pp-capacity.md)与[多卡验收](review/v1.6.1-flash-next.md)。

**复核 Flash-Next**　打开[1 组预热](http://127.0.0.1:61120/replay/q38-1-warm)或[32 组预热](http://127.0.0.1:61120/replay/q38-32-warm)，PP 填 1，目标填 88%，分别用 TP1、2、4 计算。MemCache 采用默认水位，关闭 HBM 跨请求复用，仍给单卡 44 GiB 工作预算。若要复核边界，可逐档扫描 1–12 或 196–211 GiB。1 组均为 6 GiB，32 组分别为 205、208、207 GiB。要看 TP2 在 207 GiB 的未命中请求，将当前值和上下限均设为 207。回放关闭 HBM 复用仍假定状态可写，已核对的 AscendStore 路径要求引擎的 Mamba 组处于 align 模式。

**按启动参数复核**　打开 [TP4 × PP1 预填场景](http://127.0.0.1:61120/replay/q38-32-bf16)，点击「计算容量」。对应 `--mamba-ssm-cache-dtype bfloat16` 的选项为「递归状态精度 → BF16 / FP16」。主 KV 与索引另设。未填 `--block-size` 时，普通 BF16 KV、无草稿的 Flash-Next 可选「自动推算」，切换 TP 或递归状态精度会同步提示预计块长。若已知实际块长，请填实值。真实轨迹始终按导入时的块长回放。要核对 164、165、168 GiB，指定逐档扫描 164–168，当前值仍填 200。若要对照六种并行组合，打开[交互对照](http://127.0.0.1:61120/reports/pc90-pp/)。

```powershell
python run.py replay --model qwen3.8-flash-next --tp 4 --pp 1 --mamba-ssm-cache-dtype bfloat16 --block-size auto --max-num-batched-tokens 8192 --prefix-num 32 --prefix-test --scheduler concurrent --no-hbm --hbm-gib 44 --backend memcache --current-total-gib 200 --nodes 1 --external-target-pct 88 --min-gib 164 --max-gib 168 --grid-mode exact
```

CLI 使用目录模型时，普通 Flash-Next KV 显式传入 SSM 精度、未传块长就按 `auto` 解析。两者都不传仍沿用历史 1,792 固定基线。导出的场景记录解析后的数值，复用导出文件时相同块长保持不变。使用已分块的轨迹时禁止用 `--block-size` 覆写边界。

**PP2 的查键提醒**　PLE 在第一个阶段有张量，MemCache 逐层查键会检查全部阶段。支持全局分组的路径中，TP4 × PP2 可由 4 个状态键加 4 个空阶段占位键凑齐。工具按这一条件估算。核对部署版本、占位分配字节和查回结果，真实缺键需先排查连接器。JSON 见 `replay.capacity_overview.pp_lookup`。[PP2 分析](review/v1.6.2-pp.md)

**推荐与首档**　`replay.selected_gib` 是首个达标的已测总量，`replay.capacity_overview.recommendation` 分开记录取整建议、每实例容量、追加量与回退原因。MemCache 首档 ≥128 GiB 时按 8 GiB 向上取整。4 至不足 128 GiB 且有空阶段占位时先加 2 GiB 再向上取偶数。最后按每进程步长对齐。若较小的实算参考点已经达到相同命中率，且进程均分后已包含 2 GiB 余量，就不重复多加一档。此时 `reserve_base_gib` 保存参考点。取整档需要实际回放且命中率不回落，越界、未测或不达标时保留原档。调度明细仍跟随首档，可将扫描上下限设为同一目标容量查该档明细。

**扫描精度**　「计算高级设置」可指定区间和步长。多卡自动抽样会在首次测到最高命中率的附近补测可注册档位，最多补 15 档，样本以外仍可能存在更早达标点。需要严格证明一段区间内的左边界时，选「区间逐档」。只调整外池命中目标会复用已测结果。调整 TP、PP 或其他仿真参数后再点击计算。

**AISBench 前缀预热** 可在手填负载下单独切换。粘贴命令时，以命令中的 `--prefix_test` 为准，省略即关闭。开启后每组先发送 `dp` 条共享前缀，默认 1 条。额外请求计入缓存占用和驱逐，随后重置计分计数器。原始请求数、组别和顺序保持不变。JSON 配置使用 `workload.prefix_test` 和可选的 `workload.dp`。CLI 支持 `--prefix-test` 和 `--no-prefix-test`。导入的真实请求不追加合成预热。参见[两组 PC90 预热核验](review/v1.3-memcache.md)。

### 全池容量如何落到节点和进程

在「容量规划目标」填写 **外池 DRAM 总量**。同一池的所有节点合计只填一次。例如双机共 200 GiB，输入 200 和 2。独立部署与融合部署可直接切换，TP、PP 和物理节点数也可以改。调整参数只更新预览，按「计算容量」才开始回放。

| MemCache 部署 | 默认贡献进程 | TP4 × PP2、双机、全池 200 GiB | 建议全池为 168 GiB 时 |
| --- | --- | --- | --- |
| `standalone` | 每台 1 个独立 Provider | 每台 100 GiB，Provider 100 GiB，推理 Worker 0 | 每台 84 GiB，Provider 84 GiB，推理 Worker 0 |
| `in_process` | 单 P 的 8 个 Worker 各提供一份 | 每台 100 GiB，4 个 Worker 各 25 GiB | 每台 84 GiB，4 个 Worker 各 21 GiB |

贡献进程数只统计实际向同一池提供内存的进程。若独立 Provider 集中部署，物理节点数按提供内存的主机填写。若部分 Worker 提供 0 GiB、额外的 D 侧进程也提供内存，或每节点部署了多个 Provider，在「高级配置」手动填写总数。手动值会保留，清空后恢复自动。DP 预热次数不改变贡献进程数。Mooncake 的对应角色为独立 Holder 或贡献内存的客户端，设置项为 `global_segment_size`。

**预算和注册步长**　容量按贡献进程均分。不能按每进程步长均分时，保留输入的总量作为对照，候选档按「贡献进程总数 × 每进程步长」检查。每进程上限和每台主机的净预算分别生效。3 个进程分到 2 台，按 2 个与 1 个放置，每进程 10 GiB 时需要 20 和 10 GiB。预算按 20 GiB 核对。机器预算不同时，可按最小值保守填写，实际放置不均时另核实每台机器。

**按进程配置**　结果表分开列出当前与建议。展开「查看建议档的进程配置」核对 `ock.mmc.local_service.dram.size`，独立部署的推理进程使用 0。`max.dram.size` 是同池约定的单进程上限。环境变量和协议对齐可能改变最终生效量。按实际系统设置每进程步长，核对各进程日志。参见 [vLLM-Ascend 外池配置](https://docs.vllm.ai/projects/ascend/zh-cn/main/user_guide/feature_guide/kv_cache_pool_ascend_store.html)和 [MemCache 参数表](https://gitcode.com/Ascend/memcache/blob/938f1b2d80bb23fa9b6bd4629e839c8407da52f1/docs/zh/memcache_config.md)。

### 复核输入并保存结果

1. 前缀组数每次只填一个正整数。默认 `1`，改为 `32` 后点击“计算容量”即可查看另一个场景。
2. 也可展开“AISBench 命令”，粘贴 `aisbench_test.py` 命令或参数片段。只解析文本。计算后保留命令并更新表单。`--prefix_num` 每次写单个整数，兼容 `--prefix__num`。`--dataset xx` 和 `--dataset none` 表示自动生成。指定实际文件请走下方导入入口。支持 `--seed 1024` 与 `--repeat_rate 90%`。
3. 先看建议外池 DRAM 总容量，再核对主机净预算。净预算应扣除系统及其他业务内存，空白时仅给条件建议。
4. 展开计算明细，可以复核对象数量、单键字节、分配对齐和切分假设。若同组实际共享长度只有 117,504 token，在“共享长度与速率”中填入该值，默认前瞻为 1 时，32 组固定切分改为整池 163 GiB。
5. “保存输入 JSON”可供 CLI 复算。“结果 JSON”包含中间值与判断，不作为输入。导出的 HTML 是无需本地服务的只读报告。

### HBM 跨请求复用

网页回放默认使用 MemCache，也可选择 [Mooncake Store](review/v1.5-deployment.md)。两种后端均考虑检查点、内存对齐、驱逐水位和写入失败。开启 HBM 跨请求复用时，先查本地，外池命中率以本地未命中的 token 为分母。关闭后，直接查外池，以全部计分输入为分母。单 P 并发回放仍为活跃请求分配 HBM 工作空间。整批完整保留不使用这个开关。

点击「导出请求轨迹」可保存按请求顺序排列的 JSONL。每行含块长、输入长度和重新编号的前缀 ID。导出只在本机进行。对外分享前请确认允许披露请求长度和共享关系。

### 导入真实请求

在「请求负载」展开「导入本地 JSONL」，每行一条请求，按行序回放。完整导入后选中新的负载，点击「计算容量」。原始文本只在本机处理，已导入的轨迹保留在「负载来源」。三种文件任选一种格式，文件内保持一致。

| 字段 | 单行示例 | 处理方式 |
|---|---|---|
| `question` | `{"question":"请解释连续批处理","answer":"none"}` | 用 DeepSeek-R1 分词器，选择原始正文或单轮聊天模板。忽略 answer。 |
| `token_ids` | `{"token_ids":[25,7,518,113]}` | 直接采用已分词的输入，适合任意模型。可以附带相同长度的 `input_length`。 |
| `hash_ids` | `{"input_length":513,"hash_ids":[23,61]}` | 此例选择 512 token 块，最后不足一块也需要标识。父路径不同的相同标识不会共享。 |

可选整数 `group` 用于展示，不会强制命中。块长可选 16～8,192 的二次幂以及 896、1,536、1,664、1,792，默认 512。文件上限 192 MiB、25,000 条、500,000 个块，每条最多 8,192 块。仅持久化派生的前缀路径、组号、长度及格式元数据，保存在 `%LOCALAPPDATA%\kvpool-advisor\datasets`。保存输入 JSON 只记录轨迹编号，跨机器复算时需用相同选项重新导入同一文件。

本机已配置 R1 分词器。新机器需要导入 `question` 时，可运行 `python tools/setup_r1_tokenizer.py`，下载并校验固定版本的 tokenizer.json，安装独立的 tokenizers 依赖。既有轨迹切换模型后保持分词结果，若要按新模型重新分词，请导入该模型产生的 `token_ids`。外池完整块按轨迹计数，无法从现有块标识还原更小的块或前瞻 token 时会明确提示。

```powershell
python run.py replay --model deepseek-r1 --kv-dtype fp8_int8 --no-hbm --grid-mode auto --external-target-pct 50 --dataset examples/r1-pc90-aisbench/group-32/chat-512.jsonl --dataset-block-size 512
```

CLI 也支持 `--dataset-mode raw` 和 `--dataset-mode chat`。向 `--dataset-trace` 传入 `r1_chat_1`、`r1_chat_32`、`r1_raw_1`、`r1_raw_32`、`mooncake_fast25` 或导入编号可重复选用固定轨迹。场景 JSON 用顶层 `dataset_trace` 取代 `workload`。不应用 A5 的专用前瞻、MTP 或混合状态策略时，建议从 R1 示例开始。

### 如何读容量图

静态容量图展示**整批留存的静态推算**。该模式按相同物理键只留一份来计数，不回放 HBM 命中、外池读写和淘汰。PC90 的 90% 描述输入前缀重复比例，无法直接给出实际复用率。

1. **数唯一键。** A5 示例每条有 113 个公开整块，同组共享 102 个。固定切分时状态保存在第 56、112、113 块，只有第 56 块可共享。设前缀组数为 G，128 条请求共有 `102 × G + 11 × 128` 个 Full 键、`G + 2 × 128` 份完整 GDN 状态。见[布局](../src/kvpool_advisor/layout.py#L32)与[去重规则](../src/kvpool_advisor/policy.py#L71)。
2. **算分配量。** [每键先按 4 KiB 对齐](../src/kvpool_advisor/storage.py#L24)。本例 Full 键 24.75 MiB，GDN 每组键 20.9375 MiB，均已对齐。每份完整状态含 3 个组键。32 组的新增分配量为 `(4,672 × 24.75 + 288 × 3 × 20.9375) / 1,024 = 130.587890625 GiB`。
3. **反推注册量。** 单实例、无已有占用和暂存时，[规划公式](../src/kvpool_advisor/advisor.py#L84)为 `新增分配 × (1 + 额外预留比例) / 规划水线`，最后按规划步长向上取整。默认额外预留 10%、规划水线 90%、步长 1 GiB。

| 前缀组数 | 新增分配 | 预留 10% 后的规划需求 | 预留 0% 时建议总容量 | 预留 10% 时建议总容量 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 52.26 GiB | 57.49 GiB | 59 GiB | 64 GiB |
| 32 | 130.59 GiB | 143.65 GiB | 146 GiB | 160 GiB |

**为何缺口和扩容量不同？** 32 组默认情景下，当前 128 GiB 的水线内预算为 115.2 GiB，距规划需求差 28.45 GiB。新增容量也要满足水线和步长约束，因此需增加 32 GiB。

**10% 是碎片率吗？** 这是一项未经实机校准的额外预留，仅对新增分配量上浮一次。已知的对齐、已有占用和暂存分别计算。可先设为 0% 查看基线，再用同负载的分配记录校准。模型未模拟分配器碎片。

**规划水线等于驱逐水位吗？** 规划水线控制试配预算。参考 Memcache `938f1b2d` 的[运行配置](https://gitcode.com/Ascend/memcache/blob/938f1b2d80bb23fa9b6bd4629e839c8407da52f1/docs/zh/memcache_config.md#L31)，默认高、低水位是 90%、80%。常规检查在当前已用量严格超过高水位时触发，恰好等于时不触发。回收批量按对象数估算，字节占用未必恰好回到低水位。碎片整理另有判据。静态规划不执行回放。V1.3 的串行与单 P 回放均使用 [MemCache 键数配额](review/v1.3-memcache.md)。调度图下方可展开驱逐过程，按执行轮次核对触发占用率、目标键数和实际占用变化。导出输入的 `replay.backend` 为 `memcache` 或 `mooncake`，缺省使用 MemCache。实际部署需核对目标 SDK。

后端源码以 `src/memcache/csrc/` 为根，可查 `config/mmc_config_const.h:33–34`、`meta_service/mmc_global_allocator.h:549–582` 和 `meta_service/mmc_meta_container_lru.cpp:1356–1366`。

## 2. CLI 批处理与四种输入路径

在项目根目录运行 `python run.py` 或 `.\start.cmd plan`，默认批量计算 A5 PC90 的 1 组与 32 组。`--config` 可接单个 JSON 对象或非空数组，每项独立规划。Windows 可用 `.\start.cmd` 代替下列 `python run.py`。

```powershell
python run.py models
python run.py template --model deepseek-v3.2 -o catalog-input.json
python run.py replay --config catalog-input.json --external-target-pct 50
python run.py template -o my-input.json
python run.py --config my-input.json --format json -o result.json
python run.py --config examples/imported-layout.json
python run.py --config examples/objects.json
python run.py --config examples/gqa.json --format html -o gqa.html
python run.py --prefix-num 32 --services 2 --busy-pct 80
```

| 输入 | 计算链路 | 使用条件 |
| --- | --- | --- |
| [目录型号](../examples/deepseek-v32-pc90.json) | 02–08 | `catalog.id` 选择主干结构，在 `catalog` 中指定对应的 KV、索引与递归精度。按主干、无草稿层、单副本计算 |
| [模型与部署参数](../examples/a5-pc90.json) | 02–08 | 结构化导入模型字段和生效部署值。支持示例 Full + GDN 和[普通 GQA](../examples/gqa.json) 子集。V1.0 不执行或通用解析 vLLM 启动脚本 |
| [已知布局](../examples/imported-layout.json) | 03、04 导入后接 05–08 | 将 `model` 替换为 `layout`，给名称与来源、块长、单个 Full 键字节、各同步状态组的每键字节数组。纯 Full 用空数组。要求统一块长和一个 Full 组 |
| [已知对象清单](../examples/objects.json) | 07–08 | 输入已去重、互不重叠的对象桶。每桶提供类型、数量、单键有效字节。没有逐请求增量，不能反查请求数 |

使用 `catalog` 或支持的 `model` 输入时，可按模型头数和层数配置 TP、PP。直接导入的 `layout` 缺少逐层分片信息，要求 TP 和 PP 都为 1。`objects` 需提供已去重的完整物理键清单，仅用于静态估算。滑窗、MLA 和索引由已收录的 `catalog` 配置提供。

## 3. 参数和结果

- `deployment` 记录部署生效值。将启动参数 `--max-num-batched-tokens`、`--max-model-len` 分别填到 `max_batched_tokens`、`max_model_len`。`mtp_steps` 预测步数与 `mtp_full_layers` 真实注册层数独立。`hash_lookahead` 表示生成块哈希所需的后续 token 数。本例取 1，需与实际版本核对。
- `workload` 可填参数对象或一条 AISBench 命令。`shared_tokens` 为实测或假设的共享 token 长度，覆盖由重复率计算的值。单 P 回放按并发窗口补位，暂不模拟按秒限速。整批保留和串行对照不使用并发。仅计输入整块，输出不作为另一个写入方。
- 混合模型的 `policy.mode` 支持 `fixed` 固定切分、`junction` 第二条补存分叉、`bounded` 每请求每组最多 `max_states` 个端点、`dense` 公开块密集上界。固定切分假设每次可用完整单步预算。各策略的结果在 `sensitivity` 内并列，不能应用的情景列原因。纯 Full 模型可省略 `policy`。
- `alignment_bytes` 是单键分配粒度，默认 4,096 B。`capacity` 内 `_gib` 字段以 GiB 为单位，`_pct` 填百分数 0–100。`capacity.current_total_gib` 为全池当前总量，对应 `--current-total-gib` 或 `--total-gib`。旧 `current_gib` 和 `--current-gib` 保留每进程含义。总量和每进程容量互斥。为兼容旧命令，只传 `--current-gib` 且没有新拓扑参数时，默认 1 个贡献进程。建议改用 `--current-total-gib` 和 `--nodes`。
- `step_gib`、`limit_gib`、`occupied_gib`、`temporary_gib` 均按每个贡献进程填写，`host_gib` 是单节点净预算。扫描上下限按全池填写。
- `deployment.nodes` 为提供内存的物理节点数，默认 1。`deployment.local_service_mode` 选 `standalone` 或 `in_process`。省略 `capacity.services` 自动推算。手动填正整数会覆盖自动值，CLI 用 `--services auto` 恢复自动。旧 JSON 只有 `current_gib` 且未指定节点或贡献进程时，按历史默认的一个实例解释。
- 结果 `pool_deployment` 给出 `nodes`、`workers`、`services`、`source` 及 `current` 和 `recommendation`。两种分配各有 `total_gib`、`per_node_gib`、`each_gib` 和 `node_groups`。节点承载不同数量的进程时，`per_node_gib` 为 `null`，以 `node_groups` 为准。无合法建议时 `recommendation` 为 `null`，不能直接把上限档或当前档当建议。
- `busy_pct` 为最忙实例最多承担的新增分配份额，单实例填 100。多实例网页留空或 JSON 填 `"equal"` 按精确均分估算。显式填 `null` 或 100 时按全部集中推算。该项只用于静态估算。键不可拆分，结果中的有效份额会按整键数量校正。混合键大小和实际路由仍可能使最忙实例超过该下限。`waterline_pct` 为规划水线，`overhead_pct` 为额外预留，`step_gib` 为规划步长。
- `placements.selected` 给指定放置条件，`placements.concentrated` 给一个实例承担全部新增对象的压力。`total_gib` 是外池总量，`required_gib` 是单实例容量。例如 32 组、2 实例、80% 份额时，总量为 256 GiB，每个实例 128 GiB。`current_total_gib`、`extra_total_gib` 分别给当前总容量和需增加的总容量。`fits_current` 只核对当前规划余量，`current_valid` 另核对当前资源约束。`feasible` 只校验已知的候选约束。若 `host_fits` 或 `limit_fits` 为 `null`，对应信息没有核实。
- `reverse` 只对固定切分、固定前缀顺序、已知增量关系反查。默认最多搜索 100 万条，达到上限只能解释为至少能覆盖这么多条。`unshared_dense_bytes` 是固定公开键域下取消共享、每块保存全部状态的分配压力，不包含其他租户或池外开销。

## 4. 模块边界与验证

[场景执行器](../src/kvpool_advisor/planner.py) 用 `plan(scenario)` 串起七个模块。每次运行独立，输入与输出均可 JSON 序列化。静态路径由 06 根据 04、05 的结果生成 `kind / count / key_bytes` 对象桶，07 处理分配，08 做预算、放置和反查。回放路径由 06 产生读写行为，07 维护驻留与驱逐，08 逐档比较外池命中率。界面与命令行不维护第二套模型或容量公式。

新增同结构型号时优先添加模型元数据。新增保存规则要说明是否满足单调追加，再决定是否允许静态反查。新增回放后端时按 [ReplayPool 接口](../src/kvpool_advisor/pool_backend.py) 实现独立会话，并在[后端注册表](../src/kvpool_advisor/backends.py)登记。只有当前选定的后端参数参与计算。

在项目根目录执行 `python -B -X utf8 -m unittest discover -s tests -t . -q`。关键回归包括 [PC90 全链路](../tests/test_integration.py)、[单 P 并发](../tests/test_concurrent_planner.py)、[TP 与 PP 回放](../tests/test_parallel_replay.py)、[取整建议](../tests/test_recommendation.py)、[多实例选档](../tests/test_multi_replay.py)、[节点与进程换算](../tests/test_pool_topology.py)、[后端隔离](../tests/test_backends.py) 和 [本地 Web](../tests/test_web.py)。[开发交接](../AGENTS.md)列出了完整复算步骤。200 G 的实机反馈仅供对照，回放值和容量边界尚未完成实机校准。当前只评估 DRAM 外池。
