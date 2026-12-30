# V1.7.0 · 同一笔 DRAM 如何分到节点和进程

[32 组对照页](http://127.0.0.1:61120/reports/pc90-topology/) · [1 组对照页](http://127.0.0.1:61120/reports/pc90-topology/1) · [16 个组合的原始数据](topology.csv) · [TP4 × PP2 的 32 种请求顺序](pp2-order.csv) · [使用说明](../../../docs/usage.md)

## 1. 从全池 200 GiB 开始

以 **Qwen3.8-Flash-Next、TP4 × PP2、两台机器** 为例。工具只接收一次全池总量。两台机器均分，各提供 100 GiB。独立部署默认每台 1 个 Provider，给 Provider 配 100 GiB，推理 Worker 配 0。融合部署假设单 P 的全部 8 个 Worker 贡献 DRAM，每台 4 个，给每个 Worker 配 25 GiB。

| 全池口径 | 每台 1 个 Provider | 每台 4 个 Worker |
| --- | --- | --- |
| 当前 200 GiB | 2 台 × 1 × 100 GiB | 2 台 × 4 × 25 GiB |
| 32 组标准顺序，目标 88%，建议 168 GiB | 2 台 × 1 × 84 GiB | 2 台 × 4 × 21 GiB |
| 32 组检查不同顺序，可试 184 GiB | 2 台 × 1 × 92 GiB | 2 台 × 4 × 23 GiB |
| 1 组标准顺序，目标 88%，建议 8 GiB | 2 台 × 1 × 4 GiB | 2 台 × 4 × 1 GiB |

这里的「每台」只含外池注册的 DRAM。操作系统、推理框架及基础内存开销另留。`standalone` 的推理进程即使注册 0 GiB，也可能有其他主机内存占用。各模式可以手动覆盖实际贡献进程总数。P 和 D 的副本数、预热请求数、零容量代理数都不会自动变成额外的存储副本。

## 2. 两组 PC90 的 16 个组合

固定 MemCache、单 P、并发 32、每组额外预热 1 条、按组轮转。正式请求 128 条，每条输入 131,072 token，输出 1，重复率 0.9。关闭 HBM 跨请求复用，单卡工作预算 44 GiB。KV、索引及递归状态用 BF16，自动推算的块长 512，调度预算 8,192 token。驱逐高低水位设为 90% 和 80%，按每进程 1 GiB 的注册步长验证。外池命中目标为 **88%**。

每条共享前缀有 117,964 token，可恢复 230 个完整块。上限为 230 × 512 ÷ 131,072 = **89.84375%**。两组的各个配置在 200 GiB 和各自建议档都复用 15,073,280 / 16,777,216 token，预热及正式阶段均无写入失败。精确要求 90% 时本例无解。

表内容量均为 GiB。「首档」指满足目标与资源条件的最小已测可配置总量。「建议」依次列出全池、每节点、每个贡献进程。

| TP4 并行 | 节点 | 部署 | 贡献进程 | 当前每进程 | 1 组首档 | 1 组建议 总 / 节点 / 进程 | 32 组首档 | 32 组建议 总 / 节点 / 进程 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PP1 | 1 | standalone | 1 | 200 | 5 | 5 / 5 / 5 | 165 | 168 / 168 / 168 |
| PP1 | 1 | in_process | 4 | 50 | 8 | 8 / 8 / 2 | 168 | 168 / 168 / 42 |
| PP1 | 2 | standalone | 2 | 100 | 6 | 6 / 3 / 3 | 166 | 168 / 84 / 84 |
| PP1 | 2 | in_process | 4 | 50 | 8 | 8 / 4 / 2 | 168 | 168 / 84 / 42 |
| PP2 | 1 | standalone | 1 | 200 | 5 | 8 / 8 / 8 | 166 | 168 / 168 / 168 |
| PP2 | 1 | in_process | 8 | 25 | 8 | 8 / 8 / 1 | 168 | 168 / 168 / 21 |
| PP2 | 2 | standalone | 2 | 100 | 6 | 8 / 4 / 4 | 166 | 168 / 84 / 84 |
| PP2 | 2 | in_process | 8 | 25 | 8 | 8 / 4 / 1 | 168 | 168 / 84 / 21 |

### 为什么首档会变化

- **1 组，PP1**　4 GiB 的命中率为 0，5 GiB 即可恢复全部可复用块。独立提供者增加至 2 个后，全池只能按 2 GiB 递增，首档变成 6 GiB。融合部署有 4 个 Worker，按 4 GiB 递增，首档为 8 GiB。
- **1 组，PP2**　空阶段占位的小池建议额外留 2 GiB，再向上取偶数。8 个 Worker 只能按 8 GiB 提交。单独回放全池 6 GiB 的参考点，确认已达相同命中率，8 GiB 已含这笔余量。6 GiB 不能按每进程 1 GiB 的步长均分给 8 个 Worker。工具保留 8 GiB 的可配置档，避免再加到 16 GiB。
- **32 组，PP1**　164 GiB 命中 87.74%，165 GiB 命中 89.84%。独立部署单机首档 165 GiB，双机 166 GiB。4 个 Worker 的融合部署首档 168 GiB。较大的 MemCache 池按 8 GiB 向上取整，实算建议统一为 168 GiB。
- **32 组，PP2**　165 GiB 命中 87.74%，166 GiB 命中 89.84%。8 个 Worker 时，相邻可选档为 160 和 168 GiB，分别命中 84.12% 和 89.84%。在 168 GiB 时，PP1 正式阶段驱逐 6,451 个键，PP2 驱逐 12,786 个键。在 200 GiB 时，这两个组合都没有驱逐。命中率相同的配置仍可能有不同的回收压力。

## 3. 目标为 88% 时如何选择

[PP1](../v1.6.2/bf16-order.csv) 和 [PP2](pp2-order.csv) 均按种子 1024–1055 重排每批 32 条正式请求，保留预热、每组请求数量及公共前缀。PP1 测单机独立部署，PP2 测双机融合部署。结果为零额外占用、全池等容量的逻辑回放。

| 全池容量 | TP4 × PP1 命中范围 | TP4 × PP2 命中范围 | PP2 达到 88% |
| ---: | ---: | ---: | ---: |
| 168 GiB | 88.44%–89.14% | 88.44%–89.84% | 32 / 32 |
| 176 GiB | 88.44%–89.84% | 88.44%–89.84% | 32 / 32 |
| 184 GiB | 89.84% | 89.84% | 32 / 32 |
| 192 GiB | 89.84% | 89.84% | 32 / 32 |
| 200 GiB | 89.84% | 89.84% | 32 / 32 |

**168 GiB 是按 88% 目标得到的试配建议。** 如果更看重在请求顺序变化后仍贴近上限，可以先在实机对照 184 GiB 和原有 200 GiB。184 GiB 是这五档中最小的稳定观测点。32 种顺序无法覆盖所有实际调度。已有实机反馈仅限 TP4 × PP1、独立部署 200 G 时命中率接近 90%。建议先核对单位、实际注册量、块长、水位、分片放置与命中率日志，再决定是否缩容。

## 4. 如何复算

从仓库根目录启动服务，打开[对照页](http://127.0.0.1:61120/reports/pc90-topology/)，选择任一行「复算」，确认参数并点击「计算容量」。也可以直接复算 [32 组双机融合部署](http://127.0.0.1:61120/replay/q38-32-bf16/pp2/2/in_process)。

```powershell
python run.py replay --model qwen3.8-flash-next --tp 4 --pp 2 --mamba-ssm-cache-dtype bfloat16 --block-size auto --max-num-batched-tokens 8192 --prefix-num 32 --prefix-test --scheduler concurrent --no-hbm --hbm-gib 44 --backend memcache --current-total-gib 200 --nodes 2 --local-service-mode in_process --external-target-pct 88 --min-gib 160 --max-gib 171 --grid-mode exact
python -B -X utf8 tools/check_topology.py --workers 4 --check
python -B -X utf8 tools/check_topology.py --workers 4 --order --check
```

第一条命令的全池总量为 200 GiB。将 `--local-service-mode` 换成 `standalone`，或把 `--nodes` 改为 1，保持 `--current-total-gib 200` 即可对照。复算 1 组时同步改为 `--prefix-num 1 --min-gib 1 --max-gib 12`。命令行默认不使用旧 `--current-gib`，该选项仍表示单进程容量。

[检查脚本](../../../tools/check_topology.py)从 16 个网页复算入口读取输入，实际运行 215 个自动测点和 192 个逐档测点。1 组逐档扫描 1–12 GiB，32 组扫描 160–171 GiB。逐档测点和 200 GiB 当前档与 [V1.6.2 的逐 GiB 数据](../v1.6.2/bf16-curve.csv)核对命中 token、峰值、预热及正式阶段各自的写入和驱逐次数、两阶段写入失败之和。用历史曲线从 1 GiB 起检查更小档位。结果 CSV 中的 `previous_gib` 为空表示首个可配置总量已经达标。`--order` 独立检查 32 种顺序的 5 档容量。去掉 `--check` 会重写对应 CSV。

## 5. 模拟边界

- 同一外池按单副本、统一驱逐与等容量贡献估算。每进程固定占用、每进程上限、单节点预算和步长参与约束。节点布局没有改变相同可用全池容量下的 KV 访问序列。未模拟实际分片 LRU、跨机重路由、NUMA 或非均衡内存放置。
- TP 和 PP 先改变缓存写入的分片与占位。只有融合部署的默认计数还用到单 P 的 TP × PP。重复乘以节点数或再乘模型分片数会放大总量。PP2 依赖 PLE 空阶段键成功发布与恢复，见[源码核对](../../../docs/review/v1.6.2-pp.md)。
- [vLLM-Ascend 参数说明](https://docs.vllm.ai/projects/ascend/zh-cn/main/user_guide/feature_guide/kv_cache_pool_ascend_store.html)和[MemCache 配置](https://gitcode.com/Ascend/memcache/blob/938f1b2d80bb23fa9b6bd4629e839c8407da52f1/docs/zh/memcache_config.md)给出进程注册语义。程序未连接真实集群。每节点一个 Provider 和单 P 全部 Worker 贡献均为可覆盖的规划假设。
