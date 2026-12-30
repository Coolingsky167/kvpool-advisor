# TP、PP 如何影响外池 DRAM

> 下文保留多卡开发前的推演。当前版本已经核对 Flash-Next 的三个 GDN 组、独立 PLE 和压缩索引写入者。详见 [V1.6.1 源码和同口径回放](v1.6.1-flash-next.md)。

[使用说明](../usage.md) · [Flash-Next 写入路径](qwen38-memcache.md) · [双后端基线](v1.5-deployment.md)

**同一个模型、同一批请求，切分主 K/V 通常只改变每张卡负责的部分。** 对共享池，要把恢复前缀所需的不同分片加起来。各卡持有的重复数据是否也在池中重复保存，取决于连接器如何选写入者、生成键。目标命中率下的推荐总量还受 HBM、驱逐和提交顺序影响。

本页记录 V1.5 的源码推演和固定分片、只改变 HBM 的单变量对照。多卡分片现已在 [V1.6 实现并验收](v1.6-parallel.md)。`services` 只统计向同一共享池贡献 DRAM 的实例数。1P2D 描述 Prefill 和 Decode 实例数量，PP2 描述同一个模型的两段流水线。三者独立。

## 一个完整块由谁保存

以 Qwen3.8-Flash-Next 主干为例。假设普通 BF16 K/V，12 层 Full Attention，2 个 KV 头，K 和 V 的头维都是 256，块长 1,792，无草稿、无额外上下文并行、单副本。只算主 K/V。

```text
1,792 × 12 层 × 2 个 KV 头 × (256 + 256) × 2 B = 42 MiB
```

TP（张量并行）在同一层拆分头，PP（流水线并行）把层分配到不同阶段。按 [vLLM 每卡头数和层范围](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/config/model.py#L1905-L1975)及 [QSA 分片规则](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/models/qwen4_exp/amd/qsa.py#L558-L569)，PP2 均分 48 层时，每段有 6 层 Full。以下按 AscendStore 的 MemCache 逐层路径推演。假设主 K/V 属于一个逻辑组，所有分片均发布成功。

| TP | PP | 每卡主 K/V | 全部卡合计 | 外池主 K/V 的不同分片 | 外池合计 |
| ---: | ---: | ---: | ---: | --- | ---: |
| 1 | 1 | 42 MiB | 42 MiB | 1 × 42 MiB | 42 MiB |
| 2 | 1 | 21 MiB | 42 MiB | 2 × 21 MiB | 42 MiB |
| 1 | 2 | 21 MiB | 42 MiB | 2 × 21 MiB | 42 MiB |
| 2 | 2 | 10.5 MiB | 42 MiB | 4 × 10.5 MiB | 42 MiB |
| 4 | 1 | 21 MiB | 84 MiB | 2 × 21 MiB | 42 MiB |

最后一行有 4 个 TP rank，模型只有 2 个 KV 头。普通注意力路径得到 `put_step = 4 / 2 = 2`。rank 0 和 1 映射到同一头，rank 2 和 3 映射到另一头。无 PCP、DCP 和 KVPP 时，0 和 2 分别负责写入。参见 [put_step](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L310-L332)、[分组键映射](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L1252-L1261) 和 [写入者选择](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L803-L839)。

本次离线检查单独调用了上述分片映射、写入者选择、[MemCache 键构造](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py#L199-L217)和[查询合并函数](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_scheduler.py#L502-L554)，以构造的缓存组和模拟的可读结果核对。每种组合的写入键集合与查询键集合相同。移除一个必需分片后，该组的块均判为未命中。验证范围止于键和可读性，没有运行设备或真实存储。

## 为什么推荐总量仍然可能变

1. **不同缓存组有不同的写入规则。** 以 TP4、PP1 为例，普通主 K/V 可以只写两个不同的头分片，按 TP 切分的 GDN 状态组则需要四个分片。按当前目录 BF16 卷积和 FP32 递归状态计算，36 层完整 GDN 快照合计约 110.11 MiB，均分后每个 rank 约 27.53 MiB。只在有保存资格的端点计算这份状态。PLE 只属于持有对应层的 PP 阶段，短卷积形状也有单独规则。参见 [GDN 与 PLE](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/models/qwen4_exp/amd/model.py#L755-L809)、[状态形状](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/model_executor/layers/mamba/mamba_utils.py#L275-L298)和 [Ascend 的阶段布局](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/models/qwen4_exp/cache_config.py#L428-L440)。
2. **压缩索引可能重复。** 本例的 BF16 压缩索引每块约 1.3125 MiB。若每个不同的主 K/V 分片键都附带一整份索引，TP2 相比单份就多 1.3125 MiB/块。32 组各 65 个共享块会多约 2.67 GiB。这个数仅表示重复一份的敏感度，实际应核对[索引布局](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/models/qwen4_exp/common/qsa_indexer.py#L964-L977)、注册段和每个物理键的分配量。
3. **驱逐会影响整块恢复。** PP 阶段使用不同键。对一个需要 4 片的块，3 片可读仍不能恢复该块。按键数回收、逐键取整、分片被分别驱逐和异步提交，都会影响恢复位置。不能把单键命中率当作 token 命中率，也不能假设各分片独立。Mooncake 和 MemCache 的[逐层查询](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/layerwise_keys.py#L108-L119)使用各自后端提供的键和阶段范围。V1.5 仍按逻辑组做回放。
4. **HBM 会改变外池接收到的流量。** 每卡分得的层、KV 头和权重变化都会影响可用块数。此版 [vLLM 的缓存规划](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/v1/core/kv_cache_planning.py#L1452-L1467)会将各 rank 的块数统一到最小值。优先使用引擎实际可用的块数，不把各卡相加。即使关闭 HBM 跨请求复用，单 P 调度仍需工作空间。启用时要分别观察外池命中率 `E/(T−H)` 与综合复用率 `(E+H)/T`。

## 与现有 PC90 结果怎样对照

沿用[单 P 并发输入](../../examples/qwen38-pc90/concurrent.json)。正式请求 128 × 131,072 token，重复率 0.9，每组预热一次，并发 32，预算 8,192，MemCache 单实例，水位 90% / 80%，关闭 HBM 跨请求复用，外池目标 88%。每组共享 `floor(117,964 / 1,792) = 65` 个完整块。

| 前缀组数 | 只计共享主 K/V | 1,039 个可用槽的首档 | 2,079 个可用槽的首档 | 128 GiB 外池命中率 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.666 GiB | 6 GiB | 6 GiB | 88.87% |
| 32 | 85.313 GiB | 205 GiB | 205 GiB | 0% |

表中第二列仅为不重复的共享主 K/V。完整回放还包括索引、状态、请求后缀、分配和驱逐。两组分别从 1 扫至 12 和 244 GiB，步长 1 GiB。32 组在两种预算下均为 204 GiB 命中 86.7844%，205 GiB 命中 88.8672%。这里只改变 `--hbm-blocks`，程序会扣除 1 个空槽，未改变物理分片。可在根目录复算后两档。

```powershell
python run.py replay --model qwen3.8-flash-next --prefix-num 32 --prefix-test --scheduler concurrent --no-hbm --hbm-blocks 1040 --current-gib 128 --external-target-pct 88 --min-gib 204 --max-gib 205 --grid-mode exact --backend memcache
```

将 `1040` 改为 `2080` 即可重复对照。**不能据此把 205 GiB 当成 TP2 的实测推荐。** [A5 官方部署](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/docs/source/tutorials/models/Qwen3.8-Flash-Next.md#L2527-L2557)还使用 TP2、PP1、DP2、MXFP8 KV、BF16 SSM 和 MTP 2，与表中精度和分支均有差异。

### 开启本地复用后，外池指标为何会变化

仍用 32 组预热，固定外池为 128 GiB。将命令的 `--no-hbm` 换为 `--hbm`，扫描上下限都改为 128，依次传入 `--hbm-blocks 1040`、`2301`、`2561`。以下为独立选择的工作空间样本，不对应特定 TP 或 PP。

| 可用槽 | HBM 命中率 | 外池命中率 | 综合复用率 | 外池无限容量时的外池命中率 |
| ---: | ---: | ---: | ---: | ---: |
| 1,039 | 0% | 0% | 0% | 88.87% |
| 2,300 | 8.33% | 15.15% | 22.22% | 87.86% |
| 2,560 | 88.87% | 0% | 88.87% | 0% |

第二行，HBM 恢复了 1,397,760 个 token，外池再恢复 2,329,600 个。外池命中率为 `2,329,600 ÷ (16,777,216 − 1,397,760)`。第三行，所有可共享完整块已由 HBM 提供，剩余请求内容在池里没有可复用的前缀。若目的是降低重算量，跨并行配置比较时还要看综合复用率。若目的是验证外池自身的能力，则固定输入、调度预算和发布规则，关闭 HBM 跨请求复用再比较。

## 实现进度

[分片布局](../../src/kvpool_advisor/parallel.py)记录按阶段、缓存组、写入者推导的分片大小。[分片回放](../../src/kvpool_advisor/sharded_pool.py)把分配与驱逐交给所选后端，按整组可读性判断恢复。缺少逐层布局的目录条目按已知层数和头数等效估算。Flash-Next 的索引复制、PLE 归属和组内合并仍需从目标部署核实。
