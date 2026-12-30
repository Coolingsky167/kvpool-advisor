# Qwen3.8-Flash-Next 在 Ascend 上如何写入 MemCache

**结论**　vLLM Ascend 有该型号的 950DT（A5）PD 分离、三层池化部署示例。P 侧通过 AscendStore 逐层保存。能公开复用的对象包括主 KV 与压缩索引所在的组，以及满足保存条件的状态组。实际写入量需要知道每组的物理布局、请求被切分的位置和已有 key。仅凭模型名与 `4096`，推不出每请求写多少份状态，也推不出实机 DRAM 的最小值。[官方池化章节](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/docs/source/tutorials/models/Qwen3.8-Flash-Next.md#L1930-L1934) [950DT 启动命令](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/docs/source/tutorials/models/Qwen3.8-Flash-Next.md#L2527-L2557)

## 1. 先确认型号和部署

本次按本地只读源码 [vLLM e87f2af](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/model_executor/models/registry.py#L645-L648)、[vLLM Ascend 5e44f88](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/models/__init__.py#L61-L74)、[MemCache 938f1b2](https://gitcode.com/Ascend/memcache/blob/938f1b2d80bb23fa9b6bd4629e839c8407da52f1/src/memcache/csrc/meta_service/mmc_blob_allocator.cpp#L320-L329) 分别核对。文档覆盖的版本见[官方说明](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/docs/source/tutorials/models/Qwen3.8-Flash-Next.md#L11-L15)。三份本地代码没有联编、实机部署验证，不能保证它们恰好配套。

[Qwen 官方配置](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json#L2-L113)写明 `Qwen4ExpForConditionalGeneration` / `qwen4_exp`。主干 48 层中，12 层为 full attention，36 层为 linear attention。另有 1 层 MTP 草稿层，PLE 配置在第 2 号层。Ascend 的 [Qwen4Exp 实现](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/models/qwen4_exp/model.py#L393-L436)明确指向 Qwen3.8-Flash-Next。不能凭类名把其他 Qwen4、Qwen3Next 的结论套来。例如[名称含 Qwen38 的 PD 测试](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/tests/e2e/pull_request/four_card/test_qwen38_pd_pool.py#L37-L47)默认用 Qwen3.8-27B，不能证明本模型的行为。

| 项目 | 950DT 官方池化示例 |
| --- | --- |
| 权重与缓存 | `Eco-Tech/Qwen3.8-Flash-Next-w4a8c8-mxfp`，KV 为 MXFP8，跳过层 48，SSM 为 BF16 |
| 并行 | 每侧 TP2 × PP1 × DP2，P 用卡 0–3，D 用卡 4–7 |
| 调度 | `block_size=1792`，`max_num_batched_tokens=8192`，`max_num_seqs=128`，`max_model_len=141312` |
| 前缀与草稿 | 两侧开启前缀缓存，Mamba 需 align 模式，`qwen3_5_mtp` 每轮推测 2 个 token |
| 传输 | MultiConnector 下 MooncakeConnectorV2 负责 P→D。AscendStoreConnector 使用 MemCache，P 为 producer 且逐层，D 为 consumer 且非逐层 |

依据为[P 侧配置](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/docs/source/tutorials/models/Qwen3.8-Flash-Next.md#L2527-L2557)、[D 侧配置](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/docs/source/tutorials/models/Qwen3.8-Flash-Next.md#L2613-L2636)与[兼容性说明](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/docs/source/tutorials/models/Qwen3.8-Flash-Next.md#L2681-L2687)。D 端挂载连接器不能直接按第二份写入计费。默认 `kv_consumer` 关闭查询，且 `save_decode_cache=False`，没有 PUT 权限。改动角色或选项需重新判断。[权限判断](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L104-L113) [解码保存条件](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L601-L630)

## 2. 哪些数据能成为外池对象

[Ascend 分组逻辑](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/models/qwen4_exp/cache_config.py#L316-L338)按张量用途和缓存规格识别角色，再按[组装规则](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/models/qwen4_exp/cache_config.py#L1009-L1061)合并。以下描述的是普通、可跨请求复用的完整 key。

| 数据 | 保存口径 |
| --- | --- |
| QSA 主 K/V、压缩索引 K | 主 K/V 与压缩索引归入同一组。索引压缩比为 4。完整可发布前缀内的块是候选。需按注册的实际段长计量，量化附加数据也会占空间。[量化布局](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/models/qwen4_exp/qsa.py#L2338-L2362) |
| QSA 原始索引暂存 | 单列为循环缓冲区。其管理器[禁止前缀复用](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/v1/core/single_type_kv_cache_manager.py#L1558-L1575)，普通公开写入会[过滤非复用组](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/cache_config.py#L243-L252)。不能把每个暂存区都加到公共状态 key 上。 |
| GDN | 卷积历史和递归状态按 MambaSpec 管理。恢复机制可能增加第三段。兼容的层按槽位数分组，草稿与主干、不同几何规格分开。只有可恢复且有物理块的保存位置才有机会写出。[形状与精度分支](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/models/qwen4_exp/model.py#L408-L436) |
| PLE | 有独立[短卷积状态](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/models/qwen4_exp/amd/ple_layer.py#L515-L529)。[共享页对齐时排除 PLE](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/models/qwen4_exp/model.py#L432-L436)不能证明它一律不写外池。需核对运行时分组、注册段与保存掩码。整张 embedding 表不属于这些状态。 |

**块大小也受模型约束。** 对普通 QSA，Ascend 要求块长是 128 的倍数，并至少能在单层 K/V 页中放下该 rank 最大的 SSM 状态。以 TP1、PCP1、BF16 KV、FP32 SSM、无额外恢复或草稿的普通规格为例，单层 SSM 为 `48 × 128 × 128 × 4 = 3,145,728 B`，KV 每 token 为 `2 × (256 + 256) × 2 = 2,048 B`。只看 SSM 需 1,536 token。实际自动对齐还包括卷积的 61,440 B，因此本例为 1,664 token。128 是对齐单位。详见[混合页与 BF16 参数复核](v1.6.2-pp.md)。INT8 C8 和 QSAMXFP4 有专门分支。此处仅说明普通规格的一项下限，950DT 量化示例应按第 1 节独立核算。[状态形状](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/model_executor/layers/mamba/mamba_utils.py#L275-L299) [对齐单位](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/models/qwen4_exp/gbsa_union.py#L17) [检查及例外](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/models/qwen4_exp/cache_config.py#L467-L484)

## 3. 从请求到已提交的 key

1. **先查本地，再判断外池的增量。** vLLM 先取[本地前缀](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/v1/core/sched/scheduler.py#L697-L710)，再让[连接器查询](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/v1/core/sched/scheduler.py#L1189-L1198)。在该路径中，同一候选块需要的[所有物理 key 都可读](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_scheduler.py#L502-L554)，还要满足[跨组可恢复条件](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_scheduler.py#L348-L391)。外池可补充的 token 数为 `max(0, 外池可恢复前缀 − 本地命中前缀)`，受[前缀上限和角色限制](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L262-L340)。单个 key 存在不等于能复用整段。
2. **确定本步终点。** `T = 已计算 token 数 + 本步实际调度 token 数`。[调度器](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/v1/core/sched/scheduler.py#L582-L694)根据剩余预算、对齐、前缀分叉与尾部边界切分。例如从零开始，单请求占满 8,192 预算，块长 1,792，走普通非末段向下对齐分支且无更早停点时，候选终点为 `4 × 1,792 = 7,168`。并发或已有命中会改变终点。[传递给连接器的长度](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L466-L545)
3. **限定可发布范围。** 设 G 为可缓存组有效块长的最小公倍数，h 为哈希块长，H 为已有完整哈希数。在通常丢弃残块的路径上，完整保存上限为 `G × min(⌊T/G⌋, ⌊H/(G/h)⌋)`。还要排除已保存、仅加载或禁止保存的范围。[粒度](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_scheduler.py#L119-L161) [plan_save](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/request_state.py#L170-L248) [前瞻 token 对哈希的影响](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/v1/core/kv_cache_utils.py#L1013-L1039)
4. **逐组筛选。** [协调器计算保存掩码](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/coordinator.py#L272-L324)。对 MemCache 逐层 GVA 路径的 align 状态组，若非末段的实际终点恰好落在本组可保存的整块末尾且满足传输对齐，worker 还会[补保留该段最后一块的状态](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/pool_worker.py#L1323-L1385)。不能据此推断每个完整块都有状态。末段、回放位置与额外保留间隔另受[缓存配置](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/config/cache.py#L289-L295)和掩码约束。
5. **去重、分配并提交。** [链式前缀哈希](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/v1/core/kv_cache_utils.py#L747-L776)包含父前缀、当前 token 和附加信息。[多组完整 key](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py#L199-L217)形如 `model@group_id[@ppN]@hash@head_or_tp_rank`。worker 要有保存权限和写入归属，块必须有有效物理 ID、掩码及哈希。[GVA 逻辑](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/gva.py#L144-L290)跳过已在 DRAM 或 SSD 提交的 key 及本步重复分配，按组申请空间。逐层复制完成后才[通知写入完成](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/kv_transfer.py#L816-L846)。启用 layerwise offload 时还可能有[请求私有的残块](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/layerwise/planes/gva.py#L294-L318)，需另计。

还要区分两种边界。[默认状态保留间隔](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/v1/core/single_type_kv_cache_manager.py#L2097-L2137)为 `0` 时只保留可达边界，正值会额外保留间隔端点，`None` 表示密集保留。[原请求重发与追加下一轮](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/v1/core/kv_cache_coordinator.py#L61-L80)可能用到不同的最后一块。前者要给 logits 或哈希前瞻留出 token，后者可考虑完整提示。第 4 步的实际分段补存来自 [MemCache 选择的 GVA 路径](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/backend/memcache_backend.py#L304-L308)，不能只看这个保留间隔。

## 4. 为什么 4,096 不能直接当写入间隔

- **调度预算，单位为 token。** [官方配置表](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/docs/source/tutorials/models/Qwen3.8-Flash-Next.md#L2910-L2938)里 950DT 混部为 4,096，池化 P、D 各为 8,192。预算由同一步的请求共享。
- **分配对齐，单位为字节。** MemCache 在[分配对象](https://gitcode.com/Ascend/memcache/blob/938f1b2d80bb23fa9b6bd4629e839c8407da52f1/src/memcache/csrc/meta_service/mmc_blob_allocator.cpp#L66-L75)时调用[4,096 字节向上对齐](https://gitcode.com/Ascend/memcache/blob/938f1b2d80bb23fa9b6bd4629e839c8407da52f1/src/memcache/csrc/meta_service/mmc_blob_allocator.cpp#L320-L329)，最大值模式还可能放大对象。应按各物理 key 分别处理。
- **工具中的固定切分。** [固定端点策略](../../src/kvpool_advisor/policy.py#L23-L39)假设请求独占预算并保留最后可发布整块。它给出一种可复算的场景，不能取代调度记录。

### 按官方块长看 PC90 的边界

假设分词后每条 131,072 token，前 117,964 token 在组内相同，各组不同，后缀均不同。只看块长 1,792 的一组主 KV，每条有 73 个整块和 256 个尾部 token，其中 65 块完整共享。128 条请求、g 组前缀，对应 `65g + 8 × 128` 个不同的完整前缀，g 为 1 和 32 时分别是 1,089 和 3,104 个。这里还没有按物理分片拆 key，也没有计状态。

如果连续按每次 7,168 token 切分，最后一个仍完全共享的分段终点是 114,688，第 65 个共享块却结束在 116,480。若后者没有可读的 GDN 状态，只有该位置的主 KV 不能让下一条请求从那里续算。调度器若在共享边界提前停下并成功保存状态，结果就可能不同。这是需要实际分段记录的原因。

### PC90 旧口径的复算示例

为解释固定切分结果，特意采用逻辑块长 128、每步预算 4,096、BF16 KV 与索引、FP32 递归状态、无草稿、冷启动整批保留。**这组逻辑参数过不了第 2 节普通规格的块长检查，以下数值不能用作 A5 配置建议。**

每条输入 131,072，共 128 条。共享部分取 117,964 token，折合 921 个完整共享块，私有部分还有 103 个块。每条有 32 个固定状态端点，其中 28 个在共享区。设前缀组数为 g，则主数据块数为 `921g + 103 × 128`，状态端点数为 `28g + 4 × 128`。按该口径每主块 3,244,032 B，每份状态从 115,654,768 B 对齐为 115,658,752 B。[工具中的状态估算](../../src/kvpool_advisor/hybrid_bytes.py#L119-L128)还包括索引暂存和 PLE 估值。

| 前缀组数 | 去重主块 | 去重状态端点 | 两项相加的整批净量 |
| ---: | ---: | ---: | ---: |
| 1 | 14,105 | 540 | 100.78 GiB |
| 32 | 42,656 | 1,408 | 280.54 GiB |

## 5. 本次修正后的外池估算

解码器单请求总量仍保留目录统计。外池检查点只计入拟发布张量。普通 TP1、无草稿、BF16 卷积、FP32 递归状态下，GDN 为 `36 × (61,440 + 3,145,728) = 115,458,048 B`，PLE 短卷积为 `2,560 × 4 × (4−1) × 3 × 2 = 184,320 B`。合计 **115,642,368 B**，已经按 4 KiB 对齐。移除 12,384 B 原始索引暂存估值和 16 B 历史 token ID。后者由[请求维护的历史 token](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/models/qwen4_exp/model_state.py#L190-L216)提供。[PLE 卷积形状](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/models/qwen4_exp/amd/ple_layer.py#L443-L453) [状态尺寸](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/model_executor/layers/mamba/mamba_utils.py#L252-L299)

上述历史对照合并了同一位置的状态，1 组整批净量为 100.773 GiB，32 组为 280.516 GiB。见[两种块长的历史对照](qwen38-pc90.md)。V1.6.1 在 PP1、无草稿、align 的普通 BF16 路径中，按三个 GDN 组和一个 PLE 组分别写入。每个有效端点的状态键数为 4 × TP，每个完整块的压缩索引随主 KV 保存 min(TP, 2) 份。见[物理键、源码验证及容量变化](v1.6.1-flash-next.md)。

## 6. 怎样与实机对账

记录最终生效的块长、组 ID、组内层与缓存精度、每个 rank 的 `group_block_len`、写入归属和 `put_step`。再逐步记录 T、保存范围、组掩码、物理 key、`batch_alloc` 字节与提交结果。通常每个 key 申请该组本地各段长度之和。共享 DCP 分片等分支另有 2 MiB 步长对齐。[外池申请字节与注册段](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/pool_worker.py#L667-L741)

冷启动、单副本、无驱逐的整批保留，可对成功写入的不同物理 key 累加实际分配字节。若要找给定命中收益的最小 DRAM，还需按实际访问顺序回放本地命中、外池可恢复前缀及驱逐。存在 SSD、临时残块、预留或多副本时，应分别核对 DRAM 驻留峰值与临时占用，避免把累计写入字节当成容量。
