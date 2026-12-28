# Qwen3.8-Flash-Next 的 PC90 前缀预热验证

> 本页保留 V1.2 的算法与历史结果。当前版本和验证脚本已改用按键数驱逐，见 [V1.3 源码核对与 PC90 结果](v1.3-memcache.md)。

[可复算场景](../../examples/qwen38-pc90/v1.2/prefix-test.json) · [离线报告](../../examples/qwen38-pc90/v1.2/prefix-test.html) · [逐档 CSV](../../examples/qwen38-pc90/v1.2/prefix-test.csv) · [独立核验脚本](../../tests/verify_flash_prefix_test.py)

## 结果

完整池化口径，关闭 HBM 跨请求复用，单个 LocalService，纯 DRAM，1 GiB 步长，高低水位 90% / 80%。按请求顺序逐条执行，写入同步生效。首档指在全部已扫描档位中，无写入失败且命中 token 数与无容量淘汰回放相同的最小容量。

| 前缀组 | 前缀预热 | 额外请求 | 正式命中 token | 理论最高外池命中率 | 128 GiB 命中率 | 低一档的命中率 | 达到上限的首档 | 无淘汰净量 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 关 | 0 | 14,565,376 | 86.82% | 86.82% | 5 GiB 为 0% | 6 GiB | 89.142 GiB |
| 1 | 开 | 1 | 14,909,440 | 88.87% | 88.87% | 5 GiB 为 0% | 6 GiB | 75.464 GiB |
| 32 | 关 | 0 | 11,010,048 | 65.63% | 0% | 188 GiB 为 64.30% | 189 GiB | 227.791 GiB |
| 32 | 开 | 32 | 14,909,440 | 88.87% | 0% | 168 GiB 为 87.67% | 169 GiB | 217.451 GiB |

四个场景分别从 1 GiB 扫描至 100、84、254、242 GiB，共 680 个容量点。每档独立执行，包含驱逐，不假设命中率单调。首档允许淘汰用过的独立后缀，通常小于整批留存需要的容量。主机可注册净预算未指定。

## 为什么从 64 块变成 65 块

命令使用 `--input_len 131072 --output_len 1 --data_num 128 --concurrency 32 --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.9 --seed 1024`。前缀组数分别为 1 和 32。开启时追加 `--prefix_test`，使用默认 `--dp 1`。`--dataset xx` 只作占位。种子用于记录，合成模型按共享键和独立后缀生成顺序，不做真实分词。

1. 两组正式输入都为 128 × 131,072 = 16,777,216 token。共享前缀向下取整为 117,964 token，包含 65 个完整块和 1,484 token 尾段。
2. 逻辑块长 1,792，单步预算 8,192，固定切分每步最多 4 个完整块。冷起时每组首条完整请求依次在第 4、8、…、64、68、72、73 块保存状态。共享部分止于第 65 块，最近可恢复位置在第 64 块。
3. 冷起时每组首条未命中。1 组可命中 127 × 64 × 1,792 个 token。32 组轮转，每组 4 条，其中 3 条可命中，合计 96 × 64 × 1,792 个 token。
4. 开启预热时额外发送短前缀。预热请求到达第 64 块后，只剩一个完整块，末次可以在第 65 块保存状态。正式 128 条都可复用 65 块。额外的 117,964 或 3,774,848 个预热 token 不计入分母。正式命中率为 128 × 65 × 1,792 ÷ 16,777,216 = 88.8671875%。
5. 预热后从第 65 块续算，保存位置变为第 69、73 块。无淘汰时，完整前缀键数为 65 × 组数 + 8 × 128。状态数从 16 × 组数 + 3 × 128 变为 17 × 组数 + 2 × 128。四组的逐键去重净量均与无限容量回放峰值相等。

[前缀生成](https://github.com/rayn-zzz/aisbench_auto_tools_prefix/blob/4f47a7cfa45bbf6f38ade57ec05120f1e0301de6/generate_dataset.py#L269-L309)和[分阶段执行](https://github.com/rayn-zzz/aisbench_auto_tools_prefix/blob/4f47a7cfa45bbf6f38ade57ec05120f1e0301de6/aisbench_test.py#L506-L539)用于确定请求和计分窗口。固定切分和按状态恢复的建模依据见 [vLLM 调度](https://github.com/vllm-project/vllm/blob/e87f2af7a56295e0ada7df45ca9ef681f033bc83/vllm/v1/core/sched/scheduler.py#L608-L694)及 [AscendStore 匹配](https://github.com/vllm-project/vllm-ascend/blob/5e44f8872cc5ea4eac8793e7fad73b32e8585a3a/vllm_ascend/distributed/kv_transfer/kv_pool/ascend_store/coordinator.py#L266-L336)。

## 32 组预热后为什么 128 GiB 仍为零

预热共写入 32 × (65 + 17) = 2,624 个键。无驱逐时仅预热前缀就需要 146.568 GiB。128 GiB 的高水位为 115.2 GiB，预热阶段已经驱逐 692 个键。正式请求按同一组序轮转，失去必要前缀的请求会重算并写入，后续组的必要前缀继续被驱逐。正式测量期累计驱逐 11,762 个键，128 条均未恢复。

163 GiB 时预热可以全部写完，但第一批正式请求的后缀还会占用池空间。164 GiB 时命中率为 83.95%，169 GiB 首次命中全部可恢复前缀。精确目标若为 88.87%，会略高于实际的 88.8671875%。选档按原始 token 比较。

## 验证范围与复算

使用目录模型、BF16 KV 及索引、FP32 递归状态、固定切分和单副本。Flash-Next 的 GDN 与 PLE 状态按保存位置合并估算。HBM 开关只控制跨请求复用。真实并发、分词、物理分组、异步提交及服务端计数口径都需要实机校准。本次未在 A5 节点压测。

网页从 Qwen3.8-Flash-Next 的 1 组或 32 组示例进入，选择预热开关后点击计算。单层网站算法没有混合模型状态约束。使用相同 1,792 块长、无 HBM 的网站对照口径时，冷起 1 组和 32 组分别为 88.17% 和 66.65%，预热均为 88.87%。两种算法的结果应分开解释。

在项目目录运行下列命令可重新生成报告与逐档数据。核验脚本也会检查修改命中率目标时只读取缓存，并分别检查 90% 不可达和精确上限达标。

```powershell
python tests/verify_flash_prefix_test.py
python run.py replay --config examples/qwen38-pc90/prefix-test.json --format html -o pc90.html
```
