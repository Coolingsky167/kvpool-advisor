# DeepSeek-R1 的两组 AISBench PC90 容量复核

**按原始请求顺序，2 GiB 在两组测试中都没有达到 95% 收益保留目标。** 采用 R1 默认聊天模板时，1 组和 32 组按整 GiB 扫描，首个达标容量分别为 **4 GiB 和 138 GiB**。这些数值是关闭 HBM 的单层模拟结果，适用于比较缓存算法。尚未实测并发调度、MemCache 写入或水线驱逐。

## 使用的数据

已从 [aisbench_auto_tools_prefix 固定版本](https://github.com/rayn-zzz/aisbench_auto_tools_prefix/tree/4f47a7cfa45bbf6f38ade57ec05120f1e0301de6) 直接调用参数解析与 `create_gsm8k_dataset`，在两个隔离目录各生成 128 条 GSM8K 请求。使用仓库自带语料、[DeepSeek-R1 分词器与聊天模板](https://huggingface.co/deepseek-ai/DeepSeek-R1/tree/56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad)、Transformers 4.57.3、PyTorch 2.8.0 CPU 和 Tokenizers 0.22.2。没有启动模型或向推理服务发请求。

```text
--input_len 131072 --output_len 1 --data_num 128 --concurrency 32 --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.9 --seed 1024 --prefix_num 1
--input_len 131072 --output_len 1 --data_num 128 --concurrency 32 --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.9 --seed 1024 --prefix_num 32
```

按自动生成方式省略 `--dataset`，`--prefix_num` 使用单下划线。[生成器](https://github.com/rayn-zzz/aisbench_auto_tools_prefix/blob/4f47a7cfa45bbf6f38ade57ec05120f1e0301de6/generate_dataset.py#L269-L309) 先取 117,964 个前缀 token，插入 3 个随机 token，再接 13,105 个后缀 token。前缀按行号轮转。`--seed 1024` 用于随机分隔串，抽取前缀语料发生在设种之前，同参数重新生成可能有细微差异。已保存此次数据的 SHA-256 和逐请求块标识。

[工具默认禁用额外预热](https://github.com/rayn-zzz/aisbench_auto_tools_prefix/blob/4f47a7cfa45bbf6f38ade57ec05120f1e0301de6/aisbench_test.py#L110-L115)，`--prefix_test` 未开启。本次主表额外假设起始缓存为空，128 条全部计分。命令并不会清空线上缓存。并发 32 和速率 0 仅记录，模拟中每条请求写完后才处理下一条。

## 结果

DeepSeek-R1，KV FP8，512 token 一块，每块 17,989,632 B。按单层前缀 LRU 计费，尾块占整块、命中按实际 token。表中均为可用于缓存的净容量，不含外池额外预留、已有占用、暂存或水线。

| 输入形式 | 前缀组 | 总输入 token | 2 GiB 命中率 | 2 GiB 保留率 | 无限容量命中率 | 95% 首档，步长 1 GiB | 整批去重净容量 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 工具等长合成 | 1 | 16,777,216 | 45.73% | 51.30% | 89.14% | 4 GiB | 59.61 GiB |
| 生成器正文 | 1 | 16,777,220 | 45.73% | 51.30% | 89.14% | 4 GiB | 59.68 GiB |
| 正文加 R1 模板 | 1 | 16,777,860 | 45.73% | 51.30% | 89.14% | 4 GiB | 61.76 GiB |
| 工具等长合成 | 32 | 16,777,216 | 0% | 0% | 67.38% | 137 GiB | 179.07 GiB |
| 生成器正文 | 32 | 16,777,221 | 0% | 0% | 67.38% | 137 GiB | 179.15 GiB |
| 正文加 R1 模板 | 32 | 16,777,861 | 0% | 0% | 67.38% | 138 GiB | 181.21 GiB |

收益保留率为当前命中 token 数除以无限容量命中 token 数。启用页面默认的 50% 统计预热后，前 64 条只更新缓存，两组的无限容量命中率都约为 89.84%，本次整 GiB 达标档位没有改变。原页面的 32 条 × 8,192、4 组场景只含 262,144 个目标输入 token，为本次规模的 1/64。

### 为什么 32 组需要更多空间

逐条重新分词后，正文同组最长公共前缀有 117,963～117,964 个 token，均覆盖 230 个完整块。1 组只需在相邻请求间保留同一段前缀，32 组要隔 31 条请求才会复用。32 组的公共块就占 123.31 GiB，期间写入的后缀也会参与 LRU 驱逐。2 GiB 只能放 119 块，按[单层算法的小容量规则](../../src/kvpool_advisor/single_cache.py)长请求写入时会再失去一个新叶块，1 组下次能复用 118 块，32 组下次访问时已无命中。

[参考的 AISBench 题目模板](https://github.com/AISBench/benchmark/blob/637bf6a9442fb3bbfa988cfd2c1a29b6c6e8be7b/ais_bench/benchmark/configs/datasets/gsm8k/gsm8k_gen_0_shot_cot_str_perf.py#L6-L13) 使用 question 字段。[聊天接口](https://github.com/AISBench/benchmark/blob/637bf6a9442fb3bbfa988cfd2c1a29b6c6e8be7b/ais_bench/benchmark/models/api_models/vllm_custom_api_chat.py#L140-L158) 的近似采用单条 user 消息和 R1 自带模板，打开生成提示，不再添加额外特殊 token。此次每条增加 5 个 token，全部跨到第 257 块。实际服务模板未知。

| 本次轨迹 | 95% 首个达标块数 | 前一块保留率 | 达标块保留率 | 前一整 GiB 保留率 | 首个达标整 GiB 保留率 |
|---|---:|---:|---:|---:|---:|
| 1 组正文和模板 | 220 | 94.78% | 95.22% | 3 GiB，77.39% | 4 GiB，100% |
| 32 组正文 | 8,156 | 94.75% | 95.18% | 136 GiB，78.22% | 137 GiB，100% |
| 32 组模板 | 8,186 | 94.78% | 95.22% | 137 GiB，91.30% | 138 GiB，100% |

### 复核资料

[对比数据](../../examples/r1-pc90-aisbench/compare.csv) 含合成、原文、聊天模板三组口径，以及 0 和 64 条预热结果。[1 组样本](../../examples/r1-pc90-aisbench/group-1/) 和 [32 组样本](../../examples/r1-pc90-aisbench/group-32/) 保留了生成参数、分词长度统计和两类逐请求路径。`hash_ids` 为同一条轨迹内由父块和当前 token ID 序列联合确定的编号，不能跨文件比较，也不代表 MemCache 的实际物理键。

原文和聊天模板路径直接传给工具的 `run_single`。按块检查首个达标点和前一块，并将能容纳最长请求的候选点与 `measure_curve` 对照。以下命令在项目根目录运行，复核网页当前的**等长合成**模型，分别得到 4 和 137 GiB。现已内置两组原文和聊天模板轨迹，也可[导入 JSONL](../usage.md#导入真实请求)。两份生成器原文各以 raw 和 chat 重新分词，512 条记录的长度与每个路径编号均与本次存档一致。

```powershell
python run.py replay --config examples/r1-pc90-aisbench/group-1/planner-input.json
python run.py replay --config examples/r1-pc90-aisbench/group-32/planner-input.json
```
