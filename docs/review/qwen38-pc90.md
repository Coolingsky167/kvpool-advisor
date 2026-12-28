# Qwen3.8-Flash-Next 的 PC90 容量复核

**32 组原先的 99 与 233 GiB 使用了两套规则。** 旧界面关闭 HBM 时也取消了状态、对齐与高低水位，切换成网站前缀 LRU。现在「计算口径」决定这些规则，「HBM 跨请求复用」只决定本地能否命中。负载保持不变。结果均为离线模拟，未在 A5 上执行推理或测量 MemCache。

[1 组场景](http://127.0.0.1:61120/replay/q38-1) · [32 组场景](http://127.0.0.1:61120/replay/q38-32) · [源码核查](qwen38-memcache.md) · [1,264 个逐档结果](qwen38-sweep.csv) · [32 个网站图点](pc90-site.csv)

## 冷起回放

128 条 × 131,072 输入，输出 1，共 16,777,216 输入 token。合成器按组轮转，`repeat_rate=0.9`，`seed=1024` 只记录，`prefix_test=false`，`request_rate=0`。并发 32 只记录，按请求顺序同步回放，无 SSD。KV 和索引按 BF16，SSM 用 FP32，单写入者、TP1、无草稿。开启本地复用时用 44 GiB 等效预算。关闭后仅保留单请求工作空间。

目标为相同条件下**无限外池增量的 95%**，容量步长 1 GiB。表中比率均为收益保留率，不能当作占全部输入的命中率。

| 规则 | 分组 | 关闭 HBM | 开启 HBM | 前一档 → 入选档的保留率，关闭 HBM | 整批净量 |
|---|---:|---:|---:|---:|---:|
| 池化，128 块长，4,096 预算 | 1 | 8 GiB | 8 GiB | 0 → 100% | 100.773 GiB |
| 同上 | 32 | 233 GiB | 233 GiB | 0 → 95.65% | 280.516 GiB |
| 池化，1,792 块长，8,192 预算 | 1 | 6 GiB | 6 GiB | 0 → 100% | 89.142 GiB |
| 同上 | 32 | 184 GiB | 184 GiB | 92.19% → 95.31% | 227.791 GiB |
| 网站算法，128 块长 | 1 | 3 GiB | 无外池增量 | 71.66% → 100% | 42.615 GiB |
| 同上 | 32 | 99 GiB | 99 GiB | 75.24% → 100% | 128.874 GiB |

**应用边界**　128 仅用于复现旧口径，在这组普通 BF16 KV、FP32 SSM、TP1 参数下，Ascend 页约束要求至少 1,536 且按 128 对齐。第二组只借用[官方池化样例](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen3.8-Flash-Next.html)的块长和调度预算，控制其他参数不变。该样例实际还使用量化、TP2、DP2、MTP 和不同的 SSM 精度。**184 和 233 GiB 都不能直接作为 A5 注册容量。** 算法依据和应采集的物理 key 见[源码核查](qwen38-memcache.md)。

网页示例缩小扫描区间以加快交互。独立脚本从 1 GiB 起逐档检查，1 组到 16 GiB，32 组按表中三套规则分别到 240、212 和 132 GiB，未在两次测点间插值。32 组相同规则下，开关 HBM 的各档命中量、写入量和驱逐量均相同。配置和负载变化后需重算。

## 为什么 128 GiB 为零，233 GiB 又能达标

- 128 token 一块时，共享 `floor(117964/128) = 921` 块，每个请求另有 103 个私有块。每块主 KV 为 3,145,728 B，压缩索引为 98,304 B。网站对照每块收费 3,244,032 B。32 组首轮共 32,768 块，恰好 99 GiB。第 33 条请求可以复用 117,888 token。
- 池化模拟每个逻辑保存位置合并 GDN 和 PLE 的有效张量，共 115,642,368 B。假设每次独占 4,096 token 预算，首轮每条新增 32 份。首轮总量变为 **99 + 110.285 = 209.285 GiB**。驱逐高低水位为 90% 和 80%。128 GiB 只有 115.2 GiB 的高水位。232 GiB 的高水位为 208.8 GiB，首轮结束前就会淘汰最早的前缀，按轮转顺序再次访问时连续失配。233 GiB 的高水位为 209.7 GiB，能保留首轮。这个判断解释了跳变，最终选档仍按全部 128 条逐请求实算。
- 第 33 条只能从第 896 块的检查点恢复，即 114,688 token。无限容量增量为 `96 × 114688 = 11,010,048`。233 GiB 实得 10,530,816，占全部输入 62.77%，保留无限增量的 95.65%。238 GiB 达到 100% 保留。切换到 1,792 / 8,192 后，每步通常推进 `floor(8192/1792) × 1792 = 7168` token，冷请求在本策略下有 19 个候选端点，末段只保留最后完整块。实际调度不保证如此切分。
- 1 组时，默认 HBM 状态策略只保留末尾和已识别分叉。R2 在本地匹配 921 个主块，却没有配套的中间状态，故本地可恢复 0。外池有第 896 块的状态。网站算法只看前缀，若额外开启 HBM，本地已覆盖全部 14,971,776 个可复用 token，外池保留率分母为零。此时不给正容量推荐。

## 用 Customize trace 复核

1. 下载或直接打开 [pc90-1.jsonl](../../examples/qwen38-pc90/pc90-1.jsonl) 和 [pc90-32.jsonl](../../examples/qwen38-pc90/pc90-32.jsonl)。这两份是本工具的合成负载。每行仅包括 `input_length`、`block_size` 和按首次出现重编号的 `hash_ids`，保留前缀共享关系和请求顺序。
2. 已在[网站 Customize trace](https://kvcache.ai/tools/kv-cache-hit-rate-simulator/)分别加载这两个文件。选择 Qwen3-8B 和 Qwen3.5-9B，BF16/FP16，128 token 一块，只取 LRU 标签。本地用同一文件导入，网站对照，关闭 HBM，**预热 50%**。两边均为前 64 条预热、后 64 条计分，计分输入 8,388,608，上限 7,544,832，网站显示 89.9%。
3. 32 个图点的块数和显示到一位小数的命中率全部一致，其中 31 个有有限容量回放值。Qwen3.5-9B 单组 32 GiB 在预热期仅填 7,513 / 8,192 块，网站用上限补点后停止，本地保留实算值并排除选档。见[网站逻辑](https://github.com/kvcache-ai/kvcache-blog/blob/910ff5cfc6937b79d199124a41dab2a396c920d4/assets/js/kv-cache-lab.js#L1882-L1900)。
4. 32 组的 Qwen3.5-9B 在 64 GiB 为 0%，128 GiB 为 89.9%。Qwen3-8B 网站展示到 512 GiB 仍为 0%，此时只容纳 29,127 块，少于首轮 32,768 块。两个模型验证了不同每块成本下的曲线。

**Flash-Next 额外验证**　网站自定义菜单提供的是 Qwen3.8-2.4T-A95B，未列出 Flash-Next。另在本地调用原版 [kv-cache-lab.js](https://github.com/kvcache-ai/kvcache-blog/blob/910ff5cfc6937b79d199124a41dab2a396c920d4/assets/js/kv-cache-lab.js)，手动传入我们的 3,244,032 B/块，使用相同两份输入及 50% 预热。8 个点的命中 token 整数逐一相同。这里验证了给定块成本时的 LRU 计算，无法独立证明块成本、GDN/PLE 实际写量或水位。

| 分组 | 测试容量 GiB | 网站 JS 和本地引擎共同的命中 token |
|---|---|---|
| 1 | 1、2、3、4 | 2,695,168、5,406,720、7,544,832、7,544,832 |
| 32 | 97、98、99、100 | 2,965,504、5,677,056、7,544,832、7,544,832 |

## 复算命令

在项目根目录运行。场景文件位于 [examples/qwen38-pc90](../../examples/qwen38-pc90)。`--hbm-gib 44` 可以在同一配置上开启本地复用。

```powershell
python run.py replay --config examples/qwen38-pc90/pool-32-128.json
python run.py replay --config examples/qwen38-pc90/pool-32-1792.json --hbm-gib 44
python run.py replay --model qwen3.8-flash-next --prefix-num 32 --format jsonl -o pc90-32.jsonl
python run.py replay --model qwen3.5-9b --dataset pc90-32.jsonl --dataset-block-size 128 --accounting reference --no-hbm --warmup-pct 50 --target-pct 95
python tests/verify_flash_next.py
$env:PYTHONPATH = "src"
python -m tests.verify_customize_trace
python -m unittest tests.test_site_trace
node tests/verify_flash_next_site.cjs "$env:TEMP\kvpool-ref-iter"
```

最后一条命令使用本机已缓存的两个上游脚本。换机器时传入相同版本的 [assets/js 目录](https://github.com/kvcache-ai/kvcache-blog/tree/910ff5cfc6937b79d199124a41dab2a396c920d4/assets/js)，运行前校验文件摘要。
