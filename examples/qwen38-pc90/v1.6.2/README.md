# Qwen3.8-Flash-Next 两组 PC90 回放

[图解使用步骤](../../../README.md#图解使用步骤) · [使用说明](../../../docs/usage.md) · [源码核对与假设](../../../docs/review/v1.6.2-pp.md) · [本地交互对照](http://127.0.0.1:61120/reports/pc90-pp/)

本目录保存 **V1.6.2 离线回放数据**。在仓库根目录执行 `python run.py web --port 61120 --open` 后可以打开本地交互对照。离线查看时，保留目录内的三个 JS 文件，双击 [compare.html](compare.html)。GitHub 上可直接查看下方 CSV。

## 复现 200 GiB 单实例

两组都用 MemCache standalone 单实例、单 P、TP4 × PP1、并发 32、128 条正式请求。每条输入 131,072 token，输出 1。每组额外预热一次，预热不计分。跳过 HBM 跨请求复用，单卡 HBM 工作预算 44 GiB。递归状态 BF16、普通 BF16 KV，自动推算块长 512。目标为外池命中率至少 88%。

| 前缀组数 | 每组正式请求 | 200 GiB 外池命中率 | 首个达标总量 | 取整后建议总量 |
| ---: | ---: | ---: | ---: | ---: |
| [1](http://127.0.0.1:61120/replay/q38-1-bf16) | 128 | 89.84% | 5 GiB | 5 GiB |
| [32](http://127.0.0.1:61120/replay/q38-32-bf16) | 4 | 89.84% | 165 GiB | 168 GiB |

从仓库根目录执行以下命令，复查 32 组在临界值附近的表现。要改成 1 组，将 `--prefix-num 32` 换成 `--prefix-num 1`，扫描区间改成 `--min-gib 1 --max-gib 12`。

```powershell
python run.py replay --model qwen3.8-flash-next --scheduler concurrent --no-hbm --hbm-gib 44 --prefix-num 32 --prefix-test --tp 4 --pp 1 --mamba-ssm-cache-dtype bfloat16 --block-size auto --max-num-batched-tokens 8192 --backend memcache --local-service-mode standalone --services 1 --current-gib 200 --external-target-pct 88 --min-gib 164 --max-gib 168 --grid-mode exact
```

## 从 CSV 核对一个结果

1. 打开 [bf16-summary.csv](bf16-summary.csv)，筛选 `groups=32`、`warm=True`、`tp=4`、`pp=1`。这一行的 `first_gib` 是逐档首个达标容量，`recommended_gib` 是取整后通过复算的建议量，`hits_200` 是 200 GiB 下实际复用的模拟 token 数。空白首档表示扫描中没有达标档。
2. 在 [bf16-curve.csv](bf16-curve.csv) 中筛选 `case=32-1-1-4`。编号依次是 **前缀组数、是否预热、PP、TP**。预热开启记为 1。用 `external_tokens` 除以 128 × 131,072 得到外池命中率。这一分母适用于本例关闭本地复用的口径。
3. 对比 164 和 165 GiB。164 GiB 复用 14,720,000 token，命中 87.74%。165 GiB 复用 15,073,280 token，命中 89.84%。两档相差 3 条请求的完整前缀。168 GiB 仍有驱逐，但标准顺序下能恢复相同数量的 token。
4. 查看 [bf16-order.csv](bf16-order.csv)。按每批 32 条正式请求重排，32 种顺序下，168 GiB 的命中率为 88.44%–89.14%。实机反馈只有 200 G 时接近 90%。若希望缩容，建议先在实机验证建议档和相邻档。

## 两套参数如何区分

| 数据 | 覆盖范围 | 复算入口 |
| --- | --- | --- |
| [BF16 汇总](bf16-summary.csv)、[逐档数据](bf16-curve.csv) | MemCache、自动块长、24 组。1 组扫描 1–12 GiB 并另测 200 GiB，32 组扫描 1–224 GiB，共 2,844 个测点 | [check_flash_next_bf16.py](../../../tools/check_flash_next_bf16.py) |
| [请求顺序扰动](bf16-order.csv) | 32 组预热、TP4 × PP1，32 个种子各测 7 档 | 同一脚本加 `--order` |
| [固定块长汇总](parallel.csv)、[PP2 前后对照](memcache-pp2.csv) | FP32 递归状态、块长 1,792，两个后端共 48 组。PP2 表单列 MemCache 的占位差异 | [check_parallel.py](../../../tools/check_parallel.py) |

从根目录运行下列只读检查。常规单元测试和可选的上游源码核对见[开发交接](../../../AGENTS.md#修改后怎样验证)。

```powershell
python -B -X utf8 tools/check_flash_next_bf16.py --workers 4 --check
python -B -X utf8 tools/check_flash_next_bf16.py --workers 4 --order --check
python -B -X utf8 tools/check_parallel.py --workers 4 --check
```
