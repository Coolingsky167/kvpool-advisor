# AISBench 文本对照

在 A5 的实验目录运行。先用不带 `--execute` 的命令查看计划。执行时把 `N` 换成已预约的物理卡号。每条命令使用独立容器和冷池。

```bash
python3 -B experiment.py aisbench --groups 1 --gib 56
python3 -B experiment.py aisbench --groups 1 --gib 56 --card N --execute
python3 -B experiment.py aisbench --groups 32 --gib 56 --card N --execute
```

## 运行了哪些工具

实验配置使用 r290 镜像 `ae32db32adab`，自带 AISBench 3.1.20261013，核心源码在 `/vllm-workspace/vllm-ascend/benchmark`。服务启动前先运行 `bash /opt/pc90/aisbench.sh check`，检查依赖、CLI 兼容性和 Qwen3-8B 分词器。该检查不向服务发请求。

从 Git 克隆后，原生文本对照需要在实验目录下另行准备 `text-tools/`。该目录仅存在于本机或整理好的实验包中。使用[前缀工具](https://github.com/rayn-zzz/aisbench_auto_tools_prefix)的兼容版本（准备实验时为 `1d638ca`），按 [aisbench.sh](aisbench.sh) 中的文件清单放入 `aisbench_test.py`、`generate_dataset.py`、`data_picker.py`、`default_api.py`、`save_file.py`、`cal_prefix_hit_rate.py` 和可用的 `GSM8K.jsonl`。精确 token ID 路径与离线预测均不依赖这些文件。

服务就绪后调用 `aisbench_test.py`，自动生成文本，使用流式聊天接口。运行时在本次结果目录生成独立的模型配置、数据集链接和语料使用记录。只给私有副本添加指标采集和命令失败检查，不修改共享源码。原生参数如下。

```bash
python3 aisbench_test.py --input_len 8192 --output_len 1 --data_num 128 \
  --concurrency 32 --request_rate 0 --dataset_type prefix_cache --repeat_rate 0.9 \
  --seed 1024 --prefix_num 1 --prefix_test --dp 1
```

32 组时改为 `--prefix_num 32`。`--prefix_test` 先发 1 或 32 条前缀请求，再发 128 条正式请求。[AISBench 自带的额外预热](https://github.com/AISBench/benchmark/blob/master/docs/source_zh_cn/base_tutorials/all_params/cli_args.md) 由工具指定 `--num-warmups 0` 关闭。语料抽取发生在部分设种操作之前。复核同一批输入时请保留 `data/` 中的两份 JSONL。

## 看结果

在该档位目录下打开 `aisbench/g<组数>-<随机后缀>/text-report.json`。正式阶段的 `formal.external_rate` 取 vLLM 外池 hits 增量除以 queries 增量，分母为 `formal.external_queries`。预热单列在 `warmup`。若 `status` 为 `review`，先看 `notes` 里的 HBM 命中、冷池或 MemCache 异常。`invalid` 表示数据不完整或计数异常，不能据此判断达标。

同一目录的 `clients/` 保存 vLLM 的 `before.prom`、`warm.prom`、`after.prom` 和相应的 `mmc_*.prom`。预热前采一次，两阶段各结束后等待 35 秒再采。等待供计数上报，不保证所有异步写入都已完成。脚本还会核对两份 `outputs/default/**/performances/*/gsm8k.json` 的总请求数、成功数及失败数。运行中断时请检查 `aisbench_all.log` 和档位日志。

8192 输入和 7372 共享 token 是生成目标。文本拼接、聊天模板和再次分词会改变真实长度。此处使用正式阶段的实际外池计数，不把文本结果并入 `client.py` 的精确 token ID 对照表。
