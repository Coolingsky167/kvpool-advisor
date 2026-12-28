# 模型目录与验证数据来源

[KVCache.AI 容量计算器](https://kvcache.ai/tools/kv-cache-size-calculator/)与[命中率模拟器](https://kvcache.ai/tools/kv-cache-hit-rate-simulator/)的核对版本为 [kvcache-ai/kvcache-blog 910ff5cf](https://github.com/kvcache-ai/kvcache-blog/tree/910ff5cfc6937b79d199124a41dab2a396c920d4)。

- [模型参数](https://github.com/kvcache-ai/kvcache-blog/blob/910ff5cfc6937b79d199124a41dab2a396c920d4/data/kv_cache_calculator/models.yaml)与[官方型号映射](https://github.com/kvcache-ai/kvcache-blog/blob/910ff5cfc6937b79d199124a41dab2a396c920d4/data/kv_cache_calculator/model_catalog.json)提供了 82 个主要预设和 5 个别名。`catalog_data.json` 记录展开后的 87 个型号，按网站选择器合并为 11 个系列。每个条目中的 `source_url` 指向上游注明的具体模型参数来源。
- `hit_rate_supported` 记录参考站命中率模拟器的模型筛选范围，共 57 个主要预设。该字段不表示模型已在目标设备、引擎或连接器上实测。多模态模型只涵盖目录标注的解码侧缓存。
- [上游容量计算代码](https://github.com/kvcache-ai/kvcache-blog/blob/910ff5cfc6937b79d199124a41dab2a396c920d4/assets/js/kv-cache-calculator.js)仅供开发时取对照值。`tests/fixtures/catalog_reference.json` 保存 909 个单序列用例的字节结果。每个模型核对 128、4,096 和 8,192 个 token，先采用上游默认精度，再分别切换其他 KV、索引与递归精度。关闭草稿模型，线性与卷积状态在适用时开启，只记录提示词末端一个状态。`swa` 对应上游可选的滑动窗口开关，仅 DeepSeek V4.1 同时对照开关两种取值。其他架构内置的滑窗组件按原公式处理。
- 上游结果用于校验单序列逻辑缓存。块对齐、跨请求去重、端点策略、设备与外池的可见范围、驱逐及容量推荐需要分别验证。

## 复核目录

仅维护数据时需要 Python 3.10+、PyYAML 和 Node.js 20+。规划工具运行时无需联网，也不调用上游 JavaScript。

```powershell
python tools/build_catalog.py --check --check-live
```

上面的命令核对固定版本的源文件摘要、两张在线模型表和本地生成结果。离线复核可改用 `--source-dir` 指向指定版本的上游源码目录，并省略 `--check-live`。去掉 `--check` 后会重建目录和测试对照文件。

## 上游许可

下文保留[上游根目录许可](https://github.com/kvcache-ai/kvcache-blog/blob/910ff5cfc6937b79d199124a41dab2a396c920d4/LICENSE.md)。

MIT License

Copyright (c) 2016-present George Cushen (https://georgecushen.com)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
