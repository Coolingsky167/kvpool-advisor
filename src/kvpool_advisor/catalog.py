"""Offline model directory. The reference describes a decoder, not a deployment."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

from .capacity_config import DEFAULT_CAPACITY
from .workload import PC90_WORKLOAD

REFERENCE = "910ff5cfc6937b79d199124a41dab2a396c920d4"
PRECISION_NAMES = {
    "bf16_fp16": "BF16 / FP16", "fp8_int8": "FP8 / INT8", "fp4_int4": "FP4 / INT4",
    "fp32": "FP32", "fp8_sglang_packed": "FP8 · SGLang packed",
    "fp4_int4_g32_s1": "MXFP4 · 32D + 1 B", "fp8_int8_g128_s4": "FP8 · 128D + 4 B",
    "nvfp4_g16_s1": "NVFP4 · 16D + 1 B",
}
FORMULA_LABELS = {
    "standard_gqa": "全注意力 · GQA / MHA",
    "mixed_full_sliding_gqa": "全注意力 + 滑动窗口",
    "mla": "MLA · 压缩 KV",
    "dsa_mla": "MLA + 稀疏索引",
    "deepseek_v4_hybrid": "压缩注意力 + 索引 + 滑动窗口",
    "deepseek_v41_shared": "跨层共享压缩 KV + 索引 + 滑动窗口",
    "dots3_note_hybrid": "MLA + 索引 + 滑动窗口",
    "minimax_msa": "全注意力 + 稀疏注意力 + 块索引",
    "qwen_linear_full_hybrid": "全注意力 + GDN",
    "qwen4_exp_hybrid": "全注意力 + GDN + QSA + PLE",
    "kimi_kda_mla_hybrid": "MLA + KDA",
    "kimi_kda_dsa_mla_hybrid": "MLA + KDA + 稀疏索引",
    "inkling_hybrid": "全注意力 + 滑动窗口 + SConv",
}
WEIGHTS = ("未指定", "BF16", "FP16", "FP8", "INT8", "INT4", "MXFP8")
WINDOW_TYPES = {"mixed_full_sliding_gqa", "deepseek_v4_hybrid", "deepseek_v41_shared",
                "dots3_note_hybrid", "inkling_hybrid"}
STATE_TYPES = {"qwen_linear_full_hybrid", "qwen4_exp_hybrid", "kimi_kda_mla_hybrid",
               "kimi_kda_dsa_mla_hybrid", "inkling_hybrid"}
PREFIX = "ref:"


@dataclass(frozen=True)
class CatalogProfile:
    record: dict

    @property
    def id(self):
        return self.record["id"]

    @property
    def label(self):
        return self.record["label"]

    @property
    def formula(self):
        return self.record["formula"]

    @property
    def window(self):
        return self.formula in WINDOW_TYPES or bool(self.record["fields"].get("loop_swa_window"))

    @property
    def hybrid(self):
        return self.window or self.formula in STATE_TYPES

    @property
    def description(self):
        suffix = " + 滑动窗口" if self.formula == "dsa_mla" and self.window else ""
        return FORMULA_LABELS[self.formula] + suffix

    def options(self, component):
        fields = self.record["fields"]
        stem = "indexer" if component == "index" else component
        labels = {}
        for key in self.record[component + "_options"]:
            label = PRECISION_NAMES[key]
            if fields.get(stem + "_fixed_precision_id") == key:
                label = fields.get(stem + "_precision_label", label)
            labels[key] = fields.get(stem + "_precision_label_" + key, label)
        return labels

    def scenario(self, weight_format="未指定"):
        if weight_format not in WEIGHTS:
            raise ValueError("权重标记不在支持列表中")
        maximum = self.record["max_position_embeddings"]
        config = {"id": self.id, "weight_format": weight_format}
        if self.window:
            config["window_policy"] = "snapshot"
        for component in ("kv", "index", "recurrent"):
            opts = self.record[component + "_options"]
            if opts:
                config[component] = opts[0]
        return {
            "catalog": config,
            "deployment": {"block_alignment": 128, "max_batched_tokens": 4096,
                           "max_model_len": maximum},
            "workload": {**PC90_WORKLOAD, "input_len": min(8192, maximum // 2), "data_num": 32,
                         "concurrency": 8, "prefix_num": 4},
            "alignment_bytes": 4096,
            "capacity": deepcopy(DEFAULT_CAPACITY),
        }


def _load():
    rows = json.loads(Path(__file__).with_name("catalog_data.json").read_text(encoding="utf-8"))
    result = {row["id"]: CatalogProfile(row) for row in rows}
    if len(result) != len(rows) or not rows:
        raise ValueError("模型目录为空或模型 ID 重复")
    return result


DIRECTORY = _load()


def get_profile(model_id) -> CatalogProfile:
    if not isinstance(model_id, str) or model_id not in DIRECTORY:
        raise ValueError("模型目录中没有此 ID，请核对模型名称")
    return DIRECTORY[model_id]


def parse_profile(raw):
    if not isinstance(raw, dict):
        raise ValueError("catalog 需要模型 ID 和缓存精度")
    profile = get_profile(raw.get("id"))
    selection = profile.scenario(raw.get("weight_format", WEIGHTS[0]))["catalog"]
    if raw.keys() - selection.keys():
        raise ValueError("模型不支持这些参数，请核对 KV、索引和递归状态选项")
    if "window_policy" in raw:
        if raw["window_policy"] not in ("snapshot", "omit"):
            raise ValueError("未知的滑窗外池保存策略")
        selection["window_policy"] = raw["window_policy"]
    for key in ("kv", "index", "recurrent"):
        if key in raw:
            if raw[key] not in profile.record[key + "_options"]:
                raise ValueError(f"{profile.label} 不支持该 {key} 精度")
            selection[key] = raw[key]
    return profile, selection
