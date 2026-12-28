"""Deployment presets for new runs, separate from generic catalog layouts."""

from copy import deepcopy
from dataclasses import dataclass

from .advisor import DEFAULT_CAPACITY
from .catalog import PREFIX, get_profile
from .deployment import A5_DEPLOYMENT, parse_deployment
from .model import A5_MODEL, QWEN3_8B_MODEL, parse_model
from .workload import PC90_WORKLOAD

DEFAULT_MODEL = "qwen3.6-35b"
PRECISIONS = ("bf16", "fp16", "fp32")

Q38_BLOCK = 1792
Q38_BUDGET = 8192


def new_catalog_scenario(profile):
    """Use the same geometry for fresh synthetic workloads in both front ends."""
    scenario = profile.scenario()
    if profile.id == "qwen3.8-flash-next":
        scenario["deployment"].update(block_alignment=Q38_BLOCK, max_batched_tokens=Q38_BUDGET)
    return scenario

# Deliberately opt-in demos. A new, unsaved scenario has no business target.
REPLAY_EXAMPLES = {
    "/replay/8b": ("Qwen3-8B", "qwen3-8b", {"prefix_num": "4", "repeat_rate": "0.9", "hbm_gib": "5"}),
    "/replay/deepseek-v32": ("DeepSeek-V3.2 · 32 组", PREFIX + "deepseek-v3.2", {
        **{k: str(PC90_WORKLOAD[k]) for k in ("input_len", "output_len", "data_num", "concurrency",
                                               "repeat_rate", "request_rate")},
        "prefix_num": "32", "hbm_gib": "44", "grid_mode": "auto",
    }),
    "/replay/a5-1": ("A5 · 1 组", DEFAULT_MODEL, {"prefix_num": "1"}),
    "/replay/a5-32": ("A5 · 32 组", DEFAULT_MODEL, {"prefix_num": "32"}),
}


@dataclass(frozen=True)
class Preset:
    label: str
    model: dict
    weights: dict[str, str]
    deployment: dict
    workload: dict
    description: str

    @property
    def hybrid(self):
        return bool(parse_model(self.model)["state_layers"])

    def scenario(self, weight_format: str) -> dict:
        if weight_format not in self.weights:
            raise ValueError(f"{self.label} 尚未收录该权重量化版本")
        return deepcopy({
            "model": {**self.model, "name": self.weights[weight_format], "weight_format": weight_format},
            "deployment": parse_deployment(self.deployment),
            "workload": self.workload,
            "capacity": DEFAULT_CAPACITY,
            "alignment_bytes": 4096,
        })


CATALOG = {
    DEFAULT_MODEL: Preset(
        "Qwen3.6-35B-A3B", A5_MODEL,
        {"W8A8 MXFP8": A5_MODEL["name"], "BF16": "Qwen/Qwen3.6-35B-A3B"},
        A5_DEPLOYMENT, PC90_WORKLOAD,
        "混合注意力 · TP 1 · MTP 3 步",
    ),
    "qwen3-8b": Preset(
        "Qwen3-8B", QWEN3_8B_MODEL,
        {"BF16": QWEN3_8B_MODEL["name"], "FP8": "Qwen/Qwen3-8B-FP8"},
        {"block_alignment": 128, "max_batched_tokens": 8192, "max_model_len": 32768},
        {**PC90_WORKLOAD, "input_len": 28672, "data_num": 32, "repeat_rate": 0},
        "全注意力 · GQA · TP 1 · 无 MTP",
    ),
}


def preset(model_id: str):
    if isinstance(model_id, str) and model_id.startswith(PREFIX):
        return get_profile(model_id[len(PREFIX):])
    if model_id not in CATALOG:
        raise ValueError("当前模型未收录，请使用列表中的模型")
    return CATALOG[model_id]
