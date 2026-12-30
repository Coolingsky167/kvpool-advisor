"""Geometry checks are independent of workload and storage assumptions."""

import unittest
from copy import deepcopy

from kvpool_advisor.deployment import A5_DEPLOYMENT, parse_deployment
from kvpool_advisor.layout import build_layout
from kvpool_advisor.model import A5_MODEL, QWEN3_8B_MODEL, parse_model


NO_MTP = {"mtp_steps": 0, "mtp_full_layers": 0, "hash_lookahead": 0}


def layout_for(config=A5_MODEL, **options):
    deployment = parse_deployment({**A5_DEPLOYMENT, **options})
    return build_layout(parse_model(config), deployment)


class LayoutTest(unittest.TestCase):
    def test_weight_format_is_metadata_only(self):
        self.assertEqual(parse_model(A5_MODEL)["weight_format"], "W8A8 MXFP8")
        for label in ("BF16", "W4A16", None):
            with self.subTest(label=label):
                variant = {**A5_MODEL, "weight_format": label}
                self.assertEqual(parse_model(variant)["weight_format"], label)
                self.assertEqual(layout_for(variant), layout_for())
        unnamed_format = dict(A5_MODEL)
        del unnamed_format["weight_format"]
        self.assertIsNone(parse_model(unnamed_format)["weight_format"])
        for invalid in (True, 8, ["BF16"], "   "):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "weight_format"):
                parse_model({**A5_MODEL, "weight_format": invalid})

    def test_qwen3_8b_preset(self):
        spec = parse_model(QWEN3_8B_MODEL)
        self.assertEqual(spec["name"], "Qwen/Qwen3-8B")
        self.assertEqual(spec["weight_format"], "BF16")
        self.assertEqual((spec["full_layers"], spec["state_layers"]), (36, 0))
        layout = layout_for(QWEN3_8B_MODEL, **NO_MTP)
        self.assertEqual(layout["full_bytes_per_token"] * 28672 * 32, 126 * 1024**3)

    def test_a5_geometry(self):
        model = parse_model(A5_MODEL)
        self.assertEqual((model["full_layers"], model["state_layers"]), (10, 30))
        self.assertEqual(
            [i for i, layer in enumerate(model["layer_types"]) if layer == "full_attention"],
            list(range(3, 40, 4)),
        )
        self.assertEqual(model["full_elements_per_token_per_layer"], 1024)
        self.assertEqual(model["linear"]["conv_width"], 8192)
        layout = layout_for()
        expected = {
            "block_size": 1152,
            "hash_lookahead": 1,
            "full_layers": 11,
            "full_bytes_per_token": 22528,
            "full_key_bytes": 25952256,
            "conv_layer_bytes": 98304,
            "recurrent_layer_bytes": 2097152,
            "state_layer_bytes": 2195456,
            "state_group_bytes": [21954560] * 3,
            "group_widths": [11, 10, 10, 10],
            "slot_bytes": 25952256,
            "state_padding_bytes": 163840,
        }
        for key, value in expected.items():
            with self.subTest(key=key):
                self.assertEqual(layout[key], value)

    def test_mtp_steps_change_history_not_draft_layers(self):
        before = deepcopy((A5_MODEL, A5_DEPLOYMENT))
        one_step = layout_for(mtp_steps=1)
        self.assertEqual(one_step["conv_layer_bytes"], 4 * 8192 * 2)
        self.assertEqual(one_step["full_layers"], 11)
        disabled = layout_for(**NO_MTP)
        self.assertEqual(disabled["conv_layer_bytes"], 3 * 8192 * 2)
        self.assertEqual(disabled["group_widths"], [10, 10, 10, 10])
        self.assertEqual(disabled["full_bytes_per_token"], 20 * 1024)
        self.assertEqual(sum(disabled["state_group_bytes"]), 64389120)
        self.assertEqual(disabled["hash_lookahead"], 0)
        self.assertEqual((A5_MODEL, A5_DEPLOYMENT), before)

    def test_gqa_can_infer_head_dim_without_gdn(self):
        qwen3 = {
            "model_type": "qwen3", "num_hidden_layers": 36,
            "num_key_value_heads": 8, "num_attention_heads": 32, "hidden_size": 4096,
        }
        layout = layout_for(qwen3, **NO_MTP)
        self.assertEqual(layout["block_size"], 128)
        self.assertEqual(layout["full_key_bytes"], 18 * 1024**2)
        self.assertEqual(layout["full_bytes_per_token"] * 28672 * 32, 126 * 1024**3)
        self.assertEqual(layout["state_group_bytes"], [])
        self.assertEqual(layout["group_widths"], [36])
        self.assertEqual(layout["state_padding_bytes"], 0)
        with self.assertRaises(ValueError):
            layout_for(qwen3)  # cannot transfer A5 MTP assumptions to GQA

    def test_alignment_and_dtype_are_runtime_inputs(self):
        # FP16 state is half the size of FP32. Weight dtype remains unchanged.
        small = layout_for(ssm_dtype="fp16")
        self.assertEqual(small["block_size"], 640)
        self.assertEqual(small["state_layer_bytes"], 1146880)
        large = layout_for(block_alignment=256)
        self.assertEqual(large["block_size"], 1280)
        self.assertEqual(large["state_group_bytes"], layout_for()["state_group_bytes"])

    def test_same_family_different_depth(self):
        text = dict(A5_MODEL["text_config"])
        del text["layer_types"]
        text.update(num_hidden_layers=38, full_attention_interval=4)
        # 9 Full + 1 MTP. Round-robin GDN split as 10 / 10 / 9.
        layout = layout_for(text)
        self.assertEqual(layout["group_widths"], [10, 10, 10, 9])
        self.assertEqual(sum(layout["state_group_bytes"]), 29 * layout["state_layer_bytes"])

    def test_reject_unsupported_or_incomplete_models(self):
        with self.assertRaises(ValueError):
            parse_model({**A5_MODEL, "model_type": "qwen3"})
        with self.assertRaises(ValueError):
            parse_model({**A5_MODEL, "text_config": None})
        for patch in (
            {"model_type": "deepseek_v32"},
            {"layer_types": ["full_attention"]},
            {"num_key_value_heads": 0}, {"head_dim": True},
            {"linear_key_head_dim": 1.2},
            {"mtp_num_hidden_layers": 0},
            {"index_n_heads": 32}, {"sliding_window": 512},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                layout_for({**A5_MODEL["text_config"], **patch})

    def test_near_equal_buckets_and_unsupported_split(self):
        text = dict(A5_MODEL["text_config"])
        # With 11 Full and 13 GDN, one group of each kind shares a 13-page slot.
        text["num_hidden_layers"] = 23
        text["layer_types"] = ["full_attention"] * 10 + ["linear_attention"] * 13
        layout = layout_for(text)
        self.assertEqual(layout["group_widths"], [11, 13])
        self.assertEqual(layout["slot_bytes"], 13 * layout["page_bytes"])
        self.assertEqual(layout["full_key_bytes"], 11 * layout["page_bytes"])
        # This variant would require a new policy for multiple Full groups.
        text["layer_types"] = ["full_attention"] * 17 + ["linear_attention"] * 6
        with self.assertRaisesRegex(ValueError, "Full"):
            layout_for(text)

    def test_reject_unsupported_or_invalid_deployments(self):
        for patch in (
            {"tp": 0}, {"tp": 3}, {"tp": True}, {"pp": 0}, {"pp": 1.5},
            {"pcp": 2}, {"dp": True}, {"decode_write": True},
            {"ssd": True}, {"replay_ssm": True}, {"hash_lookahead": 2},
            {"block_alignment": 0}, {"mtp_steps": 0}, {"kv_dtype": "int8"},
            {"mtp_full_layers": 2}, {"max_model_len": "262144"}, {"typo": 0},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                layout_for(**patch)


if __name__ == "__main__":
    unittest.main()
