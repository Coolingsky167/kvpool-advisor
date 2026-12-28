"""Byte-level parity and boundary checks for the catalog's hybrid decoders."""

import json
from pathlib import Path
import unittest

from kvpool_advisor.hybrid_bytes import components


_ROOT = Path(__file__).resolve().parents[1]
_FAMILIES = {
    "dots3_note_hybrid", "inkling_hybrid",
    "kimi_kda_mla_hybrid", "kimi_kda_dsa_mla_hybrid",
    "qwen_linear_full_hybrid", "qwen4_exp_hybrid",
}


class HybridBytesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        catalog = _ROOT / "src/kvpool_advisor/catalog_data.json"
        cls.models = {m["id"]: m for m in json.loads(catalog.read_text(encoding="utf-8"))
                      if m["formula"] in _FAMILIES}

    def test_reference_payload_and_roles(self):
        path = _ROOT / "tests/fixtures/catalog_reference.json"
        seen = set()
        for row in json.loads(path.read_text(encoding="utf-8")):
            if row["id"] not in self.models:
                continue
            seen.add(row["id"])
            with self.subTest(**{k: row[k] for k in ("id", "tokens", "kv", "index", "recurrent")}):
                parts = components(self.models[row["id"]], row["tokens"], row["kv"],
                                   row["index"], row["recurrent"])
                groups = row["groups"]
                self.assertEqual(parts["kv"] + parts["window"], groups["kv"])
                self.assertEqual(parts["state"], groups.get("linear_state", 0) + groups.get("sconv_state", 0))
                self.assertEqual(parts["index"], groups.get("indexer", 0) + groups.get("index_tail", 0))
                self.assertEqual(sum(parts.values()), row["total_bytes"])
                self.assertTrue(all(type(size) is int for size in parts.values()))
        self.assertEqual(seen, self.models.keys())
        self.assertEqual({m["formula"] for m in self.models.values()}, _FAMILIES)

    def test_qwen_convolution_survives_recurrent_precision_change(self):
        model = self.models["qwen3.6-35b-a3b"]
        full = components(model, 1, "bf16_fp16", None, "fp32")
        half = components(model, 1024, "fp4_int4", None, "bf16_fp16")
        self.assertEqual(full["kv"], 10 * 2 * 2 * 256 * 2)
        # No MTP layers and no speculative working slots in this decoder profile.
        self.assertEqual(full["state"], 30 * (3 * 8192 * 2 + 32 * 128**2 * 4))
        self.assertEqual(full["state"] - half["state"], 30 * 32 * 128**2 * 2)

    def test_qsa_index_completion_and_pending_state(self):
        model = self.models["qwen4-35b-a3b"]
        for count, expected in ((3, 0), (4, 1), (7, 1), (8, 2)):
            parts = components(model, count, "bf16_fp16", "fp8_int8", "fp32")
            self.assertEqual(parts["index"], expected * 10 * 128)
            gdn = 30 * (3 * 8192 * 2 + 32 * 128**2 * 4)
            pending = 4 * (10 * 128 * 2 + 3 * 8)
            ple = 2048 * 4 * 3 * 3 * 2 + 2 * 8
            self.assertEqual(parts["state"], gdn + pending + ple)

    def test_kimi_packed_row_and_scaled_indexer(self):
        model = self.models["kimi-k3.1-pro"]
        for precision, index_row in (("bf16_fp16", 256), ("fp8_int8_g128_s4", 128 + 4),
                                     ("fp4_int4_g32_s1", 64 + 4)):
            parts = components(model, 7, "fp8_sglang_packed", precision, "fp32")
            self.assertEqual(parts["kv"], 7 * 24 * 656)
            self.assertEqual(parts["index"], 7 * 24 * index_row)
            self.assertEqual(parts["state"], 69 * (3 * 3 * 96 * 128 * 2 + 96 * 128**2 * 4))

    def test_glm_index_pool_tail_at_boundaries(self):
        model = self.models["glm-5.3-flash"]
        full_tail = 11 * 4 * 2 * 128 * 2
        for precision, row in (("bf16_fp16", 256), ("fp8_int8", 132), ("fp4_int4", 68)):
            for tokens in (1, 3, 4, 5, 7, 8, 127, 128, 129):
                parts = components(model, tokens, "bf16_fp16", precision, "fp32")
                self.assertEqual(parts["index"], tokens // 4 * 11 * row + (full_tail if tokens % 4 else 0))

    def test_dots_and_inkling_rolling_windows(self):
        dots = self.models["dots3-note-prev"]
        inkling = self.models["inkling"]
        for tokens in (1, 511, 512, 513, 8192):
            rows = min(tokens, 512)
            parts = components(dots, tokens, "fp8_int8", "fp8_int8", None)
            self.assertEqual(parts["window"], rows * 33 * (1024 + 64))
            self.assertEqual(parts["index"], tokens * 13 * (128 + 4))
            self.assertEqual(parts["state"], 0)
            parts = components(inkling, tokens, "fp8_int8", None, None)
            self.assertEqual(parts["window"], rows * 55 * 2 * 16 * 128)
            self.assertEqual(parts["state"], (11 * 14336 + 55 * 16384) * 3 * 2)

    def test_default_precisions_and_empty_prompt(self):
        for model in self.models.values():
            with self.subTest(model=model["id"]):
                kv = model["kv_options"][0]
                index = next(iter(model["index_options"]), None)
                recurrent = next(iter(model["recurrent_options"]), None)
                self.assertEqual(components(model, 128, kv, None, None),
                                 components(model, 128, kv, index, recurrent))
                self.assertEqual(components(model, 0, kv, index, recurrent),
                                 {"kv": 0, "window": 0, "index": 0, "state": 0})

    def test_incompatible_precision_and_input(self):
        for name, kv, index, recurrent in (
            ("kimi-k3.1-pro", "bf16_fp16", None, None),
            ("kimi-k3.1-pro", "fp8_int8", "fp8_int8", None),
            ("dots3-note-prev", "bf16_fp16", "fp4_int4", None),
            ("qwen4-35b-a3b", "fp4_int4", "fp8_int8", None),
            ("qwen4-35b-a3b", "fp8_int8", "fp4_int4", None),
            ("qwen3.6-35b-a3b", "bf16_fp16", "fp8_int8", None),
            ("kimi-k3", "fp4_int4", None, "fp8_int8"),
            ("inkling", "fp8_int8", None, "fp32"),
        ):
            with self.subTest(model=name), self.assertRaises(ValueError):
                components(self.models[name], 128, kv, index, recurrent)
        for tokens in (-1, 1.5, False, "8"):
            with self.assertRaises(ValueError):
                components(self.models["inkling"], tokens, "bf16_fp16", None, None)

    def test_invalid_model_geometry(self):
        model = self.models["glm-5.3-flash"]
        for key, value in (("index_kpool", 0), ("indexer_full_layers", 12),
                           ("qk_rope_head_dim", -1), ("full_attention_layers", 10),
                           ("kda_key_head_dim", False), ("num_hidden_layers", 42)):
            broken = dict(model, fields={**model["fields"], key: value})
            with self.subTest(field=key), self.assertRaises(ValueError):
                components(broken, 128, "bf16_fp16", "bf16_fp16", "fp32")
