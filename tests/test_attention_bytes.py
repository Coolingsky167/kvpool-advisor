"""Independent payload arithmetic, malformed layouts, and upstream parity."""

import json
from itertools import product
from pathlib import Path
import unittest

from kvpool_advisor.attention_bytes import FORMULAS, components


ROOT = Path(__file__).resolve().parents[1]
CATALOG = {
    m["id"]: m for m in json.loads((ROOT / "src/kvpool_advisor/catalog_data.json").read_text(encoding="utf-8"))
    if m["formula"] in FORMULAS
}


def payload(name, tokens, kv="bf16_fp16", index=None, **fields):
    model = CATALOG[name]
    return components({**model, "fields": {**model["fields"], **fields}}, tokens, kv, index, None)


class AttentionPayloadTests(unittest.TestCase):
    def test_gqa_and_mla_vector_counts(self):
        self.assertEqual(payload("qwen3-8b", 128),
                         dict(kv=18 * 1024**2, index=0, window=0, state=0))
        self.assertEqual(payload("deepseek-v3", 128)["kv"], 61 * 576 * 128 * 2)

    def test_looped_mla_shares_the_global_index(self):
        b = payload("glm-5.4", 129, index="fp8_int8")
        self.assertEqual(b, dict(kv=129 * 78 * 576 * 2, index=129 * 21 * 128,
                                 window=128 * 28 * 576 * 2, state=0))

    def test_mixed_consumers_and_asymmetric_heads(self):
        gemma = payload("gemma-4-e2b", 1024)
        self.assertEqual(gemma["kv"], 1024 * 3 * 1024 * 2)
        self.assertEqual(gemma["window"], 512 * 12 * 512 * 2)
        mimo = payload("mimo-v2.5", 127, "fp8_int8")
        self.assertEqual(mimo["kv"], 127 * 9 * 4 * (192 + 128))
        self.assertEqual(mimo["window"], 127 * 39 * 8 * (192 + 128))

    def test_msa_scales_apply_per_vector_including_partial_group(self):
        name = "minimax-m3.1-flash"
        fmt = "nvfp4_g16_s1"
        b = payload(name, 128, fmt, fmt)
        self.assertEqual(b["kv"], 128 * 60 * 8 * (64 + 8))
        self.assertEqual(b["index"], 128 * 60 * (64 + 8))
        b = payload(name, 3, fmt, fmt, head_dim=130, index_head_dim=130)
        self.assertEqual(b["kv"], 3 * 60 * 8 * (65 + 9))
        self.assertEqual(b["index"], 3 * 60 * (65 + 9))

    def test_deepseek_v4_packed_rows_and_floor_per_layer(self):
        for n in (1, 3, 4, 127, 128, 129):
            with self.subTest(tokens=n):
                b = payload("deepseek-v4-flash", n, "fp8_sglang_packed", "fp4_int4_g32_s1")
                self.assertEqual(b["window"], 43 * 128 * 584)
                self.assertEqual(b["kv"], (21 * (n // 4) + 20 * (n // 128)) * 584)
                self.assertEqual(b["index"], 21 * (n // 4) * (64 + 4))
        b = payload("deepseek-v4-pro", 128, index="fp8_int8_g128_s4")
        self.assertEqual(b["index"], 30 * 32 * (128 + 4))

    def test_deepseek_v41_does_not_double_count_reindex_layers(self):
        # Three half-rate owners, one full-rate owner and four extra consumers.
        for n in (1, 127, 129):
            b = payload("deepseek-v4.1-flash-1214", n, "fp4_int4", "fp4_int4")
            count = 3 * (n // 2) + n
            self.assertEqual(b["kv"], count * (256 + 32))
            self.assertEqual(b["index"], count * (64 + 4))
            self.assertEqual(b["window"], min(n, 128) * 40 * (512 + 16))

    def test_invalid_fields_and_mismatched_precision_cannot_fall_back(self):
        for name, kv, index, changes in (
            ("qwen3-8b", "bf16_fp16", "fp8_int8", {}),
            ("deepseek-v4-flash", "fp4_int4", "bf16_fp16", {}),
            ("deepseek-v4-flash", "fp8_int8", "fp4_int4", {}),
            ("deepseek-v4-flash", "fp8_int8", "bf16_fp16", {"compress_ratios": [4, 128]}),
            ("deepseek-v4.1-flash", "fp4_int4", "fp4_int4", {"kv_source_layer_ids": [2, 2]}),
            ("deepseek-v4.1-flash", "fp4_int4", "fp4_int4", {"kv_source_layer_ids": [0]}),
            ("deepseek-v4.1-flash", "fp4_int4", "bf16_fp16", {}),
            ("minimax-m3", "bf16_fp16", "fp8_int8", {}),
            ("glm-5.4", "fp8_int8", "bf16_fp16", {"indexer_full_layers": 78}),
            ("gemma-4-e2b", "fp4_int4", None, {"sliding_attention_layers": 35}),
        ):
            with self.subTest(name=name, kv=kv, index=index, changes=changes), self.assertRaises(ValueError):
                payload(name, 128, kv, index, **changes)
        for tokens in (-1, 1.75, True):
            with self.assertRaises(ValueError):
                payload("qwen3-8b", tokens)

    def test_prefix_block_multiplication_across_precision_pairs(self):
        # A full 128-token block is divisible by every compression ratio
        # in this catalog, but rolling windows must saturate independently.
        for name, model in CATALOG.items():
            for kv, index in product(model["kv_options"], model["index_options"] or [None]):
                with self.subTest(model=name, kv=kv, index=index):
                    block = components(model, 128, kv, index, None)
                    for n in (2, 3, 7, 32, 64):
                        prefix = components(model, n * 128, kv, index, None)
                        self.assertEqual(prefix["kv"], n * block["kv"])
                        self.assertEqual(prefix["index"], n * block["index"])
                        self.assertLessEqual(block["window"], prefix["window"])
                        self.assertLessEqual(prefix["window"], n * block["window"])
                        self.assertTrue(all(type(v) is int and v >= 0 for v in prefix.values()))

    def test_reference_vectors_by_component_and_precision(self):
        vectors = json.loads((ROOT / "tests/fixtures/catalog_reference.json").read_text(encoding="utf-8"))
        seen = set()
        for row in vectors:
            model = CATALOG.get(row["id"])
            if model is None:
                continue
            seen.add(row["id"])
            with self.subTest(name=row["id"], tokens=row["tokens"], kv=row["kv"],
                              index=row["index"], swa=row["swa"]):
                b = components(model, row["tokens"], row["kv"], row["index"], row["recurrent"])
                # The website allows omitting the V4.1 window. Other
                # rolling attention formulas always count that component.
                if model["formula"] == "deepseek_v41_shared" and not row["swa"]:
                    b["window"] = 0
                self.assertEqual(b["kv"] + b["window"], row["groups"]["kv"])
                self.assertEqual(b["index"], row["groups"].get("indexer", 0))
                self.assertEqual(sum(b.values()), row["total_bytes"])
        self.assertEqual(seen, set(CATALOG))
        self.assertEqual(FORMULAS, {m["formula"] for m in CATALOG.values()})
