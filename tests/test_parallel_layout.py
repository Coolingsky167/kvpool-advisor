"""Geometry, integer allocation and topology invariants for the pool."""
import unittest

from kvpool_advisor.catalog import DIRECTORY
from kvpool_advisor.parallel import stage_ranges
from kvpool_advisor.planner import plan, a5_scenario
from kvpool_advisor.presets import new_catalog_scenario
from kvpool_advisor.web import example_fields, scenario_from_form


MIB = 2**20


def catalog_item(name="qwen3.8-flash-next", tp=2, pp=1):
    item = new_catalog_scenario(DIRECTORY[name])
    item["deployment"].update(tp=tp, pp=pp)
    item["workload"].update(input_len=5000, prefix_num=1, prefix_test=True, data_num=4,
                            concurrency=2, repeat_rate=0.9)
    return item


class ParallelLayoutTests(unittest.TestCase):
    def test_default_partition_orders_remainder_like_vllm(self):
        self.assertEqual(list(stage_ranges(61, 2)), [(0, 31), (31, 61)])
        self.assertEqual(list(stage_ranges(36, 5)), [(0, 7), (7, 14), (14, 21), (21, 29), (29, 36)])

    def test_native_8b_gqa_preserves_bytes(self):
        base = scenario_from_form(dict(example_fields("/replay/8b"), analysis="static"))
        original = plan(base)
        self.assertEqual(original["layout"]["full_key_bytes"], 18 * MIB)
        for tp, pp in [(2, 1), (1, 2), (2, 2), (8, 1), (16, 1)]:
            with self.subTest(tp=tp, pp=pp):
                base["deployment"].update(tp=tp, pp=pp)
                projected = plan(base)
                layout = projected["layout"]
                group, = layout["parallel"]["groups"]
                self.assertEqual(group["key_count"], min(8, tp) * pp)
                self.assertEqual(layout["slot_bytes"], 18 * MIB // group["key_count"])
                self.assertEqual(group["payload_bytes"], 18 * MIB)
                self.assertEqual(projected["allocation"]["payload_bytes"], original["allocation"]["payload_bytes"])
                self.assertEqual(projected["capacity"]["services"], 1)

    def test_per_shard_alignment_and_maximum_key(self):
        item = catalog_item("qwen3-8b", tp=2, pp=2)
        item["alignment_bytes"] = MIB
        z = plan(item)
        full, = z["layout"]["parallel"]["groups"]
        self.assertEqual(full["payload_bytes"], 18 * MIB)
        self.assertEqual(full["allocated_bytes"], 20 * MIB)
        self.assertEqual(z["allocation"]["key_count"], z["demand"]["full_keys"] * 4)
        self.assertEqual(z["allocation"]["allocated_bytes"], z["demand"]["full_keys"] * 20 * MIB)
        self.assertEqual(z["allocation"]["largest_key_bytes"], 5 * MIB)
        self.assertEqual(z["sensitivity"]["fixed"]["allocated_bytes"], z["allocation"]["allocated_bytes"])

    def test_native_uneven_draft_and_round_robin_groups(self):
        item = a5_scenario()
        item["deployment"].update(tp=2, pp=2)
        z = plan(item)
        p = z["layout"]["parallel"]
        self.assertEqual([s["draft_layers"] for s in p["stages"]], [0, 1])
        self.assertEqual([s["full_layers"] for s in p["stages"]], [5, 5])
        self.assertEqual([s["state_layers"] for s in p["stages"]], [15, 15])
        self.assertEqual(z["layout"]["slot_bytes"], 6 * 1152 * 1024)
        self.assertEqual([g["payload_bytes"] for g in p["groups"][1:]], [21954560] * 3)
        self.assertEqual(z["allocation"]["payload_bytes"], plan(a5_scenario())["allocation"]["payload_bytes"])

    def test_flash_next_replicated_index_and_distinct_state_writers(self):
        for tp, pp, minimum in [(1, 1, 1664), (2, 1, 1664), (4, 1, 896), (2, 2, 1664), (4, 2, 896)]:
            with self.subTest(tp=tp, pp=pp):
                layout = plan(catalog_item(tp=tp, pp=pp))["layout"]
                p = layout["parallel"]
                full, *gdn, ple = p["groups"]
                writers = min(tp, 2)
                self.assertEqual(layout["minimum_qsa_block"], minimum)
                self.assertEqual(full["key_count"], pp * writers)
                self.assertEqual(full["index_copies"], writers)
                self.assertEqual(full["index_payload_bytes"], writers * 1376256)
                self.assertEqual(full["payload_bytes"], 42 * MIB + writers * 1376256)
                self.assertEqual(full["pieces"][0]["tp_stride"], tp // writers)
                self.assertEqual([g["key_count"] for g in gdn], [pp * tp] * 3)
                self.assertEqual([g["payload_bytes"] for g in gdn], [38_486_016] * 3)
                page = 42 * MIB // 12 // writers
                self.assertEqual(ple["key_count"], tp * pp)
                self.assertEqual(ple["payload_bytes"], tp * (184320 + (pp - 1) * page))
                self.assertEqual([piece["pp_rank"] for piece in ple["pieces"] if not piece.get("placeholder")], [0])
                self.assertEqual([piece["pp_rank"] for piece in ple["pieces"] if piece.get("placeholder")],
                                 list(range(1, pp)))
                self.assertEqual([s["ple_bytes"] for s in p["stages"]], [184320] + [0] * (pp - 1))
                self.assertEqual(layout["slot_bytes"], full["payload_bytes"] // (writers * pp))

    def test_flash_next_global_groups_then_uneven_pp_projection(self):
        layout = plan(catalog_item(tp=4, pp=5))["layout"]
        self.assertEqual(layout["parallel"]["pp_lookup"]["empty_stages"], [1, 2, 3, 4])
        self.assertEqual(layout["parallel"]["pp_lookup"]["placeholder_bytes"], 28 * MIB)
        ids = layout["state_layer_ids"]
        self.assertEqual(ids["ple"], [2])
        for i in range(3):
            group = layout["parallel"]["groups"][i + 1]
            self.assertEqual(ids[group["kind"]], list(range(i, 48, 4)))
            for piece in group["pieces"]:
                stage = layout["parallel"]["stages"][piece["pp_rank"]]
                count = sum(stage["start"] <= layer < stage["end"] for layer in range(i, 48, 4))
                self.assertEqual(piece["key_bytes"], count * (61440 + 3145728) // 4)

    def test_pp2_tp4_aligns_each_six_layer_fragment_independently(self):
        item = catalog_item(tp=4, pp=2)
        item["alignment_bytes"] = 4096
        full, *gdn, ple = plan(item)["layout"]["parallel"]["groups"]
        self.assertEqual([full["key_count"], ple["key_count"]], [4, 8])
        for group in gdn:
            self.assertEqual(group["key_count"], 8)
            for part in group["pieces"]:
                self.assertEqual((part["key_bytes"], part["aligned_key_bytes"]), (4810752, 4812800))
        self.assertEqual(sum(g["allocated_bytes"] - g["payload_bytes"] for g in gdn), 49152)

    def test_empty_stage_estimate_is_per_object_and_external_only(self):
        item = catalog_item(tp=4, pp=2)
        item["alignment_bytes"] = MIB
        result = plan(item)
        manifest = result["layout"]["parallel"]
        lookup = manifest["pp_lookup"]
        self.assertEqual(lookup["placeholder_key_bytes"], 1792 * 256 * 2 * 2)
        self.assertEqual(lookup["aligned_key_bytes"], 2 * MIB)
        self.assertEqual(lookup["placeholder_bytes"], 8 * MIB)
        self.assertEqual(manifest["groups"][-1]["allocated_bytes"], 12 * MIB)
        overhead, = [o for o in result["allocation"]["objects"] if o.get("placeholder")]
        self.assertEqual(overhead["count"], 4 * result["demand"]["checkpoints"])
        self.assertEqual(overhead["allocated_bytes"], 8 * MIB * result["demand"]["checkpoints"])
        item["replay"] = dict(backend="mooncake", hbm_enabled=False, max_gib=2)
        other = plan(item)
        for name in ("slot_bytes", "state_slot_widths", "tail_slot_widths", "state_group_bytes"):
            self.assertEqual(result["layout"][name], other["layout"][name])
        self.assertNotIn("pp_lookup", other["layout"]["parallel"])
        self.assertEqual(result["allocation"]["allocated_bytes"] - other["allocation"]["allocated_bytes"],
                         overhead["allocated_bytes"])

    def test_flash_next_alignment_per_group_and_rank_including_ple(self):
        item = catalog_item(tp=4)
        item["alignment_bytes"] = MIB
        z = plan(item)
        groups = z["layout"]["parallel"]["groups"]
        self.assertEqual([g["allocated_bytes"] // MIB for g in groups], [46, 40, 40, 40, 4])
        d, a = z["demand"], z["allocation"]
        self.assertEqual(a["key_count"], 2 * d["full_keys"] + 16 * d["checkpoints"])
        self.assertEqual(a["allocated_bytes"], (46 * d["full_keys"] + 124 * d["checkpoints"]) * MIB)

    def test_qsa_page_size_uses_per_rank_recurrent_tensor(self):
        item = catalog_item(tp=4)
        item["deployment"]["block_alignment"] = 1024
        self.assertTrue(plan(item)["layout"]["qsa_alignment_ok"])
        item["deployment"]["tp"] = 2
        self.assertFalse(plan(item)["layout"]["qsa_alignment_ok"])

    def test_mla_is_replicated_on_device_and_has_one_writer_per_stage(self):
        plain = plan(catalog_item("deepseek-r1", tp=1))
        tp = plan(catalog_item("deepseek-r1", tp=8))
        pp = plan(catalog_item("deepseek-r1", tp=8, pp=2))
        self.assertEqual(tp["layout"]["slot_bytes"], plain["layout"]["slot_bytes"])
        self.assertEqual(tp["allocation"]["key_count"], plain["allocation"]["key_count"])
        self.assertEqual(pp["allocation"]["key_count"], 2 * plain["allocation"]["key_count"])
        self.assertEqual(pp["allocation"]["payload_bytes"], plain["allocation"]["payload_bytes"])
        self.assertEqual(pp["layout"]["slot_bytes"], plain["layout"]["slot_bytes"] * 31 // 61)

    def test_v41_index_only_uses_actual_k_banks(self):
        layout = plan(catalog_item("deepseek-v4.1-flash", pp=2))["layout"]
        first, last = layout["parallel"]["stages"]
        # Three 2:1 sources vs. one uncompressed source. Re-selection is free.
        for key in ("kv_bytes", "index_bytes"):
            self.assertEqual(first[key] * 2, last[key] * 3)
        self.assertEqual(first["slot_bytes"] + last["slot_bytes"], layout["full_key_bytes"])

    def test_bad_splits_and_opaque_keys_are_not_silently_estimated(self):
        for tp, pp, error in [(3, 1, "TP3"), (16, 1, "查询"), (2, 49, "PP"), (1, 48, "仅状态")]:
            with self.subTest(tp=tp, pp=pp), self.assertRaisesRegex(ValueError, error):
                plan(catalog_item(tp=tp, pp=pp))
        item = catalog_item()
        del item["catalog"]
        item["layout"] = dict(name="opaque", block_size=1792, full_key_bytes=15, state_group_bytes=[])
        with self.assertRaisesRegex(ValueError, "导入布局"):
            plan(item)

    def test_all_catalog_layouts_conserve_primary_payload(self):
        for name in DIRECTORY:
            with self.subTest(name=name):
                item = catalog_item(name, tp=2, pp=2)
                item["replay"] = dict(accounting="pool", scheduler="concurrent", hbm_enabled=False,
                                      min_gib=8, max_gib=8)
                result = plan(item)
                groups = result["layout"]["parallel"]["groups"]
                self.assertEqual([g["kind"] for g in groups], [o["kind"] for o in result["demand"]["objects"]])
                for g, obj in zip(groups, result["demand"]["objects"]):
                    self.assertGreaterEqual(g["payload_bytes"], obj["key_bytes"])
                    self.assertGreaterEqual(g["allocated_bytes"], g["payload_bytes"])
                self.assertEqual(result["replay"]["current"]["tokens"], 20000)
