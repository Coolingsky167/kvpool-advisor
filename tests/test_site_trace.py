"""Regression checks for the source audit and the Customize trace adapter."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from kvpool_advisor.catalog import get_profile
from kvpool_advisor.cli import main
from kvpool_advisor.dataset_import import import_jsonl
from kvpool_advisor.planner import plan
from kvpool_advisor.site_trace import export_jsonl
from kvpool_advisor.workload import PC90_WORKLOAD


class SiteTraceTests(TestCase):
    def test_only_prefix_cacheable_state_priced(self):
        item = get_profile("qwen3.8-flash-next").scenario()
        for recurrent, size, minimum in (("fp32", 4, 1664), ("bf16_fp16", 2, 896)):
            item["catalog"]["recurrent"] = recurrent
            for block in (128, 896, 1536, 1664, 1792):
                item["deployment"]["block_alignment"] = block
                result = plan(item)
                layout = result["layout"]
                gdn = 36 * (61440 + 48 * 128 * 128 * size)
                self.assertEqual(layout["published_state"], {"gdn": gdn, "ple": 184320})
                self.assertEqual(layout["state_group_bytes"], [gdn // 3] * 3 + [184320])
                self.assertEqual(layout["unpublished_state_bytes"], 12400)
                self.assertEqual(layout["state_labels"], ["gdn_1", "gdn_2", "gdn_3", "ple"])
                self.assertEqual(result["model"]["decoder_bytes"]["state"], gdn + 184320 + 12400)
                self.assertEqual(layout["qsa_alignment_ok"], block >= minimum)
                self.assertEqual(layout["minimum_qsa_block"], minimum)

    def test_export_is_private_and_roundtrips_partial_blocks(self):
        text = b'{"input_length":129,"hash_ids":["99887766","1234567"]}\n' + \
               b'{"input_length":129,"hash_ids":["99887766","7654321"]}\n'
        with TemporaryDirectory() as directory, patch("kvpool_advisor.dataset_trace.local_base",
                                                       return_value=Path(directory)):
            ref = import_jsonl(BytesIO(text), len(text), block_size=128)
            out = export_jsonl({"dataset_trace": ref})
            rows = [json.loads(row) for row in out.splitlines()]
            self.assertEqual(rows, [dict(input_length=129, block_size=128, hash_ids=[1, n]) for n in (2, 3)])
            raw = out.encode()
            other = import_jsonl(BytesIO(raw), len(raw), block_size=128)
            self.assertEqual(export_jsonl({"dataset_trace": other}), out)
            coarse = export_jsonl({"dataset_trace": ref, "replay": {"single_block_size": 256}})
            self.assertEqual([json.loads(row)["hash_ids"] for row in coarse.splitlines()], [[1], [2]])

    def test_cli_no_hbm_and_pool_policies(self):
        with redirect_stdout(StringIO()) as out:
            code = main(["replay", "--model", "qwen3.8-flash-next", "--no-hbm", "--max-gib", "1",
                         "--high-pct", "85", "--low-pct", "75", "--format", "json"])
        self.assertEqual(code, 0)
        r = json.loads(out.getvalue())[0]["replay"]
        self.assertEqual(r["settings"]["accounting"], "pool")
        self.assertFalse(r["settings"]["hbm_enabled"])
        self.assertEqual(r["settings"]["high_pct"], 85)
        self.assertNotIn("single", r)

    def test_cli_export_matches_files_and_bypasses_sweep(self):
        for g in (1, 32):
            sample = Path(__file__).resolve().parents[1] / "examples" / "qwen38-pc90" / f"pc90-{g}.jsonl"
            with redirect_stdout(StringIO()) as out, patch("kvpool_advisor.cli.plan", side_effect=AssertionError):
                code = main(["replay", "--config", str(sample.with_name(f"pool-{g}-128.json")),
                             "--format", "jsonl"])
            self.assertEqual(code, 0)
            self.assertEqual(out.getvalue(), sample.read_text(encoding="utf8"))
            with redirect_stdout(StringIO()) as fresh, patch("kvpool_advisor.cli.plan", side_effect=AssertionError):
                code = main(["replay", "--model", "qwen3.8-flash-next", "--prefix-num", str(g),
                             "--format", "jsonl"])
            self.assertEqual(code, 0)
            base = json.loads(sample.with_name(f"pool-{g}-1792.json").read_text(encoding="utf8"))
            self.assertEqual(fresh.getvalue(), export_jsonl(base))

    def test_local_off_matches_upstream_js_with_projected_cost(self):
        for g, start, hits in [(1, 1, [2695168, 5406720, 7544832, 7544832]),
                               (32, 97, [2965504, 5677056, 7544832, 7544832])]:
            item = get_profile("qwen3.8-flash-next").scenario()
            item["workload"] = dict(PC90_WORKLOAD, prefix_num=g, seed=1024)
            item["replay"] = dict(accounting="reference", hbm_enabled=False, warmup_pct=50,
                                  target_pct=95, max_gib=start+3)
            r = plan(item)["replay"]
            self.assertEqual(r["single"]["block_bytes"], 3244032)
            self.assertEqual(r["selected_gib"], start+2)
            self.assertEqual([p["external_tokens"] for p in r["points"][-4:]], hits)
            self.assertTrue(all(p["tokens"] == 8388608 for p in r["points"]))
