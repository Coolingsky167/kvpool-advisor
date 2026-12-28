"""Validate every supported source, prefix identity and the original PC90 oracle."""
import csv
import gzip
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kvpool_advisor.cli import main
from kvpool_advisor.dataset_import import import_jsonl
from kvpool_advisor.dataset_trace import dataset_info, dataset_choices, dataset_requests
from kvpool_advisor.planner import plan
from kvpool_advisor.workload import parse_aisbench, parse_workload

ROOT = Path(__file__).resolve().parents[1]
PC90 = ("python3 aisbench_test.py --input_len 131072 --output_len 1 --data_num 128 "
        "--concurrency 32 --request_rate 0 --dataset_type prefix_cache --dataset xx "
        "--repeat_rate 0.9 --seed 1024 --prefix__num ")


class DataTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        local = patch("kvpool_advisor.dataset_trace.local_base", return_value=self.folder)
        local.start()
        self.addCleanup(local.stop)

    def load(self, *rows, block=16, mode="chat"):
        data = ("\n".join(json.dumps(r) for r in rows)+"\n").encode("utf-8-sig")
        return import_jsonl(io.BytesIO(data), len(data), mode=mode, block_size=block)

    def test_aisbench_parameters(self):
        for n in (1, 32):
            base = parse_aisbench(PC90+str(n))
            self.assertEqual(base["prefix_num"], n)
            self.assertEqual(base["seed"], 1024)
            self.assertEqual(parse_workload(base)["shared_tokens"], 117964)
            self.assertEqual(parse_aisbench((PC90+str(n)).replace("0.9", "90%")
                                             .replace("xx", "none").replace("__num", "_num")), base)
            self.assertNotIn("dataset", base)
        for bad in (PC90+"1/32", PC90.replace("xx", "data.jsonl")+"32",
                    PC90+"1 --prefix_num 32", PC90.replace("1024", "-10")+"1"):
            with self.assertRaises(ValueError):
                parse_aisbench(bad)

    def test_path_keys_and_reblocking(self):
        data = [dict(token_ids=[n]*16+[4]*16+[5], group=i)
                for i, n in enumerate((1, 2, 1))]
        ref = self.load(*data)
        with patch("kvpool_advisor.dataset_trace.os.replace", side_effect=PermissionError):
            self.assertEqual(self.load(*data), ref)
        self.assertIn(ref, dataset_choices())
        self.assertEqual(dataset_info(ref)["tokens"], 99)
        a,b,c = dataset_requests(ref, 16, include_tail=True)
        self.assertEqual(a.keys,c.keys)
        self.assertFalse(set(a.keys) & set(b.keys))
        d = dataset_requests(ref, 32, include_tail=True)[0]
        self.assertEqual(d.keys,a.keys[1:])
        self.assertEqual(dataset_requests(ref,32)[0].keys, a.keys[1:2])
        for block,look in ((8,0),(16,1),(24,0)):
            with self.assertRaises(ValueError):
                dataset_requests(ref,block,look)
        self.assertNotEqual(self.load(*data,block=32),ref)

    def test_hash_ids_preserve_parent_and_length(self):
        ref = self.load(*(dict(input_length=size, hash_ids=[a,"x"])
                          for size,a in ((17,"p"),(17,"q"),(18,"p"),(17,"p"))))
        a,b,c,d = dataset_requests(ref,16,include_tail=True)
        self.assertFalse(set(a.keys)&set(b.keys))
        self.assertNotEqual(a.keys[-1],c.keys[-1])
        self.assertEqual(a.keys,d.keys)
        self.assertFalse(dataset_info(ref)["workload"]["groups_known"])

    def test_raw_text_is_not_persisted(self):
        with patch("kvpool_advisor.dataset_import._r1_tokenizer") as tok:
            tok.return_value.encode.return_value.ids = [100,200,300]
            for mode in ("raw","chat"):
                ref=self.load({"question":"private-content","answer":"none"},mode=mode)
                prompt=tok.return_value.encode.call_args.args[0]
                self.assertIn("private-content",prompt)
                self.assertEqual("<think>" in prompt,mode=="chat")
                blob=gzip.decompress((self.folder/"datasets"/(ref+".jsonl.gz")).read_bytes())
                self.assertNotIn(b"private-content",blob)
                self.assertNotIn(b"100,200,300",blob)

    def test_bad_input_is_not_a_synthetic_fallback(self):
        for rec in ({"hash_ids":[1],"input_length":33}, {"token_ids":[-1]},
                    {"token_ids":[True]}, {"token_ids":[]}, {"question":""},
                    {"input_length":2, "token_ids":[1]}, {"hash_ids":[[]],"input_length":1},
                    {"question":"a","token_ids":[1]}, {"block_size":32,"token_ids":[3]}):
            with self.assertRaisesRegex(ValueError,"第 1 行"):
                self.load(rec)
        with self.assertRaises(ValueError):
            self.load({"token_ids":[1]}, {"hash_ids":["a"], "input_length":1})
        self.assertFalse((self.folder/"datasets").exists())
        for ref in ("../data", "upload_abc", "r1_chat_1.json", "upload_"+"1"*64):
            with self.assertRaises(ValueError):
                dataset_info(ref)

    def test_load_saved_hash_ids_and_recommendations(self):
        base = ROOT / "examples" / "r1-pc90-aisbench"
        with (base/"compare.csv").open(encoding="utf-8-sig") as f:
            cases = list(csv.DictReader(f))
        for groups in (1,32):
            folder = base / f"group-{groups}"
            template = json.loads((folder/"planner-input.json").read_text(encoding="utf8"))
            for name in ("raw","chat"):
                builtin = f"r1_{name}_{groups}"
                path=folder / f"{name}-512.jsonl"
                with path.open("rb") as stream:
                    imported=import_jsonl(stream,path.stat().st_size)
                self.assertEqual(dataset_requests(imported,512,include_tail=True),
                                 dataset_requests(builtin,512,include_tail=True))
                for ref in (imported,builtin):
                    item=dict(template, dataset_trace=ref)
                    del item["workload"]
                    item["replay"]=dict(accounting="reference", hbm_enabled=False, warmup_pct=0, target_pct=95)
                    expected=next(r for r in cases if r["groups"]==str(groups) and r["mode"]==name
                                  and r["warmup"]=="0")
                    replay=plan(item)["replay"]
                    self.assertEqual(replay["selected_gib"],int(expected["whole_gib"]))
                    self.assertEqual(replay["reference"]["tokens"],int(expected["inputs"]))
                    self.assertEqual(replay["current"]["external_tokens"],int(expected["two_hits"]))

    def test_cli_quick_and_real(self):
        for groups in (1,32):
            first = 6 if groups == 1 else 157
            for source in (["--dataset-trace",f"r1_chat_{groups}"],
                           ["--aisbench",PC90+str(groups)]):
                buf=io.StringIO()
                with redirect_stdout(buf):
                    self.assertEqual(main(["replay","--model","deepseek-r1","--kv-dtype","fp8_int8",
                                           "--format","json","--no-hbm","--external-target-pct","50",
                                           "--min-gib",str(first-1),"--max-gib",str(first),*source]),0)
                out=json.loads(buf.getvalue())[0]
                self.assertEqual(out["workload"]["data_num"],128)
                r=out["replay"]
                self.assertEqual(r["settings"]["accounting"], "pool")
                self.assertEqual(r["schedule"]["concurrency"], 32)
                self.assertFalse(r["settings"]["hbm_enabled"])
                self.assertNotIn("single",r)
                self.assertEqual(r["ceiling"]["warmup_requests"],0)
                self.assertEqual([p["meets"] for p in r["points"]], [False, True])
                self.assertEqual(r["selected_gib"],first)
