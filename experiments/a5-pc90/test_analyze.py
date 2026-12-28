"""Static captures only. No client, service, planner or replay calls."""

import csv
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import analyze


def metrics(hits, queries, local=0, *, engine="0", suffix="_total"):
    labels = f'engine="{engine}",model_name="qwen3-8b-pc90"'
    return (
        f"# TYPE vllm:external_prefix_cache_hits_total counter\n"
        f"vllm:external_prefix_cache_hits{suffix}{{{labels}}} {hits}\n"
        f"vllm:external_prefix_cache_queries{suffix}{{{labels}}} {queries}\n"
        f"vllm:prefix_cache_hits_total{{{labels}}} {local}\n"
        f'vllm:prompt_tokens_by_source_total{{{labels},source="external_kv_transfer"}} {hits}\n'
    )


def capture(folder, groups=32, smoke=False):
    client = folder / "clients"
    client.mkdir(parents=True)
    (folder / "status.json").write_text('{"exit_code":0}')
    count = 1 if smoke else 128
    summary = dict(groups=groups, smoke=smoke, status="ok", seed=1024, model="qwen3-8b-pc90",
                   input_len=8192, prefix_len=7372, output_len=1, warm_concurrency=groups,
                   concurrency=1 if smoke else 32)
    with (client / "requests.jsonl").open("w", encoding="utf-8") as f:
        for phase, n, length in (("warmup", groups, 7372), ("formal", count, 8192)):
            summary[phase] = dict(count=n, succeeded=n, failed=0)
            for i in range(n):
                print(json.dumps(dict(index=i, group=1 + i % groups, phase=phase, ok=True,
                                      prompt_tokens=length, completion_tokens=1, latency_ms=i + 1)), file=f)
    (client / "summary.json").write_text(json.dumps(summary))
    # Nonzero baselines and a warmup query prevent using the aggregate counter ratio.
    warm = groups * 7372 + 200
    (client / "before.prom").write_text(metrics(100, 200))
    (client / "warm.prom").write_text(metrics(100, warm))
    (client / "after.prom").write_text(metrics(100 + 7296 * count, warm + 8192 * count))
    return client


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run_dir = Path(temp.name)
        self.point = self.run_dir / "g32-040GiB"
        self.client = capture(self.point)
        self.warm = 200 + 32 * 7372
        self.after = self.client / "after.prom"
        self.data = self.after.read_text()

    def analyze(self, rc, plan=None):
        args = ["--run", str(self.run_dir)]
        if plan:
            path = self.run_dir / "predictions.csv"
            path.write_text("groups,capacity_gib," + ",".join(analyze.PREDICTIONS) + "\n" + plan)
            args.extend(["--predictions", str(path)])
        with redirect_stdout(StringIO()):
            self.assertEqual(analyze.main(args), rc)
        with (self.run_dir / "comparison.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            if row["status"] in ("review", "invalid"):
                for field in ("target_met", "measured_rate", "error_pp"):
                    self.assertEqual(row[field], "")
        return rows

    def test_comparison_by_groups_and_capacity(self):
        capture(self.run_dir / "g1-040GiB", groups=1)
        a, b = self.analyze(0, "32,40,524288,1048576,0.5,4,2,0\n1,40,933888,1048576,0.890625,8,0,0\n")
        self.assertEqual((a["status"], a["error_pp"], b["error_pp"]), ("ok", "0.0", "39.0625"))
        self.assertEqual((b["measured_hits"], b["measured_queries"]), ("933888", "1048576"))
        self.assertEqual((b["target_met"], b["latency_p95_ms"]), ("是", "122.0"))
        self.assertIn("89.0625%", (self.run_dir / "comparison.md").read_text(encoding="utf-8"))

    def test_missing_metric_never_uses_local_cache_or_log(self):
        for file in ("warm.prom", "after.prom"):
            path = self.client / file
            path.write_text("\n".join(line for line in path.read_text().splitlines()
                                      if "external_prefix_cache" not in line))
        (self.point / "vllm.log").write_text(
            "Reqid: test, Total tokens 8192, kvpool hit tokens: 7808, need to load: 7296\n")
        row, = self.analyze(1)
        self.assertEqual((row["status"], row["log_need_to_load"]), ("invalid", "7296"))
        self.assertIn("缺少 vllm:external_prefix_cache_hits", row["notes"])
        self.assertEqual(row["transfer_tokens"], "933888")
        self.assertFalse(row["measured_hits"])

    def test_bad_prometheus_series(self):
        for data in (metrics(90, self.warm + 1048576), metrics(100, self.warm),
                     metrics(101, self.warm + 1048576, engine="1"),
                     metrics(101, self.warm + 1048576) * 2, metrics("NaN", self.warm + 1),
                     metrics(102, self.warm + 1), self.data + "process_start_time_seconds 987654321.1\n"):
            with self.subTest(data=data):
                self.after.write_text(data)
                row, = self.analyze(1)
                self.assertEqual(row["status"], "invalid")

    def test_per_engine_reset_not_hidden_by_aggregate(self):
        (self.client / "before.prom").write_text(metrics(100, 200) + metrics(10, 50, engine="1"))
        (self.client / "warm.prom").write_text(metrics(100, self.warm) + metrics(10, 50, engine="1"))
        self.after.write_text(self.data + metrics(0, 50, engine="1"))
        row, = self.analyze(1)
        self.assertIn("计数重置", row["notes"])

    def test_hit_zero_supported_without_total_suffix(self):
        self.after.write_text(metrics("1.0e+02", self.warm + 1048576, suffix=""))
        row, = self.analyze(0)
        self.assertEqual((row["measured_rate"], row["target_met"]), ("0.0", "否"))

    def test_low_baselines_request_review(self):
        for g in (1, 32):
            client = capture(self.run_dir / f"g{g}-056GiB", groups=g)
            (client / "after.prom").write_text(metrics(100 + (524288 if g == 1 else 0),
                                                       200 + 7372 * g + 1048576))
        first, other, last = self.analyze(1)
        self.assertEqual((first["status"], other["status"], last["status"]), ("review", "ok", "review"))
        self.assertIn("50.0000%", first["notes"])
        self.assertIn("0.0000%", last["notes"])

    def test_logged_transfer_error_blocks_scoring(self):
        (self.point / "vllm.log").write_text("KV pool receive failed for requests=[1]\n")
        row, = self.analyze(1)
        self.assertEqual((row["status"], row["log_failures"]), ("review", "1"))

    def test_smoke_matches_plan_but_is_never_scored(self):
        client = capture(self.run_dir / "g1-056GiB", groups=1, smoke=True)
        (client.parent / "status.json").write_text('{"exit_code":0,"action":"smoke"}')
        smoke, _ = self.analyze(0, "1,56,933888,1048576,0.890625,896,0,0\n32,40,0,1048576,0,0,0,0\n")
        self.assertEqual((smoke["status"], smoke["error_pp"], smoke["target_met"]), ("smoke", "", ""))

    def test_local_hits_and_wrong_denominator(self):
        self.after.write_text(metrics(93800, self.warm + 1048576 - 2048, local=2048))
        row, = self.analyze(1)
        self.assertEqual((row["status"], row["local_hits"]), ("review", "2048"))
        self.assertIn("queries", row["notes"])

    def test_failure_in_summary_requests_or_exit(self):
        for path, old, new in ((self.point / "status.json", ":0", ":null"),
                               (self.client / "summary.json", '"ok"', '"error"'),
                               (self.client / "requests.jsonl", "true", "false")):
            with self.subTest(path=path):
                data = path.read_text()
                path.write_text(data.replace(old, new, 1))
                row, = self.analyze(1)
                self.assertEqual(row["status"], "invalid")
                path.write_text(data)

    def test_backend_ignores_rank_subtotals_and_detects_errors(self):
        for t, n in (("before", 0), ("warm", 32), ("after", 160)):
            (self.client / f"mmc_{t}.prom").write_text(
                f'memcache_total_capacity_bytes{{medium="dram"}} {40 * 2**30}\n'
                f'memcache_evict_operations_total{{rank="0"}} {n}\n'
                f'memcache_evict_operations_total {n}\nmemcache_get_failures_total 0\n')
        row, = self.analyze(0)
        self.assertEqual(row["mmc_evict_operations"], "128")
        path = self.client / "mmc_after.prom"
        path.write_text(path.read_text().replace("failures_total 0", "failures_total 1"))
        row, = self.analyze(1)
        self.assertIn("get_failures", row["notes"])

    def test_smoke_excluded_and_zero_hit_flagged(self):
        self.after.unlink()
        client = capture(self.run_dir / "g1-056GiB", groups=1, smoke=True)
        good, missing = self.analyze(1, "1,56,933888,1048576,0.890625,896,0,0\n")
        self.assertEqual((good["status"], good["predicted_rate"], good["target_met"]), ("smoke", "", ""))
        self.assertEqual(missing["status"], "invalid")
        (client / "after.prom").write_text(metrics(100, 200 + 7372 + 8192))
        bad, _ = self.analyze(1)
        self.assertEqual(bad["status"], "review")


if __name__ == "__main__":
    unittest.main()
