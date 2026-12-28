"""Offline tests only. Connection construction fails unless explicitly mocked."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import client


def reply(length):
    return json.dumps({
        "choices": [{"finish_reason": "length", "text": "do not log"}],
        "usage": {"prompt_tokens": length, "completion_tokens": 1,
                  "prompt_tokens_details": {"cached_tokens": 0}},
    }).encode()


class ClientTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.args = ["--out", str(self.out), "--port", "8011"]
        guard = patch.object(client, "HTTPConnection", side_effect=AssertionError("network"))
        self.connection = guard.start()
        self.addCleanup(guard.stop)
        pause = patch.object(client.time, "sleep")
        self.sleep = pause.start()
        self.addCleanup(pause.stop)
        quiet = redirect_stdout(StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def read(self, name):
        return (self.out / name).read_text(encoding="utf-8")

    def test_exact_workload(self):
        first = {client.workload(1, True)[0][0][0]}
        for groups in (1, 32):
            warmup, formal = client.workload(groups)
            self.assertEqual((warmup, formal), client.workload(groups))
            self.assertEqual(len(warmup), groups)
            self.assertEqual(len(formal), 128)
            self.assertEqual(len({tuple(p[:128]) for p in warmup}), groups)
            first.add(warmup[0][0])
            for i, ids in enumerate(formal):
                self.assertEqual(len(ids), 8192)
                self.assertEqual(ids[:7372], warmup[i % groups])
            self.assertEqual(len({p[7372] for p in formal}), 128)
            formal[1][7372] = formal[0][7372]
            with self.assertRaises(ValueError):
                client.validate(warmup, formal, groups, False)
        self.assertEqual(len(first), 3)

    def test_check_export_formal_only_even_with_port(self):
        path = self.out / "ids.jsonl"
        client.main(self.args + ["--groups", "32", "--check", "--export", str(path)])
        self.connection.assert_not_called()
        self.assertFalse((self.out / "summary.json").exists())
        rows = [json.loads(line) for line in self.read("ids.jsonl").splitlines()]
        self.assertEqual([r["group"] for r in rows], list(range(1, 33)) * 4)
        self.assertTrue(all(len(r["token_ids"]) == r["input_length"] == 8192 for r in rows))

    def test_smoke_raw_metrics_and_order(self):
        order, prompts = [], []

        def fake_http(port, path, timeout, payload=None):
            order.append((port, path))
            if path == "/metrics":
                return f"sample {len(order)}\n".encode()
            self.assertFalse(payload["add_special_tokens"])
            self.assertEqual(payload["max_tokens"], 1)
            prompts.append(payload["prompt"])
            return reply(len(prompts[-1]))

        with patch.object(client, "http", side_effect=fake_http):
            client.main(self.args + ["--smoke", "--mmc-port", "8012"])
        metrics = [(8011, "/metrics"), (8012, "/metrics")]
        post = [(8011, "/v1/completions")]
        self.assertEqual(order, metrics + post + metrics + post + metrics)
        self.assertEqual([len(p) for p in prompts], [7372, 8192])
        self.assertEqual(prompts[0], prompts[1][:7372])
        self.assertEqual([c.args for c in self.sleep.call_args_list], [(35,), (35,)])
        for i, label in enumerate(("before", "warm", "after")):
            self.assertEqual(self.read(label + ".prom"), f"sample {3*i+1}\n")
            self.assertEqual(self.read("mmc_" + label + ".prom"), f"sample {3*i+2}\n")
        summary = json.loads(self.read("summary.json"))
        self.assertEqual(summary["status"], "ok")
        self.assertTrue(summary["smoke"])
        self.assertEqual(summary["formal"]["succeeded"], 1)
        self.assertNotIn("do not log", self.read("requests.jsonl"))
        with self.assertRaises(ValueError):
            client.main(self.args + ["--smoke"])

    def test_full_run_contract(self):
        def fake_http(port, path, timeout, payload=None):
            return reply(len(payload["prompt"])) if payload else b"sample 0\n"

        with patch.object(client, "http", side_effect=fake_http):
            client.main(self.args + ["--groups", "32"])
        summary = json.loads(self.read("summary.json"))
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["warm_concurrency"], 32)
        self.assertEqual(summary["concurrency"], 32)
        rows = [json.loads(line) for line in self.read("requests.jsonl").splitlines()]
        for phase, count, length, phase_rows in (
            ("warmup", 32, 7372, rows[:32]), ("formal", 128, 8192, rows[32:])
        ):
            self.assertEqual(summary[phase]["succeeded"], count)
            self.assertEqual(len(phase_rows), count)
            for i, row in enumerate(phase_rows):
                self.assertEqual((row["index"], row["group"], row["phase"], row["prompt_tokens"]),
                                 (i, i % 32 + 1, phase, length))

    def test_bad_warmup_stops_before_formal(self):
        with patch.object(client, "http", side_effect=[b"x 0", reply(7373), b"x 1"]):
            with self.assertRaises(ValueError):
                client.main(self.args + ["--smoke"])
        summary = json.loads(self.read("summary.json"))
        self.assertEqual(summary["status"], "error")
        self.assertEqual(summary["warmup"]["failed"], 1)
        self.assertEqual(summary["formal"]["count"], 0)
        self.assertIn("prompt_tokens", json.loads(self.read("requests.jsonl"))["error"])
        self.assertFalse((self.out / "after.prom").exists())

    def test_timeouts_and_bad_responses_are_failures(self):
        args = client.parse_args(self.args)
        wrong = json.loads(reply(2))
        wrong["usage"]["completion_tokens"] = 0
        with patch.object(client, "http", side_effect=[
            TimeoutError(), b"{", b'{"error": "failed"}', json.dumps(wrong).encode()
        ]):
            for _ in range(4):
                row = client.complete(args, "formal", 0, [1000, 1001])
                self.assertFalse(row["ok"])
                self.assertTrue(row["error"])

    def test_loopback_only_no_redirect_or_retry(self):
        self.connection.side_effect = None
        conn = self.connection.return_value
        conn.getresponse.return_value.status = 302
        with self.assertRaisesRegex(ValueError, "302"):
            client.http(8011, "/metrics", 4)
        self.connection.assert_called_once_with("127.0.0.1", 8011, timeout=4)
        conn.request.assert_called_once_with("GET", "/metrics")
        conn.close.assert_called_once()

    def test_requires_explicit_destination(self):
        with redirect_stderr(StringIO()):
            for argv in ([], ["--port", "8011"], self.args + ["--smoke", "--groups", "32"],
                         self.args + ["--timeout", "nan"]):
                with self.assertRaises(SystemExit):
                    client.main(argv)
        self.connection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
