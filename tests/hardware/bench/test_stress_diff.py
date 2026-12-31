#!/usr/bin/env python3
"""CPU test of stress_diff.py against a local mock SSE server: a replay with a cancel passes, diffs classify
near-ties as NOTE and real divergences as FAIL, and the watchdog catches a server that stops sending tokens.

Run: python3 -m unittest coral/tests/hardware/bench/test_stress_diff.py
"""

import contextlib
import http.server
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stress_diff as S  # noqa: E402


class Mock(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, delay=0.002, stall_after=None, salt=0, byte_text=False):
        super().__init__(("127.0.0.1", 0), Handler)
        self.delay, self.stall_after, self.salt, self.running = delay, stall_after, salt, 0
        self.byte_text = byte_text  # both top tokens decode to the same text, as DeepSeek's byte tokens do
        self.lock = threading.Lock()


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path == "/health":
            body = b"ok"
        elif self.path == "/metrics":
            body = ("mock_num_requests_running %d\nmock_num_requests_waiting 0\n" % self.server.running).encode()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        with self.server.lock:
            self.server.running += 1
        try:
            for i in range(req["max_tokens"]):
                if self.server.stall_after is not None and i >= self.server.stall_after:
                    time.sleep(3600)
                tok = (sum(req["prompt"]) + i + self.server.salt * (i >= 3)) % 1000
                ch = {"text": "x", "token_ids": [tok], "finish_reason": "length" if i + 1 == req["max_tokens"] else None}
                if req.get("logprobs"):
                    ch["logprobs"] = {"top_logprobs": [top_logprobs(req, tok, i, self.server.byte_text)]}
                self.wfile.write(("data: %s\n\n" % json.dumps({"choices": [ch]})).encode())
                self.wfile.flush()
                time.sleep(self.server.delay)
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            with self.server.lock:
                self.server.running -= 1


def top_logprobs(req, tok, i, byte_text):
    """vLLM's top-2 dict: keyed by text, or by "token_id:N" when the request sets return_tokens_as_token_ids."""
    pairs = [(tok, "a", -0.1), (tok + 1, "b", -0.2 if i == 3 else -3.0)]
    key = (lambda t, txt: "token_id:%d" % t) if req.get("return_tokens_as_token_ids") else \
        (lambda t, txt: "\ufffd" if byte_text else txt)
    return {key(t, txt): lp for t, txt, lp in pairs}


def serve(**kw):
    m = Mock(**kw)
    threading.Thread(target=m.serve_forever, daemon=True).start()
    return m, "http://127.0.0.1:%d" % m.server_address[1]


DUMP = {"program": "mock", "seed": 7, "shape": {"slots": 2, "max_ctx": 61, "pool_tokens": 64, "chunk": 8},
        "reqs": [{"prompt": [1, 2, 3], "max_new": 8, "ignore_eos": True, "eos": 155},
                 {"prompt": [4, 5], "max_new": 40, "ignore_eos": True, "eos": 155},
                 {"prompt": [6], "max_new": 6, "ignore_eos": False, "eos": 155},
                 {"prompt": [9, 9], "max_new": 5, "ignore_eos": True, "eos": 155}],
        "acts": [{"submit": 0}, {"submit": 1}, "step", "step", {"cancel": 1}, {"cancel": 3}, {"submit": 2},
                 {"submit": 3}, "step"]}


class StressDiff(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dump = os.path.join(self.tmp.name, "dump.jsonl")
        with open(self.dump, "w") as f:
            f.write(json.dumps(dict(DUMP, seed=6)) + "\n" + json.dumps(DUMP) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def run_cli(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = S.main(list(argv))
        return rc, out.getvalue()

    def replay(self, url, name, *extra):
        path = os.path.join(self.tmp.name, name)
        rc, out = self.run_cli("run", "--dump", self.dump, "--seed", "7", "--base-url", url, "--model", "m",
                               "--step-ms", "5", "--out", path, *extra)
        with open(path) as f:
            return rc, out, json.load(f)

    def test_replay_with_cancels_passes(self):
        m, url = serve(delay=0.01)
        rc, out, doc = self.replay(url, "run.json")
        m.shutdown()
        self.assertEqual(rc, 0, out)
        self.assertIn("seed 7: PASS", out)
        self.assertTrue(doc["requests"]["1"]["cancelled"])
        self.assertLess(len(doc["requests"]["1"]["ids"]), 40)
        self.assertEqual(doc["never_sent"], [3])  # cancelled before its submit
        self.assertNotIn("3", doc["requests"])
        self.assertEqual(len(doc["requests"]["0"]["ids"]), 8)
        self.assertEqual(doc["idle_gauges"], {"num_requests_running": 0.0, "num_requests_waiting": 0.0})

    def test_diff_equal_near_tie_and_divergence(self):
        m1, u1 = serve()
        m2, u2 = serve()
        m3, u3 = serve(salt=1)
        _, _, a = self.replay(u1, "a.json")
        _, _, b = self.replay(u2, "b.json", "--logprobs", "2")
        _, _, c = self.replay(u3, "c.json")
        for m in (m1, m2, m3):
            m.shutdown()
        pa, pb, pc = (os.path.join(self.tmp.name, n) for n in ("a.json", "b.json", "c.json"))
        rc, out = self.run_cli("diff", pa, pb)
        self.assertEqual(rc, 0, out)
        self.assertIn("PASS", out)
        # c diverges from position 3, where its token is the reference's second, 0.1 nats below the top-1: a near-tie
        # (NOTE) under 0.25 ...
        rc, out = self.run_cli("diff", pc, pb)
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE", out)
        self.assertIn("position 3", out)
        # ... and a FAIL under a tighter bound, or against a reference without log-probabilities.
        rc, out = self.run_cli("diff", pc, pb, "--bound", "0.05")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAIL", out)
        rc, out = self.run_cli("diff", pc, pa)
        self.assertEqual(rc, 1, out)
        self.assertIn("no reference log-probabilities", out)

    def test_negctl_a_near_tie_gap_with_another_token_is_a_fail(self):
        # d diverges at position 3 with a token the reference does not rank in its top-2 (whose own gap there is a
        # 0.1 near-tie): judged by the drop to our token, which is unknown, so FAIL, never NOTE.
        m1, u1 = serve()
        m2, u2 = serve(salt=2)
        _, _, b = self.replay(u1, "b.json", "--logprobs", "2")
        _, _, d = self.replay(u2, "d.json")
        m1.shutdown()
        m2.shutdown()
        pb, pd = (os.path.join(self.tmp.name, n) for n in ("b.json", "d.json"))
        rc, out = self.run_cli("diff", pd, pb)
        self.assertEqual(rc, 1, out)
        self.assertIn("our token not among the reference's top log-probabilities", out)

    def test_byte_tokens_with_equal_text_stay_distinct(self):
        # Two byte tokens decode to the same text. Keyed by text they collapse to one entry (control: a request
        # without return_tokens_as_token_ids); the driver keys by token id, so its top-2 keeps both and position 3
        # is a near-tie NOTE, not a "no reference log-probabilities" FAIL.
        m, u = serve(byte_text=True)
        self.assertEqual(len(top_logprobs({}, 5, 3, True)), 1)
        self.assertEqual(top_logprobs({"return_tokens_as_token_ids": True}, 5, 3, True),
                         {"token_id:5": -0.1, "token_id:6": -0.2})
        _, _, ref = self.replay(u, "ref.json", "--logprobs", "2")
        m.shutdown()
        self.assertTrue(all(len(t) == 2 for t in ref["requests"]["0"]["top2"]), ref["requests"]["0"]["top2"])
        m2, u2 = serve(salt=1)
        self.replay(u2, "cand.json")
        m2.shutdown()
        rc, out = self.run_cli("diff", os.path.join(self.tmp.name, "cand.json"), os.path.join(self.tmp.name, "ref.json"))
        self.assertEqual(rc, 0, out)
        self.assertIn("NOTE", out)
        self.assertNotIn("no reference log-probabilities", out)

    def test_watchdog_catches_a_stalled_server(self):
        m, url = serve(stall_after=2)
        t = time.monotonic()
        rc, out, doc = self.replay(url, "stall.json", "--watchdog-s", "1", "--timeout", "5")
        m.shutdown()
        self.assertEqual(rc, 1, out)
        self.assertIn("no token from any of", out)
        self.assertIn("replay: stress_diff.py run --dump", out)
        self.assertLess(time.monotonic() - t, 20)

    def test_unknown_seed_exits(self):
        with self.assertRaises(SystemExit):
            S.load_seed(self.dump, 99)


if __name__ == "__main__":
    unittest.main()
