#!/usr/bin/env python3
"""CPU-only test of abba.py: the slot order, the verdict on planted run files, and a dry run end to end against
mock servers it boots itself (no GPU, no network). The planted controls: at c=1 a run whose Coral arms, or whose vLLM
arms, differ in tokens fails; at c>1 the same difference is reported as self-divergence and does not fail.

Run: python3 -m unittest coral/tests/hardware/bench/test_abba.py
"""

import contextlib
import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import abba as A  # noqa: E402


def serve(port, first, token, flip_after_first):
    """A mock OpenAI SSE server (test_bench's) with `GET /health`, its delays set; with `flip_after_first` (a file),
    the second and later boots flip one token of every reply, as a server whose output changed between arms would."""
    import test_bench as T
    T.FIRST_DELAY, T.TOKEN_DELAY = first, token
    if flip_after_first:
        if os.path.exists(flip_after_first):
            T.Mock.diverge = "["
        else:
            open(flip_after_first, "w").close()

    class Health(T.Mock):
        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.send_header("Content-Length", "0")
            self.end_headers()

    http.server.ThreadingHTTPServer(("127.0.0.1", port), Health).serve_forever()


def mock_cmd(first, token, flip=""):
    return "%s %s --serve {port} %s %s %s" % (sys.executable, os.path.abspath(__file__), first, token, flip)


def write_run(path, tok_s, ttft, tpot50, tpot90, tokens, errors=0, cached=None):
    recs = [{"id": i, "token_ids": t} for i, t in tokens.items()]
    s = {"output_tok_s": tok_s, "ttft_ms": {"p50": ttft}, "tpot_ms": {"p50": tpot50, "p90": tpot90},
         "errors": errors, "short_outputs": 0, "prompt_tokens": 1000, "cached_prompt_tokens": cached}
    with open(path, "w") as f:
        json.dump({"summary": s, "records": recs}, f)


def planted(out, coral_speed=1.1, flip_slot=None, blocks=2, c=1):
    """A run directory with no servers at concurrency `c`: Coral at `coral_speed` times vLLM on every metric; with
    `flip_slot`, that slot's tokens (either engine's) differ on one request."""
    arms, _ = A.order(blocks)
    with open(os.path.join(out, "plan.json"), "w") as f:
        json.dump({"blocks": blocks, "runs": [[c, 2]], "arms": arms, "extra": {}}, f)
    for k, arm in enumerate(arms):
        toks = {"r0": [1, 2, 3], "r1": [4, 5, 6]}
        if k == flip_slot:
            toks["r1"] = [4, 5, 7]
        sp = coral_speed if arm == A.CORAL else 1.0
        write_run(A.run_file(out, k, arm, c), 100 * sp, 50 / sp, 4 / sp, 5 / sp, toks)


class Order(unittest.TestCase):
    def test_abba_blocks_give_two_pairs_each(self):
        arms, pairs = A.order(2)
        self.assertEqual(arms, ["coral", "vllm", "vllm", "coral"] * 2)
        self.assertEqual(pairs, [(0, 1), (3, 2), (4, 5), (7, 6)])

    def test_runs_parse_and_refuse(self):
        self.assertEqual(A.parse_runs("1:8,32:128"), [(1, 8), (32, 128)])
        with self.assertRaises(A.SetupError):
            A.parse_runs("1:8,32")


class Verdict(unittest.TestCase):
    def test_coral_at_or_above_vllm_passes(self):
        with tempfile.TemporaryDirectory() as d:
            planted(d, 1.1)
            ok, r = A.judge(d)
            self.assertTrue(ok, r)
            self.assertAlmostEqual(r["c"]["1"]["metrics"]["output_tok_s"]["median"], 1.1)
            self.assertAlmostEqual(r["c"]["1"]["metrics"]["tpot_p90"]["median"], 1.1)

    def test_coral_below_vllm_fails(self):
        with tempfile.TemporaryDirectory() as d:
            planted(d, 0.9)
            ok, r = A.judge(d)
            self.assertFalse(ok)
            self.assertTrue(any("median" in p for p in r["c"]["1"]["problems"]), r)

    def test_planted_control_coral_arms_differing_in_tokens_fail(self):
        # Faster than vLLM on every metric, but one Coral arm's tokens differ: the run fails.
        with tempfile.TemporaryDirectory() as d:
            planted(d, 1.5, flip_slot=3)
            ok, r = A.judge(d)
            self.assertFalse(ok)
            self.assertTrue(any("tokens differ" in p and "slot 3" in p for p in r["c"]["1"]["problems"]), r)

    def test_planted_control_vllm_arms_differing_in_tokens_at_c1_fail(self):
        # vLLM's arms are held to the same c=1 rule: slot 2 is a vLLM slot.
        with tempfile.TemporaryDirectory() as d:
            planted(d, 1.5, flip_slot=2)
            ok, r = A.judge(d)
            self.assertFalse(ok)
            self.assertTrue(any("vllm's tokens differ" in p and "slot 2" in p for p in r["c"]["1"]["problems"]), r)

    def test_self_divergence_above_c1_is_reported_not_judged(self):
        # At c=8 a Coral arm (slot 3) and a vLLM arm (slot 2) differ on one request each: reported, the run passes.
        for slot, engine in ((3, A.CORAL), (2, A.VLLM)):
            with tempfile.TemporaryDirectory() as d:
                planted(d, 1.5, flip_slot=slot, c=8)
                ok, r = A.judge(d)
                self.assertTrue(ok, r)
                dv = r["c"]["8"]["self_divergence"]
                self.assertEqual(dv[engine]["differ"], 1, r)
                self.assertEqual(dv[engine]["first"], "r1", r)
                self.assertEqual(dv[engine]["compared"], 2 * 3, r)

    def test_other_requests_fail_at_any_c(self):
        with tempfile.TemporaryDirectory() as d:
            planted(d, 1.5, c=8)
            write_run(A.run_file(d, 3, A.CORAL, 8), 150, 50 / 1.5, 4 / 1.5, 5 / 1.5, {"r0": [1, 2, 3]})
            ok, r = A.judge(d)
            self.assertFalse(ok)
            self.assertTrue(any("other requests" in p for p in r["c"]["8"]["problems"]), r)

    def test_an_error_fails(self):
        with tempfile.TemporaryDirectory() as d:
            planted(d, 1.2)
            write_run(A.run_file(d, 1, A.VLLM, 1), 100, 50, 4, 5, {"r0": [1, 2, 3], "r1": [4, 5, 6]}, errors=1)
            ok, r = A.judge(d)
            self.assertFalse(ok)


    def test_each_engine_s_cached_prompt_tokens_stand_beside_its_speed(self):
        # Two arms an engine: Coral found 600 and 650 of 1,000 prompt tokens each, vLLM 700 and 0. Reported, not judged.
        with tempfile.TemporaryDirectory() as d:
            planted(d, 1.1, blocks=1, c=8)
            for k, engine, tok_s, cached in ((0, A.CORAL, 110, 600), (1, A.VLLM, 100, 700), (2, A.VLLM, 100, 0), (3, A.CORAL, 130, 650)):
                write_run(A.run_file(d, k, engine, 8), tok_s, 50 * 100 / tok_s, 4 * 100 / tok_s, 5 * 100 / tok_s,
                          {"r0": [1, 2, 3], "r1": [4, 5, 6]}, cached=cached)
            ok, r = A.judge(d)
            self.assertTrue(ok, r)
            said = self.printed(r)
            self.assertIn("c=8: coral output tok/s median 120.0, cached prompt tokens 1250/2000 (62.5 %) (reported only)", said)
            self.assertIn("c=8: vllm output tok/s median 100.0, cached prompt tokens 700/2000 (35.0 %) (reported only)", said)
            # One arm of vLLM's was not started to say it: no rate of the others stands for it.
            write_run(A.run_file(d, 2, A.VLLM, 8), 100, 50, 4, 5, {"r0": [1, 2, 3], "r1": [4, 5, 6]})
            said = self.printed(A.judge(d)[1])
            self.assertIn("c=8: vllm output tok/s median 100.0, cached prompt tokens - (reported only)", said)
            self.assertIn("1250/2000", said)

    @staticmethod
    def printed(report):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            A.print_report(report)
        return said.getvalue()


class DryRun(unittest.TestCase):
    """The driver end to end on mock servers: Coral's mock answers faster than vLLM's."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.trace = os.path.join(self.tmp.name, "t.jsonl")
        with open(self.trace, "w") as f:
            for i in range(4):
                f.write(json.dumps({"id": "r%d" % i, "session": "r%d" % i, "turn": 0,
                                    "prompt": [1000 + 7 * i + j for j in range(16)], "max_tokens": 4}) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def drive(self, coral, out):
        # vLLM's mock is 100 ms a token slower: a busy machine adds tens of milliseconds to either side.
        argv = ["run", "--coral", coral, "--vllm", mock_cmd(0.2, 0.1), "--runs", "1:2,2:4", "--blocks", "1",
                "--out", out, "--boot-timeout", "30", "--stop-timeout", "5",
                "--", "--trace", self.trace, "--model", "m", "--saturate", "--warmup", "0"]
        return subprocess.run([sys.executable, os.path.join(HERE, "abba.py")] + argv, capture_output=True, text=True)

    def test_a_faster_coral_passes(self):
        out = os.path.join(self.tmp.name, "pass")
        r = self.drive(mock_cmd(0.005, 0.001), out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("abba: PASS (2 pairs)", r.stdout)
        self.assertEqual(sorted(f for f in os.listdir(out) if f.endswith(".c1.json")),
                         ["slot0-coral.c1.json", "slot1-vllm.c1.json", "slot2-vllm.c1.json", "slot3-coral.c1.json"])
        # One server per arm and concurrency: a level never finds an earlier level's prompts in the prefix cache.
        self.assertEqual(sorted(f for f in os.listdir(out) if f.endswith(".server.log")),
                         sorted("slot%d-%s.c%d.server.log" % (k, arm, c)
                                for k, arm in enumerate(["coral", "vllm", "vllm", "coral"]) for c in (1, 2)))
        self.assertEqual(r.stdout.count("cached_prompt_tokens=-"), 8, r.stdout)

    def test_planted_control_a_coral_arm_with_other_tokens_fails(self):
        out = os.path.join(self.tmp.name, "flip")
        flag = os.path.join(self.tmp.name, "booted-once")
        r = self.drive(mock_cmd(0.005, 0.001, flag), out)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("tokens differ", r.stdout)
        self.assertIn("abba: FAIL", r.stdout)


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--serve":
        serve(int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else "")
    else:
        unittest.main()
