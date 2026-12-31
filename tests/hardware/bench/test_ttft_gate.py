#!/usr/bin/env python3
"""CPU test of ttft_gate.py on synthetic run files: an equal candidate passes, and each kind of regression fails,
including the negative control the gate exists for (a candidate with prefix reuse off).

Run: python3 -m unittest coral/tests/hardware/bench/test_ttft_gate.py
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ttft_gate as G  # noqa: E402

MODEL = "gemma-3-27b-it"
SCENARIOS = ("s3-cross-vendor", "s4-pd-offload", "s9-coding-agent-1k")
CONCURRENCY = (1, 16, 32)


def run_doc(label, scenario, c, p50, p99, hits=40, ok=50, errors=0):
    """A minimal `bench_openai.py run` file: the fields the gate reads."""
    return {"label": label, "scenario": scenario, "concurrency": c, "model": MODEL, "workload_digest": "ab" * 8,
            "summary": {"requests": ok + errors, "ok": ok, "errors": errors, "prefix_hit_requests": hits,
                        "ttft_ms": {"p50": p50, "p95": p99 * 0.9, "p99": p99}}}


def write_set(root, coral=lambda s, c: (100.0 + c, 300.0 + c, 40), vllm=lambda s, c: (90.0 + c, 280.0 + c),
              skip=()):
    """One result directory: a coral and a vLLM run per cell (coral's (p50, p99, hits) and vLLM's (p50, p99))."""
    for s in SCENARIOS:
        for c in CONCURRENCY:
            d = os.path.join(root, MODEL, s)
            os.makedirs(d, exist_ok=True)
            if (s, c) not in skip:
                p50, p99, hits = coral(s, c)
                with open(os.path.join(d, "coral.c%d.json" % c), "w") as f:
                    json.dump(run_doc("coral", s, c, p50, p99, hits), f)
            if vllm:
                p50, p99 = vllm(s, c)
                with open(os.path.join(d, "vllm.c%d.json" % c), "w") as f:
                    json.dump(run_doc("vllm", s, c, p50, p99), f)


def gate(base, cand, *extra):
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        rc = G.main([base, cand, *extra])
    return rc, out.getvalue()


class TtftGate(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = os.path.join(self.tmp.name, "base")
        write_set(self.base)

    def tearDown(self):
        self.tmp.cleanup()

    def cand(self, **kw):
        d = os.path.join(self.tmp.name, "cand")
        write_set(d, **kw)
        return d

    def test_an_equal_candidate_passes(self):
        rc, out = gate(self.base, self.cand())
        self.assertEqual(rc, 0, out)
        self.assertIn("ttft_gate: PASS", out)
        self.assertEqual(out.count("c="), len(SCENARIOS) * len(CONCURRENCY))

    def test_within_tolerance_passes(self):
        rc, out = gate(self.base, self.cand(coral=lambda s, c: ((100.0 + c) * 1.04, (300.0 + c) * 1.04, 40)))
        self.assertEqual(rc, 0, out)

    def test_negative_control_reuse_off_fails(self):
        # The gate's purpose: a candidate whose prefix reuse is off. Its prefill is redone on every turn, so TTFT
        # rises and no request reports cached positions; both checks must refuse it.
        rc, out = gate(self.base, self.cand(coral=lambda s, c: ((100.0 + c) * 3, (300.0 + c) * 3, 0)))
        self.assertEqual(rc, 1, out)
        self.assertIn("prefix reuse is off", out)
        self.assertIn("coral TTFT p50", out)
        self.assertIn("ttft_gate: FAIL", out)

    def test_reuse_off_fails_even_at_equal_timings(self):
        rc, out = gate(self.base, self.cand(coral=lambda s, c: (100.0 + c, 300.0 + c, 0)))
        self.assertEqual(rc, 1, out)
        self.assertIn("prefix reuse is off", out)

    def test_one_cell_p99_regression_fails(self):
        def coral(s, c):
            return (100.0 + c, (300.0 + c) * (1.10 if (s, c) == ("s4-pd-offload", 32) else 1.0), 40)
        rc, out = gate(self.base, self.cand(coral=coral))
        self.assertEqual(rc, 1, out)
        self.assertIn("s4-pd-offload c=32: coral TTFT p99", out)
        fails = [line for line in out.splitlines() if line.startswith("FAIL ")]
        self.assertEqual(len(fails), 2, out)  # the p99 itself and its ratio to vLLM

    def test_ratio_regression_fails_when_vllm_got_faster(self):
        # Coral unchanged, but the candidate's own vLLM run is 10% faster: coral/vLLM worsened by over 5%.
        rc, out = gate(self.base, self.cand(vllm=lambda s, c: ((90.0 + c) / 1.10, (280.0 + c) / 1.10)))
        self.assertEqual(rc, 1, out)
        self.assertIn("coral/vLLM TTFT p50 ratio", out)
        self.assertNotIn("coral TTFT p50 ", out)

    def test_candidate_without_vllm_uses_the_baselines(self):
        rc, out = gate(self.base, self.cand(vllm=None))
        self.assertEqual(rc, 0, out)
        self.assertIn("ratio", out)

    def test_a_missing_cell_fails(self):
        rc, out = gate(self.base, self.cand(skip={("s9-coding-agent-1k", 16)}))
        self.assertEqual(rc, 1, out)
        self.assertIn("s9-coding-agent-1k c=16: the candidate has no coral run", out)

    def test_errors_fail(self):
        d = self.cand()
        path = os.path.join(d, MODEL, "s3-cross-vendor", "coral.c1.json")
        with open(path) as f:
            doc = json.load(f)
        doc["summary"]["errors"] = 2
        with open(path, "w") as f:
            json.dump(doc, f)
        rc, out = gate(self.base, d)
        self.assertEqual(rc, 1, out)
        self.assertIn("2 error(s)", out)

    def test_bad_inputs_exit_2(self):
        empty = os.path.join(self.tmp.name, "empty")
        os.makedirs(empty)
        self.assertEqual(gate(empty, self.base)[0], 2)  # no coral run in the baseline
        self.assertEqual(gate(os.path.join(self.tmp.name, "nope"), self.base)[0], 2)
        dup = os.path.join(self.base, MODEL, "s3-cross-vendor", "again.json")
        with open(dup, "w") as f:
            json.dump(run_doc("coral", "s3-cross-vendor", 1, 1.0, 2.0), f)
        self.assertEqual(gate(self.base, self.base)[0], 2)  # two runs for one cell

    def test_json_verdict(self):
        out_json = os.path.join(self.tmp.name, "v.json")
        rc, _ = gate(self.base, self.cand(coral=lambda s, c: (500.0, 900.0, 0)), "--json", out_json)
        self.assertEqual(rc, 1)
        with open(out_json) as f:
            v = json.load(f)
        self.assertEqual(v["verdict"], "fail")
        self.assertTrue(v["failures"])


if __name__ == "__main__":
    unittest.main()
