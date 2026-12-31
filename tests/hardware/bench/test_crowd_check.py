#!/usr/bin/env python3
"""CPU-only test of crowd_check.py: its self test against stand-in servers (a clean run with cancels, edges, the
shared pair and the burst; the same seed gives the same schedule; planted: a batch-size dependence that is unjudged
without a reference (written for the fp32 prefix job) and with one is a tie, a fail or unjudged as token-compare's
report says, or unjudged when the reference lacks the prompt; the alone runs failed or unjudged against the reference;
a crowd-only short reply; cancelled places never given back), and the prompt pool built from the repo's reference
ids. No GPU, no network.

Run: python3 -m unittest coral/tests/hardware/bench/test_crowd_check.py
"""

# bar-reads: coral/tests/hardware/bench/crowd_check.py coral/tests/hardware/bench/decode_speed.py
# bar-reads: coral/tests/hardware/bench/reference/long_prompts.py coral/tests/hardware/bench/text_compare.py
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import crowd_check as C  # noqa: E402


class CrowdCheck(unittest.TestCase):
    def test_selftest(self):
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "crowd_check.py"), "--selftest"],
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SELFTEST PASS", r.stdout)

    def test_pool_from_the_reference_ids(self):
        """The 21 short prompts, the edges cut from the long reference (sharing its prefix), and the shared pair."""
        ref = os.path.join(HERE, "reference")
        _, o = C.parse(["u", "m", "i", "o", f"--long-ids={ref}/llama31_long_fp32.ids"])
        pool, skipped = C.prompts(os.path.join(ref, "llama31_hf21_fp32.ids"), o)
        self.assertEqual((len(pool), skipped), (21 + 8 + 2, []))
        self.assertEqual([len(pool[f"edge{n}"]) for n in (1, 15, 16, 17, 63, 64, 65, 4000)],
                         [1, 15, 16, 17, 63, 64, 65, 4000])
        self.assertEqual(pool["edge64"], pool["edge4000"][:64])
        self.assertEqual(pool["shared-a"][:2048], pool["shared-b"][:2048])
        self.assertNotEqual(pool["shared-a"], pool["shared-b"])

    def test_a_tiny_model_fits(self):
        """--id-mod and --max-len fit serve_tiny (32 ids, 64 positions): long prompts are skipped by name."""
        ref = os.path.join(HERE, "reference")
        _, o = C.parse(["u", "m", "i", "o", f"--long-ids={ref}/llama31_long_fp32.ids", "--id-mod=31", "--max-len=64",
                        "--max-tokens=16", "--shared-prefix=24"])
        pool, skipped = C.prompts(os.path.join(ref, "llama31_hf21_fp32.ids"), o)
        self.assertTrue(all(max(v) < 31 and len(v) + 16 <= 64 for v in pool.values()))
        self.assertEqual(skipped, ["edge63", "edge64", "edge65", "edge4000"])

if __name__ == "__main__":
    unittest.main()
