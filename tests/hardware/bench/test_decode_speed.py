#!/usr/bin/env python3
"""CPU-only test of decode_speed.py: its self test against a stand-in streaming server (both servers' chunk shapes,
and the planted refusals: a short reply, text without token ids, a stream without [DONE], an HTTP error, two token ids
in one chunk), and the
21 short prompts it is run on. No GPU, no network.

Run: python3 -m unittest coral/tests/hardware/bench/test_decode_speed.py
"""

# bar-reads: coral/tests/hardware/bench/decode_speed.py coral/tests/hardware/bench/reference/llama31_hf21_fp32.ids
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import decode_speed as D  # noqa: E402


class DecodeSpeed(unittest.TestCase):
    def test_selftest(self):
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "decode_speed.py"), "--selftest"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SELFTEST PASS", r.stdout)

    def test_short_prompts(self):
        prompts = D.read_prompts(os.path.join(HERE, "reference", "llama31_hf21_fp32.ids"))
        self.assertEqual(len(prompts), 21)
        self.assertTrue(all(p[0] == 128000 for p in prompts))  # each starts with Llama 3.1's BOS

    def test_rounds_need_a_counted_round(self):
        with self.assertRaises(SystemExit):
            D.parse(["u", "m", "i", "o", "--conc=1,32", "--rounds=1,4"])


if __name__ == "__main__":
    unittest.main()
