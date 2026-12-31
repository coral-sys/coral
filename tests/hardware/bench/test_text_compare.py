#!/usr/bin/env python3
"""CPU-only test of text_compare.py: its self test against two stand-in servers (prompt ids, output ids and text
compared; planted differences: a chat template that adds an id, the same ids with other text, another pick; planted
refusals: a reply without ids, a short reply, a prompt off its stated length, replies of another prompt file), and the
prompt sets it is run on. No GPU, no network.

Run: python3 -m unittest coral/tests/hardware/bench/test_text_compare.py
"""

# bar-reads: coral/tests/hardware/bench/text_compare.py coral/tests/hardware/bench/prompts
# bar-reads: coral/tests/hardware/bench/reference/long_prompts.py
import json
import os
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import text_compare as T  # noqa: E402


class TextCompare(unittest.TestCase):
    def test_selftest(self):
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "text_compare.py"), "--selftest"],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("SELFTEST PASS", r.stdout)

    def test_prompt_sets_build(self):
        """Every case of both prompt sets makes a request; ids are unique; the logbook cases are their stated size."""
        for name in ("text_compare.json", "text_compare_tiny.json"):
            cases = json.load(open(os.path.join(HERE, "prompts", name)))["cases"]
            self.assertEqual(len({c["id"] for c in cases}), len(cases), name)
            for c in cases:
                body = T.request_body(c, "m", 64)
                self.assertTrue(body["return_token_ids"] and body["ignore_eos"], c["id"])
                if "logbook" in c:
                    spec = c["logbook"]
                    self.assertEqual(len(body["prompt"]), spec["chars"] + len(spec.get("suffix", "")), c["id"])

    def test_shared_prefix_pair_shares_its_logbook(self):
        cases = {c["id"]: c for c in json.load(open(os.path.join(HERE, "prompts", "text_compare.json")))["cases"]}
        a, b = (T.request_body(cases[k], "m", 64)["prompt"] for k in ("shared-first", "shared-last"))
        self.assertEqual(a[:6000], b[:6000])
        self.assertNotEqual(a, b)


if __name__ == "__main__":
    unittest.main()
