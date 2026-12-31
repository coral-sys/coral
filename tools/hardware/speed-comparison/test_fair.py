#!/usr/bin/env python3
"""fair.py's own comparisons: whole ones pass, and each condition taken out of one is refused by its name (`fair.py --test`), CPU only, under a second."""
# bar-reads: coral/tools/hardware/speed-comparison/fair.py
import os
import re
import subprocess
import sys
import unittest

FAIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fair.py")


class Fair(unittest.TestCase):
    def fair(self, *args):
        return subprocess.run([sys.executable, "-I", FAIR, *args], capture_output=True, text=True, timeout=60)

    def test_whole_comparisons_pass_and_planted_ones_are_refused(self):
        r = self.fair("--test")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        whole, planted = map(int, re.search(r"(\d+) whole ones pass, (\d+) planted ones refused", r.stdout).groups())
        self.assertGreaterEqual(min(whole, planted), 10)

    def test_a_comparison_that_is_not_there_is_no_fair_one(self):
        r = self.fair("/nonexistent/COMPARISON.json")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("NOT READ", r.stdout)


if __name__ == "__main__":
    unittest.main()
