#!/usr/bin/env python3
"""text_json.py's own cases: honest texts are counted and written, and each planted fault is refused (`text_json.py --test`), CPU only, under a second."""
# bar-reads: coral/tools/hardware/speed-comparison/text_json.py coral/tools/hardware/speed-comparison/fair.py
import os
import re
import subprocess
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))


class TextJson(unittest.TestCase):
    def test_honest_texts_are_written_and_planted_ones_refused(self):
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "text_json.py"), "--test"], capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertGreaterEqual(int(re.search(r"(\d+) faults refused", r.stdout)[1]), 9)

    def test_both_programs_draw_the_line_at_the_same_number(self):
        least = [re.search(r"^LEAST = (\d+)", open(os.path.join(HERE, f)).read(), re.M)[1] for f in ("text_json.py", "fair.py")]
        self.assertEqual(*least)


if __name__ == "__main__":
    unittest.main()
