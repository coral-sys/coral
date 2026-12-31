#!/usr/bin/env python3
"""Controls for tools/bar_health.py (the pre-merge bar's time budget monitor): the percentiles and the culprit, each
breach (total p50 over 90 s, p90 over 180 s, max over 240 s, a non-Verus step's p90 over 60 s) refused for its own reason, the Verus steps judged by
the total alone, the window, the duplicate bar, the inputs (log lines, summaries, directories, stdin) and the exit
codes. No build, no network.

Run: python3 coral/tools/test_bar_health.py
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bar_health  # noqa: E402

NOW = "2026-12-20T12:00:00Z"


def line(hour: int, total: int, head: str = "", **steps: int) -> str:
    st = " ".join(f"{k.replace('_', '-')}={v}" for k, v in steps.items())
    return (f"2026-12-20T{hour:02d}:00:00Z head={head or f'{hour:040x}'} base={'b' * 40} host=h total={total} "
            f"overhead=0 {st}\n")


def run(args: list[str], stdin: str = "") -> tuple[int, str]:
    out = io.StringIO()
    old = sys.stdin
    sys.stdin = io.StringIO(stdin)
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            rc = bar_health.main([*args, "--now", NOW])
    finally:
        sys.stdin = old
    return rc, out.getvalue()


SUMMARY = """NEEDS-SIGN: none
bar.sh summary (pre-merge) for {head} (base {base})
step       exit    secs  note
select     0          3  1 edited crates
verus      0        288  crates expected 1
dependents-check 0          0  skipped
test       0         97  1 crates; build 57 s
lint-rest  0        180  skip strata
time: total 391 s of a 300 s budget; non-Verus overhead 195 s of 120 s; steps, slowest first: verus 288 s
RESULT: PASS
"""


class Health(unittest.TestCase):
    def test_fast_bars_are_healthy(self):
        log = "".join(line(h, 80, verus=50, test=40, lint=15) for h in range(1, 11))
        rc, out = run(["-"], log)
        self.assertEqual(rc, 0, out)
        self.assertIn("10 bars", out)
        self.assertIn("total p50 80 s, p90 80 s; top culprit: verus (p90 50 s)", out)
        self.assertNotIn("BREACH", out)

    def test_total_p90_over_the_budget_names_the_top_culprit(self):  # negative control
        log = "".join(line(h, 80, verus=50, test=40) for h in range(1, 9))
        log += line(9, 640, verus=200, test=59) + line(10, 650, verus=420, test=58)
        rc, out = run(["-"], log)
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.splitlines()[0],
                         "BREACH: verus 200s (total p90 640 s over 180 s; top culprit)")
        self.assertEqual(out.splitlines()[1], "BREACH: total max 650s (over the 240 s ceiling)")

    def test_the_p50_and_the_ceiling_breach_alone(self):  # negative controls: p90 within its target
        rc, out = run(["-"], "".join(line(h, 100, verus=60) for h in range(1, 11)))
        self.assertEqual(rc, 1, out)
        self.assertEqual([ln for ln in out.splitlines() if ln.startswith("BREACH")],
                         ["BREACH: total p50 100s (over 90 s)"])
        log = "".join(line(h, 80, verus=60) for h in range(1, 20)) + line(20, 250, verus=240)
        rc, out = run(["-"], log)
        self.assertEqual(rc, 1, out)
        self.assertEqual([ln for ln in out.splitlines() if ln.startswith("BREACH")],
                         ["BREACH: total max 250s (over the 240 s ceiling)"])

    def test_a_slow_non_verus_step_breaches_alone(self):  # negative control: the total is within budget
        log = "".join(line(h, 80, verus=60, features=120) for h in range(1, 11))
        rc, out = run(["-"], log)
        self.assertEqual(rc, 1, out)
        self.assertIn("BREACH: features 120s (non-Verus step p90 over 60 s, 10 bars)", out)

    def test_a_slow_verus_step_is_judged_by_the_total_alone(self):  # control: controls 150 s, total 280 s
        log = "".join(line(h, 80, verus=50, controls=150, dependents_check=70, cost=65) for h in range(1, 11))
        rc, out = run(["-"], log)
        self.assertEqual(rc, 0, out)

    def test_a_step_is_judged_on_the_bars_that_ran_it(self):  # 2 of 10 bars ran lint-tests, each 200 s
        log = "".join(line(h, 80, lint_tests=200 if h > 8 else 0) for h in range(1, 11))
        rc, out = run(["-"], log)
        self.assertEqual(rc, 1, out)
        self.assertIn("BREACH: lint-tests 200s (non-Verus step p90 over 60 s, 2 bars)", out)

    def test_the_window_and_the_duplicates(self):
        old = "2026-12-18T01:00:00Z head=" + "a" * 40 + " total=900 test=800\n"  # over 24 h ago: left out
        log = old + "".join(line(h, 80, test=30) for h in range(1, 4)) + line(3, 80, test=30)  # bar 3 twice
        rc, out = run(["-"], log)
        self.assertEqual(rc, 0, out)
        self.assertIn("3 bars", out)
        rc, out = run(["-", "--hours", "100"], log)
        self.assertEqual(rc, 1, out)  # the old bar now counts: its test step breaches
        rc, out = run(["-", "--last", "2"], log)
        self.assertEqual(rc, 0, out)
        self.assertIn("2 bars in the last 24 h (of 4 read), fewer than 3: no verdict", out)

    def test_too_few_bars_is_no_verdict_and_no_bars_is_an_error(self):
        rc, out = run(["-"], line(1, 900, test=800))
        self.assertEqual(rc, 0, out)
        self.assertIn("fewer than 3: no verdict", out)
        rc, out = run(["-"], "not a bar line\n")
        self.assertEqual(rc, 2, out)

    def test_summaries_and_slot_directories(self):
        with tempfile.TemporaryDirectory() as d:
            slot = Path(d)
            for k, hour in enumerate((9, 10, 11)):
                bar = slot / "bar" / f"{k:012x}-20261220T{hour:02d}0000Z-1"
                bar.mkdir(parents=True)
                (bar / "summary.txt").write_text(SUMMARY.format(head=f"{k:040x}", base="b" * 40))
            # slow-bars.log is a biased sample: read only when the slot has no bar-times.log and no summaries
            (slot / "slow-bars.log").write_text(line(8, 999, test=999))
            rc, out = run([str(slot)])
            self.assertEqual(rc, 1, out)
            self.assertIn("3 bars", out)
            self.assertIn("total p50 391 s, p90 391 s; top culprit: verus (p90 288 s)", out)
            self.assertIn("BREACH: lint-rest 180s", out)
            self.assertIn("BREACH: test 97s", out)
            self.assertNotIn("999", out)
            rc, out = run([str(next(slot.glob("bar/*")) / "summary.txt"), str(slot / "slow-bars.log")])
            self.assertIn("2 bars", out)  # fewer than 3: no verdict
            (slot / "bar-times.log").write_text(line(7, 100, test=10))
            rc, out = run([str(slot)])
            self.assertIn("4 bars", out)


if __name__ == "__main__":
    unittest.main()
