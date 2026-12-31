#!/usr/bin/env python3
"""Controls for tools/main_red.py (bar.sh's excuse for a red that is main's own). Run: python3 coral/tools/test_main_red.py"""
from __future__ import annotations

import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import main_red  # noqa: E402

NOW = dt.datetime(2026, 12, 16, 18, 0, tzinfo=dt.timezone.utc)
TABLE = """
[[red]]
gate = "hygiene"
owner = "o"
until = "2026-12-17T00:00:00-08:00"
why = "w"

[[red]]
gate = "release"
owner = "o"
until = "2026-12-16T08:00:00-08:00"
why = "expired"
"""
class MainRed(unittest.TestCase):
    def check(self, table: str) -> tuple[int, str]:
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as d:
            t = Path(d) / "t.toml"
            t.write_text(table)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                rc = main_red.main(["check", str(t)], now=NOW)
        return rc, out.getvalue()

    def test_gate_rows_are_read_and_an_expired_one_excuses_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            t = Path(d) / "t.toml"
            t.write_text(TABLE)
            red, bad = main_red.entries(t, NOW)
        self.assertEqual(list(red), ["gate:hygiene"])
        self.assertEqual(len(bad), 1)
        self.assertIn("expired", bad[0])
        rc, out = self.check(TABLE)
        self.assertEqual(rc, 0, out)  # expired is printed, not a malformed table

    def test_a_test_row_is_read_by_job_crate_and_name(self):
        row = ('\n[[red]]\ntest = "release-claim-tests:coral-clean-boot-tests::tests::mesh_boot::x"\nowner = "o"\n'
               'until = "2026-12-17T00:00:00-08:00"\nwhy = "w"\n')
        with tempfile.TemporaryDirectory() as d:
            t = Path(d) / "t.toml"
            t.write_text(TABLE + row)
            red, _ = main_red.entries(t, NOW)
        self.assertIn("test:release-claim-tests:coral-clean-boot-tests::tests::mesh_boot::x", red)
        rc, out = self.check(TABLE + row)
        self.assertEqual(rc, 0, out)

    def test_control_a_row_with_both_gate_and_test_is_malformed(self):
        rc, out = self.check(TABLE + '\n[[red]]\ngate = "kv"\ntest = "release-claim-tests:c::t"\nowner = "o"\n'
                                     'until = "2026-12-17T00:00:00-08:00"\nwhy = "w"\n')
        self.assertEqual(rc, 1, out)
        self.assertIn("malformed entry", out)

    def test_control_a_lint_tests_row_is_malformed(self):
        # lint-tests is judged against the merge base (lint_controls_basediff.py), never by a row; a test row names a
        # job and a crate.
        rc, out = self.check(TABLE + '\n[[red]]\ntest = "test_lint.py::Clean.x"\nowner = "o"\n'
                                     'until = "2026-12-17T00:00:00-08:00"\nwhy = "w"\n')
        self.assertEqual(rc, 1, out)
        self.assertIn("malformed entry", out)

    def test_control_lint_tests_is_not_a_mode(self):
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main_red.main(["lint-tests", "log"], now=NOW), 2)

    def test_the_committed_table_parses_and_every_entry_has_an_owner(self):
        red, bad = main_red.entries(HERE / "main_red.toml", dt.datetime(2000, 1, 1, tzinfo=dt.timezone.utc))
        self.assertEqual(bad, [])
        self.assertTrue(all(e["owner"] and e["why"] for e in red.values()))


if __name__ == "__main__":
    unittest.main()
