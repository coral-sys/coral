#!/usr/bin/env python3
"""CPU test of plant.py: a planted sync or malloc in a clean fixture trace makes trace_check.py fail on exactly that
check; the clean trace passes it."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "trace_check_tests"))

import fixtures  # noqa: E402
import plant  # noqa: E402
import trace_check as tc  # noqa: E402


class Plant(unittest.TestCase):
    def test_each_plant_fails_its_check_and_only_after_planting(self):
        with tempfile.TemporaryDirectory() as d:
            clean = fixtures.build(Path(d) / "c.sqlite", 30)
            for kind, check in (("sync", "sync.in_loop"), ("malloc", "alloc.after_warmup")):
                before = {ln.name: ln.status for ln in tc.check(tc.load(clean), 8, 1, {}, False)}
                self.assertEqual(before[check], "PASS", kind)
                out = Path(d) / f"{kind}.sqlite"
                step = plant.plant(clean, out, kind)
                after = {ln.name: ln for ln in tc.check(tc.load(out), 8, 1, {}, False)}
                self.assertEqual(after[check].status, "FAIL", after[check])
                if kind == "sync":
                    self.assertIn(f"worst step {step}", after[check].text)

    def test_the_control_passes_on_a_trace_that_already_syncs_too_often(self):
        with tempfile.TemporaryDirectory() as d:
            noisy = fixtures.build(Path(d) / "n.sqlite", 30, sync_at=20)
            lines = plant.control(noisy, Path(d))
            self.assertEqual([(ln.name, ln.status) for ln in lines], [("control.sync", "PASS"), ("control.malloc", "PASS")],
                             [str(ln) for ln in lines])

    def test_a_trace_too_short_to_plant_into_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            short = fixtures.build(Path(d) / "s.sqlite", 9)
            with self.assertRaises(ValueError):
                plant.plant(short, Path(d) / "o.sqlite", "sync")


if __name__ == "__main__":
    unittest.main(verbosity=2)
