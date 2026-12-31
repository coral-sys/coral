import json


class BarVerusTiming:
    """The verus step's time split (measurement only): the focus run's cargo --timings report, split into the dependency
    rebuild and each verified crate's compile-and-verify seconds, in the verus row."""

    PART_OF = "Bar"

    def test_the_verus_row_names_the_rebuild_and_verify_split(self):
        units = [{"name": "dep-a", "start": 0.0, "duration": 12.0}, {"name": "dep-b", "start": 1.0, "duration": 30.0},
                 {"name": "alpha", "start": 31.0, "duration": 50.0}]
        rc, out = self.bar(STUB_TIMINGS=json.dumps(units))
        self.assertEqual(rc, 0, out)
        row = self.row(out, "verus")
        self.assertIn("timing: focus run 81 s; dependency rebuild 2 crates, 42 s summed, 31 s span (dep-b 30 s, dep-a 12 s)",
                      row)
        self.assertIn("verify alpha 50 s", row)
        self.assertNotIn("--timings", self.args("cargo-verus"), "cargo-verus's own arguments are unchanged")

    def test_no_report_adds_no_timing(self):  # control: measurement only, never a failure
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertNotIn("timing:", self.row(out, "verus"))
