class BarRlimit:
    """The verus lane's rlimit check (bar.sh rlimit_check): `cargo coral cost-gate --line` on the lane's own Verus
    output. The rule itself is tested in tools/cli/src/cost_line.rs."""

    PART_OF = "Bar"
    LINE = "rlimit line 5000000: 5 functions in 1 package(s); 1 refused, 0 over 1000000 and not refused (notes above)"

    def test_the_check_reads_the_lanes_own_run(self):
        rc, out = self.bar(CI_CACHE_DIR="/pool/cache")
        self.assertEqual(rc, 0, out)
        verus = self.args("cargo-verus").splitlines()
        self.assertEqual(len(verus), 1, "no Verus run of the check's own")
        self.assertIn("--smt-option smt.random_seed=0 --output-json --time-expanded", verus[0])
        (gate,) = self.args("cost").splitlines()
        self.assertIn("coral cost-gate --line -p alpha --results ", gate)
        self.assertIn(" --cache /pool/cache/main-costs --verus stub --base ", gate)
        (run,) = [p for p in (self.tmp / "target" / "bar").glob("*/verus-costs/alpha.alpha.*")]
        self.assertIn('"verification-results"', run.read_text())
        self.assertNotIn('"verification-results"', out, "the JSON stays out of the log")
        self.assertIn("verification results:: 5 verified, 0 errors", out)
        self.assertNotIn("store of built crates", out, "there is no such folder: each folder builds its own")

    def test_the_row_says_what_came_from_the_store_of_built_crates(self):  # ci/test_types_focus.py asks what comes from there
        rc, out = self.bar(CI_CACHE_DIR=str(self.tmp / "cache"))
        self.assertEqual(rc, 0, out)
        self.assertIn("0 crates from the machine's store of built crates, 0 built that nothing is proved of", self.row(out, "verus"))
        self.assertTrue((self.tmp / "cache/types-store").is_dir())

    def test_planted_a_refused_function_fails_the_verus_lane(self):
        rc, out = self.bar(STUB_COST_RC="1", STUB_COST_OUT="refused:   10931965  alpha::m::f: 347214 on main at 0123456789ab\\n" + self.LINE)
        self.assertEqual(rc, 1, out)
        row = self.row(out, "verus")
        self.assertIn("1 refused", row)
        self.assertIn("over the line: alpha::m::f (10931965)", row)
        self.assertIn("FAILURES:\n  verus: over the line: alpha::m::f (10931965)\n", out)  # the failure names the function, not the number of crates alone

    def test_a_dear_function_under_the_line_is_a_note_and_passes(self):
        note = "note:    4000000  alpha::m::f: 350000 on main at 0123456789ab"
        rc, out = self.bar(STUB_COST_OUT=note + "\\n" + self.LINE.replace("1 refused, 0", "0 refused, 1"))
        self.assertEqual(rc, 0, out)
        self.assertIn(note, out)
        self.assertNotIn("over the line:", self.row(out, "verus"))
        self.assertNotIn("--explained", self.args("cost"))

    def test_a_check_with_no_verdict_fails(self):  # negative control: unknown is not a pass
        rc, out = self.bar(STUB_COST_RC="101")
        self.assertEqual(rc, 1, out)
        self.assertIn("rlimit check gave no verdict (exit 101", self.row(out, "verus"))

    def test_a_verus_failure_is_reported_without_the_check(self):
        rc, out = self.bar({"alpha": "verification results:: 4 verified, 1 errors"})
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.args("cost"), "")
