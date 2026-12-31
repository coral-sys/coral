from __future__ import annotations


class BarDependentsLeft:
    """bar.sh's DEPENDENTS-LEFT line (its header, "Test lane, the direct dependents"): each crate that depends on an edited one and holds a
    test that did not run is named: an edit of coral-device-h100, say, has coral-shared-h100 proved here, and one of its tests can turn
    main red."""

    PART_OF = "Bar"

    TEST = "#[cfg(test)]\nmod tests {\n    #[test]\n    fn refuses() {}\n}\n"

    def left(self, out: str) -> str | None:
        lines = [ln for ln in out.split("bar.sh summary (", 1)[1].splitlines() if ln.startswith("DEPENDENTS-LEFT: ")]
        self.assertLessEqual(len(lines), 1, lines)
        return lines[0] if lines else None

    def test_a_direct_dependent_whose_tests_did_not_run_is_named(self):
        rc, out = self.bar()  # alpha and gamma are edited; beta depends on alpha
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.left(out), "DEPENDENTS-LEFT: 1 crates that depend on an edited one: their tests run after merge (coral-main-tests), not here: beta")
        self.assertIn("1 direct dependents' tests not run here", self.row(out, "test"))

    def test_one_without_a_test_and_one_further_away_are_not_named(self):  # control
        self.add_crate("bare", ["alpha"])
        self.add_crate("far", ["beta"], lib=self.TEST)
        self.commit("alpha/src/lib.rs", "// again\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertRegex(self.left(out) or "", r": 1 crates .* not here: beta$")

    def test_a_dependent_that_the_diff_edits_too_is_not_named(self):  # control: its whole suite runs
        self.commit("beta/src/lib.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertIsNone(self.left(out))

    def test_eight_are_named_and_the_rest_counted(self):
        for n in "abcdefghi":
            self.add_crate(f"dep-{n}", ["alpha"], lib=self.TEST)
        self.commit("alpha/src/lib.rs", "// again\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertRegex(self.left(out) or "", r": 10 crates .* not here: beta, dep-a, .*dep-g \(\+2 more\)$")
