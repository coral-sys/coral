import subprocess


class BarRepair:
    """A repair of a main that does not compile (CORAL_MAIN_BROKEN, the lander's, by main's own run) leaves the proofs to main: every other request's check fails until it lands. It is compiled with those that use it and tested; an
    edit of any other crate gets the whole check."""

    PART_OF = "Bar"

    def a_repair(self, *crates: str) -> None:
        for c in crates:
            lib = self.ws / c / "src/lib.rs"
            lib.write_text(lib.read_text() + "pub fn cured(a: u8) -> u8 { a }\n")
        subprocess.run([*self.git, "commit", "-qam", "red-fix: a name"], capture_output=True, check=True)

    def test_a_repair_leaves_its_proofs_to_main(self):
        self.a_repair("alpha")
        rc, out = self.bar(BAR_ALL_TESTS="", CORAL_MAIN_BROKEN="alpha")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.verus_runs(), [], out)
        self.assertIn(" -p alpha -p beta --all-targets ", self.args("clippy"))  # beta uses it, gamma does not
        self.assertIn("main does not compile alpha, and the request edits nothing else: Verus of 1 crates is left to main", self.row(out, "select"))
        self.assertIn("is left to main", self.row(out, "verus"))
        self.assertIn("lint-gates", self.row(out, "lint"))
        rc, out = self.bar(BAR_ALL_TESTS="", CORAL_MAIN_BROKEN="alpha", STUB_CLIPPY_FAIL_ON="-p alpha")
        self.assertEqual(rc, 1, out)  # it does not compile: no repair

    def test_planted_an_edit_of_another_crate_gets_the_whole_check(self):
        self.a_repair("alpha", "beta")
        rc, out = self.bar(BAR_ALL_TESTS="", CORAL_MAIN_BROKEN="alpha")
        self.assertEqual(rc, 0, out)
        self.assertNotEqual(self.verus_runs(), [], out)
        self.assertIn("the whole change, though main does not compile alpha: it edits beta too", out)

    def test_planted_without_the_word_every_proof_is_made(self):
        self.a_repair("alpha")
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertEqual(rc, 0, out)
        self.assertNotEqual(self.verus_runs(), [], out)
