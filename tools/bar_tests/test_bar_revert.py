import shutil
import subprocess

from bar_harness import HERE


class BarRevert:
    """A request that takes one landing back and does nothing else (CORAL_REVERT_OF, the lander's; ci/exact_revert.py finds it so) gets a short check: the lints, the compile of what it touches and of what uses that, and the tests
    that main shows red (CORAL_RED_TESTS). With one line of its own it gets the whole one."""

    PART_OF = "Bar"

    def git_(self, *a: str) -> str:
        return subprocess.run([*self.git, *a], capture_output=True, text=True, check=True).stdout.strip()

    def a_revert(self, between=lambda: None) -> tuple[str, str]:
        """(the landing, main): the landing edits alpha, on which beta stands; `between()` lands behind it; HEAD takes the landing back."""
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        shutil.copy(HERE.parent.parent / "ci/exact_revert.py", ci / "exact_revert.py")
        beta = self.ws / "beta/src/lib.rs"
        beta.write_text(beta.read_text() + "#[test]\nfn planted() {}\n")
        self.git_("add", "-A")
        self.git_("commit", "-qm", "main")
        lib = self.ws / "alpha/src/lib.rs"
        lib.write_text(lib.read_text() + "pub fn kept(a: u8) -> u8 { a }\npub fn slow(a: u8) -> u8 { a }\n// the end\n")
        self.git_("commit", "-qam", "before")
        lib.write_text(lib.read_text().replace("pub fn slow(a: u8) -> u8 { a }", "pub fn quick(a: u8) -> u8 { a + 1 }"))
        self.git_("commit", "-qam", "quick (#7)")
        landing = self.git_("rev-parse", "HEAD")
        between()
        main = self.git_("rev-parse", "HEAD")
        return landing, main

    def take_back(self, more: str = "") -> None:
        lib = self.ws / "alpha/src/lib.rs"
        lib.write_text(lib.read_text().replace("pub fn quick(a: u8) -> u8 { a + 1 }", "pub fn slow(a: u8) -> u8 { a }") + more)
        self.git_("commit", "-qam", "Revert quick (#7)")

    def test_an_exact_revert_gets_the_short_check(self):
        landing, main = self.a_revert()
        self.take_back()
        rc, out = self.bar(base=main, BAR_ALL_TESTS="", CORAL_REVERT_OF=landing, CORAL_RED_TESTS="beta=planted,beta=m::came_with_the_landing")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.verus_runs(), [], out)
        self.assertIn(" -p alpha -p beta --all-targets ", self.args("clippy"))  # and gamma, which does not name alpha, is not asked
        self.assertEqual(self.ran_binaries(), ["beta/beta"], out)
        self.assertIn("1 named-test groups (1 items), 1 binaries: 1 passed", self.row(out, "test"))
        self.assertIn("m::came_with_the_landing went with the landing", self.row(out, "test"))
        self.assertIn(f"the exact inverse of {landing[:12]} (git takes it back, and the request is that tree): Verus and all tests but main's red ones are left to main", self.row(out, "select"))
        self.assertIn("lint-gates", self.row(out, "lint"))
        rc, out = self.bar(base=main, BAR_ALL_TESTS="", CORAL_REVERT_OF=landing, CORAL_RED_TESTS="beta=planted", STUB_TEST_FAIL_ON="planted")
        self.assertEqual(rc, 1, out)  # what main shows red is red still: this revert is no cure

    def test_a_red_program_that_run_sh_alone_starts_runs_by_it(self):  # `cargo test` refuses such a program by its name, which must not make the revert red
        landing, main = self.a_revert()
        self.take_back()
        self.list_target("beta", "test", "cards", "tests/cards.rs", **{"required-features": ["only-by-run-sh"]})
        run = self.ws / "tests/fake-driver/run.sh"
        run.parent.mkdir(parents=True)
        for red, rc, plain in (("beta/cards=m::two", 0, []), ("beta/cards=m::two,beta/cards=one,beta=planted", 0, ["beta/beta"]), ("beta/cards=m::two", 1, [])):
            with self.subTest(red=red, rc=rc):
                for f in ("fake_driver.args", "bins.args", "test.args"):
                    (self.stub / f).unlink(missing_ok=True)
                run.write_text(f'echo "$*" >> "$STUB_DIR/fake_driver.args"\necho "fake-driver: {"FAILED: m::two" if rc else "ok: 1 test files"}"\nexit {rc}\n')
                got, out = self.bar(base=main, BAR_ALL_TESTS="", CORAL_REVERT_OF=landing, CORAL_RED_TESTS=red)
                self.assertEqual(got, rc, out)
                self.assertEqual(self.args("fake_driver"), "--most 5 --edited coral/beta/tests/cards.rs\n", out)
                self.assertNotIn("--test cards", self.args("test"))
                self.assertEqual(self.ran_binaries(), plain, out)
                self.assertNotIn("went with the landing", self.row(out, "test"))

    def test_planted_one_line_of_its_own_gets_the_whole_check(self):
        landing, main = self.a_revert()
        self.take_back("pub fn mine() {}\n")
        rc, out = self.bar(base=main, CORAL_REVERT_OF=landing, CORAL_RED_TESTS="beta=planted")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.verus_runs(), ["verus focus -p alpha"], out)
        self.assertIn(f"the whole change, for it is no exact revert of {landing[:12]}: no exact revert: coral/alpha/src/lib.rs: a line of the request's own: pub fn mine() {{}}", out)
        self.assertNotIn("exact inverse", self.row(out, "select"))

    def test_a_name_that_a_later_landing_gave_is_no_line_of_its_own(self):
        lib = self.ws / "alpha/src/lib.rs"

        def between():
            lib.write_text(lib.read_text().replace("kept(a", "kept(value").replace("{ a }", "{ value }").replace("quick(a: u8) -> u8 { a + 1 }", "quick(value: u8) -> u8 { value + 1 }"))
            self.git_("commit", "-qam", "a is value (#8)")
        landing, main = self.a_revert(between)
        lib.write_text(lib.read_text().replace("pub fn quick(value: u8) -> u8 { value + 1 }", "pub fn slow(value: u8) -> u8 { value }"))
        self.git_("commit", "-qam", "Revert quick (#7)")
        rc, out = self.bar(base=main, BAR_ALL_TESTS="", CORAL_REVERT_OF=landing)
        self.assertEqual((rc, self.verus_runs()), (0, []), out)
        self.assertIn("with the names since (a is value)", self.row(out, "select"))
