import subprocess

SUITE = "coral/tools/test_" + "lint.py"


class BarCutLast:
    """A test of the lint suite that the clock cut twice, beside the proofs of 70 crates, made a check red, and alone it takes 10 s: its last try comes when all lanes have ended (bar.sh cut_last)."""

    PART_OF = "Bar"

    def cut(self, says: str, rc: int, first: str = "cut: A.test_a, B.test_b [case 3]", also: str = "") -> tuple[int, str]:
        """The check of a request whose lint suite ends with `first`; asked again it prints `says` with exit `rc`. `also`: more lines of the first log."""
        (self.ws / "tools" / "lint_controls.sh").write_text(f"echo 'Ran 9 tests in 70.0 s with 4 jobs: FAILED 2: {first}'\necho 'lint-controls: rc 1 after 70 s: python3 {SUITE} -j 4'\n{also}\necho selected: test_lint > \"$4\"\nexit 1\n")
        (self.ws / "tools" / ("test_" + "lint.py")).write_text(
            "import os, pathlib, sys\nstub = pathlib.Path(os.environ['STUB_DIR'])\n"
            "done = sorted(p.stem for p in pathlib.Path(os.environ['CARGO_TARGET_DIR']).glob('bar/*/lanes/*.done'))\n"
            f"if '--last' in sys.argv:\n    (stub / 'last').write_text(' '.join([*done, '|', *sys.argv[1:]]))\n    print({says!r})\n    sys.exit({rc})\n")
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "stand-ins"], check=True)
        self.commit("tools/planted.py", "# edit\n")
        return self.bar(base="HEAD~2", STUB_TEST_SLEEP="2", STUB_TEST_SLEEP_ON="/")

    def last(self) -> str | None:
        return (self.stub / "last").read_text() if (self.stub / "last").exists() else None

    def test_what_it_says_when_the_lanes_have_ended_counts(self):
        ran = "Ran 2 tests in 20.0 s with 1 jobs: "
        for says, rc, want, row, line in (
                (ran + "OK", 0, 0, r"; cut beside the other lanes, green when asked last: A\.test_a, B\.test_b in \d+ s", None),
                (ran + "FAILED 1: failed: A.test_a", 1, 1, "FAILED: cut-last", "  lint: cut-last: coral/tools/test_lint.py: A.test_a"),  # must fail: it said no
                (ran + "FAILED 2: failed: A.test_a; cut: B.test_b", 1, 1, "FAILED: cut-last", "  lint: cut-last: coral/tools/test_lint.py: A.test_a"),  # must fail
                (ran + "FAILED 1: cut: B.test_b", 1, 0, "NOT ANSWERED: B.test_b", "TOOL TESTS NOT ANSWERED, stopped after 120 s with no other lane beside them, main's run asks them: B.test_b"),
                ("Traceback", 1, 1, "FAILED: cut-last", "  lint: cut-last: coral/tools/test_lint.py: no result, see ")):  # must fail: no word is no pass
            with self.subTest(says=says):
                self.setUp()
                code, out = self.cut(says, rc)
                self.assertEqual(code, want, out)
                self.assertEqual(self.last(), "clippy lint test verus | -j 1 --last 120 A.test_a B.test_b", out)
                self.assertRegex(self.row(out, "lint"), rf"^lint +{want} .*{row}")
                self.assertIn("\nCUT-NOW: lint: tool-suites (", out)
                self.assertNotIn("RED-NOW", out)
                self.assertRegex(self.row(out, "test"), r"^test +0 ")  # a cut ends no lane
                if line:
                    self.assertIn(f"\n{line}", out)

    def test_controls_a_red_beside_the_cut_is_red_at_once(self):
        for first, also in (("failed: C.test_c; cut: A.test_a", ""), ("cut: A.test_a", "echo 'lint-controls: rc 1 after 3 s: python3 coral/tools/test_hygiene.py'"), ("cut: A.test_a", "echo 'lint-controls: rc 1 after 0 s: part 2 ended without a result'")):
            with self.subTest(first=first, also=also):
                self.setUp()
                code, out = self.cut("Ran 1 tests in 1.0 s with 1 jobs: OK", 0, first, also)
                self.assertEqual((code, self.last()), (1, None), out)
                self.assertIn("\nRED-NOW: lint: tool-suites (", out)
