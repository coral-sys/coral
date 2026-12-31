import shutil
import subprocess

from bar_harness import HERE


class BarCompileEnds:
    """An error of the compiler in the request's own code is said at once and stops the cargo lanes beside it (bar.sh compile_red): it stood in a log after 26 s and was
    said after 21 minutes, behind the other tests of its lane."""

    PART_OF = "Bar"

    AT = "gamma/src/lib.rs:1:1"

    def broken(self, what: str = "error[E0599]: no method named `accept` found", at: str = AT, sleep: int = 20) -> dict[str, str]:
        """The clippy run of the edited crates ends with this error, while the test binaries still sleep."""
        cargo = self.stub / "bin" / "cargo"
        text, old = cargo.read_text(), 'echo "error[E0599]: no method named \\`accept\\` (planted)"; exit 101'
        self.assertIn(old, text)
        said = f"{what}\n  --> {at}\n   |\n1  | x.accept()\n   |\n\nerror: could not compile `gamma` (lib) due to 1 previous error\n"
        (self.stub / "said").write_text(said)
        cargo.write_text(text.replace(old, 'cat "$STUB_DIR/said"; exit 101'))
        return {"STUB_CLIPPY_FAIL_ON": "-p", "STUB_TEST_SLEEP": str(sleep), "STUB_TEST_SLEEP_ON": "/"}

    def test_an_own_error_of_the_compiler_is_said_at_once_and_stops_the_rest(self):
        rc, out = self.bar(**self.broken())
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, rf"\nRED-NOW: clippy: does not compile, after \d+ s: error\[E0599\]: no method named `accept` found \({self.AT}\)\n")
        self.assertRegex(self.row(out, "test"), r"^test +- +0  stopped after \d+ s: the request does not compile \(`bar-rest: yes`")
        self.assertRegex(self.row(out, "clippy"), r"^clippy +[1-9]")
        self.assertRegex(self.row(out, "lint"), r"^lint +0 ")  # lint has its answer all the same
        self.assertIn("\nFAILURES:\n  clippy: ", out)
        self.assertIn("RESULT: FAIL", out)

    def test_with_the_rest_asked_for_it_is_said_and_stops_nothing(self):
        rc, out = self.bar(CORAL_PR_BODY="bar-rest: yes\r\n", **self.broken(sleep=4))
        self.assertEqual(rc, 1, out)
        self.assertEqual(out.count("RED-NOW: clippy: "), 1, out)
        self.assertRegex(self.row(out, "test"), r"^test +0 ")

    def test_a_finding_of_clippy_is_said_while_clippy_runs_and_stops_nothing(self):  # one stood in the log and its author found it by hand
        env = self.broken("error: unused import: `X`", sleep=4)
        cargo = self.stub / "bin" / "cargo"
        cargo.write_text(cargo.read_text().replace('cat "$STUB_DIR/said"; exit 101', 'cat "$STUB_DIR/said"; printf "error: in half\\n"; sleep 4; printf "  --> gamma/src/b.rs:2:1\\n"; cat "$STUB_DIR/said"; exit 101'))
        rc, out = self.bar(**env)
        self.assertEqual(rc, 1, out)
        said = [ln for ln in out.splitlines() if ln.startswith("RED-NOW: clippy: ")]
        self.assertEqual(said, [f"RED-NOW: clippy: error: unused import: `X` ({self.AT})", "RED-NOW: clippy: error: in half (gamma/src/b.rs:2:1)"][:len(said)], out)  # each once, and none without its place
        self.assertTrue(said, out)
        self.assertLess(out.index(said[0]), out.index("== lane clippy: ended"))
        self.assertRegex(self.row(out, "test"), r"^test +0 ")

    def test_control_what_main_broke_stops_nothing(self):
        for case in ({"what": "error[E0425]: cannot find function `of_main_alone` in this scope", "at": "beta/src/lib.rs:1:1"},):
            with self.subTest(case=case):
                self.setUp()
                shutil.copy(HERE / "lost_names_of_main.py", self.ws / "tools")
                rc, out = self.bar(**self.broken(sleep=4, **case))
                self.assertNotIn("RED-NOW: clippy", out)
                self.assertRegex(self.row(out, "test"), r"^test +0 ")

    def test_a_crate_that_does_not_compile_under_verus_is_said_while_a_proof_still_runs(self):
        verus = self.stub / "bin" / "cargo-verus"
        verus.write_text(verus.read_text().replace("#!/bin/bash\n", "#!/bin/bash\nprintf 'error[E0425]: cannot find function `lemma_x`\\n --> gamma/src/lib.rs:3:1\\n\\nerror: could not compile `gamma` (lib)\\n' >&2\nsleep 120\n", 1))
        subprocess.run(self.git + ["status", "-s"], check=True, capture_output=True)
        rc, out = self.bar(base="HEAD~1")
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"\nRED-NOW: verus: does not compile, after \d+ s: error\[E0425\]: cannot find function `lemma_x` \(gamma/src/lib.rs:3:1\)\n")
        self.assertRegex(self.row(out, "verus"), r"^verus +1 +\d+  does not compile: error\[E0425\]")
        self.assertRegex(out, r"\nFAILURES:\n(  .*\n)*  verus: does not compile: error\[E0425\]")
