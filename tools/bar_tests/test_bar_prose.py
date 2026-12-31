import shutil

from bar_harness import HERE


class BarProse:
    """A request that changes comments and prose alone, as ci/prose_only.py finds it (its own suite: ci/test_prose_only.py): fmt and lint.sh's gates,
    and no Verus, Clippy or test. Anything else, also no answer, gets the whole check."""

    PART_OF = "Bar"

    def lanes_ran(self) -> list[str]:
        return [f for f in ("cargo-verus.args", "clippy.args", "test.args", "lint_controls.changed") if (self.stub / f).exists()]

    def with_program(self) -> None:
        shutil.copy(HERE.parent.parent / "ci" / "prose_only.py", self.ws.parent / "ci")

    def test_comments_alone_ask_the_text_gates_and_no_other_lane(self):
        self.with_program()  # the diff under test adds a comment to two crates; the program itself is not in it
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertEqual((rc, self.lanes_ran()), (0, []), out)
        said = "prose only: Verus, Clippy, tests not run (2 of 2 files the same but for comments)"
        for step in ("select", "verus", "clippy", "test"):
            self.assertIn(said, self.row(out, step))
        for part in ("fmt", "reverts", "lint-gates"):
            self.assertIn(f"{part} ", self.row(out, "lint"))
        self.assertIn(f"--only {self.LINT_GATES},sites", (self.stub / "lint.sh.args").read_text())  # the quoted texts of the planted faults too
        self.assertIn("\nRESULT: PASS\n", out)

    def test_prose_with_a_red_gate_is_red(self):
        self.with_program()
        rc, out = self.bar(BAR_ALL_TESTS="", STUB_FMT_RC="1")
        self.assertEqual((rc, self.lanes_ran()), (1, []), out)
        self.assertIn("\nRESULT: FAIL\n", out)

    def test_control_prose_without_an_answer_gets_the_whole_check(self):
        self.with_program()
        (self.ws.parent / "ci" / "prose_only.py").write_text("raise SystemExit('planted')\n")
        rc, out = self.bar(BAR_ALL_TESTS="", CORAL_PR_BODY="prose only: yes\n")  # the request's word is nothing
        self.assertEqual(rc, 0, out)
        self.assertIn("so the whole check: planted", out)
        self.assertEqual({"cargo-verus.args", "clippy.args"} - set(self.lanes_ran()), set(), out)

    def test_control_a_request_that_edits_the_judge_of_prose_gets_the_whole_check(self):
        yes = "print('1 of 1 files the same but for comments')\n"
        program = self.ws.parent / "ci" / "prose_only.py"
        self.commit("tools/bar.sh", "# a comment\n")
        program.write_text(yes)  # says yes to all, and is not in the diff
        self.assertNotIn("prose only:", self.bar(BAR_ALL_TESTS="")[1])
        program.unlink()
        self.commit("../ci/prose_only.py", yes)
        self.assertNotIn("prose only:", self.bar(BAR_ALL_TESTS="")[1])
        self.commit("gamma/src/lib.rs", "// a comment\n")  # control: the same judge, not in the diff
        self.assertIn("prose only:", self.bar(BAR_ALL_TESTS="")[1])

    def test_control_one_token_beside_prose_gets_the_whole_check(self):
        self.commit("gamma/src/lib.rs", "pub fn g() {}\n")
        self.with_program()
        rc, out = self.bar(BAR_ALL_TESTS="")
        self.assertEqual(rc, 0, out)
        self.assertIn("so the whole check: coral/gamma/src/lib.rs: another token", out)
        self.assertIn("clippy.args", self.lanes_ran(), out)
