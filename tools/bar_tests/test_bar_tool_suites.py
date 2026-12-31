import subprocess

# Built from parts: a literal naming the rule directory makes test_lint.py's plan() select this file for every rule edit.
RULES = "/".join(("config", "lint-rules"))


class BarToolSuites:
    """The lint lane's tool-suites part: every diff runs lint_controls.sh --changed (the tests that read a changed
    path, and test_lint.py's suite scans; those that start a lint tool only when the diff edits what one
    reads, else LINT_CONTROLS_NO_LINT=1), so a rule-data-only diff
    meets the tests reading it (an edit of a lint rule file alone too), and a Python-only diff, which selects no crate, still meets the scans that guard it
    (PlantedNames refuses a `pub struct` planted in a control file's docstring)."""

    PART_OF = "Bar"

    CONTROL = "coral/tools/lint_tests/test_day0_ratchets.py"

    def real_lint_controls(self) -> None:
        """A stand-in for lint_controls.sh that runs what its plan selects for a control-file edit: the real
        PlantedNames scan over the copied suite (test_control_selection_paths pins that selection; the real
        lint_controls.sh cannot plan in this fixture, whose control files read the whole workspace on import)."""
        (self.ws / "tools" / "lint_controls.sh").write_text(
            '[ "${LINT_CONTROLS_NO_LINT:-}" = 0 ] || { echo "a control-file edit runs the lint tools"; exit 2; }\n'
            '[ "$1 $3" = "--changed --summary" ] || { echo "usage: --changed FILE --summary OUT"; exit 2; }\n'
            'echo "selected: test_lint[1 tests]" > "$4"\n'
            'grep -q "^coral/tools/lint_tests/" "$2" || exit 0\n'
            'echo "== lint-controls: PlantedNames"\n'
            'cd "$(dirname "$0")/lint_tests" && python3 -m unittest -q test_planted_names.PlantedNames\n')
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "lint_controls.sh stand-in"], check=True)

    def test_a_planted_pub_type_in_a_control_file_fails_the_bar(self):
        self.real_lint_controls()
        self.commit(self.CONTROL.removeprefix("coral/"), "# a planted pub struct Field the docstring names\n")
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertIn("NOTHING SELECTED: the diff edits no crate", self.row(out, "select"))
        self.assertIn("PlantedNames", out)
        self.assertIn("FAILED: tool-suites", self.row(out, "lint"))

    def test_a_clean_python_only_diff_passes(self):  # control: the same file, no planted type
        self.real_lint_controls()
        self.commit(self.CONTROL.removeprefix("coral/"), "# a comment\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        row = self.row(out, "lint")
        self.assertRegex(row, r"tool-suites \d+ s")
        self.assertIn("tool suites selected: test_lint[", row)

    def test_the_part_asks_lint_controls_for_every_diff(self):  # the stub records each call
        self.commit("README.md", "edit\n")  # no control reads it: lint_controls.sh selects nothing, but it is asked
        rc, out = self.bar()
        self.assertIn("--changed", self.args("lint_controls.sh"), out)
        self.assertIn("README.md", (self.stub / "lint_controls.changed").read_text())
        (self.ws.parent / "ci").mkdir(exist_ok=True)
        (self.ws.parent / "ci" / "x.py").write_text("# edit\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "ci edit"], check=True)
        rc, out = self.bar()
        self.assertIn("--changed", self.args("lint_controls.sh"), out)
        self.assertIn("ci/x.py", (self.stub / "lint_controls.changed").read_text())

    def test_a_check_before_the_merge_bounds_them_and_one_of_all_tests_does_not(self):
        self.commit("tools/planted.py", "# edit\n")
        for everything, says in (("", " WITHIN=70 "), ("1", " WITHIN= ")):  # seconds: what does not fit is left to main by name
            (self.stub / "lint_controls.sh.args").unlink(missing_ok=True)
            rc, out = self.bar(BAR_ALL_TESTS=everything)
            self.assertIn(says, self.args("lint_controls.sh"), out)

    def test_a_check_before_the_merge_hands_on_every_edited_source_and_tool(self):
        """Which tests read them by a constant, or read the real tree, is control_shards.py's to say (test_control_selection_bound.py)."""
        (self.ws.parent / "ci").mkdir(exist_ok=True)
        (self.ws.parent / "ci" / "x.py").write_text("# edit\n")
        self.commit("alpha/src/lib.rs", "// edit\n")
        for everything, says in (("", " ALSO=ci/x.py,coral/alpha/src/lib.rs "), ("1", " ALSO= ")):
            (self.stub / "lint_controls.sh.args").unlink(missing_ok=True)
            rc, out = self.bar(BAR_ALL_TESTS=everything)
            self.assertIn(says, self.args("lint_controls.sh"), out)

    def test_a_verus_lint_rule_edit_alone_reaches_the_tool_suites(self):  # its only control input
        (self.ws / RULES).mkdir(parents=True, exist_ok=True)
        self.commit(f"{RULES}/planted.toml", "# a rule edit\n")
        rc, out = self.bar()
        self.assertIn("--changed", self.args("lint_controls.sh"), out)
        self.assertIn(f"coral/{RULES}/planted.toml", (self.stub / "lint_controls.changed").read_text())

    def lint_tools_run(self, path: str) -> bool:
        """Whether the bar of an edit of `path` lets the selected controls start lint tools."""
        (self.stub / "lint_controls.sh.args").unlink(missing_ok=True)
        self.commit(path, "# edit\n")
        rc, out = self.bar(base="HEAD~1")
        self.assertEqual(rc, 0, out)
        got = self.args("lint_controls.sh")
        self.assertRegex(got, "NO_LINT=[01] ")
        self.assertEqual("(lint-free)" in self.row(out, "lint"), "NO_LINT=1 " in got)
        return "NO_LINT=0 " in got

    def test_an_edit_of_what_a_lint_tool_reads_runs_the_controls_that_start_one(self):
        # lint.sh runs no control, so a red one passes it. lint_controls.sh picks which (ControlSelection).
        for path in ("tools/" + "lint_tests/planted.py", f"{RULES}/planted.toml", "config" + "/layers/planted.toml"):
            with self.subTest(path):
                self.setUp()  # each edit alone, so that no earlier one starts them
                (self.ws / path).parent.mkdir(parents=True, exist_ok=True)
                self.assertTrue(self.lint_tools_run(path))

    def test_a_script_that_lint_sh_runs_does_too_and_another_tool_does_not(self):
        for line, runs in (('[ 1 = 1 ] || python3 "$here/planted.py"', True), ('# python3 "$here/planted.py"', False), ('[ 1 = 1 ] || python3 "$here/planted.python"', False)):
            with self.subTest(line=line):
                self.setUp()
                lint = self.ws / "tools" / "lint.sh"
                lint.write_text(f"{line}\n{lint.read_text()}")
                subprocess.run(self.git + ["add", "-A"], check=True)
                subprocess.run(self.git + ["commit", "-qm", "lint.sh"], check=True)
                self.assertEqual(self.lint_tools_run("tools/planted.py"), runs)

    def test_a_row_of_the_consumers_does_not(self):  # control: no lint tool reads it
        (self.ws / "config" / "consumers").mkdir(parents=True, exist_ok=True)
        self.assertFalse(self.lint_tools_run("config" + "/consumers/planted.toml"))

    def test_a_crate_edit_does_not(self):  # control
        self.assertFalse(self.lint_tools_run("alpha/src/lib.rs"))

    def test_a_planted_fault_does_not(self):  # its folder stands beside the tables of config/, and it is no rule
        path = "config" + "/planted-faults/PF-alpha.mut-x.toml"
        (self.ws / path).parent.mkdir(parents=True, exist_ok=True)
        self.assertFalse(self.lint_tools_run(path))
