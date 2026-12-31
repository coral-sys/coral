class BarMetaScope:
    PART_OF = "Bar"

    # meta: lint.sh's crates.io metadata check (publish.py, about 1 s) runs in the bar's lint lane and pre-merge fails
    # only on the edited crates' findings (CORAL_LINT_META_CRATES). Else main's own
    # publish findings in unedited crates fail each bar, after about 6 minutes of lanes.
    # publish.py's own scoping (an edited crate's finding fails, an unedited crate's does not) is test_publish.py's
    # test_findings_for_*; lint.sh's hand-off is LintGateSelection's test_meta_*.

    def meta_of(self, line: int) -> str:
        return self.args("lint.sh").splitlines()[line].split(" META=", 1)[1]

    def test_lint_step_runs_meta_for_the_edited_crates_only(self):
        rc, out = self.bar()  # the fixture's head edits alpha and gamma
        self.assertEqual(rc, 0, out)
        lint = self.args("lint.sh").splitlines()
        self.assertEqual(len(lint), 1, lint)  # one lint.sh run: the no-build gates
        self.assertIn(f"--only {self.LINT_GATES},sites,complete ", lint[0])
        self.assertEqual(self.meta_of(0), "alpha gamma")
        self.assertIn("meta: findings of the edited crates only (alpha gamma", self.row(out, "lint"))

    def test_a_diff_editing_no_crate_judges_no_crate(self):
        self.commit("docs/note.md", "text\n", "a doc only")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.meta_of(0), "")

    def test_a_dependency_edit_stays_scoped(self):  # the common manifest edit: no other crate's finding can move
        self.commit_manifest_change()
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("gamma", self.meta_of(0).split())
        self.assertNotIn("beta", self.meta_of(0).split())

    def test_an_input_of_other_crates_findings_checks_every_crate(self):  # negative controls: fail closed
        for rel, text, why in (
                ("tools/publish.py", "# a rule changed\n", "tools/publish.py"),
                ("README.md", "x\n", "README.md"),
                ("LICENSE", "x\n", "LICENSE"),
                ("tools/lint-tools.env", "# pin\n", "tools/lint-tools.env"),
                ("rust-toolchain.toml", "# pin\n", "rust-toolchain.toml"),
                ("alpha/Cargo.toml", "publish = true\n", "its [package] publish or name"),  # dependents' finding
                ("delta/Cargo.toml", '[package]\nname = "delta"\n', "a crate added or removed")):
            with self.subTest(rel=rel):
                self.setUp()
                self.commit(rel, text, f"edit {rel}")
                rc, out = self.bar()
                self.assertEqual(self.meta_of(0), "unset", out)
                self.assertIn("meta: every crate (", out)
                self.assertIn(why, out)

    def test_a_meta_finding_fails_the_bar(self):
        rc, out = self.bar(STUB_LINT_RC="1")
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.row(out, "lint").split()[1], "1", out)
        self.assertIn("FAILED: lint-gates", self.row(out, "lint"))

    # A lint.sh whose lint step runs a publish.py stand-in as its meta gate, in lint.sh's log format (lint-rest: passes),
    # and that stand-in: a finding per crate directory holding NOGUARD, of the --findings-for crates.
    META_LINT_SH = (
        '[ "${1:-}" = tools ] && { [ "${2:-}" != verus-lint-impls ] || echo "VERUS_LINT_IMPLS=$STUB_DIR/bin/verus-lint-impls"; exit 0; }\n'
        'echo "$* META=${CORAL_LINT_META_CRATES-unset}" >> "$STUB_DIR/lint.sh.args"\n'
        '[[ " $* " == *" --only "* ]] || exit 0\n'
        'ws=$(cd "$(dirname "$0")/.." && pwd)\n'
        'echo "== crates.io metadata"\n'
        'python3 "$ws/tools/publish.py" --workspace "$ws" --findings-for "$CORAL_LINT_META_CRATES"; s=$?\n'
        'echo "   step meta: rc=$s in 1 s" >&2\n'
        '[ $s -eq 0 ] && exit 0\n'
        'echo "FAIL: meta rc=$s" >&2\n'
        'echo "lint.sh: FAILED steps: meta rc=$s (exit $s)" >&2\n'
        'exit $s\n')
    META_PUBLISH = (
        'import sys\nfrom pathlib import Path\n'
        'ws = Path(sys.argv[sys.argv.index("--workspace") + 1])\n'
        'scope = sys.argv[sys.argv.index("--findings-for") + 1].split()\n'
        'errs = [f"{p.parent.name}: its planted-control guard stays on" for p in sorted(ws.glob("*/NOGUARD"))'
        ' if p.parent.name in scope]\n'
        'for e in errs:\n    print(f"publish: {e}")\n'
        'sys.exit(1 if errs else 0)\n')

    def meta_fixture(self) -> None:
        import shutil
        from pathlib import Path
        tools = Path(__file__).resolve().parent.parent
        (self.ws / "tools" / "lint.sh").write_text(self.META_LINT_SH)
        (self.ws / "tools" / "publish.py").write_text(self.META_PUBLISH)
        for name in ("lint_basediff.py", "main_red.py", "main_red.toml"):
            shutil.copy(tools / name, self.ws / "tools" / name)
        self.commit("alpha/NOGUARD", "x\n", "main: alpha lacks the guard")

    def test_a_meta_finding_main_has_in_an_edited_crate_passes(self):
        # With the guard missing in a crate on main, every PR editing it would fail its bar on it.
        self.meta_fixture()
        self.commit("alpha/src/lib.rs", "// the PR's edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.row(out, "lint").split()[1], "0", out)
        self.assertIn("NOTE: meta: all 1 head finding(s) are on the merge base", out)

    def test_control_a_meta_finding_the_change_adds_fails(self):  # negative control
        self.meta_fixture()
        self.commit("gamma/NOGUARD", "x\n", "the PR's crate loses its guard")
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.row(out, "lint").split()[1], "1", out)
        self.assertIn("meta: 1 finding(s) not on the merge base", out)
        self.assertIn("publish: gamma:", out)
