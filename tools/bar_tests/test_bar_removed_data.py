import subprocess


class BarRemovedData:
    """A diff that removes Rust code tool data still names (affected.py removed_data=) runs the suites reading that
    data in the lint lane's tool-suites step, though it edits no tool file."""

    PART_OF = "Bar"

    ENTRY = "config/consumers/90-planted.toml"

    def stand_in(self) -> None:
        """lint_controls.sh's stand-in: fails as a suite reading the data does on a stale entry."""
        (self.ws / "tools" / "lint_controls.sh").write_text(
            'echo "$*" >> "$STUB_DIR/lint_controls.sh.args"\n'
            '[ "$1 $3" = "--changed --summary" ] || exit 2\n'
            'cp "$2" "$STUB_DIR/lint_controls.changed"\n'
            'echo "selected: test_affected" > "$4"\n'
            'if grep -q "^coral/config/consumers/90" "$2"; then echo "FAIL: RealTree: an entry names a deleted mutant"; exit 1; fi\n')

    def planted(self, control: str, named: bool) -> None:
        self.stand_in()
        cfg = f'#[cfg(all(feature = "mutant", coral_mut = "{control}"))]\nfn planted() {{}}\n'
        self.commit("alpha/src/planted.rs", cfg, msg="planted control")
        if named:
            self.commit(self.ENTRY, f'# {control}\n[premerge]\n"coral/alpha/src/**" = ["alpha=t::{control}"]\n', msg="entry")
        source = self.ws / "alpha/src/planted.rs"
        source.write_text("fn plain() {}\n")  # not an older state (revert guard)
        subprocess.run(self.git + ["commit", "-qam", "delete the control"], check=True)

    def test_deleting_a_control_tool_data_names_fails_the_bar(self):
        self.planted("mut-planted-gone", named=True)
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertIn(f"coral/{self.ENTRY}", (self.stub / "lint_controls.changed").read_text())
        self.assertIn(f"affected: coral/{self.ENTRY} names removed code: mut-planted-gone (mutant name "
                      "mut-planted-gone removed)", out)
        self.assertIn("FAILED: tool-suites", self.row(out, "lint"))

    def test_a_deletion_nothing_in_tool_data_names_adds_no_data_file(self):  # control
        self.planted("mut-planted-unnamed", named=False)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertNotIn("config/consumers/90", (self.stub / "lint_controls.changed").read_text(), out)
