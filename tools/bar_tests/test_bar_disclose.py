import subprocess


class BarDisclose:
    """Pre-merge, every body sign is report-only (bar.sh's CORAL_LINT_SIGNS=advisory): lint.sh's sign gates print one
    `DISCLOSE: <kind> <row-or-path> <detail>` line each and pass, and the summary repeats each DISCLOSE line above its
    table, so frun's output carries them to the lander."""

    PART_OF = "Bar"

    def disclosing_lint(self) -> None:
        lint = self.ws / "tools" / "lint.sh"
        lint.write_text('case "${1:-}" in tools | --format) ;; *)\n'
                        '  echo "SIGNS=${CORAL_LINT_SIGNS:-unset}" >> "$STUB_DIR/signs.args"\n'
                        '  [ -z "${CORAL_LINT_SIGNS:-}" ] || '
                        'echo "DISCLOSE: tcb-growth coral/support/sha256 +3 non-test / +3 total lines; no matching line" ;;\n'
                        'esac\n'
                        + lint.read_text())
        subprocess.run(self.git + ["commit", "-qam", "lint.sh discloses"], check=True)

    def test_a_disclosed_sign_passes_and_reaches_the_summary(self):
        self.disclosing_lint()
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        tail = out.split("bar.sh summary (", 1)[0].rpartition("\n\n")[2]
        self.assertIn("DISCLOSE: tcb-growth coral/support/sha256 +3 non-test / +3 total lines; no matching line", tail)
        self.assertEqual(tail.count("DISCLOSE: "), 1, tail)  # once, however many lint steps printed it
        self.assertNotIn("unset", self.args("signs"))  # every lint.sh run of the bar had the advisory mode
