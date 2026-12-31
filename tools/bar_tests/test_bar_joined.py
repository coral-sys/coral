import shutil
import subprocess

from bar_harness import HERE


class BarJoined:
    """After a join of main into a head that had passed (CORAL_PR_GREEN, the lander's), the cargo lanes take the files whose own lines the join changed,
    and the lint lane the whole change."""

    PART_OF = "Bar"

    def head_after_green(self) -> tuple[str, str]:
        """(the head that passed, main): it changes alpha and gamma; the head on top of it changes gamma alone."""
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        for f in ("joined_files.py", "bar_verdict.py"):  # the first asks the second what decides the verifier
            shutil.copy(HERE.parent.parent / "ci" / f, ci / f)
        sha = lambda: subprocess.run([*self.git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "main"], check=True)
        main = sha()
        self.commit("alpha/src/lib.rs", "// mine\n")
        self.commit("gamma/src/lib.rs", "// mine\n")
        green = sha()
        self.commit("gamma/src/lib.rs", "// after the join\n")
        return green, main

    def test_the_cargo_lanes_take_what_the_join_changed_and_the_lints_all(self):
        green, main = self.head_after_green()
        rc, out = self.bar(base=main, CORAL_PR_GREEN=green)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), ["gamma/gamma"], out)
        self.assertIn(f"1 edited crates, 1 of them verified; joined main since {green[:12]}, which passed: Verus, clippy and tests of the 1 files whose own lines the join changed", self.row(out, "select"))
        self.assertIn("alpha/src/lib.rs", (self.stub / "lint_controls.changed").read_text())

    def test_the_tool_suites_run_for_what_the_join_changed_alone(self):  # else each join runs every suite of the request again
        _, main = self.head_after_green()
        self.commit("tools/a_tool.py", "# mine\n")
        green = subprocess.run([*self.git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        self.commit("tools/b_tool.py", "# after the join\n")
        for env, want in (({"CORAL_PR_GREEN": green}, ["coral/tools/b_tool.py"]), ({}, ["coral/tools/a_tool.py", "coral/tools/b_tool.py"])):
            rc, out = self.bar(base=main, BAR_ALL_TESTS="", **env)
            self.assertEqual(rc, 0, out)
            self.assertEqual((self.stub / "lint_controls.changed").read_text().split(), want)
        head = subprocess.run([*self.git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        (self.stub / "lint_controls.changed").unlink()
        subprocess.run([*self.git, "commit", "-q", "--allow-empty", "-m", "a join"], check=True)
        rc, out = self.bar(base=main, BAR_ALL_TESTS="", CORAL_PR_GREEN=head)
        self.assertEqual(rc, 0, out)
        self.assertFalse((self.stub / "lint_controls.changed").exists(), out)  # nothing of the request's own is another: no suite, and the gates ran
        self.assertIn("lint-gates", self.row(out, "lint"))

    def test_a_file_that_main_has_by_now_is_no_edit_any_more(self):  # a piece of it has landed as a request of its own
        green, main = self.head_after_green()
        self.commit("beta/src/lib.rs", "// mine, a piece\n")
        git = lambda *a: subprocess.run([*self.git, *a], capture_output=True, text=True, check=True).stdout.strip()
        green = git("rev-parse", "HEAD")  # it passed with the piece in it
        mine = git("rev-parse", "HEAD")
        git("checkout", "-q", "-b", "landed", main)
        self.commit("beta/src/lib.rs", "// mine, a piece\n")
        piece = git("rev-parse", "HEAD")
        git("checkout", "-q", "--detach", mine)
        git("merge", "-q", "--no-edit", "-X", "ours", piece)
        rc, out = self.bar(base=piece, CORAL_PR_GREEN=green)
        self.assertEqual((rc, self.ran_binaries()), (0, []), out)
        self.assertIn("coral/beta/src/lib.rs", out[out.index("whose own lines the join changed"):][:400])  # the join did change it
        self.assertNotIn("DID NOT RUN", out)

    def test_control_without_that_head_the_whole_change_is_taken(self):
        _, main = self.head_after_green()
        rc, out = self.bar(base=main)
        self.assertEqual((rc, self.ran_binaries()), (0, ["alpha/alpha", "gamma/gamma"]), out)

    def test_a_join_that_changed_nothing_of_ours_leaves_the_lints(self):
        green, main = self.head_after_green()
        subprocess.run([*self.git, "commit", "-q", "--allow-empty", "-m", "a join"], check=True)
        head = subprocess.run([*self.git, "rev-parse", "HEAD~1"], capture_output=True, text=True, check=True).stdout.strip()
        rc, out = self.bar(base=main, CORAL_PR_GREEN=head)
        self.assertEqual((rc, self.ran_binaries()), (0, []), out)
        self.assertIn("NOTHING SELECTED", self.row(out, "select"))

    def test_a_green_head_that_is_not_below_this_one_counts_for_nothing(self):
        _, main = self.head_after_green()
        rc, out = self.bar(base=main, CORAL_PR_GREEN="0" * 40)
        self.assertEqual((rc, self.ran_binaries()), (0, ["alpha/alpha", "gamma/gamma"]), out)
        self.assertIn("the whole change, for what the join changed is not known", out)
