import subprocess


class BarMergeBase:
    """bar.sh's pre-merge base when the head contains a newer main than --base: the pool bar runs on the PR head merged
    into the current main (frun's BAR-MERGE, first parent main), and a caller may pin --base at the PR's own older merge
    base. Every step must measure what the change adds on top of the newest main HEAD contains (merge-base(origin/main,
    HEAD)), never main's commits in between (trust-sign would refuse the change for a row that another one edited). Controls: no
    origin/main and a base off main (a stacked PR's parent) keep --base."""
    PART_OF = "Bar"

    def g(self, *args: str) -> str:
        return subprocess.run(self.git + list(args), check=True, capture_output=True, text=True).stdout.strip()

    def newer_main(self) -> tuple[str, str, str]:
        """(the PR's base, the PR head, a newer main that edits beta), with origin/main at the newer main."""
        base, pr = self.g("rev-parse", "HEAD~1"), self.g("rev-parse", "HEAD")
        self.g("checkout", "-q", "--detach", base)
        with open(self.ws / "beta" / "src" / "lib.rs", "a") as fh:
            fh.write("// main's own edit\n")
        self.g("commit", "-qam", "main moves on")
        main = self.g("rev-parse", "HEAD")
        self.g("update-ref", "refs/remotes/origin/main", main)
        return base, pr, main

    def bar_merge(self, first: str, second: str) -> str:
        merge = self.g("commit-tree", self.g("merge-tree", "--write-tree", first, second), "-p", first, "-p", second,
                       "-m", "merge")
        self.g("checkout", "-q", "--detach", merge)
        return merge

    def lint_base(self) -> str:
        return self.args("lint.sh").split("--base ", 1)[1].split()[0]

    def test_a_pinned_base_older_than_the_main_the_head_contains_is_raised(self):
        base, pr, main = self.newer_main()
        merge = self.bar_merge(main, pr)
        rc, out = self.bar(base=base)
        self.assertIn(f"bar.sh (pre-merge): head {merge}, base {main} ", out)
        self.assertIn(f"bar.sh: base {base} is older than main {main}, which HEAD already contains", out)
        self.assertEqual(self.lint_base(), main, out)
        self.assertIn("\npackages=alpha gamma\n", out)  # beta is main's edit, not the PR's

    def test_a_head_that_merged_main_is_measured_from_that_main_not_its_first_parent(self):
        base, pr, main = self.newer_main()
        merge = self.bar_merge(pr, main)
        rc, out = self.bar(base=base)
        self.assertIn(f"bar.sh (pre-merge): head {merge}, base {main} ", out)
        self.assertEqual(self.lint_base(), main, out)

    def test_without_origin_main_the_pinned_base_is_kept(self):
        base, pr, main = self.newer_main()
        self.g("update-ref", "-d", "refs/remotes/origin/main")
        merge = self.bar_merge(main, pr)
        rc, out = self.bar(base=base)
        self.assertIn(f"bar.sh (pre-merge): head {merge}, base {base} ", out)
        self.assertEqual(self.lint_base(), base, out)

    def test_a_stacked_base_off_main_is_kept(self):
        base, pr, main = self.newer_main()
        self.g("checkout", "-q", "--detach", pr)
        self.commit("gamma/src/lib.rs", "// the child PR\n", "child")
        rc, out = self.bar(base=pr)
        self.assertIn(f"base {pr} ", out)
        self.assertNotIn("which HEAD already contains", out)
        self.assertEqual(self.lint_base(), pr, out)
