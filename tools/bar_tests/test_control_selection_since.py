"""ControlSelection part: the controls that a range can change (lint_controls.sh --since), and what a pre-merge bar runs of test_bar.py."""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from bar_harness import HERE, clean_env

# Paths that a test asks plan() about stand in pieces: a name written whole reads as "this suite reads that file", and plan() would pick these tests for it.
RULES, OWN = "/".join(("coral", "config", "lint-rules", "")), "/".join(("coral", "tools", ""))


class ControlSelectionSince:
    PART_OF = "ControlSelection"

    def dry(self, repo: Path, *args: str, **env: str) -> str:
        r = subprocess.run(["bash", str(repo / "coral/tools/lint_controls.sh"), *args, "--dry-run"], cwd=repo, capture_output=True, text=True, env=clean_env(**env))
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def small(self, d: str, says: str) -> tuple[Path, str]:
        """A repository of two commits whose test_lint.py answers `--plan` with `says`; its first commit."""
        repo = Path(d) / "repo"
        (repo / "coral/tools").mkdir(parents=True)
        for f in ("lint_controls.sh", "control_shards.py", "control_shards.tsv"):
            shutil.copy(HERE / f, repo / "coral/tools" / f)
        (repo / "coral/tools/test_lint.py").write_text(f"import sys\nif sys.argv[1] == '--plan': print({says!r})\n")
        git = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a], capture_output=True, text=True,  # noqa: E731
                                        check=True).stdout.strip()
        git("init", "-q")
        for text in ("one\n", "two\n"):
            (repo / "coral/a.rs").write_text(text)
            git("add", "-A")
            git("commit", "-qm", text)
        return repo, git("rev-parse", "HEAD~1")

    def test_since_deals_the_selection_over_its_shards(self):
        """Each selected test in exactly one shard, the controls that start a lint tool among them (never --lint-free: this is where they run)."""
        ids = [f"T.test_{i}" for i in range(9)]
        with tempfile.TemporaryDirectory() as d:
            repo, base = self.small(d, "coral/tools/test_lint.py\t" + "\t".join(ids) + "\nci/test_disk_guard.py\tD.test_x\tD.test_y")
            got = [self.dry(repo, "--since", base, "--shard", f"{k}/3") for k in (1, 2, 3)]
            self.assertEqual(sorted(re.findall(r"\b[TD]\.test_\w+", "\n".join(ln for o in got for ln in o.splitlines() if ln.startswith("== lint-controls: python3")))),
                             sorted([*ids, "D.test_x", "D.test_y"]))
            self.assertNotIn("--lint-free", "".join(got))

    def test_since_is_the_full_list_on_any_doubt(self):
        with tempfile.TemporaryDirectory() as d:
            repo, base = self.small(d, "full\ta path nobody can bound")
            for args in (("--since", base), ("--since", "ALL"), ("--since", "0" * 40)):
                with self.subTest(args=args):
                    self.assertIn("full list", self.dry(repo, *args))
            (repo / "coral/tools/control_shards.py").write_text("raise SystemExit(1)\n")  # planted: a deal that fails is no empty pass
            (repo / "coral/tools/test_lint.py").write_text("import sys\nprint('ci/test_disk_guard.py\\tD.test_x')\n")
            r = subprocess.run(["bash", str(repo / "coral/tools/lint_controls.sh"), "--since", base, "--shard", "1/2", "--dry-run"], cwd=repo, capture_output=True,
                               text=True, env=clean_env())
            self.assertEqual(r.returncode, 1, r.stdout)

    def test_a_changed_guard_runs_its_controls_at_once(self):
        """A rule, a guard's allow list, the sign guard, a trust assumption and the core: an edit selects the controls that read it or plant in it, on
        the commit and not at the hour (a signature names a commit, so its controls ran on that commit)."""
        import test_lint  # noqa: PLC0415  (tools/ is on the path here)
        suites = re.search(r"(?s)^SUITES=\((.*?)\)", (HERE / "lint_controls.sh").read_text(), re.M).group(1).split()
        tools, rules = OWN, RULES
        for path, wants in ((f"{rules}trusted-entry" + "-callsite.toml", "Trust"), (f"{rules}planted-checks" + "-run.toml", "PlantedChecksRun"),
                            (f"{tools}needs" + "_sign.py", "ControlSelection|NeedsSign|Sign"), (f"{tools}claim" + "_roots.toml", "Sign"),
                            (f"{tools}move" + "_rights.py", "Rights")):
            with self.subTest(path=path):
                self.assertTrue((self.ROOT / path).is_file())
                reason, sel = test_lint.plan([path], suites, self.ROOT)
                self.assertTrue(reason or any(re.search(wants, i) for ids in sel.values() for i in ids) or any(not ids for ids in sel.values()), sel)
        # Every control that names a file of the core, a trust assumption or the drivers, which is how it plants there: an edit of that file, or of a
        # file in the folder that it names, selects it. Each path is asked by itself: in one call the controls of another path hide a gap.
        sites, src, seen = test_lint.anchor_sites(), test_lint._Source(), set()
        for a in sorted(sites):
            if not a.startswith(("core/spec/", "core/theorems/", "support/sha256/", "support/real-axioms/", "std/drivers/")) or not (at := self.ROOT / "coral" / a).exists():
                continue
            seen.add(a.split("/")[1])
            edited = at if at.is_file() else next(f for f in sorted(at.rglob("*")) if f.is_file())
            with self.subTest(path=a):
                want = src.tests_for_lines(set(sites[a]))
                self.assertTrue(want, a)
                reason, sel = test_lint.plan([str(edited.relative_to(self.ROOT))], suites, self.ROOT)
                self.assertTrue(reason or want <= set(sel.get(f"{tools}test_lint" + ".py") or ()), a)
        self.assertEqual(seen, {"spec", "theorems", "sha256", "real-axioms", "drivers"})

    def test_the_plan_of_a_change_drops_no_test_of_this_suite(self):
        """What plan() selects of test_bar.py is asked, whichever file selects it. How much of it a check runs before the merge is bounded by seconds alone, and what it leaves is
        named (test_control_selection_bound.py): only cheap checks hold a merge, and each run of main has the full list."""
        import test_lint  # noqa: PLC0415  (tools/ is on the path here)
        me = OWN + "test_bar" + ".py"
        for path in (OWN + "bar" + ".sh", OWN + "cap_delta" + ".py", OWN + "move" + "_rights.py", OWN + "needs" + "_sign.py", RULES + "size" + ".toml"):
            with self.subTest(path=path), tempfile.NamedTemporaryFile("w", suffix=".changed") as f:
                f.write(path + "\n")
                f.flush()
                reason, sel = test_lint.plan([path], [me], self.ROOT)
                ran = re.search(rf"(?m)python3 {re.escape(me)}(.*)$", self.dry(self.ROOT, "--changed", f.name, LINT_CONTROLS_NO_LINT="1"))
                self.assertEqual(ran is not None, bool(reason) or me in sel, path)
                if ran and not reason:
                    self.assertEqual(set(sel[me]) - set(ran.group(1).split()), set(), path)
