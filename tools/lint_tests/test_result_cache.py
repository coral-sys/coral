"""Lint controls: class ResultCache (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

from lint_harness import CACHE_STATS, PLUGIN, STATE, Base, Tree, findings, rule_of, tools


class ResultCache(Base):
    """verus-lint-ast's results are reused across runs (tools/lint.sh's persistent `--parse-cache`, see its header):
    each test here lints in separate processes over one private cache directory, as two CI runs on one runner do. A
    hit must replay exactly the findings a cold run reports, planted ones included; a changed file, rule config or
    tool binary must miss; and a rule that reads more than one file (a ledger, another crate) must see a change in
    a file other than the one whose entry hits."""

    def setUp(self):
        super().setUp()
        self.cache = Path(self._tmp.name) / "vla-cache"
        self.few = Path(self._tmp.name) / "coral"

    def lint(self, vla: str | None = None) -> tuple[list[str], tuple[int, int, int, int]]:
        """Findings at both levels and (parse hits, parse misses, findings hits, findings misses) of one run."""
        r = self.t.vla_run(cache=self.cache, vla=vla)
        m = CACHE_STATS.search(r.stderr)
        self.assertTrue(m, r.stderr)
        return findings(r.stdout, warnings=True), tuple(map(int, m.groups()))

    def test_a_changed_file_misses_and_only_it(self):
        self.t = Tree.few_crates(self.few)
        self.lint()
        self.t.append(STATE, "pub fn planted_changed() {}\n")
        _, (_, misses, _, fmisses) = self.lint()
        self.assertEqual((misses, fmisses), (1, 1))

    def test_a_rule_config_change_misses_every_findings_entry(self):
        """The findings key holds the whole rule config, so any config edit misses every file's findings (and no
        parse: a parse does not depend on the config)."""
        self.t = Tree.few_crates(self.few)
        _, (_, n, _, _) = self.lint()
        self.assertGreater(n, 20)
        self.t.edit("config/lint-rules/one-name-one-type.toml", 'allow = ["Error"]', 'allow = ["Error", "PlantedAllowed"]')
        _, (_, misses, _, fmisses) = self.lint()
        self.assertEqual((misses, fmisses), (0, n))

    def test_a_changed_tool_binary_misses_everything(self):
        """A different binary (a new verus-lint rev; here the pinned one with one byte appended) reads no entry the
        pinned one wrote, and reports the same findings."""
        self.t = Tree.few_crates(self.few)
        cold, (_, n, _, _) = self.lint()
        self.assertGreater(n, 20)
        other = Path(self._tmp.name) / "verus-lint-ast-other"
        shutil.copy2(tools()["VERUS_LINT_AST"], other)
        with open(other, "ab") as f:
            f.write(b"\0")
        warm, (hits, misses, fhits, fmisses) = self.lint(vla=str(other))
        self.assertEqual((hits, fhits), (0, 0), "a different tool binary read the pinned one's entries")
        self.assertEqual((misses, fmisses), (n, n))
        self.assertEqual(warm, cold)

    def test_another_crates_change_is_seen_while_this_file_hits(self):
        """Negative control, a rule reading other crates (one-name-one-type): the first definition's file hits, the
        second crate's file misses, and the duplicate is reported."""
        self.t = Tree.few_crates(self.few)
        self.t.append(STATE, "pub struct PlantedName { pub x: u64, pub y: u64 }\n")
        cold, _ = self.lint()
        self.t.append(PLUGIN, "pub enum PlantedName { A }\n")
        warm, (_, misses, _, fmisses) = self.lint()
        self.assertEqual((misses, fmisses), (1, 1))  # PLUGIN only: STATE's entry hit
        new = [e for e in warm if e not in cold]
        self.assertTrue(new and {rule_of(e) for e in new} == {"one-name-one-type"}, "\n".join(new))
        self.assertTrue(any("`pub struct PlantedName` is also defined in" in e for e in new), "\n".join(new))
        print(f"  [{self._testMethodName}] rejected as expected on a hit: {new[0]}")

    def lint_sh(self, *args: str, env: dict[str, str]) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", str(self.t.root / "tools/lint.sh"), *args], capture_output=True, text=True,
                              env={**os.environ, **env})

    def test_prune_drops_old_entries_and_unused_revs_only(self):
        """lint.sh deletes entries of this rev not written for 2 days and other revs' directories unused for 4 hours,
        and keeps everything else."""
        root = Path(self._tmp.name) / "vla-cache"
        mine, old_rev, live_rev = root / "rev-a", root / "rev-old", root / "rev-live"
        old_day = time.time() - 3 * 86400
        stale, fresh = mine / "ab" / "stale", mine / "cd" / "fresh"
        for p in (stale, fresh, mine / ".used", old_rev / ".used", old_rev / "ab" / "x", live_rev / ".used"):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
        os.utime(stale, (old_day, old_day))
        for p, hours in ((old_rev / ".used", 4.1), (live_rev / ".used", 3.9)):
            os.utime(p, (time.time() - hours * 3600,) * 2)
        r = self.lint_sh("tools", env={"CORAL_VLA_CACHE": str(mine)})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"VLA_CACHE={mine}", r.stdout)
        self.assertFalse(stale.exists(), "an entry not written for 3 days was kept")
        self.assertFalse(old_rev.exists(), "a rev unused for 4.1 hours was kept")
        self.assertTrue(fresh.exists() and live_rev.is_dir() and (mine / ".used").exists())
        self.assertTrue((mine / ".coral-vla-cache").exists(), "lint.sh did not mark its cache directory")

    def test_a_run_beside_a_prune_in_progress_keeps_its_cache(self):
        """Two lint.sh runs on one runner (test_cap_delta.py's `lint.sh tools`
        beside test_lint.py's runs): while one prunes an old rev, the other must not take the half-deleted directory
        for a work area. A stub rm holds the delete open after dropping the directory's marker and stamp, as a long
        rm -rf of a large cache does, until the second run has ended."""
        root = Path(self._tmp.name) / "vla-cache"
        mine, old_rev = root / "rev-a", root / "rev-old"
        for p in (mine / ".used", old_rev / ".coral-vla-cache", old_rev / ".used", old_rev / "ab" / "x"):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
        old_day = time.time() - 3 * 86400
        os.utime(old_rev / ".used", (old_day, old_day))
        stub, deleting, second = (Path(self._tmp.name) / n for n in ("stub-bin", "deleting", "second-run-ended"))
        stub.mkdir()
        real_rm = shutil.which("rm")
        (stub / "rm").write_text(
            "#!/bin/bash\n"
            'for a in "$@"; do\n'
            '  if [ -d "$a" ] && [ -e "$a/.coral-vla-cache" ]; then\n'
            f'    {real_rm} -f "$a/.coral-vla-cache" "$a/.used"; : > "{deleting}"\n'
            f'    for _ in $(seq 500); do [ ! -e "{second}" ] || break; sleep 0.1; done\n'
            "  fi\n"
            "done\n"
            f'exec {real_rm} "$@"\n')
        (stub / "rm").chmod(0o755)
        env = {"CORAL_VLA_CACHE": str(mine), "PATH": f"{stub}{os.pathsep}{os.environ['PATH']}"}
        pruner = subprocess.Popen(["bash", str(self.t.root / "tools/lint.sh"), "tools"], stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, env={**os.environ, **env})
        try:
            deadline = time.time() + 60
            while not deleting.exists() and pruner.poll() is None and time.time() < deadline:
                time.sleep(0.05)
            self.assertTrue(deleting.exists(), "the pruner never deleted the old rev")
            r = self.lint_sh("tools", env={"CORAL_VLA_CACHE": str(mine)})
            self.assertEqual(r.returncode, 0, r.stderr)  # not exit 2, "its parent holds .../rev-old"
        finally:
            second.touch()
            out, err = pruner.communicate(timeout=120)
        self.assertEqual(pruner.returncode, 0, err)
        self.assertFalse(old_rev.exists(), "the old rev was kept")
        self.assertEqual(sorted(p.name for p in root.iterdir()), [".pruned", "rev-a"])

    def test_a_cache_beside_a_work_area_is_refused_and_nothing_is_deleted(self):
        """CORAL_VLA_CACHE=<workdir>/x: the pruner would delete every directory beside x with no recent .used, such as
        a worker's worktrees. lint.sh refuses such a path (exit 2) and deletes nothing; a marked old cache beside it is
        pruned as before."""
        work = Path(self._tmp.name) / "work"
        tree, old_cache = work / "worktree-a", work / "old-rev"
        old_day = time.time() - 3 * 86400
        for p in (tree / "README.md", old_cache / ".coral-vla-cache"):
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("x")
        os.utime(tree, (old_day, old_day))
        r = self.lint_sh("tools", env={"CORAL_VLA_CACHE": str(work / "x")})
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn(f"refusing CORAL_VLA_CACHE={work / 'x'}: its parent holds {tree}", r.stderr)
        self.assertTrue((tree / "README.md").exists(), "a work area beside the cache was deleted")
        self.assertFalse((work / "x").exists() or (work / ".pruned").exists(), "a refused cache path was written")
        # A non-empty directory lint.sh did not make, as the cache itself: refused too (its old files would go).
        r = self.lint_sh("tools", env={"CORAL_VLA_CACHE": str(tree)})
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("non-empty directory lint.sh did not create", r.stderr)
        # Without the work area, only marked directories are there: the cache is made, the unused one pruned.
        shutil.rmtree(tree)
        r = self.lint_sh("tools", env={"CORAL_VLA_CACHE": str(work / "x")})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue((work / "x" / ".coral-vla-cache").exists())
        self.assertFalse(old_cache.exists(), "a marked cache with no .used stamp was kept")
