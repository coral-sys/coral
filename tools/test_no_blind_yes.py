#!/usr/bin/env python3
"""A tool that cannot see what it is asked about says so. needs_sign.py --premises and assumed_changes.py on a repository whose top is the workspace, as the public one is: the same answer as where the
workspace is the folder coral/ of a larger one, and an error where a commit holds no workspace. And a file of lint_tests/ that is started by itself does not end green with no test run.

Run: python3 tools/test_no_blind_yes.py   (needs git; reads the committed tree, 1 to 2 minutes)
"""
# bar-reads: coral/tools/needs_sign.py coral/tools/assumed_changes.py coral/tools/claim_reach.py coral/tools/lint_tests/lint_harness.py

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = HERE.parent
CLAIM, PREMISE = "core/spec/src/claim.rs", "core/spec/premises/device_ok.toml"


def git(at: Path, *args: str, data: str = "", **env: str) -> str:
    who = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    return subprocess.run(["git", "-C", str(at), *who, *args], input=data, capture_output=True, text=True, check=True, env={**os.environ, **env}).stdout.strip()


class NoBlindYes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """A repository that borrows this one's objects: the workspace as it is committed and with the claim's body changed and a premise deleted, and with
        the claim's function renamed, each at the top and in a folder coral/."""
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.at = at = Path(cls.dir.name)
        git(at, "init", "-q", "--bare")
        (at / "objects/info/alternates").write_text(git(WS, "rev-parse", "--path-format=absolute", "--git-path", "objects") + "\n")
        tree = git(WS, "rev-parse", f"HEAD:{git(WS, 'rev-parse', '--show-prefix')}")
        env = {"GIT_INDEX_FILE": str(at / "index")}
        text = git(at, "cat-file", "blob", f"{tree}:{CLAIM}")
        trees = {"was": tree}
        for name, new, gone in (("is", "fn release_claim(t: SessionTrace) -> bool {\n    true &&", True), ("renamed", "fn release_claim_renamed(t: SessionTrace) -> bool {", False)):
            old = "fn release_claim(t: SessionTrace) -> bool {"
            assert text.count(old) == 1
            blob = git(at, "hash-object", "-w", "--stdin", data=text.replace(old, new) + "\n")
            git(at, "read-tree", tree, **env)
            git(at, "update-index", "--index-info", data=f"100644 {blob}\t{CLAIM}\n" + (f"0 {'0' * 40}\t{PREMISE}\n" if gone else ""), **env)
            trees[name] = git(at, "write-tree", **env)
        cls.commits = {name: [git(at, "commit-tree", x, "-m", name) for x in (t, git(at, "mktree", data=f"040000 tree {t}\tcoral\n"))] for name, t in trees.items()}

        def with_folder(t: str, folder: str) -> str:
            """The tree T with the tree FOLDER at coral/, in place of whatever has that name."""
            rows = [r for r in git(at, "ls-tree", t).splitlines() if r.split("\t")[1] != "coral"] if t else []
            return git(at, "mktree", data="\n".join([*rows, f"040000 tree {folder}\tcoral"]) + "\n")
        page = git(at, "mktree", data=f"100644 blob {git(at, 'hash-object', '-w', '--stdin', data='A folder of another kind.')}\tREADME.md\n")
        commit = lambda t, name: git(at, "commit-tree", t, "-m", name)  # noqa: E731
        cls.beside = {name: commit(with_folder(trees[name], page), f"{name}, beside an unrelated folder coral/") for name in ("was", "is")}
        cls.none = {"empty": commit(git(at, "mktree", data=""), "nothing"), "an unrelated folder coral/ alone": commit(with_folder("", page), "a page")}
        half = git(at, "mktree", data=f"{git(at, 'ls-tree', tree, 'Cargo.toml')}\n")
        cls.none["a manifest without the claim's roots, in both places"] = commit(with_folder(half, half), "half")
        cls.both = commit(with_folder(tree, tree), "two workspaces")

    def asked(self, tool: str, was: str, is_: str) -> tuple[int, str, str]:
        args = ["--premises", was, is_] if tool == "needs_sign.py" else [was, is_]
        p = subprocess.run([sys.executable, "-B", str(HERE / tool), *args, "--git-dir", str(self.at)], capture_output=True, text=True, timeout=400)
        return p.returncode, p.stdout, p.stderr

    def test_the_top_and_the_folder_give_one_answer(self):
        with ThreadPoolExecutor(4) as pool:
            got = {(tool, i): pool.submit(self.asked, tool, self.commits["was"][i], self.commits["is"][i]) for tool in ("needs_sign.py", "assumed_changes.py") for i in (0, 1)}
        for tool in ("needs_sign.py", "assumed_changes.py"):
            (rc, top, err), below = got[tool, 0].result(), got[tool, 1].result()
            with self.subTest(tool):
                self.assertEqual((rc, below[0]), (0, 0), err + below[2])
                self.assertEqual(json.loads(top), json.loads(below[1]))
                self.assertTrue(any(PREMISE in x for x in json.loads(top)), top[:500])
        self.assertTrue(any("release_claim" in x for x in json.loads(got["needs_sign.py", 0].result()[1])))
        self.assertNotIn("no file the claim reads is changed", got["needs_sign.py", 0].result()[2])

    def test_a_claim_that_cannot_be_read_whole_is_refused_alike(self):
        with ThreadPoolExecutor(2) as pool:
            top, below = pool.map(lambda i: self.asked("needs_sign.py", self.commits["was"][i], self.commits["renamed"][i]), (0, 1))
        self.assertEqual(top, below)
        self.assertEqual(top[:2], (2, ""))
        self.assertIn("the release claim was not read whole", top[2])

    def test_nothing_changed_is_said_where_nothing_changed(self):
        rc, out, err = self.asked("needs_sign.py", self.commits["was"][0], self.commits["was"][0])
        self.assertEqual((rc, json.loads(out)), (0, {}), err)
        self.assertIn("no file the claim reads is changed", err)

    def test_an_unrelated_folder_of_that_name_changes_nothing(self):
        """The workspace at the top, and beside it a folder coral/ that holds one page: the answer is the one without that folder."""
        with ThreadPoolExecutor(2) as pool:
            without, beside = pool.map(lambda pair: self.asked("needs_sign.py", *pair), ((self.commits["was"][0], self.commits["is"][0]), (self.beside["was"], self.beside["is"])))
        self.assertEqual((beside[0], json.loads(beside[1])), (0, json.loads(without[1])), beside[2])
        self.assertTrue(any(PREMISE in x for x in json.loads(beside[1])))

    def refused(self, words: str, *revs: str) -> None:
        """Each of REVS is refused as the base, as the head and as both, by both tools, with WORDS and exit 2."""
        for tool in ("needs_sign.py", "assumed_changes.py"):
            for rev in revs:
                for pair in ((rev, rev), (self.commits["was"][0], rev), (rev, self.commits["is"][1])):
                    with self.subTest(tool, pair=pair):
                        rc, out, err = self.asked(tool, *pair)
                        self.assertEqual((rc, out), (2, ""), err)
                        self.assertIn(words, err)

    def test_control_a_commit_without_a_workspace_is_an_error(self):
        self.refused("holds no workspace of Coral's", *self.none.values())

    def test_control_two_workspaces_in_one_commit_are_an_error(self):
        self.refused("holds two workspaces of Coral's", self.both)

    def test_a_file_of_lint_tests_started_by_itself_is_no_green_run(self):
        p = subprocess.run([sys.executable, "-B", str(HERE / "lint_tests/test_clean.py")], capture_output=True, text=True, timeout=60)
        self.assertEqual((p.returncode, p.stdout), (1, ""))
        self.assertIn("none was run. Run: python3 tools/test_lint.py Clean CleanCapBase", p.stderr)
        silent = [f.name for f in sorted((HERE / "lint_tests").glob("test_*.py")) if "__main__" not in (text := f.read_text(encoding="utf-8")) and "import lint_harness" not in text and "from lint_harness import" not in text]
        self.assertEqual(silent, [], "without the harness such a file would end green")


if __name__ == "__main__":
    unittest.main()
