#!/usr/bin/env python3
"""Controls for tools/pr_size.py (lint.sh gate prsize: the pull request size limit).

Each test builds a small git repository (the repository root, with paths under coral/ as in llm-eq), commits a base on
`main`, makes a change on a branch and runs pr_size.py's main with that base. Planted negative controls: an added .rs
file of 5,001 lines and 151 touched files are refused, as are a malformed and a doubled signed line and an unreadable
body. Exemptions that must pass: the same 5,001 lines with a signed line, a 6,000-line pure move, a big generated
refresh, a pure deletion, and main's own growth (the landing delta, on an unmerged head and on a merge commit).

Run: python3 coral/tools/test_pr_size.py   (about 5 s)
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pr_size  # noqa: E402

KV = "coral/tools/offline/kernel-verifiers"
SIGNED = "Splits a crate.\n\nlarge-pr-ok: Orchestrator, one generated table cannot be split\n"


def lines(n: int, tag: str = "x") -> str:
    return "".join(f"pub fn {tag}{i}() {{}}\n" for i in range(n))


class Repo(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        self.write("coral/Cargo.toml", "[workspace]\n")
        self.write("coral/a/src/lib.rs", lines(10, "a"))
        self.commit("base")
        self.git("checkout", "-q", "-b", "pr")

    def tearDown(self):
        self._tmp.cleanup()

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True,
                              text=True).stdout

    def write(self, path: str, text: str) -> None:
        p = self.root / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self, msg: str) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)

    def run_gate(self, body: str | None = "", base: str = "main") -> tuple[int, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("CORAL_PR", "CORAL_PR_BODY")}
        if body is not None:
            env["CORAL_PR_BODY"] = body
        out = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(out):
            rc = pr_size.main(["--workspace", str(self.root / "coral"), "--base", base])
        return rc, out.getvalue()


class Limits(Repo):
    def test_5701_added_rs_lines_are_refused(self):  # planted control
        self.write("coral/b/src/lib.rs", lines(5701))
        self.commit("big")
        rc, out = self.run_gate()
        self.assertEqual(rc, 1, out)
        self.assertIn("5701 added .rs/.rs.txt/.py lines (limit 5700)", out)
        self.assertIn("over the limit of 5700", out)
        self.assertIn("large-pr-ok: Orchestrator, <reason>", out)  # the refusal says how to sign
        self.assertIn("orchestrator-v2", out)  # and that the arm script needs the Orchestrator's sign for the head

    def test_the_push_hook_has_the_same_limit(self):  # it runs alone, without this tool
        hook = (Path(__file__).resolve().parents[2] / "ci/hooks/push_yes.py").read_text()
        self.assertIn(f"\nLIMIT = {pr_size.MAX_ADDED_LINES}  #", hook)

    def test_rust_kept_as_text_is_counted_wherever_it_stands(self):  # planted
        self.write("coral/std/kernels/contract-parts/tests/drafts/x.rs.txt", lines(5700))
        self.write("notes/y.rs.txt", lines(1))
        self.commit("big")
        rc, out = self.run_gate()
        self.assertEqual(rc, 1, out)
        self.assertIn("adds 5701 .rs/.rs.txt/.py lines, over the limit of 5700", out)

    def test_other_text_is_not_counted(self):  # receipts, data and prose
        for name in ("receipts/r.json", "receipts/r.txt", "notes/rs.txt", "table.tsv", "a.rs.txt.json"):
            self.write(f"coral/{name}", lines(5701))
        self.commit("data")
        rc, out = self.run_gate()
        self.assertEqual(rc, 0, out)
        self.assertIn("0 added .rs/.rs.txt/.py lines (limit 5700), 5 touched files", out)

    def test_5700_added_lines_pass(self):  # the boundary: at the limit is within it
        self.write("coral/b/src/lib.rs", lines(4700))
        self.write("coral/tools/b.py", "x = 1\n" * 1000)
        self.commit("at limit")
        rc, out = self.run_gate()
        self.assertEqual(rc, 0, out)
        self.assertIn("5700 added .rs/.rs.txt/.py lines", out)

    def test_signed_line_accepts_5701_lines(self):
        self.write("coral/b/src/lib.rs", lines(5701))
        self.commit("big")
        rc, out = self.run_gate(SIGNED)
        self.assertEqual(rc, 0, out)
        self.assertIn("accepted by `large-pr-ok: Orchestrator, one generated table cannot be split`", out)
        self.assertIn("the arm script refuses the PR unless the Orchestrator", out)
        rc, out = self.run_gate("`large-pr-ok: orchestrator, a move with edits`")  # backticks and case are allowed
        self.assertEqual(rc, 0, out)

    def test_malformed_or_doubled_signed_line_is_refused(self):  # planted controls
        self.write("coral/b/src/lib.rs", lines(5701))
        self.commit("big")
        for body in ("large-pr-ok: Orchestrator", "large-pr-ok: me, because", "large-pr-ok: Orchestrator,  "):
            rc, out = self.run_gate(body)
            self.assertEqual(rc, 1, (body, out))
            self.assertIn("is not in the form", out)
        rc, out = self.run_gate("large-pr-ok: Orchestrator, a\nlarge-pr-ok: Orchestrator, b")
        self.assertEqual(rc, 1, out)
        self.assertIn("has 2 large-pr-ok lines", out)

    def test_a_leads_line_is_refused(self):  # also one given by mistake
        self.write("coral/b/src/lib.rs", lines(5701))
        self.commit("big")
        for who in ("Velocity lead", "Core lead", "Orchestrator lead", "Orchestrator and Velocity lead"):
            rc, out = self.run_gate(f"large-pr-ok: {who}, one generated table cannot be split")
            self.assertEqual(rc, 1, (who, out))
            self.assertIn("only the Orchestrator can waive the limit, not a lead", out)

    def test_unreadable_body_is_refused(self):  # fail closed
        self.write("coral/b/src/lib.rs", lines(5701))
        self.commit("big")
        rc, out = self.run_gate(None)
        self.assertEqual(rc, 1, out)
        self.assertIn("its body cannot be read", out)

    def test_151_files_are_refused_and_150_pass(self):  # planted control and its boundary
        for i in range(150):
            self.write(f"coral/docs/n{i}.md", "note\n")
        self.commit("150")
        rc, out = self.run_gate()
        self.assertEqual(rc, 0, out)
        self.write("coral/docs/n150.md", "note\n")
        self.commit("151")
        rc, out = self.run_gate()
        self.assertEqual(rc, 1, out)
        self.assertIn("touches 151 files, over the limit of 150", out)

    def test_other_suffixes_count_as_files_not_lines(self):
        self.write("coral/docs/big.md", "line\n" * 10000)
        self.commit("doc")
        rc, out = self.run_gate()
        self.assertEqual(rc, 0, out)
        self.assertIn("0 added .rs/.rs.txt/.py lines (limit 5700), 1 touched files", out)

    def test_no_base_passes(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = pr_size.main(["--workspace", str(self.root / "coral")])
        self.assertEqual(rc, 0)
        self.assertIn("nothing to measure", out.getvalue())


class Exempt(Repo):
    def test_6000_line_pure_move_passes(self):
        self.git("checkout", "-q", "main")
        self.write("coral/old/src/big.rs", lines(6000))
        for i in range(200):  # a directory move of more files than the file limit
            self.write(f"coral/old/src/m{i}.rs", lines(3, f"m{i}_"))
        self.commit("main: a big crate")
        self.git("checkout", "-q", "pr")
        self.git("reset", "-q", "--hard", "main")
        self.git("mv", "coral/old", "coral/new")
        self.commit("move")
        rc, out = self.run_gate()
        self.assertEqual(rc, 0, out)
        self.assertIn("0 added .rs/.rs.txt/.py lines (limit 5700), 0 touched files", out)
        self.assertIn("201 pure moves", out)

    def test_moved_file_counts_only_its_edit(self):
        self.git("checkout", "-q", "main")
        self.write("coral/old/big.rs", lines(6000))
        self.commit("main: big")
        self.git("checkout", "-q", "pr")
        self.git("reset", "-q", "--hard", "main")
        self.git("mv", "coral/old/big.rs", "coral/new.rs")
        with (self.root / "coral/new.rs").open("a") as f:
            f.write(lines(7, "extra"))
        self.commit("move with edit")
        rc, out = self.run_gate()
        self.assertEqual(rc, 0, out)
        self.assertIn("7 added .rs/.rs.txt/.py lines (limit 5700), 1 touched files", out)

    def test_big_generated_refresh_passes(self):
        self.write(f"{KV}/schema/contracts.json", "{}\n" * 20000)
        for i in range(300):
            self.write(f"{KV}/certs/k{i}.seed.json", "{}\n" * 30)
            self.write(f"{KV}/certs/k{i}.litmus.json", "{}\n")
        self.write("coral/std/kernels/h100/kernels/sm90/manifests/k.manifest", "kernel k\n")
        self.commit("refresh")
        rc, out = self.run_gate()
        self.assertEqual(rc, 0, out)
        self.assertIn("0 added .rs/.rs.txt/.py lines (limit 5700), 0 touched files", out)
        self.assertIn("602 generated files", out)

    def test_a_generator_mark_in_rust_counts(self):  # planted control: no self-declared exemption
        self.write("coral/tools/hand.rs", "// generated by `kv-export contracts-rs other`\n" + lines(5701))
        self.commit("hand")
        rc, out = self.run_gate()
        self.assertEqual(rc, 1, out)

    def test_pure_deletion_passes(self):
        self.git("checkout", "-q", "main")
        for i in range(200):
            self.write(f"coral/gone/f{i}.rs", lines(50))
        self.commit("main: files")
        self.git("checkout", "-q", "pr")
        self.git("reset", "-q", "--hard", "main")
        self.git("rm", "-q", "-r", "coral/gone")
        self.commit("delete")
        rc, out = self.run_gate()
        self.assertEqual(rc, 0, out)
        self.assertIn("200 deleted", out)


class Speed(Repo):
    """The gate stays under a second on a large diff: one git diff-tree call, not a call per file."""

    def test_large_rename_plus_edit_diff_under_a_second(self):
        self.git("checkout", "-q", "main")
        for i in range(600):
            self.write(f"coral/old/src/f{i}.rs", lines(40, f"f{i}_"))
        self.commit("main: a big crate")
        self.git("checkout", "-q", "pr")
        self.git("reset", "-q", "--hard", "main")
        self.git("mv", "coral/old", "coral/new")
        for i in range(600):  # every moved file edited, as a crate move that fixes its paths
            with (self.root / f"coral/new/src/f{i}.rs").open("a") as f:
                f.write(lines(2, f"g{i}_"))
        for i in range(400):
            self.write(f"coral/added/a{i}.md", "note\n")
        self.commit("move with edits")
        best = None
        for _ in range(3):  # CPU seconds, git's included, the best of three: a busy host fails a bound on the wall clock
            t = sum(os.times()[:4])
            rc, out = self.run_gate(SIGNED)
            best = min(best or 1e9, sum(os.times()[:4]) - t)
        self.assertEqual(rc, 0, out)
        self.assertIn("1200 added .rs/.rs.txt/.py lines (limit 5700), 1000 touched files", out)
        self.assertIn("0 generated files", out)
        self.assertLess(best, 1.0, f"pr_size took {best:.2f} s of CPU on 1,020 changed files")
        print(f"  [{self._testMethodName}] {best:.2f} s")


class Landing(Repo):
    """The landing delta: main's own growth since the branch point never counts against the pull request."""

    def grow_main(self):
        self.write("coral/b/src/lib.rs", lines(10, "b"))
        self.commit("pr: small")
        self.git("checkout", "-q", "main")
        for i in range(200):
            self.write(f"coral/m/f{i}.rs", lines(30))
        self.commit("main: grows")
        self.git("checkout", "-q", "pr")

    def test_unmerged_head_behind_main(self):  # bar.sh
        self.grow_main()
        rc, out = self.run_gate()
        self.assertEqual(rc, 0, out)
        self.assertIn("landing delta: HEAD merged into main", out)
        self.assertIn("10 added .rs/.rs.txt/.py lines (limit 5700), 1 touched files", out)

    def test_merge_commit(self):  # CI's refs/pull/N/merge checkout, base HEAD^1
        self.grow_main()
        self.git("checkout", "-q", "main")
        self.git("merge", "-q", "--no-ff", "-m", "merge", "pr")
        rc, out = self.run_gate(base="HEAD^1")
        self.assertEqual(rc, 0, out)
        self.assertIn("10 added .rs/.rs.txt/.py lines (limit 5700), 1 touched files", out)


if __name__ == "__main__":
    unittest.main()
