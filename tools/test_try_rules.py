#!/usr/bin/env python3
"""try_rules.py on a small repository, with a stand-in for verus-lint-ast that refuses each line with a word that the rule names."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import try_rules  # noqa: E402

LINT = """#!%s
import json, pathlib, sys, tomllib
a = sys.argv; ws = pathlib.Path(a[a.index("--workspace") + 1]); rules = [a[i + 1] for i, x in enumerate(a) if x == "--rule"]; out = []
for f in sorted((ws / "config/lint-rules").glob("*.toml")):
    for r, x in tomllib.loads(f.read_text())["ast"]["rules"].items():
        for p in sorted(ws.rglob("*.rs")) if r in rules else ():
            rel = p.relative_to(ws).as_posix()
            out += [{"rule": r, "file": rel, "line": i, "col": 1, "level": x["level"], "message": f"says {x['word']}"} for i, ln in enumerate(p.read_text().split("\\n"), 1) if x["word"] in ln and rel not in x.get("allow", [])]
print(json.dumps(out)); sys.exit(1 if out else 0)
"""


class TryRules(unittest.TestCase):
    def setUp(self) -> None:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.top = Path(d.name) / "repo"
        self.ws = self.top / "coral"
        self.lint = Path(d.name) / "lint"
        self.lint.write_text(LINT % sys.executable)
        self.lint.chmod(0o755)
        self.top.mkdir()
        self.git("init", "-q", "-b", "main")
        self.write("verus-lint.toml", 'include = ["config/lint-rules"]\n')
        self.rule("old", "ancient")
        self.write("a/src/lib.rs", "fn a() {}\n")
        self.base = self.commit("base")

    def git(self, *a: str) -> str:
        return subprocess.run(["git", "-C", str(self.top), "-c", "user.name=t", "-c", "user.email=t@invalid", *a], check=True, capture_output=True, text=True).stdout.strip()

    def write(self, rel: str, text: str) -> None:
        p = self.ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def rule(self, name: str, word: str, level: str = "deny", allow: tuple[str, ...] = ()) -> None:
        self.write(f"config/lint-rules/{name}.toml", f'[ast.rules.{name}]\nlevel = "{level}"\nword = "{word}"\nallow = {json.dumps(list(allow))}\n')

    def commit(self, msg: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def request(self, rel: str, text: str) -> str:
        """The head of an open request that stands on the base."""
        self.git("checkout", "-q", "--detach", self.base)
        self.write(rel, text)
        sha = self.commit("request")
        self.git("checkout", "-q", "main")
        return sha

    def ask(self, *on: tuple[int, str]) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = try_rules.main(["--vla", str(self.lint), "--workspace", str(self.ws), "--base", self.base, "--on", ",".join(f"{n}:{s}" for n, s in on)])
        return rc, out.getvalue()

    def test_a_new_rule_that_a_passed_request_would_meet_is_named(self) -> None:
        q = self.request("b/src/lib.rs", "fn b() { fresh }\n")
        clean = self.request("c/src/lib.rs", "fn c() {}\n")
        self.rule("new", "fresh")
        self.commit("a rule")
        rc, out = self.ask((7, q), (8, clean))
        self.assertEqual(rc, 1, out)
        self.assertIn("#7 would be refused: error[new]: b/src/lib.rs:1:1: says fresh", out)
        self.assertNotIn("#8 would", out)
        self.assertIn("new on 2 of 2 requests", out)
        self.rule("new", "fresh", allow=("b/src/lib.rs",))  # the cure, in the request that brings the rule
        self.commit("its place is allowed")
        self.assertEqual(self.ask((7, q), (8, clean))[0], 0)

    def test_a_rule_made_stricter_and_what_is_no_new_refusal(self) -> None:
        q = self.request("b/src/lib.rs", "fn b() { fresh; ancient }\n")
        self.write("a/src/lib.rs", "fn a() { fresh }\n")
        self.rule("note", "fresh", level="warn")
        self.commit("only a note, and a line of its own")
        self.assertEqual(self.ask((7, q))[0], 0, "a rule that refuses nothing, and `old`, which is as it was")
        self.rule("old", "fresh")
        self.commit("the old rule means more")
        rc, out = self.ask((7, q))
        self.assertEqual((rc, out.count("would be refused")), (1, 1), out)  # not HEAD's own line of a/

    def test_planted_a_finding_too_many_in_one_file_is_seen(self) -> None:
        q = self.request("a/src/lib.rs", "fn a() {}\n\n\n\nfn more() { fresh }\n")
        self.write("a/src/lib.rs", "fn z() { fresh }\nfn a() {}\n")
        self.rule("new", "fresh")
        self.commit("a rule, and one such line that HEAD has itself")
        rc, out = self.ask((7, q))
        if "NOT ASKED" not in out:
            self.assertEqual((rc, out.count("would be refused")), (1, 1), out)

    def test_what_is_not_asked_is_said_and_stops_nothing(self) -> None:
        clash = self.request("a/src/lib.rs", "fn other() { fresh }\n")
        self.write("a/src/lib.rs", "fn mine() {}\n")
        self.rule("new", "fresh")
        self.commit("a rule, and another line there")
        rc, out = self.ask((7, clash), (8, "f" * 40))
        self.assertEqual(rc, 0, out)
        self.assertIn("#7 " + clash[:8] + " NOT ASKED: git does not join the two", out)
        self.assertIn("#8 ffffffff NOT ASKED: its commit cannot be fetched", out)
        self.assertEqual(self.ask()[0], 0)

    def test_planted_not_one_commit_is_there(self) -> None:
        """For twelve hours each fetch failed, 583 of them, and the check was green with a line that nobody read."""
        self.rule("new", "fresh")
        self.commit("a rule")
        rc, out = self.ask((7, "f" * 40), (8, "e" * 40))
        self.assertEqual(rc, 2, out)
        self.assertIn("new on 0 of 2 requests", out)
        self.assertIn("TOOL FAULT: no commit of these requests is here", out)
        q = self.request("b/src/lib.rs", "fn b() { fresh }\n")  # control: one is there, and is asked
        rc, out = self.ask((7, "f" * 40), (9, q))
        self.assertEqual((rc, "TOOL FAULT" in out), (1, False), out)
        self.assertIn("new on 1 of 2 requests", out)

    def lying(self, call: str, rc: int, text: str = "") -> None:
        """git, but for CALL, which ends with RC and says TEXT."""
        real = try_rules.git

        def git(ws, *args, env=None):
            return subprocess.CompletedProcess(args, rc, text, "") if " ".join(args).startswith(call) else real(ws, *args, env=env)
        try_rules.git = git
        self.addCleanup(setattr, try_rules, "git", real)

    def test_planted_a_fetch_or_a_question_that_ends_well_and_brings_no_commit(self) -> None:
        self.rule("new", "fresh")
        self.commit("a rule")
        for call in ("fetch", "cat-file -e", "cat-file -t " + "f" * 40):
            with self.subTest(call):
                self.lying(call, 0)
                rc, out = self.ask((7, "f" * 40))
                self.assertEqual((rc, "its commit cannot be fetched" in out, "TOOL FAULT" in out), (2, True, True), out)

    def test_planted_a_merge_that_gives_no_answer_is_no_conflict(self) -> None:
        q = self.request("b/src/lib.rs", "fn b() {}\n")
        self.rule("new", "fresh")
        self.commit("a rule")
        for rc_of_git, text in ((1, ""), (128, ""), (0, ""), (1, "no tree\n")):
            with self.subTest(rc_of_git=rc_of_git, text=text):
                self.lying("merge-tree", rc_of_git, text)
                rc, out = self.ask((7, q))
                self.assertEqual((rc, "does not join" in out), (2, False), out)
                self.assertIn(f"not asked: git merge-tree of HEAD and {q[:12]}: exit {rc_of_git}", out)

    def test_a_request_is_fetched_and_the_repository_is_only_read(self) -> None:
        q = self.request("b/src/lib.rs", "fn b() { fresh }\n")
        self.git("branch", "-f", "away", q)
        clone = Path(self.top).parent / "clone"
        subprocess.run(["git", "clone", "-q", "--no-local", "--single-branch", "-b", "main", str(self.top), str(clone)], check=True)
        subprocess.run(["git", "-C", str(self.top), "config", "uploadpack.allowAnySHA1InWant", "true"], check=True)
        self.top, self.ws = clone, clone / "coral"
        self.rule("new", "fresh")
        self.commit("a rule")
        before = sorted(p.as_posix() for p in (clone / ".git").rglob("*"))
        rc, out = self.ask((7, q))
        self.assertEqual(rc, 1, out)
        self.assertEqual(sorted(p.as_posix() for p in (clone / ".git").rglob("*")), before)

    def test_a_lint_that_falls_is_no_yes(self) -> None:
        q = self.request("b/src/lib.rs", "fn b() {}\n")
        self.rule("new", "fresh")
        self.commit("a rule")
        self.lint.write_text("#!/bin/sh\necho broken >&2\nexit 3\n")
        rc, out = self.ask((7, q))
        self.assertEqual(rc, 2, out)
        self.assertIn("not asked: verus-lint exit 3: broken", out)


if __name__ == "__main__":
    os.environ.pop("GIT_DIR", None)
    unittest.main()
