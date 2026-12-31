#!/usr/bin/env python3
"""Tests for tools/release_rehearsal.py: what it asks of this workspace, and that each kind of failure is named and gives exit status 1. cargo and Verus are replaced: nothing is built.

Run: python3 coral/tools/test_release_rehearsal.py   (needs cargo for `cargo metadata`; no network)
"""
# bar-reads: coral/tools/release_rehearsal.py coral/tools/publish.py coral/tests/external

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import release_rehearsal as rr  # noqa: E402

TREE = rr.Tree(HERE.parent)
GOOD = "verification results:: 3 verified, 0 errors\ntest result: ok. 2 passed; 0 failed\n"


def stage(ws, names, out, without=()):
    """What publish.stage leaves, with empty crates."""
    for n in names:
        (out / f"crates/{n}-0.1.0/src").mkdir(parents=True)
        (out / f"crates/{n}-0.1.0/Cargo.toml").write_text("")
    (out / "crates/vstd-0.0.0").mkdir()
    (out / "config.toml").write_text("")
    (out / "packages").write_text("".join(f"{n} 0.1.0\n" for n in names if n not in without))
    return 0


class Rehearsal(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.work = Path(t.name)

    def asked(self, part, answer=lambda cmd: (0, GOOD), stage=stage, gpus=("h100: a line",)) -> tuple[int, str, list[list[str]]]:
        """PART with cargo answering ANSWER: (exit status, what was printed, the commands)."""
        cmds: list[list[str]] = []

        def run(cmd, cwd, **env):
            cmds.append(cmd)
            if "tools" in cmd:
                return 0, "VERUS_MUTANTS=/planted\n"
            if "verus-mutants" in cmd:
                by = [x.get("by") for f in (self.work / "user/planted-faults").iterdir() for x in tomllib.loads(f.read_text())["planted_features"]["expect"].values()]
                n = self.by_compiler = by.count("compiler")
                return answer(cmd) if answer(cmd)[1] != GOOD else (0, f"  {len(by) - n} killed by Verus\n  0 killed by policy\n  {n} killed by the compiler (planted controls)\n  0 survived\n")
            return answer(cmd) if cmd[1] != "tree" or answer(cmd)[1] != GOOD else (0, "coral-spec v0.1.0\n")
        out = io.StringIO()
        with mock.patch.object(rr, "run", run), mock.patch.object(rr.publish, "stage", stage), mock.patch.object(rr.replay_sources, "coverage", lambda root: list(gpus)), contextlib.redirect_stdout(out):
            code = part(TREE, self.work)
        return code, out.getvalue(), cmds

    def users(self, t, work):
        return rr.users(t, work, (1, 1))

    def test_each_command_has_the_solvers_path(self):
        """As a user has it who did what our readmes say. Where no release of Verus stands, nothing is set."""
        said = ["sh", "-c", "echo ${VERUS_Z3_PATH-none}"]
        with mock.patch.dict(rr.os.environ), mock.patch.object(rr.shutil, "which", lambda name: str(self.work / "bin" / name)), contextlib.redirect_stdout(io.StringIO()):
            rr.os.environ.pop("VERUS_Z3_PATH", None)
            (self.work / "bin").mkdir()
            self.assertEqual(rr.run(said, self.work), (0, "none\n"))
            (self.work / "bin/z3").write_text("")
            self.assertEqual(rr.run(said, self.work), (0, f"{self.work.resolve() / 'bin/z3'}\n"))

    def test_what_is_to_release(self):
        names = TREE.release()
        for n in (*rr.publish.STANDALONE, "coral-tcb", "coral-plan-verifier", "coral-runtime-execution", "coral-server-command", "coral-runtime-serving", "coral-runtime-session", "coral-kernel-host"):
            self.assertIn(n, names)
        for n in ("coral-test-plans", "coral-simulated-backend", "coral-cli", "coral-kernel-h100", "coral-llama31-h100"):
            self.assertIn(n, TREE.pkgs)
            self.assertNotIn(n, names)
        self.assertEqual(TREE.needs(names), names, "what they need is among them")

    def test_every_part_passes_and_asks_something(self):  # positive control
        code, said, cmds = self.asked(rr.archives)
        self.assertEqual(code, 0, said)
        self.assertEqual(sum(c == ["cargo", "check"] for c in cmds), len(TREE.release()))
        self.assertIn("coral-plan-schema: its own tests, 2 ran", said)
        self.assertIn("coral-tcb: 2 documented examples", said)
        self.setUp()
        code, said, cmds = self.asked(self.users)
        self.assertEqual(code, 0, said)
        self.assertIn("PASS claim: proved, 3 verified", said)
        self.assertRegex(said, r"PASS false proofs: ([1-9]\d*) of \1 refused")
        self.assertGreater(self.by_compiler, 0, "among them one that the compiler refuses, which the tool counts on a line of its own")
        self.assertRegex(said, r"not asked: rwkv7/run stands on .*not to be released")

    OLD = "mi210: 2 of the files changed: 0 judged by reading, 2 that nobody compared or read. This version as a whole was not compared on this GPU"

    PARTS = {"archives": rr.archives, "users": lambda t, w: rr.users(t, w, (1, 1)), "earlier": lambda t, w: rr.users(t, w, (1, 1), rr.earlier(t.ws, "HEAD", w))}

    def test_an_old_comparison_is_told_and_holds_no_part_up(self):
        for name, part in self.PARTS.items():
            self.setUp()  # an empty folder
            with self.subTest(name):
                code, said, cmds = self.asked(part, gpus=[self.OLD])
                self.assertEqual(code, 0, said)
                self.assertGreater(len(cmds), 10, "it runs to its end")
                self.assertEqual([x for x in said.splitlines() if "mi210" in x], ["GPU comparison, no check: " + self.OLD], "it is told once, and neither PASS nor FAIL")
                self.assertRegex(said, r"rehearsal: (\d+) of \1 passed\nGPU comparison")

    def test_control_a_failure_beside_an_old_comparison_is_still_one(self):
        for name, part in self.PARTS.items():
            self.setUp()
            with self.subTest(name):
                code, said, _ = self.asked(part, lambda cmd: (101, "error: no") if cmd[1] == "check" else (0, GOOD), gpus=[self.OLD])
                self.assertEqual(code, 1, said)
                self.assertIn("\n  not: ", said)
                self.assertIn("GPU comparison, no check: " + self.OLD, said)
        self.setUp()
        code, said, _ = self.asked(self.users, lambda cmd: (1, "  1 killed by Verus\n  1 survived\n") if "verus-mutants" in cmd else (0, GOOD), gpus=[self.OLD])
        self.assertEqual((code, "FAIL false proofs: 1 of" in said, self.OLD in said), (1, True, True), said)

    def test_control_a_record_that_cannot_be_read_ends_a_part_before_it_begins(self):
        def unread(root):
            raise rr.replay_sources.Unreadable("one-gpu.txt: a line of another form")
        for args in (["archives"], ["users"], ["earlier", "--from", "HEAD"]):
            self.setUp()
            out = io.StringIO()
            with self.subTest(args), mock.patch.object(rr.replay_sources, "coverage", unread), mock.patch.object(rr.publish, "stage", side_effect=AssertionError), contextlib.redirect_stdout(out):
                self.assertEqual(rr.main([args[0], str(self.work), *args[1:]]), 2)
            self.assertEqual(out.getvalue(), "rehearsal: what the GPUs compared cannot be read, so nothing was asked:\none-gpu.txt: a line of another form\n")

    def test_what_is_told_of_the_gpus_can_be_given(self):
        """release_prepare.py gives it, for a tree out of git has no record that could be read: then no part ends for want of it."""
        def unread(root):
            raise rr.replay_sources.Unreadable("not a git repository")
        with mock.patch.object(TREE, "gpus", ["cannot be read here"]):
            say_all = {}
            for name, part in self.PARTS.items():
                self.setUp()
                out = io.StringIO()
                with self.subTest(name), mock.patch.object(rr, "run", lambda cmd, cwd, **env: (0, GOOD)), mock.patch.object(rr.publish, "stage", stage), mock.patch.object(rr.replay_sources, "coverage", unread), \
                        mock.patch.object(rr, "faults", lambda *a: None), contextlib.redirect_stdout(out):
                    part(TREE, self.work)
                say_all[name] = out.getvalue()
            for name, said in say_all.items():
                self.assertIn("GPU comparison, no check: cannot be read here", said, name)

    def test_a_users_manifest_names_versions_alone(self):
        """Every crate that is asked parses, stands on no path but to a neighbour that is there too, and has its tests' packages only where these are released."""
        self.asked(self.users)
        user = self.work / "user"
        members = tomllib.loads((user / "Cargo.toml").read_text())["workspace"]["members"]
        self.assertGreater(len(members), 15)
        for f in members:
            m = tomllib.loads((user / f / "Cargo.toml").read_text())
            self.assertNotIn(rr.ROOT, str(m), f)
            for d in rr.deps(m, (*rr.USES, "dev-dependencies")).values():
                self.assertTrue("path" not in d or (user / f / d["path"] / "Cargo.toml").is_file(), (f, d))

    def test_each_failure_is_named(self):
        """A build, a proof, a test, a proof of which Verus prints nothing, a false proof that passes, and a crate that comes from a checkout."""
        def when(word, answer):
            return lambda cmd: answer if word in " ".join(cmd) else (0, GOOD)
        for part, answer, words in (
            (rr.archives, when("check", (101, "error: no")), "FAIL coral-spec: builds from its archive"),
            (rr.archives, when("test --doc", (0, "test result: ok. 0 passed; 0 failed")), "FAIL documented examples: 0 ran"),
            (rr.archives, when("test --doc", (101, "test result: FAILED. 1 passed; 1 failed")), "FAIL coral-tcb: no documented examples"),
            (self.users, when("external-claim", (0, "")), "FAIL claim: proved, 0 verified"),
            (self.users, when("external-claim", (0, "verification results:: 1 verified, 1 errors")), "FAIL claim: proved, 0 verified"),
            (self.users, when("check -p mamba2-model", (101, "error: no")), "FAIL mamba2/model: builds"),
            (self.users, when("test -p external-graph", (101, "test result: FAILED. 1 passed; 1 failed")), "FAIL graph: 0 tests"),
            (self.users, when("test -p external-optimizer", (0, "test result: ok. 0 passed; 0 failed")), "FAIL optimizer: 0 tests"),
            (self.users, when("verus-mutants", (1, "  1 killed by Verus\n  1 survived\n")), "FAIL false proofs: 1 of"),
            (self.users, when("cargo tree", (0, "coral-spec v0.1.0 (/elsewhere/coral/core/spec)\n")), "FAIL each crate that they stand on is out of an archive; not:"),
        ):
            with self.subTest(words):
                self.setUp()
                code, said, _ = self.asked(part, answer)
                self.assertEqual(code, 1, said)
                self.assertIn(words, said)
                self.assertRegex(said, r"rehearsal: \d+ of \d+ passed\n  not: ")

    def test_an_archive_that_is_missing_is_named(self):
        code, said, _ = self.asked(rr.archives, stage=lambda *a: stage(*a, without=("coral-runtime-execution",)))
        self.assertEqual(code, 1)
        self.assertIn("FAIL coral-runtime-execution: has no archive", said)

    def test_a_stage_that_fails_ends_the_part(self):
        with self.assertRaises(SystemExit) as e:
            self.asked(self.users, stage=lambda *a: 1)
        self.assertEqual(e.exception.code, 1)

    def test_a_session_of_a_users_own(self):
        """The outside session stands on packages to release alone, so it is asked with the others, its proof and its tests."""
        code, said, _ = self.asked(self.users)
        self.assertEqual(code, 0, said)
        self.assertIn("PASS session: proved, 3 verified", said)
        self.assertRegex(said, r"PASS session/run: \d+ tests")

    def test_nothing_asked_is_no_pass(self):
        code, said, _ = self.asked(lambda t, w: rr.users(t, w, (1, 1), ({}, {})))
        self.assertEqual(code, 1)
        self.assertIn("FAIL nothing was asked", said)

    def test_the_parts_ask_each_crate_once(self):
        def proved(k, n):
            self.setUp()
            return [ln.split(":")[0] for ln in self.asked(lambda t, w: rr.users(t, w, (k, n)))[1].splitlines() if ln.startswith("PASS") and ("proved" in ln or "builds" in ln)]
        self.assertEqual(sorted(proved(1, 2) + proved(2, 2)), sorted(proved(1, 1)))

    def test_an_earlier_crate_whose_package_is_gone(self):
        """Its folder had a package that has another name now: a user's manifest breaks."""
        at = self.work.parent / f"{self.work.name}-old"
        (at / "one").mkdir(parents=True)
        self.addCleanup(lambda: __import__("shutil").rmtree(at))
        (at / "one/Cargo.toml").write_text('[package]\nname = "one"\n[dependencies]\nold = { path = "CORAL_ROOT/core/old" }\n')
        code, said, _ = self.asked(lambda t, w: rr.users(t, w, (1, 1), (rr.outside(at), {"core/old": "coral-old"})))
        self.assertEqual(code, 1)
        self.assertIn("FAIL one: names ['coral-old'], which the workspace has no more", said)

    def test_the_outside_crates_of_a_commit(self):
        crates, names = rr.earlier(TREE.ws, "HEAD", self.work)
        self.assertEqual(sorted(crates), sorted(rr.outside(TREE.ws / "tests/external")))
        self.assertEqual(names["core/spec"], "coral-spec")

    def test_the_command_line(self):
        for args in (["users"], ["earlier", str(self.work)], ["users", str(self.work), "--from", "HEAD"], ["users", str(self.work), "--part", "3/2"], ["users", str(HERE)]):
            with self.subTest(args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as e:
                rr.main(args)
            self.assertEqual(e.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
