#!/usr/bin/env python3
"""ci_plan.py on this very tree, with planted changes; and that ci_tests.py asks each test program of a crate once."""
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
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_plan  # noqa: E402
import ci_tests  # noqa: E402
import verify_plan  # noqa: E402

META = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=ci_plan.WS, capture_output=True, text=True, check=True).stdout)
COST = ci_plan.costs(ci_plan.COSTS)


class Plan(unittest.TestCase):
    tree = ci_plan.for_tests(verify_plan.Tree(ci_plan.WS, META), META)

    def ask(self, *paths):
        made = ci_plan.plan(self.tree, ci_plan.reached(self.tree, list(paths)), COST)
        return made, {p.split("/")[0] for s in made["shards"] for p in s["pieces"]}

    def test_a_page_asks_nothing_and_no_list_is_empty(self):
        made, crates = self.ask("docs/architecture.d/README.md")
        self.assertEqual((crates, made["code"], made["outside"], made["gpu"], [s["name"] for s in made["shards"]]), (set(), False, False, ["nothing"], ["nothing"]))

    def test_a_page_that_a_test_opens_asks_that_test(self):
        self.assertIn("coral-test-plans", self.ask("docs/guarantee/40-statement.md")[1])

    def test_a_small_crate_asks_little_and_a_low_one_nearly_all(self):
        made, crates = self.ask("tests/skeleton/src/lib.rs")
        self.assertEqual((made["gpu"], "coral-skeleton" in crates, len(crates) < 10), (["nothing"], True, True), crates)
        made, crates = self.ask("support/collections/src/lib.rs")
        self.assertEqual((made["gpu"], len(crates) > 90, made["outside"]), (ci_plan.GPU_PARTS, True, True))

    def test_what_only_tests_stand_on_asks_them(self):
        only = [(n, d["name"]) for n, p in ((p["name"], p) for p in META["packages"]) for d in p["dependencies"] if d.get("path") and d["kind"] == "dev"]
        self.assertTrue(only)
        for n, d in only:
            self.assertIn(n, self.ask(f"{self.tree.at[d]}/src/lib.rs")[1])

    def test_what_is_not_sure_asks_everything(self):
        for path in ("Cargo.toml", "core/spec/Cargo.toml", "tools/hygiene.py", ".github/workflows/ci.yml", "outside.lock", "strata.toml", "a/new/file.rs"):
            with self.subTest(path):
                made, crates = self.ask(path)
                self.assertEqual((crates, made["gpu"], made["outside"], made["code"]), (set(self.tree.at), ci_plan.GPU_PARTS, True, True))

    def test_every_crate_and_program_is_in_one_shard(self):
        made = ci_plan.plan(self.tree, {"every": "planted"}, COST)
        got = sorted(p for s in made["shards"] for p in s["pieces"])
        self.assertEqual(got, sorted([*self.tree.at, *(p for p in COST if "/" in p)]))

    def test_planted_a_crate_whose_reads_are_unknown_is_asked_for_every_code_change(self):
        self.tree.guess.add("coral-host-model")
        try:
            self.assertIn("coral-host-model", self.ask("tests/skeleton/src/lib.rs")[1])
        finally:
            self.tree.guess.discard("coral-host-model")
        self.assertNotIn("coral-host-model", self.ask("tests/skeleton/src/lib.rs")[1])


class Tests(unittest.TestCase):
    def test_a_cut_crate_has_each_program_once_wherever_its_pieces_are(self):
        crates = {"a": (True, ["x"]), "cut": (True, ["long", "new", "short"]), "bin": (False, [])}
        cut = {"cut/long"}
        calls = [c for shard in (["a", "cut/long"], ["bin", "cut"]) for c in ci_tests.commands(shard, crates, cut)]
        self.assertEqual(calls, [["-p", "a"], ["-p", "cut", "--test", "long"], ["-p", "bin"], ["-p", "cut", "--lib", "--bins", "--test", "new", "--test", "short"], ["-p", "cut", "--doc"]])

    def test_a_large_program_has_a_call_of_its_own_with_fewer_tests_at_once(self):
        crates = {"a": (True, ["x"]), "big": (True, []), "cut": (True, ["long", "new"])}
        calls = ci_tests.commands(["a", "big", "cut", "cut/long"], crates, {"cut/long"}, {"big": 2, "cut/long": 1})
        self.assertEqual(calls, [["-p", "a"], ["-p", "big", "--", "--test-threads=2"], ["-p", "cut", "--test", "long", "--", "--test-threads=1"], ["-p", "cut", "--lib", "--bins", "--test", "new"], ["-p", "cut", "--doc"]])

    def program(self, text: str) -> tuple[int, str]:
        """ci_tests.apart on a program that is this shell text."""
        lists = 'case "$*" in *--ignored*) echo "slow: test"; exit;; *--list*) printf "a: test\\nb: test\\nslow: test\\n"; exit;; esac\n'
        with tempfile.TemporaryDirectory() as d:
            exe, out = Path(d, "long"), io.StringIO()
            exe.write_text("#!/bin/sh\n" + lists + text)
            exe.chmod(0o755)
            with mock.patch.object(ci_tests, "built", lambda piece: (str(exe), Path(d))), mock.patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": f"{d}/s"}), contextlib.redirect_stdout(out):
                code = ci_tests.apart("cut/long")
            return code, out.getvalue() + "SUMMARY " + Path(d, "s").read_text()

    OK = 'echo "test result: ok. 1 passed; 0 failed"\n'

    def test_each_test_of_a_program_by_itself(self):
        code, said = self.program('[ $# = 2 ] && [ "$1" = --exact ] || exit 9\n' + self.OK)
        self.assertEqual((code, "SUMMARY cut/long: 2 of 2 tests passed, each by itself" in said), (0, True), said)
        self.assertEqual(ci_plan.by_itself(ci_plan.COSTS), {"coral-test-plans/served"})

    def test_planted_a_test_that_fails_is_killed_or_does_not_run_is_red_by_its_name(self):
        for bad, why in (('[ "$2" = a ] || exit 101\n' + self.OK, "b (exit 101)"), ('[ "$2" = a ] || kill -9 $$\n' + self.OK, "b (killed by SIGKILL)"),
                         ('[ "$2" = a ] || { echo "test result: ok. 0 passed; 0 failed"; exit; }\n' + self.OK, "b (exit 0)")):
            code, said = self.program(bad)
            self.assertEqual((code, f"1 of 2 tests passed, each by itself; FAILED: {why}" in said), (1, True), said)


if __name__ == "__main__":
    unittest.main()
