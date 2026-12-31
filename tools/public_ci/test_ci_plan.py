#!/usr/bin/env python3
"""ci_plan.py on this very tree, with planted changes; and that ci_tests.py asks each test program of a crate once."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_plan  # noqa: E402
import ci_tests  # noqa: E402
import verify_plan  # noqa: E402

META = json.loads(subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1"], cwd=ci_plan.WS, capture_output=True, text=True, check=True).stdout)
COST = ci_plan.costs(ci_plan.COSTS)


class Plan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = ci_plan.for_tests(verify_plan.Tree(ci_plan.WS, META), META)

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


if __name__ == "__main__":
    unittest.main()
