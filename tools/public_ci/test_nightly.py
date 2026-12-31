#!/usr/bin/env python3
"""nightly_run.py leaves nothing out unsaid, and calls nothing good that was not: each way to go wrong has a planted case."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nightly_run as night  # noqa: E402
import verify_plan  # noqa: E402

KINDS = ("whole", "faults", "manual", "vacuity", "slow", "outside", "archives")


def result(name: str, outcome: str) -> dict:
    return {"mutant": {"id": name, "file": "f.rs", "function": "f"}, "outcome": outcome}


class Here(unittest.TestCase):
    """The plans of this repository."""

    @classmethod
    def setUpClass(cls):
        meta = subprocess.run(["cargo", "metadata", "--no-deps", "--format-version", "1", "--manifest-path", str(night.WS / "Cargo.toml")], capture_output=True, text=True, check=True).stdout
        cls.tree = verify_plan.Tree(night.WS, json.loads(meta))
        cls.nights = [night.plan(night.WS, cls.tree, d, "c") for d in range(20000, 20000 + night.TURNS)]

    def asked(self, plan: dict, kind: str) -> list[str]:
        return [i for s in plan["shards"] if s["kind"] == kind for i in s["asked"]]

    def test_the_nights_of_one_round_ask_every_fault_once(self):
        self.assertEqual(sorted(i for n in self.nights for i in self.asked(n, "faults")), sorted(p.stem for p in (night.WS / "config/planted-faults").iterdir()))
        for n in self.nights:
            of = len(self.asked(n, "faults"))
            self.assertIn(f", {of} of {len(night.fault_ids(night.WS))} asked; {len(night.fault_ids(night.WS)) - of} are for the other nights", n["told"][1])

    def test_each_night_asks_all_else_whole(self):
        for n in self.nights:
            self.assertEqual(sorted(self.asked(n, "whole")), sorted([*self.tree.proved, *(f"tests/external/{p}" for p in self.tree.outside)]))
            self.assertEqual({s["kind"] for s in n["shards"]}, set(KINDS))
            self.assertEqual(len({s["name"] for s in n["shards"]}), len(n["shards"]))
            pieces = [i.split(" ") for i in self.asked(n, "vacuity")]
            for c, part in pieces:
                k, of = map(int, part.split("/"))
                self.assertLessEqual({(c, f"{j}/{of}") for j in range(1, of + 1)}, {(a, b) for a, b in pieces}, k)
            self.assertEqual({c for c, _ in pieces}, {c for c in self.tree.proved if night.requires_in(night.WS, self.tree.at[c])})
        self.assertGreater(len({n["seed"] for n in self.nights}), 4)
        self.assertNotIn(0, night.SEEDS)

    def test_each_slow_test_stands_ignored_in_its_file_and_the_others_are_named(self):
        there, rows = night.ignored(night.WS), night.slow_rows(HERE / "nightly_tests.tsv")
        for r in rows:
            self.assertEqual(len(r), 7, r)
            self.assertIn(f"{r[1]} {r[2].split('::')[-1]}", there)
            self.assertTrue(Path(night.WS, self.tree.at[r[0]]) in (night.WS / r[1]).parents, r)
        self.assertIn(f"ignored tests: {len(rows)} asked, {len(there) - len(rows)} not: ", self.nights[0]["told"][2])

    def test_the_slow_tests_are_those_of_the_other_list_where_that_is(self):
        other = night.WS.parent / "ci/ignored_tests.tsv"
        if other.is_file():
            self.assertEqual({(r[1], r[2]) for r in night.slow_rows(HERE / "nightly_tests.tsv")}, {(r[1], r[2]) for r in night.slow_rows(other) if r[0] == "daily"})

    def test_the_clocks_alone_are_slower(self):
        text = (night.WS / ".verus-mutants.toml").read_text()
        a, b = text.splitlines(), night.slower_clocks(text).splitlines()
        self.assertEqual([(x, y) for x, y in zip(a, b, strict=True) if x != y], [("timeout_seconds = 300", "timeout_seconds = 1200"), ("baseline_timeout_seconds = 540", "baseline_timeout_seconds = 2160")])
        with self.assertRaises(ValueError):
            night.slower_clocks("timeout_seconds = 300\n")


class Good(unittest.TestCase):
    def test_a_fault_counts_by_its_own_refusal(self):
        said = [result("a", "killed-by-proof"), result("b", "survived"), result("c", "killed-elsewhere"), result("d", "timeout"), result("e", "infrastructure-failure"), result("f", "new-word"), result("g", "killed-by-compiler"),
                result("i", "killed-by-proof"), result("i", "survived")]
        self.assertEqual(night.refused(list("abcdefghi"), said), ["a", "g"])  # h has no result

    def test_a_probe_that_verifies_or_says_nothing_is_not_good(self):
        self.assertTrue(night.met(0, [result("a", "killed-by-proof")], ""))
        self.assertTrue(night.met(0, [], f"x\n{night.NO_PROBE}\n"))
        self.assertFalse(night.met(1, [], night.NO_PROBE))
        self.assertFalse(night.met(1, [result("a", "killed-by-proof")], ""))
        for bad in ([], [result("a", "vacuous")], [result("a", "killed-by-proof"), result("b", "timeout")], [result("a", "not-in-build")], [result("a", "killed-elsewhere")]):
            self.assertFalse(night.met(0, bad, ""), bad)

    def test_the_forms_of_an_ignored_test(self):
        for text in ('#[ignore = "why"]\nfn x() {', '#[ignore]\n    fn x() {', '#[ignore = "a \\"b\\""]\n#[cfg(x)]\n// words\npub(crate) fn x(', '#[ignore]\n#[should_panic]\npub fn x('):
            self.assertEqual([m[2] for m in night.IGNORED.finditer(text)], ["x"], text)


class Verdict(unittest.TestCase):
    def setUp(self):
        self.plan = {"commit": "c", "told": ["seed 3"], "shards": [{"name": k, "kind": k, "asked": [f"{k}-1", f"{k}-2"]} for k in KINDS]}
        self.got = {k: {"commit": "c", "asked": [f"{k}-1", f"{k}-2"], "good": [f"{k}-1", f"{k}-2"], "wrong": [], "told": [], "seconds": 1} for k in KINDS}

    def test_green(self):
        red, told = night.verdict(self.plan, self.got, "c")
        self.assertEqual(red, [])
        self.assertIn("faults: 2 of 2", told)
        self.assertIn("seed 3", told)

    def test_red(self):
        for words, change in {"faults: no answer to 2 asked": lambda: self.got.pop("faults"), "not good: slow-2": lambda: self.got["slow"]["good"].pop(), "whole: refused": lambda: self.got["whole"]["wrong"].append("refused"),
                              "another commit": lambda: self.got["manual"].update(commit="d"), "of other things": lambda: self.got["manual"].update(asked=[]), "asks nothing of ['vacuity']": lambda: self.plan["shards"].pop(3),
                              "it asks nothing": lambda: self.plan["shards"][0]["asked"].clear(), "did not ask": lambda: self.got.update(x=self.got["slow"]), "plan is of commit": lambda: self.plan.update(commit="d")}.items():
            with self.subTest(words):
                self.setUp()
                change()
                red, _ = night.verdict(self.plan, self.got, "c")
                self.assertTrue(any(words in r for r in red), red)


if __name__ == "__main__":
    unittest.main()
