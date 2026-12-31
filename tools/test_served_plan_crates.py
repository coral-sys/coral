#!/usr/bin/env python3
"""A change that can part a served plan from its card's declarations starts the test that holds the two together (config/consumers/42-plan-tests.toml).

A startup takes a plan only when each kernel that it launches is one that the card declares. The plan is made by the planner and the model, the declaration by the kernels' texts, and the check of the one against
the other by the plan verifier; each crate that these build on can move one side alone, and then no server opens. So each of them starts the test, and so do the models' sizes. The crates come from the
workspace's own dependencies, so a new one cannot be left out. The rows are read as the bar reads them: a test that a cost table calls too slow for it is not in them, and then this fails.

Run: python3 coral/tools/test_served_plan_crates.py   (about 4 s; with --reads it prints the manifests of those crates)
"""
# bar-reads: coral/config/consumers/42-plan-tests.toml
# bar-reads: coral/tools/affected.py
# bar-reads: ci/main_test_costs.tsv
# bar-reads: ci/bar_test_costs.tsv
# bar-reads: ci/bar_gate_tests.tsv
# bar-reads-from: coral/tools/test_served_plan_crates.py --reads

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import affected  # noqa: E402
import hygiene  # noqa: E402

WS = Path(__file__).resolve().parents[1]
# What makes a plan, what declares a kernel, the libraries that a startup knows both by, and who holds the one against the other. By folder, so that a new model, law, kernel or library
# cannot be left out. The crates that open a card (std/devices/h100, mi210) make none of these: they bring its drivers.
MAKERS, JUDGES = ("std/drafters/", "std/models/", "std/planners/", "std/rewrites/", "std/kernels/", "std/open/library-"), ("plan/verifier/", "plan/schema/")
READER = "std/kernels/manifest"  # it reads what a build left beside a kernel, for the backends: no plan and no declaration is made with it
# The lists that several serving roots name.
SHARED = ("std/ops/dense/src/operators.rs", "std/rewrites/dense/src/partition/laws.rs", "std/kernels/host/src/weights.rs", "std/formats/tensor/src/lists.rs", "std/rewrites/quant/src/fp8.rs", "std/rewrites/deepseek4/src/lists.rs")
ROOTS = tuple(sorted(p.relative_to(WS).as_posix() for p in WS.glob("engines/*/*/src/lib.rs") if hygiene.CHECKED_ROOT.match(p.relative_to(WS).as_posix())))
# A root of each card that the search has to find: the one that serves the plain models there.
CARDS_ROOTS = frozenset(f"engines/shared/{card}/src/lib.rs" for card in ("h100", "mi210"))
# One test a card.
ASKS = tuple(f"coral-test-plans/served=declared_kernels::every_{card}_plan_runs_declared_kernels" for card in ("h100", "mi210"))


def built_on(crates: list[dict]) -> list[dict]:
    """The crates of MAKERS and JUDGES and every workspace crate they build on, by name."""
    by_name = {c["name"]: c for c in crates}
    todo, seen = [c["name"] for c in crates if f"{c['rel']}/".startswith(MAKERS + JUDGES) and c["rel"] != READER], set()
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo += [d for d in by_name[n]["lib_deps"] if d in by_name]
    return [by_name[n] for n in sorted(seen)]


class ServedPlanCrates(unittest.TestCase):
    @classmethod
    def setUpClass(cls):  # one reading of the workspace for all: nobody writes into it
        cls.crates = affected.crates(WS)
        costs = WS.parent / "ci"
        heavy = affected.heavy_tests(costs / "main_test_costs.tsv", costs / "bar_test_costs.tsv")
        cls.rows = affected.whole_crate_rows(affected._consumer_table()["[premerge]"], cls.crates, heavy)

    def starts(self, path: str, rows=None) -> bool:
        return set(ASKS) <= set(affected.premerge_tests(self.rows if rows is None else rows, [path], set(), set()))

    def silent(self, rows=None) -> list[str]:
        return [c["rel"] for c in built_on(self.crates) if not self.starts(f"coral/{c['rel']}/src/lib.rs", rows)]

    def test_each_crate_that_a_served_plan_is_built_from_starts_the_test(self):
        used = {c["rel"] for c in built_on(self.crates)}
        self.assertLessEqual({"plan/kernel-declarations", "std/rewrites/deepseek4", "std/models/qwen36", "std/ops/quant", "plan/ir"}, used)
        self.assertGreater(len(used), 35)
        self.assertEqual(self.silent(), [])
        self.assertTrue(self.starts("coral/std/models/configs/llama31_8b.config.json"))

    def test_a_missing_row_is_seen_and_a_crate_beside_the_plans_starts_nothing(self):
        beside = affected.premerge_tests(self.rows, ["coral/server/frontends/openai/src/lib.rs"], set(), set())
        self.assertFalse(set(ASKS) & set(beside))
        for rel in ("std/formats/tensor", "plan/kernel-declarations", "std/rewrites/deepseek4"):
            without = [r for r in self.rows if r[0] != f"coral/{rel}/**"]
            self.assertLess(len(without), len(self.rows), rel)
            self.assertEqual(self.silent(without), [rel])

    def test_a_roots_picks_and_a_list_that_roots_share_start_every_plan_test(self):
        def missing(rows) -> set[str]:
            plan_tests = lambda rel: {t for t in affected.premerge_tests(rows, [f"coral/{rel}"], set(), set()) if t.startswith("coral-test-plans/")}  # noqa: E731
            every = plan_tests("std/rewrites/dense/src/partition/law.rs")
            self.assertGreater(len(every), 1000)
            return {f for f in (*SHARED, *ROOTS) if every - plan_tests(f)}
        self.assertEqual([f for f in (*SHARED, *ROOTS) if not (WS / f).is_file()], [])
        lacking = lambda roots: CARDS_ROOTS - set(roots)  # noqa: E731
        self.assertEqual(lacking(ROOTS), set(), "the search finds no root of a card")
        for card in ("h100", "mi210"):  # planted: a search that finds no root of the card
            self.assertEqual(lacking(f for f in ROOTS if card not in f), {f"engines/shared/{card}/src/lib.rs"})
        self.assertEqual(missing(self.rows), set())
        places = {"engines/shared/**", "engines/*/*-session/**"}
        mine = {"std/kernels/host/src/weights.rs", "std/formats/tensor/src/lists.rs", "std/rewrites/quant/src/fp8.rs", "std/rewrites/deepseek4/src/lists.rs", *places}  # planted: without these rows
        self.assertEqual(missing([r for r in self.rows if r[0].removeprefix("coral/") not in mine]), (mine | set(ROOTS)) - places)

    def test_the_test_is_there_and_no_cap_leaves_it_out(self):
        for asked in ASKS:
            crate, target, test = asked.split("/")[0], *asked.split("/")[1].split("=")
            module, _, fn = test.partition("::")
            self.assertIn(f"fn {fn}(", (WS / "tests" / "plans" / "tests" / target / f"{module}.rs").read_text(encoding="utf-8"))
            self.assertIn((crate, test), affected.gate_tests(WS.parent / "ci" / "bar_gate_tests.tsv"))


if __name__ == "__main__":
    if sys.argv[1:] == ["--reads"]:
        print("\n".join(f"coral/{c['rel']}/Cargo.toml" for c in built_on(affected.crates(WS))))
    else:
        unittest.main()
