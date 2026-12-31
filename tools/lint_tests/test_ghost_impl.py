"""Lint controls: class GhostImpl (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lint_harness import WS, ghost_impl, module_of, trait_ghost_items

TRAIT = ("verus! {\n/// Doc.\npub trait Planted {\n    /// a spec fn\n    spec fn a(x: nat) -> Seq<(nat, u64)>;\n\n"
         "    proof fn b(x: nat)\n        ensures\n            forall|i: nat| i < x ==> {\n                &&& i >= 0\n"
         "            },\n    ;\n\n    fn c(x: u64) -> (r: u64)\n        ensures r == x,\n    ;\n\n"
         "    open spec fn d(x: nat) -> nat {\n        x + 1\n    }\n\n    // spec fn commented_out() -> nat;\n"
         "    spec fn e(&self, k: nat) -> bool;\n}\n}\n")


class GhostImpl(unittest.TestCase):
    """ghost_impl reads a trait's ghost items from its definition, so a planted impl follows the trait (a hand copy
    goes stale, and its controls fail on main, whenever the trait gains an item)."""

    def trait_file(self, text: str) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        p = Path(td.name) / "trait.rs"
        p.write_text(text, encoding="utf-8")
        return p

    def test_items_are_read_with_their_exact_signatures(self):
        # A spec fn and a proof fn (its ensures, braces and all, dropped); the exec fn, the default-bodied spec fn
        # and the commented-out item are not ghost items to define.
        self.assertEqual(trait_ghost_items(self.trait_file(TRAIT), "Planted"),
                         [("spec", "a(x: nat) -> Seq<(nat, u64)>"), ("proof", "b(x: nat)"),
                          ("spec", "e(&self, k: nat) -> bool")])
        self.assertEqual(ghost_impl(self.trait_file(TRAIT), "Planted", "S", bodies={"e": "true"}),
                         "impl Planted for S {\nopen spec fn a(x: nat) -> Seq<(nat, u64)> { arbitrary() }\n"
                         "proof fn b(x: nat) {}\nopen spec fn e(&self, k: nat) -> bool { true }\n}")

    def test_an_item_added_to_the_trait_is_picked_up(self):  # the control: no hand list to go stale
        added = TRAIT.replace("    spec fn e(", "    spec fn planted_new(rank: nat, g: nat) -> Seq<nat>;\n\n    spec fn e(")
        out = ghost_impl(self.trait_file(added), "Planted", "S")
        self.assertIn("open spec fn planted_new(rank: nat, g: nat) -> Seq<nat> { arbitrary() }\n", out)
        self.assertNotIn("planted_new", ghost_impl(self.trait_file(TRAIT), "Planted", "S"))
        print(f"  [{self._testMethodName}] picked up as expected: planted_new")

    def test_the_real_traits_parse(self):
        # A verified crate's trait with ghost items: read without a refusal, and at least one is found.
        self.assertTrue(trait_ghost_items(WS / module_of("coral-runtime-plugin", "pub trait StepRule"), "StepRule"))

    def test_unreadable_traits_fail_closed(self):
        cases = {"no such trait": (TRAIT, "Missing"),
                 "no closing brace": (TRAIT.rsplit("}\n}", 1)[0], "Planted"),
                 "no ghost item": ("pub trait Planted {\n    fn c(x: u64) -> u64;\n}\n", "Planted"),
                 "unknown modifier": ("pub trait Planted {\n    weird spec fn a() -> nat;\n}\n", "Planted"),
                 "an item with no end": ("pub trait Planted {\n    spec fn a() -> nat\n}\n", "Planted")}
        for why, (text, trait) in cases.items():
            with self.subTest(why=why), self.assertRaises(ValueError):
                trait_ghost_items(self.trait_file(text), trait)
        with self.assertRaises(ValueError):  # a body for an item the trait does not have
            ghost_impl(self.trait_file(TRAIT), "Planted", "S", bodies={"gone": "true"})
        print(f"  [{self._testMethodName}] refused as expected: {len(cases) + 1} unreadable cases")
