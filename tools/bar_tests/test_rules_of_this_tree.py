"""tools/needs_sign.py knows every key of the real rules that it reads. Run by tools/test_bar.py.

A key that the guard does not know asks for a sign at any change of it, whatever the edit lets through. So a rule that gets a new key needs a word on it there first.

In a file of its own that writes out the rules' folder and the file above them: plan() of tools/test_lint.py then picks this file's tests at each edit of a rule, and of a
value in the file above, so the bar of that edit runs them. The cases of test_rules_in_lock.py are made up, and no rule's edit changes them."""

from __future__ import annotations

import unittest
from pathlib import Path

import needs_sign

FOLDER, ABOVE = "config/lint-rules", "coral/verus-lint.toml"
WORKSPACE = Path(needs_sign.__file__).parents[1]
KNOWN = needs_sign.SPARES | needs_sign.JUDGES | needs_sign.SAYS | needs_sign.WIDE | {"kind", "level", "tests", "ledger", "registry", "report_unused_exclude", "guarded_fields",
                                                                                                        "counts", "unseen_spec_items", "quoted", "vendored", "prefix", "loc"}  # any change of `counts` and `loc` asks: a count may rise, or count less


def unknown(text: str) -> set[str]:
    """The keys of the rules in one file's text that the guard does not know; a table that is no rule counts too."""
    given = needs_sign.tomllib.loads(text)
    beside = {*given} - {"ast"} | {f"ast.{k}" for k in given.get("ast", {})} - {"ast.rules"}
    return beside | {k for rule in given["ast"]["rules"].values() for k in rule} - KNOWN


def tables(text: str) -> tuple[list[str], list[str]]:
    """What the file above the rules holds: its keys, and those of its table `ast`."""
    top = needs_sign.tomllib.loads(text)
    return [*top], [*top["ast"]]


class RulesOfThisTree(unittest.TestCase):
    def files(self) -> list[Path]:
        found = sorted(f for f in (WORKSPACE / FOLDER).iterdir() if needs_sign.RULES.search(f"coral/{FOLDER}/{f.name}"))
        self.assertGreater(len(found), 15)
        return found

    def test_the_rules_of_this_tree_are_read(self):
        """Each has a form that the guard reads, with keys that it knows: else an edit would ask about its form and not about what it lets through."""
        self.assertEqual(ABOVE, needs_sign.ALL_RULES)
        self.assertEqual(tables((WORKSPACE.parent / ABOVE).read_text()), (["include", "ast"], ["test_files"]))
        for f in self.files():
            with self.subTest(f.name):
                self.assertEqual(unknown(f.read_text()), set())

    def test_a_key_that_the_guard_does_not_know_is_named(self):
        # Negative control: the file above with a made-up key in each place, and each real rule file with one, and with a table that is no rule.
        above = (WORKSPACE.parent / ABOVE).read_text()
        self.assertEqual(tables("made_up = false\n" + above), (["made_up", "include", "ast"], ["test_files"]))
        self.assertEqual(tables(above.replace("\n[ast]\n", "\n[ast]\nmade_up = false\n", 1)), (["include", "ast"], ["made_up", "test_files"]))
        for f in self.files():
            with self.subTest(f.name):
                text = f.read_text()
                self.assertIn('\nkind = "', text)
                self.assertEqual(unknown(text.replace('\nkind = "', '\nmade_up = false\nkind = "', 1)), {"made_up"})
                self.assertEqual(unknown(text + "\n[ast.others]\nx = 1\n"), {"ast.others"})
