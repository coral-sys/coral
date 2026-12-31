"""Lint controls: class SmallTree (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest import mock

import lint_harness
from lint_harness import ENGINE, PLUGIN, STATE, Base, Tree, crate_map, owning_crate, part_noise, pristine, pristine_all, rule_of, siblings, uncounted


class SmallTree(Base):
    """A control's lint run covers the part of the tree its plant can reach (Tree.part), not the whole tree. Class Clean
    lints the whole tree with every rule."""

    FILE_RULE, WORKSPACE_RULE = "quarantined_syntax", "no_duplicate_pub_type_name"

    def setUp(self):
        super().setUp()
        self.map = crate_map()
        self.state, self.plugin = (owning_crate(f, self.map.dirs) for f in (STATE, PLUGIN))

    def test_a_file_rule_reads_the_planted_crates_only(self):
        self.t.append(PLUGIN, "// planted\n")
        self.assertEqual(self.t.part((self.FILE_RULE,)).crates, {self.plugin})

    def test_a_workspace_rule_reads_the_crates_they_depend_on_too(self):
        self.assertTrue(self.map.deps[self.plugin], f"{self.plugin} depends on no crate: this control shows nothing")
        self.t.append(PLUGIN, "// planted\n")
        for rules in ((self.WORKSPACE_RULE,), ()):  # (): every rule, workspace rules among them
            crates = self.t.part(rules).crates
            self.assertLessEqual({self.plugin} | self.map.deps[self.plugin], crates)
            for c in crates:
                self.assertLessEqual(self.map.deps[c], crates, f"{c}'s dependencies")

    def test_a_planted_dependency_counts(self):
        self.t.new_crate("std/planted-kind/x", "coral-planted-x", [self.state])
        self.assertIn(self.state, self.t.part((self.WORKSPACE_RULE,)).crates)
        self.assertEqual(self.t.part((self.FILE_RULE,)).crates, {"std/planted-kind/x"})

    def test_the_whole_tree_where_a_part_could_hide_a_finding(self):
        for what, plant in self.cases((
                ("an unchanged tree", lambda: None),
                ("a rule file", lambda: self.t.append("config/lint-rules/bytes.toml", "# planted\n")),
                ("the configuration", lambda: self.t.append("verus-lint.toml", "# planted\n")),
                ("a trust assumption with a line changed", lambda: self.t.edit(self.row(), "|", "| ")),
                ("a control that asks for it", lambda: setattr(self.t, "whole", True)))):
            with self.subTest(what):
                if what != "an unchanged tree":
                    self.t.append(STATE, "// planted\n")
                plant()
                self.assertIsNone(self.t.part((self.FILE_RULE,)))

    def test_a_changed_row_with_the_plants_alone_is_in_a_part(self):
        for plants_only, whole in ((True, False), (False, True)):  # the second: negative control
            self.tearDown()
            self.setUp()
            self.t.plants_only = plants_only
            self.t.edit(self.row(), "|", "| ")
            self.t.append(STATE, "// planted\n")
            part = self.t.part((self.FILE_RULE,))
            self.assertEqual(part is None, whole)
            if part:
                self.assertEqual(part.crates, {self.state})
        self.t.append("config/lint-rules/bytes.toml", "# planted\n")  # a rule file is never taken so
        self.t.plants_only = True
        self.assertIsNone(self.t.part((self.FILE_RULE,)))

    def test_a_changed_list_with_the_files_it_is_judged_on_is_in_a_part(self):
        for judges, crates in (((PLUGIN,), {self.plugin}), ((), None)):  # the second: negative control
            self.tearDown()
            self.setUp()
            self.t.judges = judges
            self.t.append("config/lint-rules/bytes.toml", "# planted\n")
            part = self.t.part((self.FILE_RULE,))
            self.assertEqual(part and part.crates, crates)
        self.t.judges = ("planted-gone/src/lib.rs",)  # a file of no crate judges nothing
        with self.assertRaises(AssertionError):
            self.t.part((self.FILE_RULE,))

    def test_a_plant_with_a_word_that_a_rule_names_makes_no_other_finding_new(self):
        """The names that the part lacks are named in it with or without the plant, by lines that also count the live ones."""
        self.t.append(ENGINE, "macro_rules! planted_words { () => {}; }\n")
        self.assertIsNotNone(self.t.part(()))
        self.assertEqual([e for e in self.t.vla() if rule_of(e) == "rule-names"], [])
        dead = "error[rule-names]: config/lint-rules/x.toml:1:1: `x`: `patterns` names `{}`, which is nowhere in the code ({} of 10 names of this key live)"
        self.assertEqual(uncounted(dead.format("a", 4)), uncounted(dead.format("a", 5)))
        self.assertNotEqual(uncounted(dead.format("a", 4)), uncounted(dead.format("b", 4)))  # another name is another finding

    def row(self) -> str:
        return next(f for f in sorted(self.map.shared) if "/assumptions/" in f and "|" in (self.t.root / f).read_text())

    def test_the_unchanged_tree_is_compared_by_the_kind_of_rule(self):
        """A control's findings are compared with those of the unchanged tree of the same kind of rule. Where that kind was not made ready, it is linted when a finding of it comes: the answer is that of the run of every rule."""
        whole = frozenset(lint_harness.findings(Tree(pristine(), copy=False).vla_run().stdout, warnings=True))
        by_kind = {k: [e for e in whole if lint_harness.kinds().get(rule_of(e)) == k] for k in ("forbid_type_pattern", "attributes")}
        self.assertTrue(all(by_kind.values()), "the unchanged tree has no finding of these: this control shows nothing")
        with tempfile.TemporaryDirectory() as d, mock.patch.multiple(lint_harness, _PRISTINE_ALL=[], _WHOLE_BEGUN=[], _shared_dir=lambda: Path(d)):
            for kind, lines in by_kind.items():
                new = lint_harness.Unchanged()
                self.assertEqual([e for e in lines if e not in new], [])
                self.assertEqual(new.lines[kind], frozenset(lines))
                planted = lines[0].replace(": ", ": planted ", 1)
                self.assertNotIn(planted, new)
                self.assertEqual(({planted, lines[0]} - new, {planted, lines[0]} & new), ({planted}, {lines[0]}))
                self.assertEqual((set(new.lines), lint_harness._PRISTINE_ALL), ({kind}, []))  # no other rule was run for it
            other = next(k for k in by_kind if k != kind)
            self.assertEqual([e for e in by_kind[other] if e not in new], [])  # the second that nobody foresaw: all at once
            self.assertEqual(lint_harness._PRISTINE_ALL, [whole])

    def test_a_missing_file_is_no_finding_and_a_plant_is(self):
        """A part lacks files the rules name, so verus-lint reports entries of theirs that keep out nothing: those are
        left out, by what the unchanged part reports, and the planted fault beside them is not."""
        self.t.append(STATE, "pub struct PlantedId(pub u32);\n")
        part = self.t.part(())
        noise = part_noise(part, ())
        self.assertTrue(noise, "the unchanged part reports nothing of its own: this control shows nothing")
        self.assertFalse(noise & pristine_all())
        new = [e for e in self.t.vla(warnings=True) if e not in pristine_all()]
        self.assertEqual({rule_of(e) for e in new}, {"newtypes-at-home"}, "\n".join(new))
        # The same plant judged on the whole tree gives the same line. That run asks this rule alone: every rule judged the plant above, on
        # the part, and all rules on the whole tree cost most of this test's time.
        self.t.whole = True
        rules = siblings("newtypes-at-home")
        self.assertTrue(rules, "every rule would run")
        self.assertIsNone(self.t.part(rules))
        self.assertEqual([e for e in self.t.vla(warnings=True, rules=rules) if e not in pristine_all()], new)
        print(f"  [{self._testMethodName}] rejected as expected: {new[0]}")
