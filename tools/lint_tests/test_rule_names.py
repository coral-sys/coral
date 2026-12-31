"""Lint controls: class RuleNames (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import RULE_FILES, STATE, Base

RULE = "rule-names"
ENSURES = f"{RULE_FILES}trusted-ensures.toml"
MARKERS = f"{RULE_FILES}tcb-markers.toml"


class RuleNames(Base):
    """config/lint-rules/rule-names.toml: a rule names what the tree has. A control edits a rule file, so it reads the whole
    tree; one that only takes a name away or adds one in Rust sets `whole`."""

    def test_the_rules_as_they_are_pass(self):
        self.t.whole = True
        self.t.append(STATE, "\n")
        self.assertEqual([e for e in self.t.vla(warnings=True, rules=(RULE,)) if f"[{RULE}]" in e], [])

    def test_one_dead_name_is_named(self):
        self.t.edit(ENSURES, '"serve_holds", ', '"serve_holds", "planted_gone", ')
        self.only_vla(RULE, "`trusted-ensures`: `forbid` names `planted_gone`, which no item defines")

    def test_a_rule_with_only_dead_names_guards_nothing(self):
        self.t.write(ENSURES, '[ast.rules.trusted-ensures]\nkind = "forbid_path_in_external_body_ensures"\n'
                              'forbid = ["planted_gone", "planted_lost"]\n')
        self.only_vla(RULE, "0 of 2 names of this key live, so the rule guards nothing with this key")

    def test_a_deleted_item_is_missed_by_the_rule_that_names_it(self):
        # The way both lists died: the code moves on, and no rule file changes.
        self.t.whole = True
        self.t.edit(self.home("spec fn e2e_serving"), "spec fn e2e_serving", "spec fn planted_renamed")
        self.only_vla(RULE, "names `e2e_serving`, which no item defines")

    def home(self, text: str) -> str:
        found = [p for p in sorted(self.t.root.glob("runtime/**/src/**/*.rs")) if text in p.read_text()]
        self.assertEqual(len(found), 1, f"{text!r} is defined in {found}")
        return found[0].relative_to(self.t.root).as_posix()

    def test_a_name_that_must_stay_absent_is_refused_when_it_appears(self):
        # `accept_recursive_types` is on tcb-markers' `absent` list; with nothing defining it the tree passes (above).
        self.t.whole = True
        self.t.append(STATE, "fn accept_recursive_types() {}\n")
        self.only_vla(RULE, "`tcb-markers`: `accept_recursive_types` must stay absent")

    def test_an_absent_entry_nobody_uses_is_refused(self):
        self.t.edit(MARKERS, 'absent = [', 'absent = ["planted_unused", ')
        self.only_vla(RULE, "names `planted_unused`, which the instance does not use")
