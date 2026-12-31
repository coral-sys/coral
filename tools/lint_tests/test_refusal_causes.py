"""Lint controls: class RefusalCauses (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path

RULE = "refusal-causes-asserted"
LIB = crate_path("coral-plan-verifier", "src/lib.rs")
CAUSE = 'pub const PLANTED_CAUSE: &\'static str = "a planted cause";\n'


class RefusalCauses(Base):
    """config/lint-rules/refusal-causes-asserted.toml: each cause the plan verifier refuses with is named by a test, and a
    test asserts the whole refusal (rule and cause)."""

    def plant(self, code: str, test: str) -> None:
        self.t.append(LIB, code + "#[cfg(test)]\nmod planted_tests {\n    use super::*;\n    #[test]\n"
                      f"    fn planted() {{\n        {test}\n    }}\n}}\n")

    def test_a_cause_no_test_names_is_refused(self):  # else a cause goes untested
        self.plant(CAUSE, "assert_eq!(1, 1);")
        self.only_vla(RULE, "no test names the cause `PLANTED_CAUSE`")

    def test_a_cause_covered_only_by_is_err_is_refused(self):
        self.plant(CAUSE, "assert!(planted_check().is_err()); let _ = PLANTED_CAUSE;")
        self.only_vla(RULE, "a test asserts `.is_err()`")

    def test_a_negated_bool_helper_is_refused(self):  # it passes on any refusal, whatever its cause
        self.plant("", "let table = |d: u8| planted_check(d).is_ok(); assert!(table(1)); assert!(!table(2));")
        self.only_vla(RULE, "`table(..)`, which returns `.is_ok()`, is false")

    def test_a_refusal_read_without_its_cause_is_refused(self):
        self.plant("", "assert!(matches!(planted_check(), Err(Refusal::Failed { rule: Rule::Order, .. })));")
        self.only_vla(RULE, "`Refusal::Failed` without `cause`")

    def test_a_cause_of_a_part_may_be_named_by_a_test_of_the_entry_points(self):
        self.t.append(crate_path("coral-plan-analysis", "src/lib.rs"), CAUSE)
        self.only_vla(RULE, "no test names the cause `PLANTED_CAUSE`")
        self.plant("", "assert_eq!(planted_check(), Err(Refusal::Failed { rule: Rule::Order, cause: coral_plan_analysis::PLANTED_CAUSE, "
                   "site, values }));")
        self.clean_vla(rule=RULE)

    def test_the_whole_refusal_passes(self):
        self.plant(CAUSE, "assert_eq!(planted_check(), Err(Refusal::Failed { rule: Rule::Order, cause: PLANTED_CAUSE, "
                   "site, values }));")
        self.clean_vla(rule=RULE)
