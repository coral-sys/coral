"""Lint controls: class PlantedCfg (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

from lint_harness import Base, crate_path, siblings

LIB = crate_path("coral-collections", "src/lib.rs")
TEST = crate_path("coral-collections", "tests/planted_cfg.rs")
RULE = "planted-cfg"


class PlantedCfg(Base):
    """config/lint-rules/planted-cfg.toml: a planted control is a file, so no source file says the cfg `coral_mut`."""

    def test_the_word_is_refused_in_each_form(self):
        # Negative controls: the form that a control in the source had, negated, beside another word, and bare. (`cfg!` is refused by cfg-select too.)
        one = 'all(feature = "mutant", coral_mut = "mut-x")'
        for code in self.cases((f"#[cfg({one})]\nfn planted_here() {{}}", f"#[cfg(not({one}))]\nfn planted_here() {{}}", "#[cfg_attr(coral_mut, inline)]\nfn planted_here() {}",
                                "#[cfg(coral_mut)]\nfn planted_here() {}")):
            with self.subTest(code=code):
                self.t.append(LIB, f"\n{code}\n")
                self.only_vla(RULE, "coral_mut")

    def test_a_test_file_is_read_too(self):  # negative control
        self.t.write(TEST, '#[cfg(coral_mut = "mut-x")]\n#[test]\nfn planted_here() {}\n')
        self.only_vla(RULE, "coral_mut")

    def test_another_word_passes(self):
        self.t.append(LIB, '\n#[cfg(feature = "mutant")]\nfn planted_here() {}\n')
        self.assertEqual([e for e in self.t.vla(rules=siblings(RULE)) if f"[{RULE}]" in e], [])
