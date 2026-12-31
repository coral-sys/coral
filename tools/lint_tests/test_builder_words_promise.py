"""Lint controls: class BuilderWordsPromise (run by tools/test_lint.py; shared harness in lint_harness.py). A public word that takes or
gives a contract's Builder says what it leaves there: config/lint-rules/builder-words-promise.toml."""

from __future__ import annotations

from lint_harness import Base, crate_path, siblings

RULE = "builder-words-promise"
BUFFER = crate_path("coral-plan-contract-builders", "src/buffer.rs")
NONE = "has no `ensures`"
# Each word that promises too little: its text, and words of the refusal.
REFUSED = [
    ("pub fn planted(b: &mut Builder) -> (r: u64) { 1 }", NONE),
    ("pub fn planted(b: &Builder) -> (r: u64) { 1 }", NONE),
    ("pub fn planted() -> (r: Option<Builder>) { None }", NONE),
    ("impl Buf { pub fn planted(self, b: &mut Builder) -> (r: Buf) { self } }", NONE),
    ("pub trait Planted: Sized { fn planted(self, b: &mut Builder); }", NONE),
    ("pub fn planted(b: &mut Builder) -> (r: u64) ensures r == 1 { 1 }", "may write `b`"),
]


class BuilderWordsPromise(Base):
    def planted(self, text: str) -> list[str]:
        self.t.append(BUFFER, f"verus! {{ {text} }}\n")
        return [e for e in self.new_findings(rules=siblings(RULE)) if "planted" in e]

    def test_a_word_that_promises_too_little_is_refused(self):
        for text, why in self.cases(REFUSED):
            with self.subTest(text):
                found = self.planted(text)
                self.assertEqual(len(found), 1, "\n".join(found))
                self.assertTrue(found[0].startswith(f"error[{RULE}]") and why in found[0], found[0])

    def test_a_word_outside_verus_is_refused(self):
        self.t.append(BUFFER, "pub fn planted(b: &mut Builder) {}\n")
        found = [e for e in self.new_findings(rules=siblings(RULE)) if "planted" in e]
        self.assertTrue(len(found) == 1 and "stands outside `verus!`" in found[0], "\n".join(found))

    def test_a_word_that_says_what_it_leaves_passes(self):
        for text in self.cases([
            "pub fn planted(b: &mut Builder) -> (r: u64) ensures *final(b) == *old(b), r == 1 { 1 }",
            "pub(crate) fn planted(b: &mut Builder) {}",
            "pub fn planted(n: u64) -> (r: u64) { n }",
        ]):
            with self.subTest(text):
                self.assertEqual(self.planted(text), [])
