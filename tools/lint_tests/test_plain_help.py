"""Lint controls: class PlainHelp (run by tools/test_lint.py; shared harness in lint_harness.py): plain Rust may implement a trait that checked code asks
for help only while that trait promises nothing (config/lint-rules/plain-help.toml)."""

from __future__ import annotations

import re

from lint_harness import Base, crate_path, said_by

RULES = ("ghost-trait-impls", "plain-help")
WATCH = crate_path("coral-backend-compiled", "src/own/watch.rs")
STOPPED = crate_path("coral-backend-compiled", "src/seam/stopped.rs")
TEXTS = crate_path("coral-backend-compiled", "src/seam/stopped/texts.rs")
PLAIN = crate_path("coral-backend-pjrt", "src/plain.rs")
VENDOR = crate_path("coral-device-tpu-vendor", "src/lib.rs")
# The trait, its file, the file of its impl in plain Rust, one of its methods.
HELP = (("Watch", WATCH, WATCH, "fn left(&self, then: &Self::Moment) -> Duration;"),
        ("OperatorWords", STOPPED, TEXTS, "fn kept(why: &CallStopped) -> &'static str;"),
        ("PlainHelp", PLAIN, PLAIN, "fn left(limit: Duration, since: &Self::Moment) -> Duration;"),
        ("PlainParts", VENDOR, VENDOR, "fn limits(step_limit_secs: u32) -> OwnerLimits;"))
# What one of these files hands on that is no trait: its line, the file that makes the names, and the words by which it makes them.
HANDED_ON = {VENDOR: ("pub use coral_backend_compiled::seam::{HostHolds, HOST_HOLDS};", crate_path("coral-backend-compiled", "src/seam/memory/early.rs"),
                      ("pub struct HostHolds {", "pub const HOST_HOLDS: HostHolds "))}
# A trait with a contract, of a crate that both use.
PROMISES = "pub struct Planted;\nimpl coral_backend_compiled_driver::ProgramDriver for Planted {\n    fn close(&mut self) { }\n}\n"


class PlainHelp(Base):
    def found(self) -> list[str]:
        return [e for e in self.t.vla(rules=("ghost_trait_impl",)) if any(f"[{r}]" in e for r in RULES)]

    def test_the_help_as_it_is_passes(self):
        for _, _, at, _ in HELP:
            self.t.append(at, "// planted: a control reads the crates that it changes\n")
        self.assertEqual([e for e in self.found() if any(at in e for _, _, at, _ in HELP)], [])

    def test_help_that_promises_is_not_plain_rusts_any_more(self):
        for name, home, at, method in self.cases(HELP):
            with self.subTest(name):
                head, _, given = method.removesuffix(";").rpartition(" -> ")
                self.t.edit(home, method, f"{head} -> (r: {given})\n        ensures\n            true,\n    ;")
                if at != home:
                    self.t.append(at, "// planted: a control reads the crates that it changes\n")
                errs = [e for e in self.found() if f"{at}:" in e]
                self.assertEqual(len(errs), 1, "\n".join(errs))
                self.assertIn("[plain-help]", errs[0])
                self.assertIn(f"impl {name} for", errs[0])

    def test_a_promise_is_not_kept_in_these_files(self):
        for name, _, at, _ in self.cases(HELP):
            with self.subTest(name):
                self.t.append(at, PROMISES)
                errs = [e for e in self.found() if "for Planted" in e]
                self.assertEqual(len(errs), 1, "\n".join(errs))
                self.assertIn("[plain-help]", errs[0])

    def test_the_help_says_nothing_to_a_proof(self):
        """The rule sees no ghost function that has a body of its own, so the traits are read here."""
        for name, home, _, method in HELP:
            self.t.there(home)
            source = (self.t.root / home).read_text()
            self.assertIn(method, source, f"the row of `{name}` names a text that its file has not, so nothing would be planted")
            self.assertEqual(said_by(source, name), [], f"`{name}` tells a proof something: then plain Rust may not implement it (plain-help.toml)")
            for planted in ("open spec fn planted(&self) -> bool { true }", "proof fn planted(&self) { }", "fn planted(&self, x: Ghost<int>);"):
                self.assertEqual(len(said_by(source.replace(method, f"{method}\n    {planted}"), name)), 1, planted)

    def test_these_files_hand_no_trait_on(self):
        """A renaming import is refused in every file but those let out, so they re-export nothing."""
        reexports = lambda text: re.findall(r"\bpub(?:\([^)]*\))?\s+use\b", re.sub(r"//[^\n]*", "", text))  # noqa: E731
        for _, _, at, _ in HELP:
            self.t.there(at)
            source = (self.t.root / at).read_text()
            if at in HANDED_ON:
                line, made, words = HANDED_ON[at]
                self.t.there(made)
                self.assertEqual([source.count(line), *((self.t.root / made).read_text().count(w) for w in words)], [1] * (1 + len(words)), at)
                source = source.replace(line, "")
            self.assertEqual(reexports(source), [], at)
            self.assertEqual(len(reexports(source + "pub(crate) use coral_backend_compiled_driver::ProgramDriver as Planted;\n")), 1)
