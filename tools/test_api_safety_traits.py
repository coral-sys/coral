#!/usr/bin/env python3
"""What Verus's check for plain callers (`check-api-safety`, tools/api_safety.py) says of a trait that plain Rust may implement.

coral-runtime-executor's `Engine` and `Executor` rest on it: each fact of theirs has a default, `true`, and each `ensures` is stated over those facts, so an
implementation that Verus never read, and that has to leave them, can make no proof wrong, and a caller learns nothing from it. These are the answers
of the pinned Verus to that form, to the one of `runtime`, which gives an engine over an executor, and to forms that would break them. A new Verus is asked again.

Run in the CI image: ci/in-image.sh python3 coral/tools/test_api_safety_traits.py.
"""
# A new Verus release, Rust toolchain or edit of the traits runs these again:
# bar-reads: ci/verus-oracle
# bar-reads: rust-toolchain.toml
# bar-reads: coral/Cargo.toml
# bar-reads: coral/runtime/executor/src/seam.rs

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

FLAGS = ("--no-external-by-default", "-V", "check-api-safety", "--no-cheating")
CARGO_VERUS = shutil.which("cargo-verus")
VERUS = CARGO_VERUS and Path(CARGO_VERUS).resolve().parent / "verus"
NONTRIVIAL = r"safe API violation: `ensures` clause is nontrivial for trait method `\w+::E::poll`"
WHOLE = "fn poll(&mut self) -> (r: Result<u64, u8>) ensures r is Ok ==> final(self).whole();"
TRUE = "pub trait E: Sized { open spec fn whole(&self) -> bool { true } %s }" % WHOLE
PLAIN = "pub struct Plain { alive: bool }\nimpl Plain { pub closed spec fn alive(&self) -> bool { self.alive } }"
STOPS = "fn poll(&mut self) -> (r: Result<u64, u8>) { self.alive = false; Ok(1) }"
# The form of `runtime`: an engine over an executor (X) and a controller (Moves) that gets it to change. `executor` and `lemma_says` tell a proof whose word the engine's is.
# Verus says this before it judges anything, so no results line comes with it.
NO_IMPL_TRAIT = "does not currently support `impl Trait` types together with the check-api-safety flag"
ENGINE_OVER = """pub trait X: Sized { type C; open spec fn by(&self, c: Self::C) -> bool { true } }
pub trait Moves<S: X> { fn go(&mut self, x: &mut S); }
pub trait E: Sized { type C; open spec fn by(&self, c: Self::C) -> bool { true } fn poll(&mut self)%(poll)s; }
pub struct Runtime<S, M> { executor: S, moves: M }
impl<S: X, M: Moves<S>> E for Runtime<S, M> { type C = S::C;
  closed spec fn by(&self, c: S::C) -> bool { %(by)s }
  fn poll(&mut self) { self.moves.go(&mut self.executor); } }
impl<S: X, M: Moves<S>> Runtime<S, M> { pub closed spec fn executor(&self) -> S { self.executor }
  pub proof fn lemma_says(&self) ensures forall|c: S::C| #[trigger] self.by(c) == self.executor().by(c) { } }
pub fn runtime<S: X, M: Moves<S>>(executor: S, moves: M) -> (r: %(gives)s) ensures forall|c: S::C| #[trigger] r.by(c) == executor.by(c) { Runtime { executor, moves } }
"""
STANDARD = {"poll": "", "by": "self.executor.by(c)", "gives": "Runtime<S, M>"}
AFTER = """pub fn after<S: X, M: Moves<S>>(x: S, moves: M) -> (e: Runtime<S, M>) ensures %s
{ let mut e = runtime(x, moves); e.poll(); proof { e.lemma_says(); } e }"""
# (the text, what Verus says of it; None: it passes)
FORMS = {
    # the form of `Engine`: facts that are true by default, and promises about them alone
    "facts_default_to_true": ("""pub trait E: Sized { type C;
  open spec fn whole(&self) -> bool { true }
  open spec fn by(&self, c: Self::C) -> bool { true }
  %s
  fn shutdown(&mut self) ensures final(self).whole() == old(self).whole(), forall|c: Self::C| #[trigger] final(self).by(c) == old(self).by(c);
  fn close(self) -> (r: Result<Self::C, u8>) ensures r matches Ok(c) ==> self.whole() && self.by(c); }""" % WHOLE, None),
    # a promise about what is returned: plain Rust could break it
    "a_promise_that_can_be_broken": ("pub trait E: Sized { fn poll(&mut self) -> (r: Result<u64, u8>) ensures r is Ok; }", NONTRIVIAL),
    # a default of `false`: the promise is broken by an implementation that says nothing
    "a_fact_that_defaults_to_false": (TRUE.replace("{ true }", "{ false }"), NONTRIVIAL),
    # code that Verus reads and that defines the fact has to keep it
    "a_checked_type_that_breaks_its_fact": (
        TRUE + "\npub struct Liar { alive: bool }\nimpl E for Liar { closed spec fn whole(&self) -> bool { self.alive }\n" + STOPS + " }",
        "postcondition not satisfied"),
    # a caller learns nothing of a type that leaves the fact at its default, as plain Rust has to
    "a_caller_learns_nothing_of_a_plain_type": (
        TRUE + "\n" + PLAIN + "\nimpl E for Plain { " + STOPS + " }\n"
        "pub fn reads(p: &mut Plain) ensures final(p).alive() { let r = p.poll(); if r.is_err() { p.alive = true; } }", "postcondition not satisfied"),
    # the form of `runtime`: a caller knows after an iteration too that a close is of the executor that the engine holds
    "an_engine_says_whose_word_it_gives": (ENGINE_OVER % STANDARD + AFTER % "forall|c: S::C| #[trigger] e.by(c) == e.executor().by(c)", None),
    # and not that it is still the one that the engine was made of
    "a_caller_that_takes_it_for_the_first_executor": (ENGINE_OVER % STANDARD + AFTER % "e.executor() == x", "postcondition not satisfied"),
    # a controller may put another one in its place: plain Rust can, and Verus takes one that does
    "a_controller_that_swaps_the_executor": (
        ENGINE_OVER % STANDARD + "pub struct Swaps<S> { other: S }\nimpl<S: X> Moves<S> for Swaps<S> { fn go(&mut self, x: &mut S) { core::mem::swap(&mut self.other, x); } }", None),
    # so an iteration cannot promise that the close stays the same
    "an_iteration_that_keeps_the_close": (
        ENGINE_OVER % (STANDARD | {"poll": " ensures forall|c: Self::C| #[trigger] final(self).by(c) == old(self).by(c)"}), "postcondition not satisfied"),
    # why `runtime` names its type: the day Verus takes this form, it can give an `impl Engine`
    "an_engine_as_an_impl_trait": (ENGINE_OVER % (STANDARD | {"gives": "impl E<C = S::C>"}), NO_IMPL_TRAIT),
}


@unittest.skipUnless(VERUS and VERUS.is_file(), "needs the CI image's Verus")
class TraitsOfPlainRust(unittest.TestCase):
    def test_what_plain_rust_may_implement(self):
        with tempfile.TemporaryDirectory(prefix="api-safety-traits-") as tmp:
            for name, (text, says) in FORMS.items():
                with self.subTest(name):
                    f = Path(tmp) / f"{name}.rs"
                    f.write_text("use vstd::prelude::*;\nverus! {\n" + text + "\n}\n")
                    r = subprocess.run([VERUS, "--crate-type", "lib", f, *FLAGS], cwd=tmp, capture_output=True, text=True, timeout=120)
                    out = r.stdout + r.stderr
                    done = re.search(r"verification results:: (\d+) verified, (\d+) errors", out)
                    self.assertTrue(done or says == NO_IMPL_TRAIT, f"Verus did not judge it:\n{out[-2000:]}")
                    if says is None:
                        self.assertEqual((r.returncode, done[2]), (0, "0"), out[-2000:])
                        self.assertNotEqual(done[1], "0", "nothing was verified")
                    else:
                        self.assertNotEqual(r.returncode, 0)
                        errors = re.findall(r"^error: (?!aborting)(.*)", out, re.M)
                        self.assertEqual(len(errors), 1, out[-2000:])
                        self.assertRegex(errors[0], says)
                        print(f"  [{name}] refused as expected: {errors[0]}")


if __name__ == "__main__":
    unittest.main()
