"""tools/claim_home.py: core/spec holds the words of the release claim and nothing else. Each red case is a good crate with one thing more, and must
be red for that thing alone. Run by tools/test_bar.py."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from bar_harness import HERE  # (puts coral/tools on the path)

import claim_home
import needs_sign

HOME, PROOFS = "coral/core/spec/", "coral/core/theorems/"
ROOTS = ('premises = ["verify::top::rows_ok"]\nconclusions = []\ncontracts = ["theorems::serve::theorem_serve"]\nends = []\nsign = ["coral/core/spec/"]\n'
         'beside = ["verify::pin::lemma_pinned"]\noutside = ["Some", "None", "Seq"]\n')
MANIFEST = '[package]\nname = "verify"\n\n[dependencies]\nvstd = { workspace = true }\n'
TOP = """pub open spec fn low(x: int) -> bool { x > 0 }
pub open spec fn middle(x: int) -> bool { low(x) }
pub open spec fn rows_ok(x: int) -> bool { middle(x) }
pub open spec fn served(x: int) -> bool { x > 1 }"""
PIN = """pub struct Pin { hidden: int }
pub closed spec fn pinned(p: Pin) -> bool { p.hidden > 0 }
pub proof fn lemma_pinned(p: Pin)
    ensures
        pinned(p) ==> pinned(p),
{
}"""
SERVE = """pub proof fn theorem_serve(x: int, p: Pin)
    requires
        pinned(p),
    ensures
        served(x) ==> served(x),
{
}"""


def rs(body: str, before: str = "") -> str:
    return f"use vstd::prelude::*;\n{before}\nverus! {{\n\n{body}\n\n}} // verus!\n"


GOOD = {needs_sign.ROOTS_FILE: ROOTS, HOME + "Cargo.toml": MANIFEST, HOME + "README.md": "# verify\n", HOME + "src/lib.rs": "pub mod pin;\npub mod top;\n",
        HOME + "src/top.rs": rs(TOP), HOME + "src/pin.rs": rs(PIN), PROOFS + "Cargo.toml": '[package]\nname = "theorems"\n\n[dependencies]\nverify = { path = "../spec" }\n',
        PROOFS + "src/lib.rs": "pub mod serve;\n", PROOFS + "src/serve.rs": rs(SERVE, "use verify::pin::{pinned, Pin};\nuse verify::top::served;")}


class WhenItRuns(unittest.TestCase):
    def test_a_change_that_the_claim_may_read_runs_it(self):
        """lint.sh leaves the step out where nothing changed that the claim reads: the line itself, run on a small repository."""
        line = next(x for x in (HERE / "lint.sh").read_text().splitlines() if x.startswith("if ") and "claim_home.py" in x).removeprefix("if ").removesuffix("; then")
        d = Path(tempfile.mkdtemp(prefix="claim-home-when."))
        self.addCleanup(shutil.rmtree, d)
        git = ["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "-q", str(d)], check=True)
        (d / "coral").mkdir()
        for f, left_out in (("docs/a.md", True), ("trust/assumptions/a.md", False), ("tests/fx/src/lib.rs", True), *((f"{top}/fx/src/lib.rs", False) for top in ("core", "std", "engines", "support", "graph", "plan", "runtime", "server"))):
            subprocess.run([*git, "commit", "-qm", "before", "--allow-empty"], check=True)
            (d / "coral" / f).parent.mkdir(parents=True, exist_ok=True)
            (d / "coral" / f).write_text("x\n")
            subprocess.run([*git, "add", "-A"], check=True)
            subprocess.run([*git, "commit", "-qm", "after"], check=True)
            with self.subTest(f):
                self.assertEqual(subprocess.run(["bash", "-c", line], env={**os.environ, "ws": str(d / "coral"), "base": "HEAD^"}).returncode == 0, left_out)


class ClaimHome(unittest.TestCase):
    def judged(self, more: dict[str, str], link: dict[str, str] | None = None) -> tuple[list[claim_home.Finding], str]:
        d = Path(tempfile.mkdtemp(prefix="claim-home."))
        self.addCleanup(shutil.rmtree, d)
        for rel, text in {**GOOD, **more}.items():
            (d / rel).parent.mkdir(parents=True, exist_ok=True)
            (d / rel).write_text(text)
        for rel, to in (link or {}).items():
            (d / rel).symlink_to(to)
        git = ["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "c"]):
            subprocess.run([*git, *args], check=True, capture_output=True)
        return claim_home.judge(d / ".git", "HEAD")

    def red(self, more: dict[str, str], *want: tuple[str, str], link: dict[str, str] | None = None) -> list[claim_home.Finding]:
        """The findings are `want`, each (kind, what it names), and no other."""
        found = self.judged(more, link=link)[0]
        self.assertEqual(sorted({(f.kind, f.item) for f in found}), sorted(want), found)
        return found

    def each_red(self, want: tuple[str, str], *texts: str) -> None:
        """Each text at the end of top.rs is red for `want` alone."""
        for text in texts:
            with self.subTest(text):
                self.red(self.top(text), want)

    def top(self, more: str) -> dict[str, str]:
        return {HOME + "src/top.rs": rs(f"{TOP}\n{more}")}

    def test_control_the_claims_words_alone_are_green(self):
        """With a definition that is read through two others, one that only a contract of another crate reads, and the listed lemma."""
        found, counts = self.judged({})
        self.assertEqual(found, [])
        self.assertIn("6 definitions in 3 files, 6 read by the claim", counts)

    def test_a_lemma(self):
        found = self.red(self.top("pub proof fn lemma_low(x: int)\n    ensures\n        low(x) ==> x > 0,\n{\n}"), ("proof", "verify::top::lemma_low"))
        self.assertEqual(found[0].at, f"{HOME}src/top.rs:9")
        self.red(self.top("broadcast proof fn lemma_low(x: int)\n    ensures\n        #[trigger] low(x) ==> x > 0,\n{\n}"), ("proof", "verify::top::lemma_low"))

    def test_an_axiom_and_a_broadcast_lemma(self):
        self.red(self.top("pub axiom fn axiom_low(x: int)\n    ensures\n        low(x),\n;"), ("proof", "verify::top::axiom_low"))
        self.red(self.top("pub broadcast proof fn lemma_low(x: int)\n    ensures\n        #[trigger] low(x) ==> x > 0,\n{\n}"), ("proof", "verify::top::lemma_low"))

    def test_a_fn_that_runs(self):
        self.red(self.top("pub fn run(x: u64) -> u64 {\n    x\n}"), ("runs", "verify::top::run"))
        self.red(self.top("pub const fn run(x: u64) -> u64 {\n    x\n}"), ("runs", "verify::top::run"))

    def test_a_fn_is_found_wherever_it_stands(self):
        """After an attribute on its line, in a block of one line, in a module, with its words on two lines."""
        self.each_red(("runs", "verify::top::run"), "#[inline] pub fn run() {}", "impl Pin { pub fn run(&self) -> u64 { 0 } }", "mod inner { pub fn run() {} }", "pub(in crate::spec) fn run() {}",
                      "pub\nfn run() {}")
        self.each_red(("proof", "verify::top::lemma_x"), "#[allow(unused)] pub axiom fn lemma_x();", "mod inner { pub proof fn lemma_x() {} }", "pub proof\nfn lemma_x() {}")
        self.red({HOME + "src/top.rs": rs(TOP.replace("{ x > 0 }", "{ proof fn lemma_x() {} x > 0 }", 1))}, ("not read", ""), ("proof", "verify::top::lemma_x"))
        self.red({HOME + "src/top.rs": rs(TOP.replace("{ x > 0 }", "{ fn run() -> u64 { 0 } x > 0 }", 1))}, ("not read", ""), ("runs", "verify::top::run"))
        for item in ("pub const RUN: fn(u64) -> u64 = |x| x + 1;", "pub type Run = fn (u64) -> u64;", "pub struct Holds { pub f: fn(u64) -> u64 }"):
            with self.subTest(item):
                self.assertIn(("runs", "verify::top::fn"), {(f.kind, f.item) for f in self.judged(self.top(item))[0]})
        self.assertEqual(self.judged({HOME + "src/top.rs": rs(TOP.replace("pub open spec fn low", "pub open spec\nfn low"))})[0], [], "control: a spec fn on two lines")
        self.assertEqual(self.judged({HOME + "src/top.rs": rs(TOP.replace("low(x: int) -> bool { x > 0 }", 'low(x: int) -> bool { let f: spec_fn(int) -> bool = |y: int| y > 0; let s = "proof fn a, fn b"; f(x) }'))})[0], [],
                         "control: a spec closure, and words in a text")

    def test_what_the_reader_does_not_know(self):
        """A type or a constant inside a definition that the claim reads: the reader sees its text and not that it defines something."""
        for item in ("struct Inner { x: int }", "const INNER: u64 = 1;"):
            with self.subTest(item):
                found = self.judged({HOME + "src/top.rs": rs(TOP.replace("{ x > 0 }", f"{{ {item} x > 0 }}", 1))})[0]
                self.assertEqual({f.item.lower() for f in found if f.kind == "unread"}, {"verify::top::inner"}, found)

    def test_a_definition_that_nothing_reads(self):
        self.red(self.top("pub open spec fn idle(x: int) -> bool { x > 2 }"), ("unread", "verify::top::idle"))
        self.red(self.top("pub struct Idle { pub x: int }"), ("unread", "verify::top::Idle"))

    def test_a_definition_that_only_an_unread_one_reads(self):
        self.red(self.top("pub open spec fn idle(x: int) -> bool { idler(x) }\npub open spec fn idler(x: int) -> bool { x > 2 }"),
                 ("unread", "verify::top::idle"), ("unread", "verify::top::idler"))

    def test_a_definition_that_only_a_lemma_elsewhere_names(self):
        lemma = "pub proof fn lemma_idle(x: int)\n    ensures\n        idle(x) ==> x > 2,\n{\n}"
        self.red({**self.top("pub open spec fn idle(x: int) -> bool { x > 2 }"),
                  PROOFS + "src/serve.rs": rs(f"{SERVE}\n{lemma}", "use verify::pin::{pinned, Pin};\nuse verify::top::{idle, served};")}, ("unread", "verify::top::idle"))

    def test_a_word_of_the_claim_that_left(self):
        """Both ways: what the claim reads and what stands in core/spec are one set. A definition that went to the proofs is red there, signed or not, and one
        that nothing reads is red here. A root's own statement may stand with the proofs, and so may a definition that only a proof names."""
        gone = "pub open spec fn served(x: int) -> bool { x > 1 }"
        left = {HOME + "src/top.rs": rs(TOP.replace(gone, "")), PROOFS + "src/serve.rs": rs(f"{SERVE}\n{gone}", "use verify::pin::{pinned, Pin};")}
        for roots in (ROOTS, ROOTS.replace('sign = ["coral/core/spec/"]', 'sign = ["coral/core/spec/", "coral/core/theorems/"]')):
            found = self.red({**left, needs_sign.ROOTS_FILE: roots}, ("elsewhere", "theorems::serve::served"))
            self.assertEqual(found[0].at, f"{PROOFS}src/serve.rs:12")
        self.assertEqual({f.kind for f in self.judged({**left, HOME + "src/top.rs": rs(TOP.replace(gone, "pub open spec fn idle(x: int) -> bool { x > 1 }"))})[0]}, {"elsewhere", "unread"})
        only = "pub open spec fn step(x: int) -> bool { x > 3 }\npub proof fn lemma_step(x: int)\n    ensures\n        step(x) ==> x > 3,\n{\n}"
        self.assertEqual(self.judged({PROOFS + "src/serve.rs": rs(f"{SERVE}\n{only}", "use verify::pin::{pinned, Pin};\nuse verify::top::served;")})[0], [], "control: a proof's own")

    def test_a_word_of_the_claim_in_another_crate_of_core(self):
        """One built on core/spec, directly or through another: red, unless the list signs it."""
        gone = "pub open spec fn served(x: int) -> bool { x > 1 }"
        for needs, more in (("verify", {}), ("mid", {"coral/core/mid/Cargo.toml": '[package]\nname = "mid"\n\n[dependencies]\nverify = { path = "../spec" }\n', "coral/core/mid/src/lib.rs": ""})):
            tree = {**more, HOME + "src/top.rs": rs(TOP.replace(gone, "")), "coral/core/far/Cargo.toml": f'[package]\nname = "far"\n\n[dependencies]\n{needs} = {{ path = "../{needs}" }}\n',
                    "coral/core/far/src/lib.rs": rs(gone), PROOFS + "Cargo.toml": '[package]\nname = "theorems"\n\n[dependencies]\nverify = { path = "../spec" }\nfar = { path = "../far" }\n',
                    PROOFS + "src/serve.rs": rs(SERVE, "use verify::pin::{pinned, Pin};\nuse far::served;")}
            with self.subTest(needs):
                self.red(tree, ("elsewhere", "far::served"))
                self.assertEqual(self.judged({**tree, needs_sign.ROOTS_FILE: ROOTS.replace('sign = [', 'sign = ["coral/core/far/", ')})[0], [], "control: signed")

    def test_the_manifest(self):
        """One dependency, one library, and no other table: a table that is not named here is red, whatever cargo makes of it."""
        math = {"coral/support/math/Cargo.toml": '[package]\nname = "math"\n', "coral/support/math/src/lib.rs": ""}
        line = 'math = { path = "../math" }\n'
        self.red({**math, HOME + "Cargo.toml": MANIFEST + line}, ("edge", "math"))
        for table in ("dev-dependencies", "dev_dependencies", "build-dependencies", "build_dependencies", "target.'cfg(unix)'.dependencies", "target.'cfg(unix)'.dev_dependencies"):
            with self.subTest(table):
                self.red({**math, HOME + "Cargo.toml": f"{MANIFEST}\n[{table}]\n{line}"}, ("edge", table.split(".")[0]))
        for how in ('{ package = "serde", version = "1" }', '"1"', '{ path = "../math" }', '{ workspace = true, features = ["alloc"] }'):
            with self.subTest(how):
                self.red({HOME + "Cargo.toml": MANIFEST.replace("{ workspace = true }", how)}, ("edge", "vstd"))
        for more, what in (('[lib]\npath = "../theorems/src/lib.rs"\n', "lib.path"), ("[lib]\nproc-macro = true\n", "lib.proc-macro"), ('[[bin]]\nname = "b"\npath = "src/top.rs"\n', "bin"),
                           ('[[test]]\nname = "t"\npath = "../theorems/src/lib.rs"\n', "test"), ("[build-dependencies]\n", "build-dependencies")):
            with self.subTest(more):
                self.red({HOME + "Cargo.toml": f"{MANIFEST}\n{more}"}, ("edge", what))
        self.red({HOME + "Cargo.toml": MANIFEST.replace("\n\n[dep", '\nbuild = "src/top.rs"\n\n[dep')}, ("edge", "package.build"))
        self.assertEqual(self.judged({HOME + "Cargo.toml": MANIFEST + '\n[lib]\nname = "verify"\npath = "src/lib.rs"\n\n[features]\nmutant = []\n\n[lints]\nworkspace = true\n'})[0], [],
                         "control: what the real one has")

    def test_what_describes_the_package(self):
        """For a registry: five keys, each the workspace's, and the licence, whose text is Coral's."""
        said = "".join(f"{key}.workspace = true\n" for key in sorted(claim_home.INHERITED))
        good = {HOME + "Cargo.toml": MANIFEST.replace("\n\n[dep", f"\n{said}\n[dep"), "coral/LICENSE": "ours\n", HOME + "LICENSE": "ours\n"}
        self.assertEqual(self.judged(good)[0], [])
        for key in sorted(claim_home.INHERITED):
            self.red({**good, HOME + "Cargo.toml": good[HOME + "Cargo.toml"].replace(f"{key}.workspace = true", f'{key} = "own"')}, ("edge", f"package.{key}"))
        self.red({**good, HOME + "Cargo.toml": good[HOME + "Cargo.toml"].replace("license.workspace = true", "license.workspace = true\ninclude.workspace = true")}, ("edge", "package.include"))
        self.red({**good, HOME + "LICENSE": "another\n"}, ("beside", HOME + "LICENSE"))
        self.red({HOME + "LICENSE": "ours\n"}, ("beside", HOME + "LICENSE"))
        self.red({**good, HOME + "src/LICENSE": "ours\n"}, ("beside", HOME + "src/LICENSE"))

    def test_text_from_outside(self):
        """A link, and a file where cargo would look for another target."""
        for path in ("build.rs", "tests/t.rs", "src/main.rs", "src/bin/b.rs"):
            with self.subTest(path):
                self.red({HOME + path: "fn main() {}\n"}, ("beside", HOME + path))
        self.red({}, ("beside", HOME + "src/far.rs"), link={HOME + "src/far.rs": "../../theorems/src/serve.rs"})

    def test_an_exception_is_by_full_name(self):
        """Another lemma beside the listed one, and one of the same last name in another module."""
        self.red({HOME + "src/pin.rs": rs(f"{PIN}\npub proof fn lemma_more(p: Pin)\n    ensures\n        pinned(p) ==> pinned(p),\n{{\n}}")}, ("proof", "verify::pin::lemma_more"))
        self.red(self.top("pub proof fn lemma_pinned(x: int)\n    ensures\n        low(x) ==> low(x),\n{\n}"), ("proof", "verify::top::lemma_pinned"))

    def test_an_exception_is_one_plain_lemma_at_the_top_of_its_module(self):
        """In the very file of the listed one: another of its name in a module or an impl, twice, and the lemma itself in another form."""
        name, gone = ("proof", "verify::pin::lemma_pinned"), ("not read", "verify::pin::lemma_pinned")
        for more in ("mod inner { pub proof fn lemma_pinned() {} }", "impl Pin { pub proof fn lemma_pinned(&self) {} }", "pub proof fn lemma_pinned() {}"):
            with self.subTest(more):
                self.red({HOME + "src/pin.rs": rs(f"{PIN}\n{more}")}, name)
                if "{ pub" in more:
                    self.red({HOME + "src/pin.rs": rs(PIN.split("pub proof fn")[0] + more)}, name, gone)
        for form in ("pub broadcast proof fn", "pub(crate) proof fn", "proof fn", "pub axiom fn"):
            with self.subTest(form):
                self.red({HOME + "src/pin.rs": rs(PIN.replace("pub proof fn", form))}, name, gone)

    def test_an_exception_that_is_gone(self):
        self.red({HOME + "src/pin.rs": rs(PIN.split("pub proof fn")[0])}, ("not read", "verify::pin::lemma_pinned"))

    def test_what_lies_beside_the_words(self):
        self.red({HOME + "NOTES.md": "x\n"}, ("beside", HOME + "NOTES.md"))

    def test_a_condition_of_the_build(self):
        """Every one but whether Verus reads the text: a test, a feature, a planted control, the switch of the guard, a target, and a word that is no `cfg`. On a definition,
        in one that the claim reads, on a module, with a comment that names one beside it."""
        line = lambda condition: f"#[cfg({condition})]"  # noqa: E731
        for condition in ("test", "\n    test\n", "any(test, unix)", "not(test)", 'feature = "mutant"', 'all(feature = "mutant", coral_mut = "mut-x")', 'not(all(feature = "mutant", coral_mut = "mut-x"))',
                          "coral_mutant_check", "not(coral_mutant_check)", "debug_assertions", 'target_pointer_width = "64"', "all(verus_keep_ghost, unix)", "verus_keep_ghost_body"):
            said = "".join(condition.split())
            with self.subTest(condition):
                self.red({HOME + "src/top.rs": rs(TOP.replace("{ x > 0 }", f"{{\n    {line(condition)}\n    let a = true;\n    x > 0 }}", 1))}, ("build", said))
                self.assertIn(("build", said), {(f.kind, f.item) for f in self.judged({HOME + "src/lib.rs": f"pub mod pin;\npub mod top;\n{line(condition)}\nmod secret {{\n}}\n"})[0]})
        self.red({HOME + "src/lib.rs": "pub mod pin;\n#[cfg_attr(test, allow(unused))]\npub mod top;\n"}, ("build", "test"))
        self.red({HOME + "src/pin.rs": rs(PIN.replace("pub struct Pin", '#[cfg_attr(feature = "mutant", derive(Debug))]\npub struct Pin'))}, ("build", 'feature="mutant"'))
        self.red({HOME + "src/lib.rs": "pub mod pin;\n#[cfg_attr(verus_keep_ghost, cfg(test))]\npub mod top;\n"}, ("build", "test"))
        for macro in ("cfg!", "cfg !"):
            self.red({HOME + "src/top.rs": rs(TOP.replace("{ x > 0 }", f"{{ {macro}(test) || x > 0 }}", 1))}, ("build", "cfg!"))
        # A bracket or a comma in a text of the attribute hides nothing after it.
        for text in ("[", "]", "[[[[]]]]", "),", "\\\"["):
            with self.subTest(text):
                self.red({HOME + "src/lib.rs": f'pub mod pin;\n#[cfg_attr(feature = "mutant", doc = "{text}", cfg(test))]\npub mod top;\n'}, ("build", 'feature="mutant"'), ("build", "test"))
                self.red({HOME + "src/lib.rs": f'#![cfg_attr(feature = "mutant", doc = r#"{text}"#)]\npub mod pin;\npub mod top;\n'}, ("build", 'feature="mutant"'))
        self.assertEqual(self.judged({HOME + "src/top.rs": rs(TOP.replace("low(x: int)", "low(x: int, test: bool, cfg: int)").replace("low(x) }", "low(x, true, 1) }"), "#[cfg(verus_keep_ghost)]\nuse crate::pin::Pin;")
                                      + "// `#[cfg(test)]` is not here\n",
                                      HOME + "src/lib.rs": '#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, reason = "see cfg(test), [here"))]\n#[doc = "the cfg of a device"]\n'
                                                           "pub mod pin;\n#[allow(clippy::cfg_not_test)]\npub mod top;\n"})[0], [], "control: what may stand, names, and words in a text")

    def test_the_guard_of_the_library_is_one_exception(self):
        """The two lines above the `compile_error!` of lib.rs, together, once, and in that file alone."""
        guard = '#[cfg(not(coral_mutant_check))]\n#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]\n::core::compile_error!("no");\n'
        mods, both = "pub mod pin;\npub mod top;\n", (("build", "not(coral_mutant_check)"), ("build", 'all(feature="mutant",not(verus_keep_ghost))'))
        self.assertEqual(self.judged({HOME + "src/lib.rs": guard + mods})[0], [])
        self.red({HOME + "src/lib.rs": guard + guard + mods}, *both)
        self.red({HOME + "src/lib.rs": guard.replace("::core::compile_error!(\"no\");", "") + mods}, *both)
        self.red({HOME + "src/pin.rs": guard + rs(PIN)}, *both)

    def test_a_second_name(self):
        """In every form: any `pub`, a group, a rename, a private import, and one through `self::`, `crate::` or `super::`; and a name that nobody defines. The crate's own names may be
        given out."""
        mods = "pub mod pin;\npub mod top;\n"
        for use, said in (("pub use vstd::seq::Seq;", "vstd::seq::Seq"), ("pub use {vstd::seq::Seq};", "vstd::seq::Seq"), ("#[allow(unused)] pub use vstd::seq::Seq;", "vstd::seq::Seq"),
                          ("pub use {top::low, vstd::seq::{Seq}};", "vstd::seq::Seq"), ("pub use ::vstd::seq::Seq;", "vstd::seq::Seq"), ("pub use vstd::seq::*;", "vstd::seq"), ("use vstd::seq as s;\npub use s::Seq;", "s::Seq"), ("use vstd::seq as s;\npub use s::*;", "s"),
                          ("use vstd::seq::Seq;\npub use self::Seq as S;", "self::Seq"), ("use vstd::seq as s;\npub use self::s::Seq;", "self::s::Seq"), ("use vstd::seq::Seq;\npub use crate::Seq as S;", "crate::Seq"),
                          ("use vstd::seq::Seq;\npub use verify::Seq as S;", "verify::Seq"), ("use std::vec::Vec as W;\npub use W as V;", "W"), ("pub use top::nobody;", "top::nobody"),
                          ("mod inner {\n    use vstd::seq::Seq;\n    pub use self::Seq as S;\n}", "self::Seq"), ("mod inner {\n    pub use super::s::Seq;\n}\nuse vstd::seq as s;", "super::s::Seq")):
            with self.subTest(use):
                self.red({HOME + "src/lib.rs": f"{mods}{use}\n"}, ("beside", said))
        for use in ("pub use top::low;", "pub use crate::top::served;", "pub use pin::*;", "pub use self::top::{low as l, middle};", "use top as t;\npub use t::low;", "pub use verify::top;",
                    "use top::low as first;\npub use self::first as second;"):
            with self.subTest(use):
                self.assertEqual(self.judged({HOME + "src/lib.rs": f"{mods}{use}\n"})[0], [], "control: its own")

    def test_a_second_name_for_a_part_of_the_crate(self):
        """`pub(..) use` can give out what a module imports for itself, by a glob too. The crate has none, and none is taken. Nor a name for two things."""
        mods = "pub mod pin;\npub mod top;\nuse vstd::seq::Seq;\n"
        for use in ("pub(crate) use vstd::seq::Seq as S;", "pub(crate) use crate::*;", "pub(crate) use top::low;"):
            with self.subTest(use):
                self.red({HOME + "src/lib.rs": f"{mods}{use}\n"}, ("beside", use))
        both = "pub use {top::low as Both, vstd::seq::Seq as Both};"
        self.red({HOME + "src/lib.rs": f"{mods}{both}\n"}, ("beside", both), ("not read", ""))
        self.red({HOME + "src/lib.rs": mods + "pub mod inner {\n    use vstd::seq::Seq;\n    pub mod child {\n        pub(in crate::inner) use super::*;\n    }\n}\n"}, ("beside", "pub(in crate::inner) use super::*;"))

    def test_a_static(self):
        """Wherever it stands, on the first line of a file too. A `'static` is none."""
        for item in ("pub static TABLE: u64 = 1;", "pub(crate) static TABLE: u64 = 1;", "#[allow(unused)] static mut TABLE: u64 = 1;", "// x\nstatic TABLE: u64 = 1;"):
            with self.subTest(item):
                self.red({HOME + "src/lib.rs": f"{item}\npub mod pin;\npub mod top;\n"}, ("beside", "verify::TABLE"))
        self.assertEqual({f.kind for f in self.judged(self.top("pub open spec fn told(x: &'static str) -> bool { true }"))[0]}, {"unread"}, "control: a lifetime")

    def test_a_variant_by_its_name(self):
        named = "pub enum Kind { One, Two }\npub open spec fn served(x: int) -> bool { x > 1 && (exists|k: Kind| k is One) }"
        top = {HOME + "src/top.rs": rs(TOP.replace("pub open spec fn served(x: int) -> bool { x > 1 }", named))}
        self.assertEqual(self.judged({**top, HOME + "src/lib.rs": "pub mod pin;\npub mod top;\npub use top::Kind::One;\npub use top::Kind::*;\n"})[0], [])

    def test_a_claim_that_cannot_be_read_is_never_green(self):
        gone = self.judged({needs_sign.ROOTS_FILE: ROOTS.replace("verify::top::rows_ok", "verify::top::rows_right")})[0]
        self.assertIn("not read", {f.kind for f in gone})
        none = self.judged({needs_sign.ROOTS_FILE: ROOTS.replace('"verify::top::rows_ok"', "").replace('"theorems::serve::theorem_serve"', "")})[0]
        self.assertIn("not read", {f.kind for f in none})
        empty = self.judged({HOME + "src/top.rs": "", HOME + "src/pin.rs": "", needs_sign.ROOTS_FILE: ROOTS.replace("verify::top::rows_ok", "theorems::serve::rows_ok"),
                             PROOFS + "src/serve.rs": rs("pub open spec fn rows_ok(x: int) -> bool { x > 0 }\npub proof fn theorem_serve(x: int)\n    ensures\n        rows_ok(x) ==> x > 0,\n{\n}")})[0]
        self.assertIn("no definition was found in it", {f.why for f in empty})
        unknown = self.judged({HOME + "src/top.rs": rs(TOP.replace("{ x > 0 }", "{ x > 0 && nobody(x) }"))})[0]
        self.assertTrue(any("nobody" in f.why for f in unknown), unknown)

    def test_a_list_that_is_gone_or_broken_is_never_green(self):
        for name, more, word in (("no list of roots", {needs_sign.ROOTS_FILE: ""}, "is not there"), ("a row that is no TOML", {HOME + "premises/a.toml": "names = [\n"}, "premise row"),
                                 ("a row about nothing", {HOME + "premises/a.toml": "kind = 1\n"}, "premise row"),
                                 ("an end that is no contract", {needs_sign.ROOTS_FILE: ROOTS.replace("ends = []", 'ends = ["theorems::serve::theorem_gone"]')}, "theorem_gone")):
            with self.subTest(name):
                self.assertTrue(any(f.kind == "not read" and word in f.why for f in self.judged(more)[0]))

    def test_the_walk_is_the_sign_tools_over_this_tree(self):
        """What this tool calls read is what needs_sign.measure reads at the real HEAD, with one spec fn added so that measure has something to do. The commit
        is written to a repository of its own, which borrows this one's objects."""
        git = lambda *a, **k: subprocess.run(["git", *a], check=True, capture_output=True, text=True, cwd=HERE, **k).stdout.strip()  # noqa: E731
        d = Path(tempfile.mkdtemp(prefix="claim-home."))
        self.addCleanup(shutil.rmtree, d)
        git("init", "-q", "--bare", str(d))
        (d / "objects/info/alternates").write_text(git("rev-parse", "--path-format=absolute", "--git-path", "objects") + "\n")
        head, at = git("rev-parse", "HEAD"), HOME + "src/lib.rs"
        env = {**os.environ, "GIT_DIR": str(d), "GIT_INDEX_FILE": str(d / "index"), **{f"GIT_{who}_{k}": "t" for who in ("AUTHOR", "COMMITTER") for k in ("NAME", "EMAIL")}}
        text = git("show", f"{head}:{at}", env=env) + "\nverus! {\npub open spec fn one_more(x: int) -> bool { x > 0 }\n}\n"
        blob = git("hash-object", "-w", "--stdin", input=text, env=env)
        git("read-tree", head, env=env)
        git("update-index", "--cacheinfo", f"100644,{blob},{at}", env=env)
        new = git("commit-tree", git("write-tree", env=env), "-p", head, "-m", "t", env=env)
        said = needs_sign.measure(d, head, new)[2]
        self.assertIn(f"read {len(claim_home.read_by_the_claim(d, new).read)} definitions", said)

    def test_the_walk_is_the_sign_tools(self):
        """What this tool calls read is what needs_sign.measure reads, over the same small tree."""
        d = Path(tempfile.mkdtemp(prefix="claim-home."))
        self.addCleanup(shutil.rmtree, d)
        git = ["git", "-C", str(d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run([*git, "init", "-q"], check=True)
        for text in (TOP, TOP.replace("x > 0", "x > 4")):
            for rel, body in {**GOOD, HOME + "src/top.rs": rs(text)}.items():
                (d / rel).parent.mkdir(parents=True, exist_ok=True)
                (d / rel).write_text(body)
            subprocess.run([*git, "add", "-A"], check=True)
            subprocess.run([*git, "commit", "-qm", "c"], check=True)
        said = needs_sign.measure(d / ".git", "HEAD^", "HEAD")[2]
        self.assertIn(f"read {len(claim_home.read_by_the_claim(d / '.git', 'HEAD').read)} definitions", said)
