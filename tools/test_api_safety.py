#!/usr/bin/env python3
"""Planted controls of api_safety.py: each crate below is refused for its own reason, by the real Verus and the real rustc.

Run in the CI image: ci/in-image.sh python3 coral/tools/test_api_safety.py. The crates are written to a temporary
workspace with coral's pinned vstd; Verus runs through tools/bar.sh's own cargo shim and driver wrapper, as
in the bar and in coral-main-verus.
"""
# A new Verus release, Rust toolchain or driver wrapper runs these again:
# bar-reads: ci/verus-oracle
# bar-reads: rust-toolchain.toml
# bar-reads: coral/Cargo.toml
# bar-reads: coral/tools/bar.sh

from __future__ import annotations

import contextlib
import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from concurrent import futures
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "ci")]
import api_safety as m  # noqa: E402
import main_verus_plan  # noqa: E402

SAID = " ".join(m.FLAGS)
WIRE = "#![forbid(unsafe_code)]\n#[derive(Clone, Debug)]\npub struct Request { pub words: Vec<u32>, pub most: u32 }\n"
ENGINE = """
pub fn opened(x: u8) -> (r: u8) ensures r == x { x }
pub fn needs(x: u8) requires x > 0 { }
#[verifier::external_body] pub fn believed() -> (r: u8) ensures r == 7 { 3 }
pub fn wraps() -> (r: u8) ensures r == 7 { believed() }
pub use believed as told;
pub mod inner { use super::*; pub struct Card { pub n: u8 } impl Card { #[verifier::external_body] pub fn drawn(&self) -> (r: u8) ensures r == 7 { 3 } } }
pub axiom fn granted() ensures 2 + 2 == 4;
#[verifier::external_body] pub proof fn shown() ensures 2 + 2 == 4 { }
#[verifier::assume_termination] pub fn endless() { endless() }
#[verifier::external] pub fn plain() -> u8 { 3 }
pub assume_specification [plain]() -> (r: u8) ensures r == 7;
pub trait Told { fn told(&self) -> (r: u8) ensures r == 7; }
impl Told for inner::Card { #[verifier::external_body] fn told(&self) -> (r: u8) { 3 } }
pub uninterp spec fn held(x: int) -> bool;
pub mod shelf { pub mod vstd { use crate::*; #[verifier::external_body] pub fn posed() -> (r: u8) ensures r == 7 { 3 } } }
pub closed spec fn both() -> bool { held(1) && held(2) }
macro_rules! believes { ($n:ident) => { verus! { #[verifier::external_body] pub fn $n() -> (r: u8) ensures r == 7 { 3 } } } }
believes!(made);
pub broadcast axiom fn all_held(x: int) ensures #[trigger] held(x);
pub broadcast group every { all_held }
pub trait Reads { fn read(&self) -> (r: u8) ensures r > 0; }
pub struct ClaimedStep { pub s: u64, pub t: Tracked<int> }
// A generic session, as coral-runtime-serving's: a root closes it over one choice of `T`.
pub struct Intake { n: u8 }
pub struct Closed { seen: Ghost<int> }  // close alone makes one
pub struct Served<T> { held: Option<T>, end: u8 }
impl<T> Served<T> {
    pub closed spec fn whole(&self) -> bool { self.held is Some }
    pub fn open(t: T) -> (s: Self) ensures s.whole() { Served { held: Some(t), end: 2 } }
    pub fn intake(&self) -> Intake { Intake { n: 1 } }
    pub fn needs(&self, x: u8) requires x > 0 { }
    pub fn close(self) -> (r: Result<Closed, u8>) ensures r is Ok <==> self.whole() {
        if self.held.is_some() { Ok(Closed { seen: Ghost(0) }) } else { Err(1) }
    }
    pub closed spec fn end(&self) -> u8 { self.end }
    pub open spec fn deliver_says(&self, old: &Self, r: u8) -> bool { self.whole() == old.whole() && r == self.end() }
    pub fn deliver(&mut self) -> (r: u8) ensures final(self).deliver_says(old(self), r) { self.end }
}
"""
# A root (engines/shared): closed types over the generic session of the crate below, one line a call.
ROOT_CLOSE = "match self.inner.close() { Ok(inner) => Ok(Ended { inner }), Err(e) => Err(e) }"
ROOT_CRATE = """
pub struct Held { inner: coral_runtime_execution::Served<u8> }
pub struct RequestSender { inner: coral_runtime_execution::Intake }
pub struct Ended { inner: coral_runtime_execution::Closed }
impl Held {
    pub closed spec fn whole(&self) -> bool { self.inner.whole() }
    pub fn open(x: u8) -> (s: Held) ensures s.whole() { Held { inner: coral_runtime_execution::Served::open(x) } }
    pub fn intake(&self) -> RequestSender { RequestSender { inner: self.inner.intake() } }
    pub fn close(self) -> Result<Ended, u8> { %s }
    pub closed spec fn session(&self) -> coral_runtime_execution::Served<u8> { self.inner }
    pub fn deliver(&mut self) -> (r: u8) ensures final(self).session().deliver_says(&old(self).session(), r) { self.inner.deliver() }
}
pub fn digest(b: u8) -> u8 { b }
""" % ROOT_CLOSE
MADE_UP = "Ok(Ended { inner: coral_runtime_execution::Closed { seen: Ghost(0) } })"
# The root with one change each: what tools/lint_tests cannot see of it.
ROOTS = {
    "root": ROOT_CRATE,
    "root-requires": ROOT_CRATE.replace("digest(b: u8) -> u8 {", "digest(b: u8) -> u8 requires b > 0 {"),
    "root-calls-requires": ROOT_CRATE + "impl Held { pub fn go(&self) { self.inner.needs(1) } }",
    "root-believes": ROOT_CRATE + "#[verifier::external_body] pub fn believed() -> (r: u8) ensures r == 7 { 3 }",
    "root-leaks": ROOT_CRATE + "impl RequestSender { pub fn leak(self) -> coral_runtime_execution::Intake { self.inner } }",
    "root-swallows": ROOT_CRATE.replace("Err(e) => Err(e)", f"Err(_) => {MADE_UP}"),
    "root-tells-other": ROOT_CRATE.replace("{ self.inner.deliver() }", "{ let _told = self.inner.deliver(); 0 }"),
    "root-never-asks": ROOT_CRATE.replace("{ self.inner.deliver() }", "{ 2 }"),
    "root-skips-close": ROOT_CRATE.replace(ROOT_CLOSE, MADE_UP),
}
READS = "#[verifier::external_type_specification] pub struct ExRequest(coral_runtime_requests::Request);\n"
CRATES = {
    **ROOTS,
    # Data of Layer 1 in and out, a closed type over the engine, and a checked function over a believed one.
    "good": READS + """
pub struct Session { held: Option<coral_runtime_execution::ClaimedStep>, x: u8 }
impl Session {
    pub fn open(r: coral_runtime_requests::Request) -> (s: Result<Session, coral_runtime_requests::Request>) {
        if r.most > 3 { Err(r) } else { Ok(Session { held: None, x: coral_runtime_execution::opened(coral_runtime_execution::wraps()) }) }
    }
    pub fn at(&self) -> u8 { self.x }
}""",
    # Verus refuses, naming the function
    "a-requires": "pub fn ask(x: u8) requires x > 0 { }",
    "calls-requires": "pub fn ask() { coral_runtime_execution::needs(1) }",
    "x-plain": "pub fn ask() { }\n}\npub fn plain(x: u8) { coral_runtime_execution::needs(x) }\nverus! {",  # outside verus!
    # Verus refuses under --no-cheating
    "believes": "#[verifier::external_body] fn seven() -> (r: u8) ensures r == 7 { 3 }",
    "calls-believed": "fn seven() -> (r: u8) ensures r == 7 { coral_runtime_execution::believed() }",
    "calls-renamed": "use coral_runtime_execution::believed as sure;\nfn seven() -> (r: u8) ensures r == 7 { sure() }",
    "calls-reexported": "fn seven() -> (r: u8) ensures r == 7 { coral_runtime_execution::told() }",
    "calls-method": "fn seven(c: &coral_runtime_execution::inner::Card) -> (r: u8) ensures r == 7 { c.drawn() }",
    "calls-axiom": "proof fn sum() ensures 2 + 2 == 4 { coral_runtime_execution::granted(); }",
    "calls-trait": "use coral_runtime_execution::Told;\nfn seven(c: &coral_runtime_execution::inner::Card) -> (r: u8) ensures r == 7 { c.told() }",
    "calls-specified": "fn seven() -> (r: u8) ensures r == 7 { coral_runtime_execution::plain() }",
    "calls-endless": "fn spin() { coral_runtime_execution::endless() }",
    "calls-shown": "proof fn sum() ensures 2 + 2 == 4 { coral_runtime_execution::shown(); }",
    "uses-broadcast": "proof fn two() ensures coral_runtime_execution::held(2) { broadcast use coral_runtime_execution::all_held; assert(coral_runtime_execution::held(2)); }",
    "uses-group": "proof fn two() ensures coral_runtime_execution::held(2) { broadcast use coral_runtime_execution::every; assert(coral_runtime_execution::held(2)); }",
    "calls-made": "fn seven() -> (r: u8) ensures r == 7 { coral_runtime_execution::made() }",  # a macro wrote it
    "calls-posed": "fn seven() -> (r: u8) ensures r == 7 { coral_runtime_execution::shelf::vstd::posed() }",  # a module that has the name of Verus's library
    "names-unmeant": "spec fn said() -> bool { coral_runtime_execution::held(2) }\nproof fn same() ensures said() == coral_runtime_execution::held(2) { }",
    "names-defined": "spec fn said() -> bool { coral_runtime_execution::both() }\nproof fn same() ensures said() == coral_runtime_execution::both() { }",  # allowed: it has a meaning
    "calls-wrapped": "fn seven() -> (r: u8) ensures r == 7 { coral_runtime_execution::wraps() }",  # allowed: the crate below answers for it
    "assumes": "proof fn wrong() ensures false { assume(false); }",
    "admits": "proof fn wrong() ensures false { admit(); }",
    "states": "axiom fn wrong() ensures false;",
    "specifies": "#[verifier::external] pub fn three() -> u8 { 3 }\npub assume_specification [three]() -> (r: u8) ensures r == 7;",  # of its own: vstd specifies more of core's at each release
    "never-ends": "#[verifier::assume_termination] fn spin() { spin() }",
    # rustc refuses
    "tracked": "pub fn ask(t: Tracked<()>) { }",
    "silenced": "#[allow(exported_private_dependencies)] pub fn ask(t: Tracked<()>) { }",
    "reexport": "pub use coral_runtime_execution::needs;\npub fn ask() { }",
    "reexport-trait": "pub use coral_runtime_execution::Reads;\npub fn ask() { }",
    "held-reexport": "pub use coral_runtime_execution::ClaimedStep;\npub fn ask() { }",
    "held-taken": "pub fn ask(r: &coral_runtime_execution::ClaimedStep) { }",
    "held-inside": "pub fn ask() -> Option<Vec<coral_runtime_execution::ClaimedStep>> { None }",
    "held-field": "pub struct Open { pub r: coral_runtime_execution::ClaimedStep }",
    "ghost-number": "pub struct Open { pub ghost g: int }",
    "held-alias": "pub type Mine = coral_runtime_execution::ClaimedStep;\npub fn ask() { }",
    "held-behind": """pub struct RequestSender { r: coral_runtime_execution::ClaimedStep }
}
impl core::ops::Deref for RequestSender { type Target = coral_runtime_execution::ClaimedStep; fn deref(&self) -> &Self::Target { &self.r } }
verus! {""",
    "engine-bound": "pub fn ask<T: coral_runtime_execution::Reads>(t: &T) -> (r: u8) ensures r > 0 { t.read() }",
    "made-public": "pub fn ask() -> Option<coral_runtime_execution::ClaimedStep> { None }",  # `public = true` in its manifest
    "elsewhere": "#[verifier::external_type_specification] pub struct ExLoose(coral_loose::Loose);\npub fn ask(r: coral_loose::Loose) { }",
    # neither sees; config/lint-rules/serving-surface.toml and the tcb lints refuse them
    "ghost-field": "pub struct Open { pub ghost g: u8 }",  # erased in the build rustc's lint looks at
    "opaque-type": "#[verifier::external_body] pub struct Hidden { x: u8 }",
    "caller-behind-alias": "type C = Box<dyn core::fmt::Debug>;\npub fn take(f: C) { }",  # its Drop runs here
    # Verus does not know these
    "pointer-out": "pub fn give() -> fn(u8) { coral_runtime_execution::needs }",
    "pointer-in": "pub fn take(f: fn(u8) -> u8) -> u8 { f(1) }",
    "async-fn": "pub async fn go() -> u8 { 1 }",
    "any": "pub fn give() -> Box<dyn std::any::Any> { Box::new(1u8) }",
    "external": "#[verifier::external] pub fn skipped(x: u8) { coral_runtime_execution::needs(x) }",
    # Verus 0.2026.12.27 refuses these for no fault of theirs (WORKAROUNDS), and takes the last
    "question-mark": "fn first(x: Option<u8>) -> Option<u8> { let y = x?; Some(y) }",
    "derived-eq": "#[derive(PartialEq)] pub enum Answer { Yes, No }",
    "derived-eq-and-ne": """pub mod other { #[derive(PartialEq)] pub enum Answer { Yes, No } }
#[derive(PartialEq)] pub enum Answer { Yes, No }
proof fn lemma_reaches_ne(a: Answer, b: Answer, r: bool) requires call_ensures(<Answer as PartialEq>::ne, (&a, &b), r) { }""",
}
PROVED = "fn proved() -> (r: u8) ensures r == 1 { 1 }"  # in every crate: a run that verifies nothing is refused
BELIEF = "`external_body`/`assume_specification` not allowed with `--no-cheating`"
CHEATS = {"believes": BELIEF, "root-believes": BELIEF, "states": BELIEF, "specifies": BELIEF,
          "assumes": "`assume`/`admit` not allowed with `--no-cheating`", "admits": "`assume`/`admit` not allowed with `--no-cheating`",
          "never-ends": "`#[verifier::assume_termination]` not allowed with `--no-cheating`"}
# What rustc's lint says of each: words of every one of its messages.
SHOWN = {"tracked": "Tracked", "silenced": "Tracked", "reexport": "needs", "reexport-trait": "Reads", "held-reexport": "ClaimedStep",
         "held-taken": "ClaimedStep", "held-inside": "ClaimedStep", "held-field": "ClaimedStep", "held-alias": "ClaimedStep",
         "held-behind": "ClaimedStep", "ghost-number": "int", "engine-bound": "Reads", "elsewhere": "Loose", "root-leaks": "`Intake` from private dependency 'coral_runtime_execution'"}
UNSEEN = ["ghost-field", "opaque-type", "external", "caller-behind-alias"]
# What only a lack of Verus holds here: its own words, so that a release that learns the form turns this red. The lint
# serving-surface refuses each by rule.
UNSUPPORTED = {"pointer-out": "does not currently support function pointer types", "pointer-in": "does not currently support function pointer types",
               "async-fn": "does not currently support `impl Trait` types together with the check-api-safety flag", "any": "not declared to Verus"}
# What Verus 0.2026.12.27 refuses under the flag though nothing is wrong: its words, and the lint rule that names the line before a build.
WORKAROUNDS = {"question-mark": ("`unwind` clause is nontrivial for trait method `core::ops::try_trait::Try::branch`", "no-question-mark-under-api-safety"),
               "derived-eq": ("no entry found for key", "derived-eq-under-api-safety")}


def package(name: str, metadata: dict | None = None, kind: str = "lib", src: str = "/x/src/lib.rs", at: str = "/x", **more) -> dict:
    return {"name": name, "id": name, "dependencies": [], "metadata": metadata, "features": {}, "manifest_path": f"{at}/Cargo.toml",
            "targets": [{"kind": [kind], "name": name, "src_path": src}], **more}


class Asks(unittest.TestCase):
    ASK = {"verus": {"verify": True}, "coral": {m.KEY: True}}

    def errs(self, metadata: dict, **kw) -> str:
        return "\n".join(m.askers({"packages": [package("c", metadata, **kw)]})[1])

    def test_a_crate_asks(self):
        ask, errs = m.askers({"packages": [package("c", self.ASK), package("d", {"verus": {"verify": True}}), package("e")]})
        self.assertEqual((list(ask), errs), (["c"], []))

    def test_an_ask_nothing_would_check_fails(self):
        v = {"verify": True}
        for metadata, kw, why in (
                ({"verus": v, "coral": {"check-api-saftey": True}}, {}, "unknown key 'check-api-saftey'"),
                ({"verus": v, "coral": {m.KEY: "true"}}, {}, "not true"),
                ({"verus": v, "coral": {m.KEY: False}}, {}, "not true"),
                ({"coral": {m.KEY: True}}, {}, "Verus never runs on it"),
                ({"verus": v, "coral": {m.KEY: True, "verify_scope": "modules"}}, {}, "verify_scope = 'modules'"),
                (self.ASK, {"features": {"fast": []}}, "has the features ['fast']"),
                (self.ASK, {"src": "/x/lib/lib.rs"}, "its library is /x/lib/lib.rs (lib), not cargo's default or a link"),
                (self.ASK, {"src": "/x/src/lib.txt"}, "its library is /x/src/lib.txt (lib), not cargo's default or a link"),
                (self.ASK, {"kind": "rlib"}, "its library is /x/src/lib.rs (rlib), not cargo's default or a link"),
                (self.ASK, {"targets": [*package("c")["targets"], {"kind": ["custom-build"], "name": "b", "src_path": "/x/build.rs"}]},
                 "has a build script"),
                (self.ASK, {"kind": "bin"}, "has no library")):
            with self.subTest(why):
                self.assertIn(why, self.errs(metadata, **kw))

    def test_a_library_behind_a_link_is_refused(self):  # cargo names the link, and verus-lint follows none
        with tempfile.TemporaryDirectory() as d:
            for name in ("plain", "file", "src", "crate"):
                real, at = Path(d) / f"{name}-real", Path(d) / name
                (real / "src").mkdir(parents=True)
                (real / "src/lib.rs").write_text("")
                if name == "crate":
                    at.symlink_to(real)
                elif name == "src":
                    at.mkdir()
                    (at / "src").symlink_to(real / "src")
                else:
                    (at / "src").mkdir(parents=True)
                    (at / "src/lib.rs").write_text("") if name == "plain" else (at / "src/lib.rs").symlink_to(real / "src/lib.rs")
                with self.subTest(name):
                    said = self.errs(self.ASK, src=f"{at}/src/lib.rs", at=str(at))
                    self.assertEqual("not cargo's default or a link" in said, name != "plain", said)

    def test_every_crate_of_the_workspace_asks_in_a_known_form(self):
        keys = set()
        for f in (ROOT / "coral").glob("**/Cargo.toml"):
            table = re.search(r"^\[package\.metadata\.coral\]\n(.*?)(?=^\[|\Z)", f.read_text(), re.M | re.S)
            keys |= set(re.findall(r"^([\w-]+)\s*=", table.group(1), re.M)) if table else set()
        self.assertLessEqual(keys, m.KNOWN)

    # The places of plain data, said here once more: one that falls out of LAYER_1 is missed here. In pieces where the folder may not be there yet.
    PLACES = ("plan" + "/schema", "runtime" + "/requests", "server" + "/frontends/traits")

    def test_each_place_of_plain_data_is_layer_1(self):
        for at in self.PLACES:
            with self.subTest(at):
                ps = [package("coral-in", at=f"/ws/{at}"), package("coral-below", at=f"/ws/{at}/more"), package("coral-near", at=f"/ws/{at}-tools"), package("coral-above", at=f"/ws/{at.split('/')[0]}")]
                meta = {"packages": ps, "workspace_members": [p["name"] for p in ps]}
                self.assertEqual([p["name"] for p in m.in_layer_1(meta, Path("/ws"))], ["coral-in", "coral-below"])
                self.assertIn("vstd: a crate of Layer 1 ", "\n".join(m.name_errors({"packages": [package("vstd", at=f"/ws/{at}")], "workspace_members": ["vstd"]}, Path("/ws"))))
        self.assertEqual(m.LAYER_1, self.PLACES)

    def test_layer_1_is_the_directory_and_the_seam_one_crate(self):  # of this workspace: neither a crate beside it nor one of another workspace
        at = {"coral-runtime-requests": "runtime/requests", "coral-near": "runtime/requests-tools/near", "coral-runtime-execution": "runtime/execution",
              "coral-runtime-executor": "runtime/executor", "coral-beside": "runtime/executor-two", "coral-inside": "runtime/executor/inner",
              "coral-runtime-root-session": "runtime/root-session", "coral-runtime-serving": "runtime/serving"}
        ps = [package(n, at=f"/ws/{d}") for n, d in [*at.items(), ("coral-guest", "runtime/requests/guest")]]
        meta = {"packages": ps, "workspace_members": list(at)}
        self.assertEqual([p["name"] for p in m.in_layer_1(meta, Path("/ws"))], ["coral-runtime-requests", "coral-runtime-executor", "coral-runtime-root-session"])
        self.assertEqual(m.name_errors(meta, Path("/ws")), [])

    ROOT = ("pub struct Lm {", "    none: (),", "}", "", "impl RootPicks for Lm {", "    type Target = H;", "    fn open(c: OpenConfig) -> S {", "        S", "    }", "}", "",
            "pub type Target = H;", "pub fn open(c: OpenConfig) -> S {", "    S", "}")

    def passing(self, lines: tuple[str, ...], at: str = "engines/shared/lm", impls: tuple[str, ...] = ("impl RootPicks",)) -> list[str]:
        """The words that pass, when rustc says one message of each `H`, `S` and `type` of `lines`, and the trait's name where one of `impls` begins."""
        def said(line: int, column: int, text: str) -> dict:
            return {"message": text, "spans": [{"is_primary": False, "file_name": "x.rs", "line_start": 5, "column_start": 1},
                                               {"is_primary": True, "file_name": "lib.rs", "line_start": line, "column_start": column}]}
        words = [(n, x.start() + 1, m.PICKS if x[0] in impls else "type `H` from private dependency 'coral_device_h100' in public interface")
                 for n, line in enumerate(lines, 1) for x in re.finditer("|".join(("type", r"\b[HS]\b", *impls)), line)]
        out = m.picked([said(*w) for w in words], at, {"lib.rs": "\n".join(lines)}.__getitem__)
        return [f"{n}:{c}" for _, n, c in map(m.primary, out)]

    def test_what_a_roots_one_impl_of_the_picks_holds_passes_and_nothing_else(self):
        whole = ["5:1", "6:5", "6:19", "7:31", "8:9"]
        self.assertEqual(self.passing(self.ROOT), whole)  # positive control: the impl, whole

        def edited(n: int, *new: str) -> tuple[str, ...]:
            return (*self.ROOT[:n - 1], *new, *self.ROOT[n:])
        for name, lines in (("a line that looks like a pick, behind a `pub`", edited(12, "pub", "    type Target = H;")), ("an item behind the impl's last bracket", edited(10, "} pub fn leak() -> H { H }")),
                            ("the same, indented", edited(9, "    } } pub fn leak() -> H { H }", "mod m {")), ("a bracket in a string", edited(8, '        let _ = "{"; S')),
                            ("one in a comment", edited(9, "    } // {"))):
            with self.subTest(name):
                self.assertEqual([x for x in self.passing(lines) if x not in ("8:9", "8:22")], whole[:4])
        for name, lines, at, impls in (("two impls", (*self.ROOT, *self.ROOT), "engines/shared/lm", ("impl RootPicks",)), ("no impl, as rustc says", self.ROOT, "engines/shared/lm", ("nowhere",)),
                                       ("the trait's name elsewhere", self.ROOT, "engines/shared/lm", ("pub fn open",)), ("an impl in a comment", edited(5, "/* impl RootPicks for Lm { */ mod m {"), "engines/shared/lm", ("impl RootPicks",)),
                                       ("a crate beside the roots", self.ROOT, "engines/shared-old/lm", ("impl RootPicks",)), ("a crate that is no root", self.ROOT, "runtime/executor", ("impl RootPicks",))):
            with self.subTest(name):
                self.assertEqual(self.passing(lines, at, impls), [])

    def test_the_session_of_every_root_shows_the_trait_alone(self):
        self.assertEqual(self.passing(self.ROOT, "runtime/root-session", ("pub struct", "pub fn")), ["1:1", "13:1"])

    def test_a_library_that_rustc_could_take_for_another_is_refused(self):
        def errs(name: str, library: str, at: str, kind: str = "lib") -> str:
            twin = package(name, at=f"/ws/{at}", kind=kind)
            twin["targets"][0]["name"] = library
            ps = [package("coral-runtime-execution", at="/ws/runtime/execution"), twin]
            return "\n".join(m.name_errors({"packages": ps, "workspace_members": ["coral-runtime-execution", name]}, Path("/ws")))
        same = "coral-runtime-execution and coral-twin: both libraries are named coral_runtime_execution"
        self.assertIn(same, errs("coral-twin", "coral_runtime_execution", "runtime/requests/twin"))
        self.assertIn(same, errs("coral-twin", "coral_runtime_execution", "std/ops/twin"))
        for kind in ("rlib", "dylib", "staticlib", "cdylib", "proc-macro"):  # a library by any other type
            self.assertIn(same, errs("coral-twin", "coral_runtime_execution", "std/ops/twin", kind))
        self.assertIn("coral-twin: its library is named vstd, as Verus's own", errs("coral-twin", "vstd", "std/ops/twin"))
        self.assertIn("coral-twin: a crate of Layer 1 (plan/schema, ", errs("coral-twin", "vstd", "runtime/requests/twin"))  # of no workspace crate
        self.assertIn("vstd: a crate of Layer 1 (plan/schema, ", errs("vstd", "vstd", "runtime/requests/twin"))


class Reached(unittest.TestCase):
    """What `--log vir` says of the functions that a crate reaches, and that a run which does not say it shows nothing."""

    def fn(self, name="low::f", of="low::", mode="Exec", proxy="None", **on) -> str:
        attrs = " ".join(f":{a} {str(a in on).lower()}" for a in m.BELIEVED)
        return f"(Function :name (Fun :path {name})\n :proxy {proxy} :owning_module {of} :mode {mode} :body None :attrs (FunctionAttrs :inline false {attrs} :atomic false))\n"

    def test_what_nobody_proved_is_named_with_its_reason(self):
        fine = self.fn() + self.fn("vstd::seq::a", "vstd::seq", "Proof", is_external_body=1) + self.fn("core::num::swap", "vstd::std_specs::num", proxy="(Path x)")
        self.assertEqual(m.reached(fine), (3, []))
        for text, says in ((self.fn(is_external_body=1), "`low::f` (of low::): its body is believed"), (self.fn("low::vstd::f", "low::vstd", is_external_body=1), "`low::vstd::f` (of low::vstd)"),
                           (self.fn("vstd_more::f", "vstd_more::", is_external_body=1), "`vstd_more::f`"), (self.fn(mode="Proof", is_external_body=1), "its body is believed"),
                           (self.fn(exec_assume_termination=1), "that it ends is assumed"), (self.fn(no_cheating_trusted=1), "it stands under #[verus::trusted]"),
                           (self.fn(proxy="(Path x)"), "only an assume_specification speaks of it"), (self.fn("core::num::swap", proxy="(Path x)"), "only an assume_specification speaks of it"),
                           (self.fn(mode="Spec", is_external_body=1), "it has no meaning (uninterp)")):
            with self.subTest(says):
                count, (line,) = m.reached(fine + text)
                self.assertEqual(count, 4)
                self.assertIn(says, line)

    def test_what_cannot_be_read_is_no_answer(self):
        for text in ("", "(Function :name something)", self.fn() + "(Function :name (Fun :path low::g))", self.fn().replace(":is_external_body", ":is_believed"), self.fn().replace(":owning_module", ":module")):
            with self.subTest(text[:60]), self.assertRaises(ValueError):
                m.reached(text)

    def test_a_run_that_wrote_nothing_shows_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIn("what it reaches of other crates is not known", m.believed_errors(package("c"), Path(d))[0])
            (at := Path(d) / "api-safety/c.log").mkdir(parents=True)
            for text, want in (("", 1), (self.fn(), 0), (self.fn(is_external_body=1), 1)):
                (at / "crate.vir").write_text(text)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(len(m.believed_errors(package("c"), Path(d))), want)


class Record(unittest.TestCase):
    """What `check` accepts of the driver wrapper's record: only a run with the flag that printed results."""

    ARGS = f"{m.SEP}--VIA-CARGO{m.SEP}x{m.SEP}{m.SEP.join(m.FLAGS)}"

    def why(self, rc="0", args=ARGS, out="verification results:: 2 verified, 0 errors\n") -> str:
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            (Path(d) / "out").write_text(out)
            (Path(d) / "api-safety").mkdir()
            (Path(d) / "api-safety" / "c").write_text(f"{rc}\n{d}/out\n{args}\n")
            return "\n".join(m.verus_errors(package("c", {"coral": {m.KEY: True}}), Path(d)))

    def test_the_record(self):
        self.assertEqual(self.why(), "")
        self.assertIn("exited 101", self.why(rc="101"))
        self.assertIn("did not get", self.why(args=f"{m.SEP}--VIA-CARGO{m.SEP}x"))
        for k in range(len(m.FLAGS)):  # each flag is needed
            args = m.SEP.join(["", "x", *m.FLAGS[:k], *m.FLAGS[k + 1:]])
            self.assertIn("did not get", self.why(args=args))
        self.assertIn("no verification results", self.why(out=""))
        whole = '{"verification-results": {"success": %s, "verified": 2, "errors": 0, "is-verifying-entire-crate": true}}'
        self.assertEqual(self.why(out=whole % "true"), "")
        self.assertIn("no success", self.why(out=whole % "false"))  # no error counted, and yet refused
        self.assertIn("no success", self.why(out="verification results:: 2 verified, 0 errors, and yet no success: {}\n"))
        self.assertIn("0 verified", self.why(out="verification results:: 0 verified, 0 errors\n"))
        self.assertIn("1 errors", self.why(out="verification results:: 1 verified, 1 errors\n"))


LANES = 4  # one Verus each, beside the other lanes of a request's check


@unittest.skipUnless(shutil.which("cargo-verus"), "needs the CI image's Verus")
class Planted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.ws = cls.tmp / "ws"
        vstd = re.search(r"^vstd = .*$", (ROOT / "coral/Cargo.toml").read_text(), re.M).group(0)
        plain = {"runtime/requests/coral-runtime-requests": WIRE, "coral-loose": WIRE.replace("Request", "Loose")}  # the second is not in Layer 1's place
        for at, body in {**plain, "coral-runtime-execution": ENGINE, **CRATES}.items():
            d, name = cls.ws / at, at.rsplit("/", 1)[-1]
            (d / "src").mkdir(parents=True)
            text = f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n'
            if at not in plain:
                text += f"[dependencies]\n{vstd}\n"
                body = f"#![allow(unused)]\nuse vstd::prelude::*;\nverus! {{\n{body}\n{PROVED}\n}}\n"
            if at in CRATES:
                text += "".join(f'{p.rsplit("/", 1)[-1]} = {{ path = "../{p}" }}\n' for p in plain)
                text += f'coral-runtime-execution = {{ path = "../coral-runtime-execution"{", public = true" if at == "made-public" else ""} }}\n'
                text += f"[package.metadata.coral]\n{m.KEY} = true\n"
            (d / "Cargo.toml").write_text(text + ("" if at in plain else "[package.metadata.verus]\nverify = true\n"))
            (d / "src/lib.rs").write_text(body)
        (cls.ws / "Cargo.toml").write_text(f'[workspace]\nresolver = "2"\nmembers = {json.dumps([*plain, "coral-runtime-execution", *CRATES])}\n')
        # a lane: a shim, a results directory and a target directory of its own, so that no two runs share one. The target directories are
        # beside the caller's when it has one: vstd's build is then warm from the last run
        target = os.environ.get("CARGO_TARGET_DIR")
        cls.lanes = [cls.tmp / f"lane{i}" for i in range(LANES)]
        cls.targets = [f"{target}/api-safety-test{i or ''}" if target else str(lane / "target") for i, lane in enumerate(cls.lanes)]
        for lane in cls.lanes:
            lane.mkdir()
            main_verus_plan.write_shim(lane / "shim")
        cls.lent = False
        cls.here = threading.local()  # .lane: the lane of this thread; the main thread has the first

    @property
    def shim(self) -> Path:
        return self.lanes[getattr(self.here, "lane", 0)] / "shim"

    @property
    def env(self) -> dict[str, str]:
        return {**os.environ, "CARGO_TARGET_DIR": self.targets[getattr(self.here, "lane", 0)]}

    def lend(self) -> None:
        """The other lanes get what the first has built of Verus's library, when they have it not: each built it anew, three beside each other, 72 s in a cold run."""
        if self.lent:
            return
        type(self).lent = True
        built = lambda at: {f.name for f in Path(at, "verus-partial/debug/.fingerprint").glob("vstd-*")}  # noqa: E731
        self.assertTrue(built(self.targets[0]), "the first lane has built Verus's library, and it is not where cargo-verus focus had it")
        for at in self.targets[1:]:
            if not built(self.targets[0]) <= built(at):
                Path(at).mkdir(parents=True, exist_ok=True)
                subprocess.run(["cp", "-a", "--reflink=auto", f"{self.targets[0]}/.", at], check=True)  # its times too: cargo knows by them what is fresh

    def side_by_side(self, judge, cases) -> None:
        """`judge(*case)` for each case, LANES at a time; each case is a subTest by its first word, and each one is judged."""
        cases = [c if isinstance(c, tuple) else (c,) for c in cases]
        self.assertTrue(cases, "no case")
        if not (self.ws / "Cargo.lock").is_file():  # one cargo writes it, before several read it
            self.assertEqual(self.focus("good")[0], 0)
        self.lend()
        free = queue.SimpleQueue()
        for i in range(LANES):
            free.put(i)

        def one(case):
            self.here.lane = free.get()
            try:
                judge(*case)
            finally:
                free.put(self.here.lane)
        with futures.ThreadPoolExecutor(LANES) as pool:
            ran = [(c[0], pool.submit(one, c)) for c in cases]
        for name, answer in ran:
            with self.subTest(name):
                answer.result()

    def focus(self, name: str, ask: bool = True, warm: bool = False) -> tuple[int, str]:
        if not warm:
            os.utime(self.ws / name / "src/lib.rs")
        results = self.shim.parent / "results"
        shutil.rmtree(results, ignore_errors=True)
        shutil.rmtree(self.shim / "api-safety", ignore_errors=True)
        results.mkdir()
        env = {**self.env, "BAR_REAL_CARGO": shutil.which("cargo"), "CARGO": str(self.shim / "cargo"),
               "BAR_SHIM": str(self.shim), "BAR_RESULTS": str(results), "BAR_API_SAFETY": name if ask else ""}
        r = subprocess.run(["cargo-verus", "verus", "focus", "-p", name, "--", "--output-json"], cwd=self.ws, env=env,
                           capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def check(self, name: str) -> tuple[int, str]:
        r = subprocess.run([sys.executable, str(HERE / "api_safety.py"), "check", "--workspace", str(self.ws), "--shim",
                            str(self.shim), name], env=self.env, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def refused_by_verus(self, name: str, *says: str) -> None:
        rc, out = self.focus(name, ask=False)
        self.assertEqual(rc, 0, out)  # its proofs are fine
        rc, out = self.focus(name)
        self.assertNotEqual(rc, 0, out)
        errors = "\n".join(ln for ln in out.splitlines() if ln.startswith("error"))
        for word in says:
            self.assertIn(word, errors)
        self.assertIn(f"{name}: Verus with {SAID} exited", self.check(name)[1])

    def shown(self, name: str) -> list[str]:
        """What `check` refuses, after a Verus run that passed."""
        rc, out = self.focus(name)
        self.assertEqual(rc, 0, out)
        rc, out = self.check(name)
        self.assertIn(f"ok   {name}: ", out)  # Verus did run with the flags
        found = [ln for ln in out.splitlines() if "FAIL" in ln]
        self.assertEqual(rc, 1 if found else 0, out)
        return found

    def test_the_good_crates_pass(self):
        def one(name):
            self.assertEqual(self.shown(name), [])
        self.side_by_side(one, ("good", "root"))

    def test_a_root_cannot_make_up_that_the_session_closed(self):
        """`Closed` has a private field, so a root that turns the fault into Ok, or never asks, has nothing to return."""
        def one(name):
            rc, out = self.focus(name)
            self.assertNotEqual(rc, 0, out)
            self.assertIn("\nerror: disallowed: constructor for an opaque datatype", out)
            self.assertIn(f"{name}: Verus with {SAID} exited", self.check(name)[1])
        self.side_by_side(one, ("root-swallows", "root-skips-close"))

    def test_a_root_cannot_tell_another_answer_than_the_session_gave(self):
        """What its line `session().<call>_says(..)` holds a root to."""
        def one(name):
            rc, out = self.focus(name)
            self.assertNotEqual(rc, 0, out)
            self.assertIn("error: postcondition not satisfied", out)
            self.assertIn("deliver_says", out)
            self.assertIn(f"{name}: Verus with {SAID} exited", self.check(name)[1])
        self.side_by_side(one, ("root-tells-other", "root-never-asks"))

    def test_a_requires_is_refused_by_name(self):
        def one(name, fn):
            self.refused_by_verus(name, f"safe API violation: `requires` clause is nontrivial for function `{fn}`")
        self.side_by_side(one, (("a-requires", "a_requires::ask"), ("calls-requires", "coral_runtime_execution::needs"), ("x-plain", "coral_runtime_execution::needs"),
                                ("root-requires", "root_requires::digest")))

    def test_a_requires_of_the_generic_session_is_refused_in_the_root(self):  # why an edit of coral-runtime-serving checks every root
        self.refused_by_verus("root-calls-requires", "safe API violation: `requires` clause is nontrivial for function `coral_runtime_execution::", "needs`")

    def test_what_is_believed_and_not_proved_is_refused(self):
        def one(name, says):
            self.refused_by_verus(name, says)
        self.side_by_side(one, CHEATS.items())

    def test_a_believed_function_of_another_crate_is_not_called(self):
        """Verus 0.2026.12.27 looks at the crate's own functions alone; this check looks at those that it reaches."""
        body, own, end, word = "its body is believed", "only an assume_specification speaks of it", "that it ends is assumed", r"it has no meaning \(uninterp\)"
        def one(name, of, why):
            self.assertEqual(self.focus(name)[0], 0, "Verus refuses it now: say so in tools/api_safety.py")
            rc, out = self.check(name)
            self.assertEqual(rc, 1, out)
            self.assertRegex(out, rf"FAIL api-safety: {name}: reaches `coral_runtime_execution::{of}` \(of coral_runtime_execution::[^)]*\): {why}")
        self.side_by_side(one, (("calls-believed", "believed", body), ("calls-renamed", "believed", body), ("calls-reexported", "believed", body), ("calls-made", "made", body), ("calls-posed", r"(?:t%)?shelf::(?:t%)?vstd::posed", body),
                              ("calls-method", r"(?:t%)?inner::[\w&%]+::drawn", body), ("calls-trait", r"[\w:&%]+::told", body), ("calls-axiom", "granted", body), ("calls-shown", "shown", body),
                              ("calls-endless", "endless", end), ("calls-specified", "plain", own), ("uses-broadcast", "all_held", body), ("uses-group", "all_held", body), ("names-unmeant", "held", word)))

    def test_a_checked_function_over_a_believed_one_is_called_and_a_name_with_a_meaning_is_named(self):  # control
        def one(name):
            self.assertEqual(self.focus(name)[0], 0)
            rc, out = self.check(name)
            self.assertEqual(rc, 0, out)
            self.assertRegex(out, rf"ok   {name}: [1-9]\d* functions reached, each proved or of vstd")
        self.side_by_side(one, ("calls-wrapped", "names-defined"))

    def test_a_public_item_shows_only_layer_1(self):
        def one(name, word):
            found = self.shown(name)
            self.assertTrue(found, "nothing was refused")
            for ln in found:
                self.assertRegex(ln, rf"FAIL api-safety: {name}: a public item shows what is not of Layer 1 \(plan/schema, [^)]*\): .*{word}")
        self.side_by_side(one, SHOWN.items())

    def test_what_was_built_beside_verus_hides_nothing(self):  # main's proof runs start `warm` with Verus and `check` behind it
        name, word = next(iter(SHOWN.items()))
        shutil.rmtree(Path(self.env["CARGO_TARGET_DIR"]) / "api-safety", ignore_errors=True)
        r = subprocess.run([sys.executable, str(HERE / "api_safety.py"), "warm", "--workspace", str(self.ws), "good", name, "coral-loose"],
                           env=self.env, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)  # it judges nothing
        self.assertIn(f"Checking {name} v0.1.0", r.stderr)
        self.assertEqual(self.shown("good"), [])
        self.assertRegex("\n".join(self.shown(name)), rf"FAIL api-safety: {name}: a public item shows what is not of Layer 1 .*{word}")

    def test_a_dependency_made_public_is_refused(self):
        (found,) = self.shown("made-public")
        self.assertIn("rustc was told that `coral_runtime_execution` is a public dependency", found)

    def test_what_these_checks_do_not_see(self):  # when one of them starts to, this file and the module's text say too little
        def one(name):
            self.assertEqual(self.shown(name), [])
        self.side_by_side(one, UNSEEN)

    def test_what_only_a_lack_of_verus_refuses(self):
        def one(name, says):
            rc, out = self.focus(name)
            self.assertNotEqual(rc, 0, out)
            self.assertIn(says, "\n".join(ln for ln in out.splitlines() if ln.startswith("error")))
        self.side_by_side(one, UNSUPPORTED.items())

    def test_what_two_lint_rules_name_ahead_of_verus(self):  # red when a release takes one: then its rule goes, and what the code writes for its sake
        def one(name, says, rule):
            self.assertTrue((ROOT / f"coral/config/lint-rules/{rule}.toml").is_file())
            self.assertEqual(self.focus(name, ask=False)[0], 0)  # its proofs are fine
            rc, out = self.focus(name)
            self.assertNotEqual(rc, 0, f"this Verus takes the shape: delete config/lint-rules/{rule}.toml, its controls and this case")
            self.assertIn(says, out)
        self.side_by_side(one, ((n, *w) for n, w in WORKAROUNDS.items()))
        self.assertEqual(self.shown("derived-eq-and-ne"), [])

    def test_a_warm_build_is_no_check(self):
        self.assertEqual(self.focus("good", ask=False)[0], 0)
        rc, out = self.focus("good", warm=True)  # nothing changed: cargo runs no Verus and passes
        self.assertEqual(rc, 0, out)
        rc, out = self.check("good")
        self.assertEqual(rc, 1, out)
        self.assertIn(f"good: Verus did not run on its library with {SAID} in this run", out)


if __name__ == "__main__":
    unittest.main()
