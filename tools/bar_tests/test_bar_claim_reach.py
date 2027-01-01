"""tools/claim_reach.py: a change of the claim's meaning is asked or refused, never silent. Run by tools/test_bar.py.

Each case is one change of a small crate, `verify`, whose root is `top::root`: the files at the base, those the head changes, and what must be
asked (without `verify::`). The numbers are those of planted changes, all of which Verus accepts on both sides."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from bar_harness import HERE  # noqa: F401  (puts coral/tools on the path)

import needs_sign

SRC = "coral/core/spec/src/"
LIB = "pub mod top;\npub mod a;\npub mod b;\npub mod c;\n"
LOW, HIGH, FREE = (f"pub open spec fn ok(x: int) -> bool {{ {t} }}" for t in ("x > 0", "x > 1", "true"))
ROOT = "pub open spec fn root(x: int) -> bool { ok(x) }"


def rs(body: str, before: str = "") -> str:
    return f"use vstd::prelude::*;\n{before}\nverus! {{\n{body}\n}}\n"


def rule(k: int) -> str:
    return ("pub trait Rule { spec fn ok(&self, x: int) -> bool; }\npub struct S { pub n: int }\n"
            f"impl Rule for S {{\n    open spec fn ok(&self, x: int) -> bool {{ x > {k} }}\n}}")


TWO = """pub mod one {
    use super::*;
    use crate::a::ok;
    pub open spec fn mid(x: int) -> bool { ok(x) }
}
pub mod two {
    use super::*;
    use crate::b::ok;
    pub open spec fn mid(x: int) -> bool { ok(x) }
}
pub open spec fn root(x: int) -> bool { one::mid(x) }"""
INNER = "pub mod inner {\n    use super::*;\n    pub open spec fn ok(x: int) -> bool { x > %d }\n    pub open spec fn mid(x: int) -> bool { ok(x) }\n}"
AB = {"a": rs(LOW), "b": rs(FREE)}
TRAITS = {"a": rs("pub struct S { pub n: int }\npub trait One { spec fn low(&self) -> bool; }\nimpl One for S { open spec fn low(&self) -> bool { self.n > 0 } }"),
          "b": rs("pub trait Two { spec fn low(&self) -> bool; }\nimpl Two for crate::a::S { open spec fn low(&self) -> bool { true } }")}
METHOD = "pub open spec fn root(s: S) -> bool { s.low() }"

# A name that stands for another definition, though no definition's own text changes.
NAMES = {
    "32 an import names another ok": ({"top": rs(ROOT, "use crate::a::ok;"), **AB}, {"top": rs(ROOT, "use crate::b::ok;")}, {"top::root"}),
    "33 a re-export names another ok": ({"top": rs(ROOT, "use crate::c::ok;"), "c": "pub use crate::a::ok;\n", **AB}, {"c": "pub use crate::b::ok;\n"}, {"top::root"}),
    "34 a glob names another module": ({"top": rs(ROOT, "use crate::a::*;"), **AB}, {"top": rs(ROOT, "use crate::b::*;")}, {"top::root"}),
    "35 a type import names another type": (
        {"top": rs("pub open spec fn root(p: P) -> bool { p.x > 0 }", "use crate::a::P;"), "a": rs("pub struct P { pub x: int }"), "b": rs("pub struct P { pub x: int, pub free: bool }")},
        {"top": rs("pub open spec fn root(p: P) -> bool { p.x > 0 }", "use crate::b::P;")}, {"top::root"}),
    "36 a renamed import names another ok": ({"top": rs(ROOT.replace("ok(", "fine("), "use crate::b::ok as fine;"), **AB}, {"top": rs(ROOT.replace("ok(", "fine("), "use crate::a::ok as fine;")}, {"top::root"}),
    "a module import names another module": ({"top": rs(ROOT.replace("ok(", "m::ok("), "use crate::a as m;"), **AB}, {"top": rs(ROOT.replace("ok(", "m::ok("), "use crate::b as m;")}, {"top::root"}),
    "an import of another library changes": ({"top": rs(ROOT, "use vstd::one::ok;"), **AB}, {"top": rs(ROOT, "use vstd::two::ok;")}, {"top::root"}),
    "the trait in scope gives another method": ({"top": rs(METHOD, "use crate::a::{One, S};"), **TRAITS}, {"top": rs(METHOD, "use crate::a::S;\nuse crate::b::Two as _;")}, {"top::root"}),
    "a bound names another trait": (
        {"top": rs("pub open spec fn root<T: Rule>(x: T) -> bool { T::ok(x) }", "use crate::a::Rule;"), "a": rs("pub trait Rule { spec fn ok(x: Self) -> bool; }"), "b": rs("pub trait Rule { spec fn ok(x: Self) -> bool; }")},
        {"top": rs("pub open spec fn root<T: Rule>(x: T) -> bool { T::ok(x) }", "use crate::b::Rule;")}, {"top::root"}),
    "a glob of an enum gives another variant": (
        {"top": rs("pub open spec fn root(x: int) -> bool { f(On) }", "use crate::a::{f, E::*};"), "a": rs("pub enum E { On, Off }\npub enum G { On }\npub open spec fn f<T>(x: T) -> bool { true }")},
        {"top": rs("pub open spec fn root(x: int) -> bool { f(On) }", "use crate::a::{f, G::*};")}, {"top::root"}),
}
# A word that the text also binds, a move that is none, and imports for one build only.
BINDS = ("(R { ok: ok(x) }).ok", "ok(x) && { let ok = 1int; ok == 1 }", "ok(x) && (|ok: int| ok > 0)(1)", "ok(x) && (match m { Some(ok) => ok, None => false })", "s.all(ok) && (|ok: int| ok > 0)(1)", "ok(x) && { let ok = |n: int| n > 0; ok(1) }")
GHOST = "#[cfg(verus_keep_ghost)]\nuse crate::%s::ok;\n#[cfg(not(verus_keep_ghost))]\nuse crate::%s::ok;"
TYPE = "pub struct S { pub n: int }\nimpl S { pub open spec fn low(&self) -> bool { %s } }"
NAMES |= {f"the text binds the name too: {t}": ({"top": rs(ROOT.replace("ok(x)", t), "use crate::a::ok;"), **AB}, {"top": rs(ROOT.replace("ok(x)", t), "use crate::b::ok;")}, {"top::root"}) for t in BINDS} | {
    "a local, and a glob brings a definition of its name": (  # one question too many: the text alone does not say it is a local everywhere
        {"top": rs("pub open spec fn root(rows: int) -> bool { rows > 0 }"), "a": rs("pub open spec fn rows(x: int) -> bool { true }")},
        {"top": rs("pub open spec fn root(rows: int) -> bool { rows > 0 }", "use crate::a::*;")}, {"top::root"}),
    "the one it named went, and another that went came back elsewhere": ({"top": rs(ROOT, "use crate::a::ok;"), **AB}, {"top": rs(ROOT, "use crate::c::ok;"), "a": "", "b": "", "c": rs(FREE)}, {"top::root"}),
    "so for a method": ({"top": rs(METHOD, "use crate::a::S;"), "a": rs(TYPE % "self.n > 0"), "b": rs(TYPE % "true")}, {"top": rs(METHOD, "use crate::c::S;"), "a": "", "b": "", "c": rs(TYPE % "true")}, {"c::S::low"}),
    "the import that proofs read turns": ({"top": rs(ROOT, GHOST % ("a", "b")), **AB}, {"top": rs(ROOT, GHOST % ("b", "b"))}, {"top::root"}),
}
DEFAULT = """pub trait Rule {
    spec fn code() -> int;
    open spec fn good(x: int) -> bool { x == Self::code() }
}
pub struct S;
impl Rule for S {
    open spec fn code() -> int { %d }
}"""
MACRO = "use crate::{a, b};\nmacro_rules! low {\n    ($x:expr) => { %s::ok($x) };\n}"
BARE_RULE = "pub trait Rule { spec fn ok(&self, x: int) -> bool; }"
EVERY = "impl<X> Rule for X {\n    open spec fn ok(&self, x: int) -> bool { %s }\n}"
CLAUSE = "pub enum M { A { n: int }, B }\npub open spec fn root(m: M, x: int) -> bool\n    recommends\n        m matches M::A { n } && n > 0,\n{\n    x > %d\n}"
AXIOM = "pub uninterp spec fn f(x: int) -> int;\n#[verifier::external_body]\npub broadcast proof fn ax(x: int)\n    ensures\n        #[trigger] f(x) > %d,\n{\n}"
READS_F = rs("pub open spec fn root(x: int) -> bool { f(x) > 0 }", "use crate::a::f;")
# A call by the trait's name, a macro's text, a type by another name, a clause with braces: the definition behind it changes.
SHAPES = {
    "11 by the trait's name": ({"top": rs("pub open spec fn root(s: S, x: int) -> bool { Rule::ok(&s, x) }", "use crate::a::{Rule, S};"), "a": rs(rule(0))}, {"a": rs(rule(1))}, {"a::S::ok"}),
    "12 <S as Rule>::ok, beside a free ok": ({"top": rs("pub open spec fn root(s: S, x: int) -> bool { <S as Rule>::ok(&s, x) }\n" + FREE, "use crate::a::{Rule, S};"), "a": rs(rule(0))}, {"a": rs(rule(1))}, {"a::S::ok"}),
    "13 a trait's default text calls Self::code()": ({"top": rs("pub open spec fn root(x: int) -> bool { S::good(x) }", "use crate::a::{Rule, S};"), "a": rs(DEFAULT % 0)}, {"a": rs(DEFAULT % 1)}, {"a::S::code"}),
    "20 a macro in a body": ({"top": rs(ROOT.replace("ok(x)", "low!(x)"), MACRO % "b"), **AB}, {"top": rs(ROOT.replace("ok(x)", "low!(x)"), MACRO % "a")}, {"top::low!"}),
    "a macro's text names what its caller imports": ({"top": rs(ROOT.replace("ok(x)", "low!(x)"), "use crate::a::ok;\nuse crate::c::low;"), **AB, "c": "macro_rules! low {\n    ($x:expr) => { ok($x) };\n}\npub(crate) use low;\n"},
                                                     {"top": rs(ROOT.replace("ok(x)", "low!(x)"), "use crate::b::ok;\nuse crate::c::low;")}, {"top::root"}),
    "a type parameter has the name of an imported type": (
        {"top": rs("pub open spec fn root<S: Rule>(s: S, x: int) -> bool { S::ok(&s, x) }", "use crate::a::Rule;\nuse crate::b::S;"), "a": rs(rule(0)), "b": rs("pub struct S;\nimpl S { pub open spec fn ok(&self, x: int) -> bool { true } }")},
        {"a": rs(rule(1))}, {"a::S::ok"}),
    "so does one of its impl": (
        {"top": rs("pub struct Of<S> { pub s: S }\nimpl<S: Rule> Of<S> { pub open spec fn low(&self) -> bool { S::ok(&self.s, 1) } }\npub open spec fn root(o: Of<int>) -> bool { o.low() }", "use crate::a::Rule;\nuse crate::b::S;"),
         "a": rs(rule(0)), "b": rs("pub struct S;\nimpl S { pub open spec fn ok(&self, x: int) -> bool { true } }")}, {"a": rs(rule(1))}, {"a::S::ok"}),
    "a bound names an associated type": (
        {"top": rs("pub open spec fn root<R: Rule<State = int>>(r: R) -> bool { r.ok(1) }", "use crate::a::Rule;"), "a": rs("pub trait Rule { type State; spec fn ok(&self, x: int) -> bool; }\npub struct S;\nimpl Rule for S {\n    type State = int;\n    open spec fn ok(&self, x: int) -> bool { true }\n}")},
        {"a": rs("pub trait Rule { type State; spec fn ok(&self, x: int) -> bool; }\npub struct S;\nimpl Rule for S {\n    type State = nat;\n    open spec fn ok(&self, x: int) -> bool { true }\n}")}, {"a::S::State"}),
    "E1 T::name, and the impl is for every type": (
        {"top": rs("pub open spec fn root(s: S) -> bool { S::ok(&s, 1) }", "use crate::a::{Rule, S};"), "a": rs(BARE_RULE + "\npub struct S { pub n: int }"), "b": rs(EVERY % "true", "use crate::a::Rule;")},
        {"b": rs(EVERY % "false", "use crate::a::Rule;")}, {"b::X::ok"}),
    "E4 U::name, and the impl is for another library's type": (
        {"top": rs("pub open spec fn root(s: U) -> bool { U::ok(&s, 1) }", "use crate::a::{Rule, U};"), "a": rs(BARE_RULE + "\npub type U = Seq<int>;"), "b": rs((EVERY % "true").replace("<X>", "").replace("for X", "for Seq<int>"), "use crate::a::Rule;")},
        {"b": rs((EVERY % "false").replace("<X>", "").replace("for X", "for Seq<int>"), "use crate::a::Rule;")}, {"b::Seq::ok"}),
    "F1 a file that a test names by its path too": (
        {"lib": LIB + '#[cfg(test)]\n#[path = "a.rs"]\nmod helper;\n', "top": rs(ROOT, "use crate::a::*;"), **AB}, {"a": rs(HIGH)}, {"a::ok"}),
    "41 a method in `impl Alias`": ({"top": rs(METHOD, "use crate::a::S;"), "a": rs("pub struct S { pub n: int }\npub type U = S;\nimpl U { pub open spec fn low(&self) -> bool { self.n > 0 } }")},
                                    {"a": rs("pub struct S { pub n: int }\npub type U = S;\nimpl U { pub open spec fn low(&self) -> bool { self.n > 1 } }")}, {"a::U::low"}),
    "42 `impl crate::a::S` beside another S": (
        {"top": rs(METHOD, "use crate::a::S;"), "a": rs("pub struct S { pub n: int }"), "c": rs("pub struct S { pub m: int }"), "b": rs("impl crate::a::S { pub open spec fn low(&self) -> bool { self.n > 0 } }", "use crate::c::S;")},
        {"b": rs("impl crate::a::S { pub open spec fn low(&self) -> bool { self.n > 1 } }", "use crate::c::S;")}, {"b::S::low"}),
    "A1 a brace in recommends": ({"top": rs(CLAUSE % 0)}, {"top": rs(CLAUSE % 1)}, {"top::root"}),
    "a brace in a type": ({"top": rs("pub open spec fn root(x: int) -> F<{ 2 }> { low(x) }\npub struct F<const N: usize>;\npub uninterp spec fn low(x: int) -> F<2>;\n")},
                          {"top": rs("pub open spec fn root(x: int) -> F<{ 2 }> { low(x + 1) }\npub struct F<const N: usize>;\npub uninterp spec fn low(x: int) -> F<2>;\n")}, {"top::root"}),
    "90 an axiom changes": ({"top": READS_F, "a": rs(AXIOM % 0)}, {"a": rs(AXIOM % -1)}, {"a::ax"}),
    "an axiom comes": ({"top": READS_F, "a": rs(AXIOM.split("\n")[0])}, {"a": rs(AXIOM % 0)}, {"a::ax"}),
    "an axiom goes": ({"top": READS_F, "a": rs(AXIOM % 0)}, {"a": rs(AXIOM.split("\n")[0])}, {"a::ax"}),
    "an axiom is used in one more place": ({"top": READS_F, "a": rs(AXIOM % 0)}, {"b": rs("broadcast use crate::a::ax;")}, {"a::ax"}),
}
F, NOT_F, GHOST_ON, GHOST_OFF = (f"#[cfg({x})]\n" for x in ('feature = "x"', 'not(feature = "x")', "verus_keep_ghost", "not(verus_keep_ghost)"))
OK = rs(ROOT, "use crate::a::ok;")
HELD = "#[verifier::external_body]\n"
# A `cfg` is a part of what its definition says, and an axiom is one whatever stands around its attribute.
SHAPES |= {
    "01 two cfg swap places": ({"top": OK, "a": rs(F + LOW + "\n" + NOT_F + FREE)}, {"a": rs(NOT_F + LOW + "\n" + F + FREE)}, {"a::ok"}),
    "02 what proofs read and what they do not swap": ({"top": OK, "a": rs(GHOST_ON + LOW + "\n" + GHOST_OFF + FREE)}, {"a": rs(GHOST_OFF + LOW + "\n" + GHOST_ON + FREE)}, {"a::ok"}),
    "04 a cfg moves to the other definition": ({"top": OK, "a": rs(LOW + "\n" + F + FREE)}, {"a": rs(F + LOW + "\n" + FREE)}, {"a::ok"}),
    "the cfg of the block around it changes": ({"top": rs(METHOD, "use crate::a::S;"), "a": rs(TYPE.replace("impl", F + "impl") % "true")}, {"a": rs(TYPE.replace("impl", NOT_F + "impl") % "true")}, {"a::S::low"}),
    "41 a doc line under an axiom's attribute": ({"top": READS_F, "a": rs(AXIOM.split("\n")[0])}, {"a": rs(AXIOM.replace(HELD, HELD + "/// f is positive.\n") % 0)}, {"a::ax"}),
    "44 an axiom's attribute over lines": ({"top": READS_F, "a": rs(AXIOM.split("\n")[0])}, {"a": rs(AXIOM.replace(HELD, HELD + "#[doc(\n    hidden\n)]\n") % 0)}, {"a::ax"}),
    "50 no comma before `decreases`": ({"top": rs(CLAUSE.replace(" && n > 0,", "\n    decreases x") % 0)}, {"top": rs(CLAUSE.replace(" && n > 0,", "\n    decreases x") % 1)}, {"top::root"}),
}
PATHS = '%s#[path = "%s.rs"]\npub mod q;\npub mod top;\npub mod c;\n'
# A file of the claim changed, and nothing above names how: the file is asked.
NET = {
    "11 the cfg of a module that the claim's file declares": ({"lib": F + LIB, "top": OK, **AB}, {"lib": NOT_F + LIB}, {f"{SRC}lib.rs"}),
    "the cfg of an import": ({"top": rs(ROOT, F + "use crate::a::ok;"), **AB}, {"top": rs(ROOT, NOT_F + "use crate::a::ok;")}, {f"{SRC}top.rs"}),
    "21 beside another ask": ({"top": rs(ROOT, F + "use crate::a::ok;"), **AB}, {"top": rs(ROOT, NOT_F + "use crate::a::ok;"), "a": rs(HIGH)}, {f"{SRC}top.rs", "a::ok"}),
    "the build that has the root changes": ({"top": '#[cfg(feature = "x")]\n' + FREE.replace("ok", "root") + "\n"}, {"top": '#[cfg(feature = "y")]\n' + FREE.replace("ok", "root") + "\n"}, {"top::root"}),
    "a bound of an impl changes": ({"top": rs(METHOD.replace("S)", "S<int>)"), "use crate::a::S;"), "a": rs("pub struct S<T> { pub n: T }\nimpl<T> S<T> { pub open spec fn low(&self) -> bool { true } }")},
                                   {"a": rs("pub struct S<T> { pub n: T }\nimpl<T: Copy> S<T> { pub open spec fn low(&self) -> bool { true } }")}, {f"{SRC}a.rs"}),
}
WRITES = "macro_rules! gen {\n    ($t:ident, $n:expr) => {\n        verus! {\n        impl $t {\n            pub open spec fn low(&self) -> bool { self.n > $n }\n        }\n        }\n    };\n}\nverus! {\npub struct S { pub n: int }\n}\ngen!(S, %d);\n"
NAMED = "#[macro_export]\nmacro_rules! gen {\n    ($f:ident) => {\n        verus! {\n        pub open spec fn $f(x: int) -> bool { x > %d }\n        }\n    };\n}\n"
METHODS = "macro_rules! gen {\n    ($t:ident, $f:ident, $n:expr) => { verus! { %spub open spec fn $f(&self) -> bool { self.n > $n }%s } };\n}\n%s\n"
CONST = "macro_rules! gen {\n    ($f:ident, $n:expr) => {\n        verus! {\n        pub const $f: u8 = $n;\n        }\n    };\n}\ngen!(LOW, %d);\n"
BY = {"top": rs(ROOT.replace("ok(", "low("), "use crate::a::low;"), "a": "crate::gen!(low);\n", "b": NAMED % 0}
# What the walk cannot settle is refused, with its place.
REFUSED = {
    "21 a macro writes a method": ({"top": rs(METHOD, "use crate::a::S;"), "a": WRITES % 0}, {"a": WRITES % 1}, "a.rs: the macro `gen!`, which writes a spec fn whose name its call does not give, is not followed"),
    "a method whose name the call gives": (
        {"top": rs(METHOD, "use crate::b::S;"), "b": rs("pub struct S { pub n: int }"), "a": METHODS % ("impl $t { ", " }", "gen!(S, low, 0);")}, {"a": METHODS % ("impl $t { ", " }", "gen!(S, low, 9);")}, "a.rs: the macro `gen!`, which writes a method, is not followed"),
    "a macro called inside an impl": (
        {"top": rs(METHOD, "use crate::b::S;"), "b": rs("pub struct S { pub n: int }"), "a": METHODS % ("", "", "impl crate::b::S {\n    gen!(S, low, 0);\n}")}, {"a": METHODS % ("", "", "impl crate::b::S {\n    gen!(S, low, 9);\n}")},
        "a.rs: the macro `gen!`, which writes a spec fn, called inside an `impl` or a `trait`, is not followed"),
    "22 a macro of another file writes the spec fn": (BY, {"b": NAMED % 1}, f"the macro `gen!` writes a spec fn, and {SRC}a.rs calls it from another file than its own"),
    "23 and another low exists": ({**BY, "c": rs(FREE.replace("ok", "low"))}, {"b": NAMED % 1}, "the macro `gen!` writes a spec fn"),
    "31 a macro writes a const, and another of its name exists": (
        {"top": rs("pub open spec fn root(x: int) -> bool { x > LOW }", "use crate::a::LOW;"), "a": CONST % 0, "b": rs("pub const LOW: u8 = 0;")}, {"a": CONST % 9},
        "`LOW`, read by verify::top::root, is imported as crate::a::LOW, and nothing this walk reads defines that"),
    "70 an import through a #[path] module": ({"lib": PATHS % ("", "a"), "top": rs(ROOT, "use crate::q::ok;"), **AB}, {"lib": PATHS % ("", "b")}, "is imported as crate::q::ok, and nothing"),
    "71 a #[path] module, and a file at its plain name": ({"lib": '#[path = "a.rs"]\npub mod b;\npub mod top;\npub mod c;\n', "top": rs(ROOT, "use crate::b::ok;"), **AB}, {"a": rs(HIGH)}, "lib.rs: the module `b` is the file a.rs, but a file has its plain name too"),
    "A2 when_used_as_spec": ({"top": rs(METHOD, "use crate::a::S;"), "a": rs("pub struct S { pub n: u8 }")}, {"a": rs("pub struct S { pub n: u8 }\nimpl S {\n    #[verifier::when_used_as_spec(low_spec)]\n    pub fn low(&self) -> bool { self.n > 0 }\n}")},
                             "a.rs: `when_used_as_spec` at line 6 is not followed"),
    "A3 x[i] is spec_index": ({"top": rs("pub open spec fn root(s: S) -> bool { s[0] > 0 }", "use crate::a::S;"), "a": rs("pub struct S { pub s: Seq<int> }")},
                              {"a": rs("pub struct S { pub s: Seq<int> }\nimpl S { pub open spec fn spec_index(self, i: int) -> int { self.s[i + 1] } }")}, "a.rs: `spec fn spec_index` at line 5 is not followed"),
    "one name by two paths": ({"top": rs(ROOT, '#[cfg(feature = "x")]\nuse crate::a::ok;\n#[cfg(not(feature = "x"))]\nuse crate::b::ok;'), **AB}, {"a": rs(HIGH)},
                              "top.rs: `ok`, imported in one module as crate::a::ok and as crate::b::ok, is not followed"),
}
# What the walk reads: `use` lines are their module's own, and a circle of re-exports hides nothing.
READ = {
    "31 a glob through a glob": ({"top": rs(ROOT, "use crate::b::*;"), "a": rs(LOW), "b": "pub use crate::a::*;\n"}, {"a": rs(HIGH)}, {"a::ok"}),
    "61 an inner module's own, beside an import of its file": (
        {"top": rs(ROOT.replace("ok(", "mid("), "use crate::a::inner::mid;"), "a": rs(INNER % 0, "use crate::b::ok;"), "b": rs(FREE)}, {"a": rs(INNER % 1, "use crate::b::ok;")}, {"a::inner::ok"}),
    "62 two inner modules import two": ({"top": rs(TWO), **AB}, {"a": rs(HIGH)}, {"a::ok"}),
    "a fn's own import is not its file's": ({"top": rs(ROOT + "\nfn run() {\n    use crate::b::ok;\n}", "use crate::a::ok;"), **AB}, {"a": rs(HIGH)}, {"a::ok"}),
    "a circle of globs": ({"top": rs(ROOT.replace("ok(x)", "ok(x) && low(x)"), "use crate::b::low;\nuse crate::c::ok;"), "a": rs(LOW),
                           "b": "pub use crate::c::*;\npub open spec fn low(x: int) -> bool { ok(x) }\n", "c": "pub use crate::b::*;\npub use crate::a::*;\n"}, {"a": rs(HIGH)}, {"a::ok"}),
    "10 a trait's impl": ({"top": rs("pub open spec fn root(s: S, x: int) -> bool { s.ok(x) }", "use crate::a::*;"), "a": rs(rule(0))}, {"a": rs(rule(1))}, {"a::S::ok"}),
}
# Controls: the names stand for the same things.
SAME = {
    "01 a comment": ({"top": rs(ROOT, "use crate::a::ok;"), **AB}, {"a": rs("// note\n" + LOW)}, set()),
    "the same import, spelled otherwise": ({"top": rs(ROOT, "use crate::a::ok;"), "c": "pub use crate::a::ok;\n", **AB}, {"top": rs(ROOT, "use crate::c::*;")}, set()),
    "a definition moves, and its import follows": ({"top": rs(ROOT, "use crate::a::ok;"), "a": rs(LOW)}, {"top": rs(ROOT, "use crate::c::ok;"), "a": "", "c": rs(LOW)}, set()),
    "a trait moves": ({"top": rs(METHOD, "use crate::a::{One, S};"), **TRAITS},
                      {"top": rs(METHOD, "use crate::a::S;\nuse crate::c::One;"), "a": TRAITS["a"].replace("pub trait One { spec fn low(&self) -> bool; }\n", "").replace("impl One", "impl crate::c::One"),
                       "c": rs("pub trait One { spec fn low(&self) -> bool; }")}, set()),
    "a type moves with its method, and another type's method of that name moves too": (
        {"top": rs(METHOD, "use crate::a::S;"), "a": rs(TYPE % "self.n > 0"), "b": rs((TYPE % "true").replace(" S ", " T "))},
        {"top": rs(METHOD, "use crate::c::S;"), "a": "", "b": "", "c": rs(TYPE % "self.n > 0")}, set()),
    "another definition of a name read elsewhere": ({"top": rs(ROOT, "use crate::a::ok;"), "a": rs(LOW)}, {"c": rs(FREE)}, set()),
}


class ClaimReach(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="claim-reach."))
        self.addCleanup(shutil.rmtree, self.d)
        self.addCleanup(setattr, needs_sign, "ROOTS", needs_sign.ROOTS)
        roots = 'premises = ["verify::top::root"]\nconclusions = []\ncontracts = []\nends = []\nsign = ["coral/core/spec/"]\noutside = ["Some", "None", "Seq"]\n'
        needs_sign.ROOTS = tomllib.loads(roots)
        self.put({needs_sign.ROOTS_FILE: roots, "coral/core/spec/Cargo.toml": '[package]\nname = "verify"\n'})
        self.git("init", "-q")

    def git(self, *a: str) -> str:
        return subprocess.run(["git", "-C", str(self.d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a],
                              capture_output=True, text=True, check=True).stdout.strip()

    def put(self, files: dict[str, str]) -> None:
        for rel, text in files.items():
            (self.d / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.d / rel).write_text(text)

    def commit(self, files: dict[str, str]) -> str:
        self.put({f"{SRC}{name}.rs": text for name, text in files.items()})
        self.git("add", "-A")
        self.git("commit", "-qm", "c", "--allow-empty")
        return self.git("rev-parse", "HEAD")

    def check(self, cases: dict) -> None:
        for name, (base, head, want) in cases.items():
            with self.subTest(name):
                b, h = self.commit({"lib": LIB, "a": "", "b": "", "c": "", **base}), self.commit(head)
                if isinstance(want, str):
                    with self.assertRaisesRegex(RuntimeError, re.escape(want)):
                        needs_sign.measure(self.d, b, h)
                    continue
                self.assertEqual({k.removeprefix("verify::") for k in needs_sign.measure(self.d, b, h)[0]}, want)

    def test_a_name_that_stands_for_another_definition_asks(self):
        self.check(NAMES)

    def test_what_the_imports_lead_to_is_read(self):
        self.check(READ)

    def test_a_call_that_does_not_name_its_definition_is_followed(self):
        self.check(SHAPES)

    def test_a_change_no_rule_names_asks_for_the_file(self):
        self.check(NET)

    def test_what_a_name_without_its_owner_may_mean(self):
        """`s.low()` is not taken for a free fn `low` of a crate built on this one: else a change is asked a sign for it by mistake."""
        k, trait = "coral/core/k/src/lib.rs", "pub trait Rule { spec fn low(&self) -> bool; }"
        self.put({"coral/core/k/Cargo.toml": '[package]\nname = "k"\n[dependencies]\nverify = { path = "../spec" }\n', k: ""})
        top = rs("pub open spec fn root<T: Rule>(s: T) -> bool { s.low() }\n" + trait)
        for name, base, head, want in (
                ("a free fn of the same crate", {"a": rs(FREE.replace("ok", "low"))}, {"a": rs(LOW.replace("ok", "low"))}, set()),
                ("a free fn of a crate above", {"/": rs(FREE.replace("ok", "low"))}, {"/": rs(LOW.replace("ok", "low"))}, set()),
                ("a method of its own of a type above", {"/": rs(TYPE % "true")}, {"/": rs(TYPE % "self.n > 0")}, set()),
                # `Use::Row` is read for a test's struct Row, and a local `named(x)` for a method. A rename of either changed the answer.
                ("a type that has a variant's name", {"a": rs("pub enum U { Row, Pick }\npub struct Row { pub x: int }"), "top": rs("pub open spec fn root(u: U) -> bool { u == U::Row }", "use crate::a::U;")},
                 {"a": rs("pub enum U { Row, Pick }\npub struct Row { pub x: nat }")}, set()),
                ("a free fn that has a local's name", {"a": rs(LOW), "top": rs("pub open spec fn root(x: int) -> bool { let ok = |n: int| n > 0; ok(x) }")}, {"a": rs(HIGH)}, set()),
                ("a method that has a local's name", {"a": rs(TYPE % "true"), "top": rs("pub open spec fn root(s: S) -> bool { let low = |n: int| n > 0; low(1) }", "use crate::a::S;")}, {"a": rs(TYPE % "self.n > 0")}, set()),
                ("what only tests hold", {"a": "#[cfg(test)]\nmod tests;\n", "top": rs("pub open spec fn root(s: S) -> bool { ok(1) }\npub struct S;", "use crate::b::ok;"), "a/tests": rs(FREE), "b": "pub use crate::c::*;\n", "c": rs(LOW)},
                 {"a/tests": rs(HIGH)}, set()),
                # A generic caller runs it, though its crate does not know this one.
                ("the trait's impl in a crate above", {"/": rs((TYPE % "true").replace("impl", "impl verify::top::Rule for").replace("pub open", "open"))},
                 {"/": rs((TYPE % "self.n > 0").replace("impl", "impl verify::top::Rule for").replace("pub open", "open"))}, {"k::S::low"})):
            with self.subTest(name):
                self.put({k: base.pop("/", "")})
                b = self.commit({"lib": LIB, "a": "", "b": "", "c": "", "top": top, "a/tests": "", **base})
                self.put({k: head.pop("/")} if "/" in head else {})
                asks, listed, _ = needs_sign.measure(self.d, b, self.commit(head))
                self.assertEqual({x.removeprefix("verify::") for x in (*asks, *listed)}, want)

    def test_a_file_that_only_a_tests_path_names_is_no_part_of_the_claim(self):
        """`#[cfg(test)] #[path = "a/more.rs"] mod tests;` brings in a test's file, as step_loop.rs of coral-server-worker does; one that a plain `mod` or another `path =` names too is read."""
        path = '#[path = "a/more.rs"]\nmod %s;\n'
        for a, only in (("#[cfg(test)]\n" + path % "tests", True), ("#[cfg(test)]\n" + path % "tests" + "mod more;\n", False), ("#[cfg(test)]\n" + path % "tests" + path % "served", False), (path % "tests", False)):
            with self.subTest(a):
                tree = needs_sign.claim_reach.Tree(self.d, self.commit({"lib": LIB, "a": a, "b": "", "c": "", "top": rs(LOW), "a/more": rs(HIGH)}))
                self.assertEqual("verify::a::more::ok" in tree.defs, not only)

    def test_a_file_in_each_folder_of_the_list_is_read(self):
        """A file planted in each folder of DIRS is seen, in the three crates of tests/ that hold proofs too, and in no other crate of tests/. With the folder off the list nobody sees the file, and
        a `sign` line that names the folder is an error: so does the lander's tool on main end where it does not know a folder of the change."""
        reach, held = needs_sign.claim_reach, {f"coral/tests/{x}" for x in ("block-diffusion-plugins", "simulated-backend", "simulated-driver")}
        self.assertLessEqual(held, set(reach.DIRS))
        for folder in (*reach.DIRS, "coral/tests/another"):
            crate, name = folder if folder.startswith("coral/tests/") else f"{folder}/planted", "planted-" + folder.rpartition("/")[2]
            self.put({f"{crate}/Cargo.toml": f'[package]\nname = "{name}"\n', f"{crate}/src/lib.rs": rs(LOW)})
        base = self.commit({"lib": LIB, "a": "", "b": "", "c": "", "top": rs("pub open spec fn root(x: int) -> bool { x > 0 }")})
        roots = (self.d / needs_sign.ROOTS_FILE).read_text()
        self.put({needs_sign.ROOTS_FILE: roots.replace("sign = [", "sign = [" + "".join(f'"{x}/", ' for x in sorted(held)))})
        head = self.commit({"top": rs("pub open spec fn root(x: int) -> bool { x > 1 }")})
        self.assertIn("verify::top::root", needs_sign.measure(self.d, base, head)[0])
        for folder in (*reach.DIRS, "coral/tests/another"):
            seen = f"planted_{folder.rpartition('/')[2].replace('-', '_')}::ok"
            with self.subTest(folder):
                self.assertEqual(seen in reach.Tree(self.d, head).defs, folder in reach.DIRS)
                with mock.patch.object(reach, "DIRS", tuple(x for x in reach.DIRS if x != folder)):  # planted
                    self.assertNotIn(seen, reach.Tree(self.d, head).defs)
                    if folder in held:
                        with self.assertRaisesRegex(RuntimeError, re.escape(f"`sign` directory {folder}/ of {needs_sign.ROOTS_FILE} holds no source file")):
                            needs_sign.measure(self.d, base, head)

    def test_a_path_in_or_to_a_root_is_not_followed(self):
        """What a root shows stands in its own files and in the one session that every root fills in: a `path =` there, or to one, is refused."""
        crate = '[package]\nname = "%s"\n[dependencies]\nverify = { path = "../../../core/spec" }\n'
        app = "coral/engines/one/card/src/"
        root, session, at = "coral/engines/shared/a/src/", "coral/runtime/root-session/src/", '#[path = "%s"]\nmod s;\n'
        self.put({"coral/engines/shared/a/Cargo.toml": crate % "a", "coral/runtime/root-session/Cargo.toml": crate % "coral-runtime-root-session",
                  f"{root}lib.rs": "mod t;\n", f"{root}t.rs": "", f"{session}lib.rs": "mod t;\n", f"{session}t.rs": "",
                  "coral/engines/one/card/Cargo.toml": crate % "card", f"{app}lib.rs": "mod t;\n", f"{app}t.rs": ""})
        self.assertEqual(needs_sign.claim_reach.Tree(self.d, self.commit({})).unread, [])  # positive control
        to = "../../../engines/shared/a/src/t.rs"
        for file, text in ((f"{root}lib.rs", at % "t.rs"), (f"{root}t.rs", at % "../../b/src/s.rs"), (f"{root}lib.rs", '#[cfg_attr(all(), path = "t.rs")]\nmod s;\n'),
                           (f"{session}lib.rs", at % "t.rs"), (f"{SRC}lib.rs", at % to), (f"{SRC}a.rs", at % f"../{to}"), (f"{SRC}lib.rs", at % "../../../runtime/root-session/src/t.rs"), (f"{SRC}lib.rs", f'#[cfg_attr(feature = "x", path = r"{to}")]\nmod s;\n'),
                           # an application beside the roots names one with no "engines" in its path, and the session of its own model
                           (f"{app}lib.rs", at % "../../../shared/a/src/t.rs"), (f"{app}lib.rs", at % "../../card-session/src/t.rs"), (f"{SRC}lib.rs", at % "../../../engines/one/card-session/src/t.rs")):
            with self.subTest(file=file, text=text):
                was = (self.d / file).read_text() if (self.d / file).is_file() else ""
                self.put({file: was + text})
                unread = needs_sign.claim_reach.Tree(self.d, self.commit({})).unread
                self.assertTrue(any(x.startswith(f"{file}: a `path =` in or to a server's root") for x in unread), unread)
                self.put({file: was})

    def test_the_session_that_every_root_fills_in_is_shown_as_a_roots_own(self):
        crate = '[package]\nname = "%s"\n[dependencies]\nverify = { path = "../../../core/spec" }\n'
        says = "pub struct S { x: u8 }\nimpl S {\n    pub fn ask(&self) -> (r: bool)\n        ensures\n            r == ok(1),\n    {\n        true\n    }\n}"
        self.put({"coral/engines/shared/a/Cargo.toml": crate % "a", "coral/runtime/root-session/Cargo.toml": crate % "coral-runtime-root-session", "coral/runtime/other/Cargo.toml": crate % "coral-other",
                  "coral/engines/shared/a/src/lib.rs": "pub use coral_runtime_root_session::S;\n", "coral/runtime/root-session/src/lib.rs": rs(says, "use verify::a::ok;"), "coral/runtime/other/src/lib.rs": rs(says, "use verify::a::ok;")})
        tree = needs_sign.claim_reach.Tree(self.d, self.commit({"a": rs(LOW)}))
        self.assertEqual(tree.shown(), ["coral_runtime_root_session::S::ask"])
        self.assertFalse([x for x in tree.unread if "pub use" in x], tree.unread)

    def test_a_path_in_or_to_the_session_of_the_roots_is_not_followed(self):
        crate = '[package]\nname = "%s"\n[dependencies]\nverify = { path = "../../../core/spec" }\n'
        session, at = "coral/runtime/root-session/src/", '#[path = "%s"]\nmod s;\n'
        self.put({"coral/runtime/root-session/Cargo.toml": crate % "coral-runtime-root-session", f"{session}lib.rs": "mod t;\n", f"{session}t.rs": ""})
        self.assertEqual(needs_sign.claim_reach.Tree(self.d, self.commit({})).unread, [])  # positive control
        for file, text in ((f"{session}lib.rs", at % "../../other/src/hidden.rs"), (f"{session}lib.rs", at % "t.rs"), (f"{session}t.rs", '#[cfg_attr(all(), path = "../t.rs")]\nmod s;\n'), (f"{SRC}lib.rs", at % "../../../runtime/root-session/src/t.rs")):
            with self.subTest(file=file, text=text):
                was = (self.d / file).read_text() if (self.d / file).is_file() else ""
                self.put({file: was + text})
                unread = needs_sign.claim_reach.Tree(self.d, self.commit({})).unread
                self.assertTrue(any(x.startswith(f"{file}: a `path =` in or to ") for x in unread), unread)
                self.put({file: was})

    # `opening.0.checked(..)` is `CheckedLoadPlan::checked`: the claim is not read into each impl of a trait with a method `checked`.
    OWN = "pub struct S { pub n: int }\nimpl S { pub open spec fn low(&self) -> bool { %s } }"
    OTHER = "pub trait Rule { spec fn low(&self) -> bool; }\npub struct T;\nimpl Rule for T { open spec fn low(&self) -> bool { %s } }"

    def reads(self, top: str, own: str, other: str) -> set[str]:
        """Which of the two methods `low`, of the type S itself (a) and of the trait's impl (b), `top::root` reads: each is changed alone."""
        out = set()
        base = {"lib": LIB, "c": "", "top": rs(top, "use crate::a::S;\nuse crate::b::Rule;"), "a": rs(own % "true"), "b": rs(other % "true", "use crate::a::S;")}
        for name, text in (("a", own), ("b", other)):
            b = self.commit(base)
            out |= {k.removeprefix("verify::") for k in needs_sign.measure(self.d, b, self.commit({name: rs(text % "false", "use crate::a::S;" if name == "b" else "")}))[0]}
        return out

    def test_a_method_of_the_receivers_own_type_is_no_traits(self):
        for name, args, call in (("a value", "s: S", "s.low()"), ("a reference", "s: &S", "s.low()"), ("a reference with a lifetime", "x: int, s: &'a S", "s.low()"),
                                 ("a tuple's part", "o: (int, S), x: int", "o.1.low()"), ("a part's part", "o: ((S, int), int)", "o.0.0.low()"), ("a reference to a tuple", "o: &(S, int)", "o.0.low()"),
                                 ("a tuple of references", "o: (&S, int)", "o.0.low()"), ("beside a closure of another name", "s: S", "s.low() && forall|t: int| t > 0"),
                                 ("by its path", "s: crate::a::S", "s.low()")):
            with self.subTest(name):
                self.assertEqual(self.reads(f"pub open spec fn root<'a, R: Rule>({args}) -> bool {{ {call} }}", self.OWN, self.OTHER), {"a::S::low"})
        by_value = self.OWN.replace("&self", "self")
        self.assertEqual(self.reads("pub open spec fn root(s: S) -> bool { s.low() }", by_value, self.OTHER.replace("&self", "self").replace("for T", "for S")), {"a::S::low"})

    def test_control_every_method_of_the_name_is_read_where_the_type_is_not_proved(self):
        root = "pub open spec fn root%s(%s) -> bool { %s }"
        for name, top, own, other in (
                ("a type parameter", root % ("<R: Rule>", "s: R, t: S", "s.low()"), None, None),
                ("a type parameter with the type's name", root % ("<S: Rule>", "s: S, t: crate::a::S", "s.low()"), None, None),
                ("a field that has a parameter's name", root % ("", "p: P, s: S", "p.s.low()") + "\npub struct P { pub s: crate::b::T }", None, None),
                ("a call's result", root % ("", "s: S", "f(s).low()") + "\npub open spec fn f(s: S) -> S { s }", None, None),
                ("its view", root % ("", "s: S", "s@.low()"), None, None),
                ("in a box", root % ("", "s: Seq<S>", "s.low()"), None, None),
                ("a part that is not there", root % ("", "o: (S, int)", "o.2.low()"), None, None),
                ("bound again by a let", root % ("<R: Rule>", "s: S, r: R", "{ let s = r; s.low() }"), None, None),
                ("bound again by a closure", root % ("<R: Rule>", "s: S, r: R", "(|s: R| s.low())(r)"), None, None),
                ("bound again by a quantifier", root % ("<R: Rule>", "s: S", "forall|i: int, s: R| #[trigger] s.low()"), None, None),
                ("bound again by a match", root % ("<R: Rule>", "s: S, r: M<R>", "match r { M::A(s) => s.low(), M::B => true }") + "\npub enum M<R> { A(R), B }", None, None),
                ("bound again by a matches", root % ("<R: Rule>", "s: S, r: M<R>", "r matches M::A(s) && s.low()") + "\npub enum M<R> { A(R), B }", None, None),
                ("another name of a type", root % ("", "s: U", "s.low()") + "\npub type U = S;", None, None),
                ("a generic type, whose method may be of other arguments", root % ("", "s: G<int>, t: S", "s.low()") + "\npub use crate::a::G;",
                 self.OWN + "\npub struct G<A> { pub a: A }\nimpl G<nat> { pub open spec fn low(&self) -> bool { true } }", None),
                ("so by its default", root % ("", "s: crate::a::G, t: S", "s.low()"), self.OWN + "\npub struct G<A = int> { pub a: A }\nimpl G<nat> { pub open spec fn low(&self) -> bool { true } }", None),
                ("a private method", root % ("", "s: S", "s.low()"), self.OWN.replace("pub open spec", "spec"), None),
                ("one that some builds have", root % ("", "s: S", "s.low()"), self.OWN.replace("impl S", '#[cfg(feature = "x")]\nimpl S'), None),
                ("a trait's that takes the value, before one that takes a reference", root % ("", "s: S", "s.low()"), None, self.OTHER.replace("&self", "self").replace("for T", "for S")),
                ("a trait's of the reference, before one that takes the value", root % ("", "s: &S", "s.low()"), self.OWN.replace("&self", "self"), self.OTHER.replace("for T", "for S"))):
            with self.subTest(name):
                got = self.reads(top, own or self.OWN, other or self.OTHER)
                self.assertTrue(any(k.startswith("b::") for k in got), got)

    def test_the_receiver_is_not_who_it_seems(self):
        """Five planted calls: each runs the trait's method, and is not settled on S's own."""
        lib, s, rule, t = LIB.replace("pub mod c;", '#[cfg(feature = "x")]\npub mod c;'), "use crate::a::S;", "use crate::a::S;\nuse crate::b::*;", "pub struct S { pub n: int }"
        root = "pub open spec fn root(s: S%s) -> bool { %s }"
        own = "impl crate::a::S { pub open spec fn low(&self) -> bool { true } }"
        macro = "macro_rules! bind {\n    ($x:ident, $v:expr, $e:expr) => { { let $x = $v; $e } };\n}\n"
        for name, base in (
                ("a trait's type parameter", {"top": rs("pub trait Go<S: Rule> { open spec fn go(&self, s: S) -> bool { s.low() } }\npub open spec fn root<G: Go<T>>(g: G, s: T) -> bool { g.go(s) }", rule)}),
                ("a macro that binds the name", {"top": rs((root % (", r: T", "bind!(s, r, s.low())")), rule + "\n" + macro)}),
                ("a field after a blank", {"top": rs((root % (", p: P", "p. s.low()")) + "\npub struct P { pub s: T }", rule)}),
                ("a field on the next line", {"top": rs((root % (", p: P", "p.\n        s.low()")) + "\npub struct P { pub s: T }", rule)}),
                ("a file that some builds have", {"lib": lib, "a": rs(t), "c": rs(own), "top": rs(root % ("", "s.low()"), rule)}),
                ("a file that says so itself", {"a": rs(t), "c": '#![cfg(feature = "x")]\n' + rs(own), "top": rs(root % ("", "s.low()"), rule)})):
            with self.subTest(name):
                b = self.commit({"lib": LIB, "c": "", "a": rs(self.OWN % "true"), "b": rs(self.OTHER % "true", s), **base})
                self.assertEqual(set(needs_sign.measure(self.d, b, self.commit({"b": rs(self.OTHER % "false", s)}))[0]), {"verify::b::T::low"})
        self.check({"control: a type between the brackets of an impl is no parameter": (
            {"top": rs("pub trait Go<A> { spec fn go(&self) -> bool; }\npub struct T;\nimpl Go<S> for T { open spec fn go(&self) -> bool { exists|s: S| s == s } }\npub open spec fn root(t: T) -> bool { t.go() }", "use crate::a::S;"),
             "a": rs(t)}, {"a": rs(t.replace("int", "nat"))}, {"a::S"})})

    def test_a_string_names_nothing(self):  # `The`, a word of a field's doc string, is no name
        text = "pub enum M { Line { #[doc = \"The line's Offset, by Rule::ok(x)\"] at: int }, Sep(char) }\npub open spec fn root(m: M) -> bool { m != M::Sep('\"') && ok(1) }\n// \"\n"
        self.check({"a doc string": ({"top": rs(text, "use crate::a::ok;"), "a": rs(LOW), "b": rs(rule(0))}, {"b": rs(rule(1))}, set()),
                    "control: what stands after it is read": ({"top": rs(text, "use crate::a::ok;"), "a": rs(LOW)}, {"a": rs(HIGH)}, {"a::ok"}),
                    **{f"code between two strings: {t}": ({"top": rs(f"pub open spec fn root(x: int) -> bool {{ {t} == t && ok(x) && u == \"b\"@ }}", "use crate::a::ok;"), "a": rs(LOW)}, {"a": rs(HIGH)}, {"a::ok"})
                       for t in ('r"a\\"@', 'r#"a " b"#@', 'br"a\\"', "['\\u{0}','\"']", "['\\x22','\"']", "['\\'','\"']", '"a\\"b"@', '"a\\\\"@')},
                    "a comment's mark in a string, after a raw one": ({"top": rs('pub open spec fn root(x: int) -> bool { r"a\\"@ == t && u == "//"@ && ok(x) }', "use crate::a::ok;"), "a": rs(LOW)}, {"a": rs(HIGH)}, {"a::ok"}),
                    "a type between two doc strings": ({"top": rs("pub struct M { #[doc = r\"a \\\"] at: S, #[doc = \"b\"] n: int }\npub open spec fn root(m: M) -> bool { m.n > 0 }", "use crate::a::S;"), "a": rs("pub struct S { pub n: int }")},
                                                       {"a": rs("pub struct S { pub n: nat }")}, {"a::S"}),
                    "control: the same word as code": ({"top": rs("pub open spec fn root(x: int) -> bool { x == The }")}, {"b": "// more\n"}, "`The`, read by verify::top::root, is defined nowhere")})

    def test_the_kind_of_a_macros_fragment_names_nothing(self):
        """`$x:ident` in the pattern of an arm is a word of the language, whatever definition has that name; in what an arm writes the same word is a name."""
        ident = lambda k: rs(f"pub open spec fn ident(x: int) -> bool {{ x > {k} }}")  # noqa: E731
        root = lambda arms, use="": rs(ROOT.replace("ok(x)", "low!(x)"), f"{use}\nmacro_rules! low {{\n{arms}}}")  # noqa: E731
        use = "use crate::a::ident;"
        cases = {
            "the kind alone": ("    ($x:ident) => { $x > 0 };\n", "", set()),
            "in a repetition, and in a second arm": ("    ($x:expr, $y:expr) => { $x > 0 };\n    ($(#[$d:meta])* $x:ident $(, $y:ident)*) => { $x > 0 };\n", use, set()),
            "control: what an arm writes calls it": ("    ($x:ident) => { ident($x) };\n", use, {"a::ident"}),
            "control: the second arm calls it": ("    ($x:expr, $y:expr) => { $x > 0 };\n    ($x:ident) => { ident($x) };\n", use, {"a::ident"}),
        }
        self.check({name: ({"top": root(arms, use), "a": ident(0)}, {"a": ident(1)}, want) for name, (arms, use, want) in cases.items()})
        self.check({"control: a type of that name in what an arm writes": (
            {"top": root("    ($x:ident) => { forall|$x: ident| $x > 0 };\n", use), "a": rs("pub type ident = int;")}, {"a": rs("pub type ident = nat;")}, {"a::ident"})})

    def test_the_name_of_a_clippy_lint_names_nothing(self):
        """An attribute on a field stands inside its type's text: `allow(clippy::type_complexity, ..)` there was read as a definition that nobody has."""
        kept = 'pub struct S {\n    #[cfg_attr(not(verus_keep_ghost), allow(clippy::type_complexity, reason = "a ghost field"))]\n    pub n: %s,\n}\npub open spec fn root(s: S) -> bool { ok(1) }'
        self.check({"the lint alone": ({"top": rs(kept % "int", "use crate::a::ok;"), "a": rs(LOW)}, {"b": rs("pub open spec fn other() -> bool { true }")}, set()),
                    "control: the field behind it is read": ({"top": rs(kept % "T", "use crate::a::{ok, T};"), "a": rs(LOW + "\npub type T = int;")}, {"a": rs(LOW + "\npub type T = nat;")}, {"a::T"}),
                    "control: a module of ours by that name is followed": (
                        {"lib": LIB + "pub mod clippy;\n", "top": rs("pub open spec fn root(x: int) -> bool { clippy::ok(x) }", "use crate::clippy;"), "clippy": rs(LOW)}, {"clippy": rs(HIGH)}, {"clippy::ok"})})

    def test_an_axiom_named_as_a_word_of_a_trust_row_asks(self):
        self.put({"coral/trust/assumptions/F.md": "| `read` | it gives the ax of the file |\n"})
        self.check({"43": ({"top": READS_F, "a": rs(AXIOM % 0)}, {"a": rs(AXIOM % -1)}, {"a::ax"})})

    def test_a_dependency_under_another_name_is_refused(self):
        self.put({"coral/core/k/Cargo.toml": '[package]\nname = "k"\n', "coral/core/k/src/lib.rs": rs(LOW)})
        self.check({"before": ({"top": rs(ROOT, "use k::ok;")}, {}, set())})
        self.put({"coral/core/k/Cargo.toml": '[package]\nname = "k"\n[lib]\nname = "other"\n'})
        self.check({"its library's name": ({"top": rs(ROOT, "use k::ok;")}, {"b": "// more\n"}, "the library of k has another name than its package")})
        self.put({"coral/core/k/Cargo.toml": '[package]\nname = "k"\n'})
        self.put({"coral/core/spec/Cargo.toml": '[package]\nname = "verify"\n[dependencies]\nj = { package = "k", path = "../k" }\n'})
        self.check({"60": ({"top": rs(ROOT, "use j::ok;")}, {"b": "// more\n"}, "coral/core/spec/Cargo.toml gives the crate k another name")})

    def test_an_axiom_a_trust_row_names_asks_nothing_here(self):
        self.put({"coral/trust/assumptions/F.md": "| `F` | `a::ax` | f is positive. |\n"})
        self.check({"in a row": ({"top": READS_F, "a": rs(AXIOM % 0)}, {"a": rs(AXIOM % -1)}, set())})

    def test_an_axiom_that_a_row_from_before_the_move_names_asks_nothing_here(self):
        self.put({"coral/core/tcb/TRUSTED.d/F.md": "| `F` | `a::ax` | f is positive. |\n"})
        self.check({"in a row": ({"top": READS_F, "a": rs(AXIOM % 0)}, {"a": rs(AXIOM % -1)}, set())})

    def test_b0_what_a_caller_of_the_end_asks_stands_in_its_trait(self):
        roots = needs_sign.ROOTS_FILE
        text = (self.d / roots).read_text().replace("contracts = []\nends = []", 'contracts = ["verify::top::thm"]\nends = ["verify::top::thm"]')
        needs_sign.ROOTS = tomllib.loads(text)
        self.put({roots: text})
        body = "%s\npub proof fn thm(x: int)\n    ensures\n        x > 1,\n{\n}\npub trait P {\n    proof fn end(x: int)\n        ensures\n            x > %d;\n}\npub struct S;\nimpl P for S {\n    proof fn end(x: int)\n    {\n        thm(x);\n    }\n}"
        plain = ROOT.replace("ok(x)", "x > 0")
        self.check({"B0": ({"top": rs(body % (plain, 1))}, {"top": rs(body % (plain, 0))}, {"top::P::end"})})

    def test_code_that_runs_above_the_end_is_a_root_and_not_followed(self):
        """From the owner's exec fn over the theorem the walk does not go on by a word such as `token`: that is the whole server, 60 to 115 s."""
        roots = needs_sign.ROOTS_FILE
        text = (self.d / roots).read_text().replace("contracts = []\nends = []", 'contracts = ["verify::top::thm"]\nends = ["verify::top::thm"]')
        needs_sign.ROOTS = tomllib.loads(text)
        self.put({roots: text})
        ask = lambda kind, name, k, call: f"pub {kind}fn {name}(x: int)\n    requires\n        x > {k},\n{{\n    {call}\n}}\n"  # noqa: E731
        body = lambda a=0, b=0, c=0, d=0: rs(ROOT.replace("ok(x)", "x > 0") + "\n" + ask("proof ", "thm", 0, "") + ask("proof ", "low", a, "thm(x);") + ask("proof ", "high", b, "low(x);")  # noqa: E731
                                             + ask("", "run", c, "proof { high(x); }") + ask("", "token", d, "run(x);") + ask("", "proof", 9, "proof { high(x); }") + ask("", "last", d, "proof(x);"))
        self.check({"a proof over it": ({"top": body()}, {"top": body(a=1)}, {"top::low"}), "a proof over that": ({"top": body()}, {"top": body(b=1)}, {"top::high"}),
                    "code that uses a proof over it": ({"top": body()}, {"top": body(c=1)}, {"top::run"}), "code that calls that code": ({"top": body()}, {"top": body(d=1)}, set())})

    def ends_at_thm(self) -> None:
        roots = needs_sign.ROOTS_FILE
        text = (self.d / roots).read_text().replace("contracts = []\nends = []", 'contracts = ["verify::top::thm"]\nends = ["verify::top::thm"]')
        needs_sign.ROOTS = tomllib.loads(text)
        self.put({roots: text})

    def test_a_proof_of_the_same_name_that_cannot_be_the_one_above_the_end_is_not_followed(self):
        """A crate that is not built on that of a fn cannot call it: its own fn of that name, and what uses that, are no roots. By the name alone the contract interpreter's 2,000 proofs
        led to 25,000 names, and the walk had no end."""
        self.ends_at_thm()
        ask = lambda name, k, call: f"pub proof fn {name}(x: int)\n    requires\n        x > {k},\n{{\n    {call}\n}}\n"  # noqa: E731
        crate = lambda name, needs: {f"coral/core/{name}/Cargo.toml": f'[package]\nname = "{name}"\n[dependencies]\n' + "".join(f'{n} = {{ path = "../{d}" }}\n' for n, d in needs)}  # noqa: E731
        self.put({**crate("k", [("verify", "spec")]), **crate("over", [("k", "k")]), **crate("apart", []), "coral/core/k/src/lib.rs": rs(ask("low", 0, "thm(x);"), "use verify::top::thm;")})
        for name, wants in (("over", {"over::high"}), ("apart", set())):
            body = lambda k: {f"coral/core/{name}/src/lib.rs": rs(("" if name == "over" else ask("low", 0, "")) + ask("high", k, "low(x);"), "use k::low;" if name == "over" else "")}  # noqa: B023,E731
            self.put(body(0))
            base = self.commit({"lib": LIB, "a": "", "b": "", "c": "", "top": rs(ROOT.replace("ok(x)", "x > 0") + "\n" + ask("thm", 0, ""))})
            self.put(body(1))
            with self.subTest(name):
                self.assertEqual(set(needs_sign.measure(self.d, base, self.commit({}))[0]), wants)

    def test_only_a_use_gives_a_name_another(self):
        """A comment's `thm as other` and a cast rename nothing."""
        self.ends_at_thm()
        ask = lambda name, k, call: f"pub proof fn {name}(x: int)\n    requires\n        x > {k},\n{{\n    {call}\n}}\n"  # noqa: E731
        top = rs(ROOT.replace("ok(x)", "x > 0") + "\n" + ask("thm", 0, ""))
        for name, before, wants in (("a use", "use crate::top::{self, thm as other};", {"a::user"}), ("a comment", "// We take thm as other proofs do.", set())):
            self.check({name: ({"top": top, "a": rs(ask("user", 0, "other(x);"), before)}, {"a": rs(ask("user", 1, "other(x);"), before)}, wants)})
        text = "/// Its constants as fields.\nuse m::{constants as c, d as\n    e};\nmacro_rules! m { ($x:ident) => { use $x::f as g; } }\nfn h(n: u8) { let k = n as nat; }\n"
        self.assertEqual(needs_sign.claim_reach.renamed_in(text), {"constants": {"c"}, "d": {"e"}, "f": {"g"}})

    def test_a_head_on_many_lines_is_read_whole(self):
        """A head whose generics close with `>` on a line of its own was cut there, so its changed `requires` asked nothing."""
        roots = needs_sign.ROOTS_FILE
        text = (self.d / roots).read_text().replace("contracts = []", 'contracts = ["verify::top::thm"]')
        needs_sign.ROOTS = tomllib.loads(text)
        self.put({roots: text})
        plain, end = ROOT.replace("ok(x)", "x > 0"), "\n    requires\n        x > %d,\n{\n    let y = 1;\n}\npub proof fn next(x: int) {\n}\n"
        self.check({name: ({"top": rs(f"{plain}\npub proof fn thm{head}{end % 2}")}, {"top": rs(f"{plain}\npub proof fn thm{head}{end % 1}")}, {"top::thm"}) for name, head in {
            "generics": "<\n    A,\n    B,\n>(x: int)", "generics and a where": "<\n    A,\n>(\n    x: int,\n) where\n    A: Seq,\n", "a result":
            "(x: int) -> (r: Seq<\n    int,\n>)", "a line no formatter writes": "<\nA,\n>(x: int)"}.items()})
        self.check({"its end is not found": ({"top": rs(f"{plain}\npub proof fn thm(x: int)\n{{\n}}")}, {"top": rs(f"{plain}\npub proof fn thm(x: int")}, "where the contract of thm ends is not found")})

    def test_a_contract_named_by_its_fn_is_read(self):
        """`call_ensures(Owner::open, ..)` says what that fn promises (coral_runtime_serving's `asked_of`). Not on the list, it is refused."""
        roots = needs_sign.ROOTS_FILE
        text = (self.d / roots).read_text()
        for listed in (True, False):
            self.put({roots: text.replace("contracts = []", 'contracts = ["verify::a::Owner::open"]').replace('"Seq"', '"Seq", "call_ensures"') if listed
                      else text.replace('"Seq"', '"Seq", "call_ensures"')})
            needs_sign.ROOTS = tomllib.loads((self.d / roots).read_text())
            top = rs("pub open spec fn root(o: Owner) -> bool { call_ensures(Owner::<'static, Seq<Seq<u8>>>::open, (1,), o) }", "use crate::a::Owner;")
            owner = "pub struct Owner { pub n: u8 }\nimpl Owner {\n    pub fn open(n: u8) -> (o: Owner)\n        ensures\n            o.n == n%s,\n    {\n        Owner { n }\n    }\n}\n"
            want = {"a::Owner::open"} if listed else "`open`, read by verify::top::root, is defined nowhere"
            self.check({f"listed: {listed}": ({"top": top, "a": rs(owner % " && n > 0")}, {"a": rs(owner % "")}, want)})

    def test_a_contract_named_by_its_fn_is_that_types(self):
        """`a::Owner::open` is listed, and the claim names the `open` of b's type of the same name."""
        roots = needs_sign.ROOTS_FILE
        text = (self.d / roots).read_text().replace("contracts = []", 'contracts = ["verify::a::Owner::open"]').replace('"Seq"', '"Seq", "call_ensures"')
        needs_sign.ROOTS = tomllib.loads(text)
        self.put({roots: text})
        owner = "pub struct Owner { pub n: u8 }\nimpl Owner {\n    pub %s\n}\n"
        a, b = (rs(owner % f"fn open(n: u8) -> (o: Owner)\n        ensures\n            o.n == n{x},\n    {{\n        Owner {{ n }}\n    }}") for x in ("", " && n > 0"))
        spec = lambda x: rs(owner % f"open spec fn open(o: Owner) -> bool {{ {x} }}")  # noqa: E731
        ensures, passed = (rs(f"pub open spec fn root(o: Owner, s: Seq<Owner>) -> bool {{ {x} }}", "use crate::b::Owner;") for x in ("call_ensures(Owner::open, (1,), o)", "s.all(Owner::open)"))
        self.check({"its promise, which is not listed": ({"top": ensures, "a": a, "b": b}, {"b": a}, "`open`, read by verify::top::root, is defined nowhere"),
                    "its spec fn": ({"top": passed, "a": a, "b": spec("o.n > 0")}, {"b": spec("true")}, {"b::Owner::open"})})

    def test_a_fn_of_a_type_parameters_trait_is_the_traits(self):
        """`call_ensures(K::said, ..)` of a `K: Kernels` rests on what the trait says of `said`, its types among it. A spec fn of that name elsewhere is another's, and a
        trait that does not say it leaves it unread."""
        roots = needs_sign.ROOTS_FILE
        text = (self.d / roots).read_text().replace('"Seq"', '"Seq", "call_ensures"')
        needs_sign.ROOTS = tomllib.loads(text)
        self.put({roots: text})
        top = rs("pub open spec fn root<K: Kernels>(o: Told) -> bool { call_ensures(K::said, (1,), o) }", "use crate::a::{Kernels, Told};")
        trait = "pub struct Told { pub n: %s }\npub trait Kernels: Sized {\n    fn %s(n: u8) -> (o: Told)%s;\n}\n"
        a, other = rs(trait % ("u8", "said", "\n        ensures\n            o.n == n")), rs("pub open spec fn said(x: int) -> bool { x > 0 }")
        self.check({"what it promises": ({"top": top, "a": a}, {"a": rs(trait % ("u8", "said", ""))}, {"a::Kernels::said"}),
                    "a type of its": ({"top": top, "a": a}, {"a": rs(trait % ("u16", "said", "\n        ensures\n            o.n == n"))}, {"a::Told"}),
                    "another's of that name": ({"top": top, "a": a, "b": other}, {"b": rs("pub open spec fn said(x: int) -> bool { x > 1 }")}, set()),
                    "a trait without it": ({"top": top, "a": a}, {"a": rs(trait % ("u8", "told", ""))}, "`said`, read by verify::top::root, is defined nowhere")})

    def test_a_path_through_a_type_parameter_is_no_free_fn(self):
        """`V::held(n)` of a `V: Vendor` is what the trait or a block of it holds. A free fn `held` is never meant, so a change of it asks for nothing; one of the trait's impl does."""
        top = rs("pub open spec fn root<V: Vendor>(n: u8) -> bool { V::held(n) }", "use crate::a::Vendor;")
        a = "pub trait Vendor { spec fn held(n: u8) -> bool; }\npub struct T;\nimpl Vendor for T { open spec fn held(n: u8) -> bool { n > %d } }"
        free = "pub open spec fn held(x: int) -> bool { x > %d }"
        self.check({"a free fn of that name": ({"top": top, "a": rs(a % 0), "b": rs(free % 0)}, {"b": rs(free % 1)}, set()),
                    "a free fn beside the trait": ({"top": top, "a": rs(a % 0 + "\n" + free % 0)}, {"a": rs(a % 0 + "\n" + free % 1)}, set()),
                    "the trait's in an impl": ({"top": top, "a": rs(a % 0), "b": rs(free % 0)}, {"a": rs(a % 1)}, {"a::T::held"})})

    def test_a_type_parameters_traits_are_read_from_its_bounds(self):
        """A trait that the walk misses, or takes from the wrong place, would let another fn of that name stand for it in silence."""
        roots = needs_sign.ROOTS_FILE
        text = (self.d / roots).read_text().replace('"Seq"', '"Seq", "call_ensures", "Sized", "Into", "Go", "K"')
        needs_sign.ROOTS = tomllib.loads(text)
        self.put({roots: text})
        tr = "pub trait %s {\n    fn said(n: u8) -> (o: u8)\n        ensures\n            o == n%s;\n}\n"
        a, more, decoy = rs(tr % ("Tr", "")), rs(tr % ("Tr", " && n > 0")), rs(tr % ("Decoy", "") + "pub open spec fn said(x: int) -> bool { x > 0 }")
        call = "{ call_ensures(K::said, (1u8,), 1u8) }"
        free = lambda generics, where="", body=call: rs(f"pub open spec fn root{generics}() -> bool {where}{body}", "use crate::a::Tr;\nuse crate::b::Decoy;")  # noqa: E731
        lost = "`said`, read by verify::top::root, is defined nowhere"
        for name, top in {"a lifetime": free("<K: 'static + Tr>"), "a type of no size": free("<K: ?Sized + Tr>"), "a trait with an argument": free("<K: Into<u8> + Tr>"), "a trait for each lifetime": free("<K: for<'x> Tr>"),
                          "a default": free("<K: Tr = u8>"), "a where": free("<K>", "where K: Tr, "), "a path": free("<K: crate::a::Tr>"), "two parameters": free("<L: Into<u8>, K: Tr>"),
                          "another type's K beside it": free("<L: Go, K: Tr>", "where L::K: Decoy, ")}.items():
            self.check({name: ({"top": top, "a": a, "b": decoy}, {"a": more}, {"a::Tr::said"}), f"{name}, and the other's text": ({"top": top, "a": a, "b": decoy}, {"b": decoy.replace("o == n", "o < n").replace("x > 0", "x > 1")}, set())})
        self.check({name: ({"top": top, "a": a, "b": decoy}, {"a": more}, lost) for name, top in {
            "another type's K alone": free("<L: Go, K>", "where L::K: Decoy, "), "a word in the body": free("<K>", body="{ forall|K: Decoy| call_ensures(K::said, (1u8,), 1u8) }"),
            "a trait of a trait": free("<K: Sub>").replace("use crate::b", "use crate::a::Sub;\nuse crate::b"), "a type of a parameter": free("<L: Go>", body="{ call_ensures(L::K::said, (1u8,), 1u8) }")}.items()})
        # The bound stands in the impl's head, which is no part of the fn's text: another import, or another bound, is another promise.
        top = lambda bound, use: rs(f"pub struct S<K> {{ pub k: K }}\nimpl<K: {bound}> S<K> {{\n    pub open spec fn root() -> bool {call}\n}}\npub open spec fn root(x: int) -> bool {{ S::<u8>::root() }}", use)  # noqa: E731
        two = {"a": a, "b": rs(tr % ("Tr", " && n > 0") + tr % ("Other", " && n > 1")), "top": top("Tr", "use crate::a::Tr;\nuse crate::b::Other;")}
        self.check({"another import": (two, {"top": top("Tr", "use crate::b::Tr;\nuse crate::b::Other;")}, {"top::S::root"}), "another bound": (two, {"top": top("Other", "use crate::a::Tr;\nuse crate::b::Other;")}, {"top::S::root", "coral/core/spec/src/top.rs"}),
                    "a trait that moves asks once": ({**two, "c": ""}, {"a": "", "c": a, "top": top("Tr", "use crate::c::Tr;\nuse crate::b::Other;")}, {"c::Tr::said"})})

    def test_a_listed_spec_fn_is_read_with_its_body(self):
        roots = needs_sign.ROOTS_FILE
        text = (self.d / roots).read_text().replace("contracts = []", 'contracts = ["verify::a::S::told"]')
        needs_sign.ROOTS = tomllib.loads(text)
        self.put({roots: text})
        told = "pub struct S { pub n: u8 }\nimpl S {\n    pub closed spec fn told(&self) -> bool { %s }\n}\n"
        self.check({"its body": ({"top": rs(ROOT.replace("ok(x)", "x > 0")), "a": rs(told % "self.n > 0")}, {"a": rs(told % "true")}, {"a::S::told"})})

    def test_the_arguments_of_a_type_may_be_nested(self):
        nested = rs("pub open spec fn root(m: M) -> bool { m.a == Seq::<Seq<u8>>::empty() && m.b == Seq::<Seq<Seq<u8>>>::empty() && ok(m) }", "use crate::a::ok;")
        self.check({"empty is Seq's": ({"top": nested, "a": rs(LOW)}, {"a": rs(LOW.replace("{", "{ true ||", 1))}, {"a::ok"})})

    def test_an_open_statement_behind_a_type_parameter_asks(self):
        """Lemmas that a theorem takes as fns of traits that no type implements must be read. A check that only asks whether some type
        implements the trait is silenced by an impl for a toy, for tests or for one argument."""
        roots = needs_sign.ROOTS_FILE
        text = (self.d / roots).read_text().replace("contracts = []", 'contracts = ["verify::top::thm"]')
        needs_sign.ROOTS = tomllib.loads(text)
        self.put({roots: text})
        plain, end = ROOT.replace("ok(x)", "x > 0"), "\n    requires\n        x > 2,\n{\n}\n"
        thm = f"{plain}\npub proof fn thm<S: Lines>(x: int){end}"
        lines = "pub trait Lines {\n    proof fn one(x: int)\n        ensures\n            x > %d,\n    ;\n%s}\n"
        two = "\n    proof fn two(x: int)\n        ensures\n            x > 7,\n    ;\n"
        code = "\n    spec fn word() -> int;\n"  # a trait that types implement
        one = "%simpl%s Lines for %s {\n    proof fn one(x: int)\n    {\n    }\n}\n"
        s = "pub struct S;\n"
        use, asked = "use crate::a::*;", {"a::Lines::one"}
        weaker = lambda top, a="", more="", own="": ({"top": rs(top, use), "a": rs(lines % (1, own) + a), **({"b": more} if more else {})}, {"a": rs(lines % (0, own) + a)})  # noqa: E731
        body = lambda k: (lines % (k, "")).replace(",\n    ;", ",\n    {\n    }")  # noqa: E731
        laid = "is not laid out as rustfmt does, or a macro writes it"
        self.check({
            "one is weaker": (*weaker(thm), asked),
            "in a where clause": (*weaker(f"{plain}\npub proof fn thm<S>(x: int) where\n    S: Lines,\n{end}"), asked),
            "one more": ({"top": rs(thm, use), "a": rs(lines % (1, ""))}, {"a": rs(lines % (1, two))}, {"a::Lines::two"}),
            "a trait above the bound": (*weaker(thm.replace("S: Lines", "S: More"), "pub trait More: Lines {\n}\n"), asked),
            "a bound of a statement": (*weaker(thm.replace("S: Lines", "S: More"), "pub trait More {\n    proof fn three<T: Lines>(x: int)\n    ;\n}\n"), asked),
            "what it names": ({"top": rs(thm, use), "a": rs((lines % (1, "")).replace("x > 1", "low(x)") + "pub open spec fn low(x: int) -> bool { x > 1 }")},
                              {"a": rs((lines % (1, "")).replace("x > 1", "low(x)") + "pub open spec fn low(x: int) -> bool { x > 0 }")}, {"a::low"}),
            "a type implements it": (*weaker(thm, s + one % ("", "", "S")), asked),
            "a type implements it for a toy argument": (
                {"top": rs(thm.replace("<S: Lines>", "<L, S: Lines<L>>"), use), "a": rs((lines % (1, "")).replace("Lines", "Lines<L>") + s + (one % ("", "", "S")).replace("Lines", "Lines<int>"))},
                {"a": rs((lines % (0, "")).replace("Lines", "Lines<L>") + s + (one % ("", "", "S")).replace("Lines", "Lines<int>"))}, asked),
            "its trait gets a word of its own and an impl": ({"top": rs(thm, use), "a": rs(lines % (1, ""))}, {"a": rs(lines % (1, code) + s + (one % ("", "", "S")).replace("{\n    proof", "{\n    open spec fn word() -> int { 0 }\n    proof", 1))}, asked),
            "the root takes it no more": ({"top": rs(thm, use), "a": rs(lines % (1, ""))}, {"top": rs(thm.replace("<S: Lines>", ""), use)}, {"top::thm", "a::Lines::one"}),
            "a brace on its own line in a clause": ({"top": rs(thm, use), "a": rs((lines % (1, "")).replace("x > 1,", "{\n                x > 1\n            },"))}, {"a": rs((lines % (0, "")).replace("x > 0,", "{\n                x > 0\n            },"))}, asked),
            "its name on the next line": ({"top": rs(thm, use), "a": rs(lines % (1, two))}, {"a": rs(lines % (0, two.replace("fn two", "fn\n        two")))}, laid),
            "a macro writes one": ({"top": rs(thm, use), "a": rs(lines % (1, ""))}, {"a": rs(lines % (1, "\n    more! { x }\n"))}, laid),
            "so after one that is proved": ({"top": rs(thm, use), "a": rs(lines % (1, ""))}, {"a": rs(lines % (1, "\n    proof fn two(x: int)\n    {\n    }\n\n    more! { x }\n"))}, laid),
            "so below an attribute, by its path": ({"top": rs(thm, use), "a": rs(lines % (1, ""))}, {"a": rs(lines % (1, "\n    #[rustfmt::skip]\n    crate::more! { x }\n"))}, laid),
            **{f"so, spelled {m}": ({"top": rs(thm, use), "a": rs(lines % (1, ""))}, {"a": rs(lines % (1, f"\n    {m} {{ x }}\n"))}, laid)
               for m in ("::more!", ":: krate :: more !", "r#more!", "crate::r#in::more!", '#[doc = "]"]\n    more!', "#[a]\n    #[b(c[1])]\n    more!", "pub more!", "default more!")},
            "so, after an attribute of the block": ({"top": rs(thm, use), "a": rs(lines % (1, ""))}, {"a": rs((lines % (1, "")).replace("Lines {", "Lines {\n    #![allow(x)]\n    more! { x }"))}, laid),
            "a clause in brackets": ({"top": rs(thm, use), "a": rs((lines % (1, "")).replace("            x > 1,", "            (x) > 1,"))}, {"a": rs((lines % (0, "")).replace("            x > 0,", "            (x) > 0,"))}, asked),
            "so before all": ({"top": rs(thm, use), "a": rs(lines % (1, ""))}, {"a": rs((lines % (1, "")).replace("Lines {", "Lines {\n    more! { x }"))}, laid),
            "a macro in a clause writes none": ({"top": rs(thm, use), "a": rs((lines % (1, "")).replace("x > 1,", "seq![x, 1] =~= seq![1, x],\n            { x > 1 } ==> seq![x].len() > 0,"))},
                                                {"a": rs((lines % (0, "")).replace("x > 0,", "seq![x, 1] =~= seq![1, x],\n            { x > 0 } ==> seq![x].len() > 0,"))}, asked),
            "its generics on lines of their own": ({"top": rs(thm, use), "a": rs((lines % (1, "")).replace("one(x", "one<\n        A,\n    >(x"))},
                                                   {"a": rs((lines % (0, "")).replace("one(x", "one<\n        A,\n    >(x"))}, asked),
            "a broadcast one, last in its file": ({"top": rs(thm, use), "a": rs((lines % (1, "")).replace("proof fn", "broadcast proof fn"))}, {"a": rs((lines % (0, "")).replace("proof fn", "broadcast proof fn"))}, asked),
            "with a word of its own and no impl": (*weaker(thm, own=code), asked),
            "so, and an impl for tests only": (*weaker(thm, s + one % ("#[cfg(test)]\n", "", "S"), own=code), asked),
            "so, and an impl in a module for tests": (*weaker(thm, "#[cfg(test)]\nmod tests {\nuse super::*;\n" + s + one % ("", "", "S") + "}\n", own=code), asked),
            "so, and an impl for what meets it already": (*weaker(thm, "pub struct W<T>(T);\n" + one % ("", "<T: Lines>", "W<T>"), own=code), asked),
            "so, and one under another name": (*weaker(thm, "", rs("pub struct W<T>(T);\n" + (one % ("", "<T: Lines>", "W<T>")).replace(" Lines for", " Same for"), "use crate::a::*;\nuse crate::a::Lines as Same;"), code), asked),
            "so, and an impl for what meets another open one": (*weaker(thm, "pub trait Open {\n    proof fn four(x: int)\n    ;\n}\npub trait Half {\n    spec fn half() -> int;\n}\n" + one % ("", "<T: Half>", "T"), own=code), asked),
            "so, and an impl of another trait of that name": (*weaker(thm, "", rs("pub trait Lines {\n    proof fn one(x: int)\n    ;\n}\n" + s + one % ("", "", "S")), code), asked),
            "so, and one of it for what meets ours": (*weaker(thm, "", rs("pub trait Lines {\n    proof fn one(x: int)\n    ;\n}\npub struct W<T>(T);\n" + s + one % ("", "", "S") + one % ("", "<T: a::Lines>", "W<T>"), "use crate::a;"), code), asked),
            "so, and its impl goes": ({"top": rs(thm, use), "a": rs(lines % (1, code) + s + one % ("", "", "S"))}, {"a": rs(lines % (1, code) + s)}, asked),
            "control: a trait with a word of its own that a type implements": (*weaker(thm, s + one % ("", "", "S"), own=code), set()),
            "control: with code of its own": (*weaker(thm, s + one % ("", "", "S"), own="\n    fn run(&self);\n"), set()),
            "control: so, elsewhere": (*weaker(thm, "", rs(s + one % ("", "", "S"), use), code), set()),
            "control: it is proved in the trait": ({"top": rs(thm, use), "a": rs(lines % (1, "") + s)}, {"a": rs(body(1) + s)}, set()),
            "control: one proved in the trait changes": ({"top": rs(thm, use), "a": rs(body(1))}, {"a": rs(body(0))}, set()),
            "control: proved and gone": ({"top": rs(thm, use), "a": rs(lines % (1, two))}, {"a": rs(lines % (1, ""))}, set()),
            "control: no root takes it": (*weaker(thm.replace("<S: Lines>", "")), set()),
        })
        method = f"{plain}\npub struct W<S>(S);\nimpl<S: Lines> W<S> {{\n    pub proof fn thm(x: int)\n        requires\n            x > 2,\n    {{\n    }}\n}}\n"
        text = text.replace("top::thm", "top::W::thm")
        needs_sign.ROOTS = tomllib.loads(text)
        self.put({roots: text})
        self.check({"a bound of the root's impl": (*weaker(method), asked)})

    def test_an_impl_that_a_macro_writes_counts_where_verus_reads_it(self):
        """`operators!` writes the impls of `Holds` in its own `verus!`, and those methods are proved, not open. The tool counts such an impl, and
        no other: with one that is never written, or that Verus does not read, the trait is open and a weaker statement of it must ask."""
        roots = needs_sign.ROOTS_FILE
        text = (self.d / roots).read_text().replace("contracts = []", 'contracts = ["verify::top::thm"]')
        needs_sign.ROOTS = tomllib.loads(text)
        self.put({roots: text, "coral/core/spec/Cargo.toml": '[package]\nname = "verify"\n[dependencies]\nk = { path = "../k" }\n', "coral/core/k/Cargo.toml": '[package]\nname = "k"\n'})
        thm = ROOT.replace("ok(x)", "x > 0") + "\npub proof fn thm<S: Lines>(x: int)\n    requires\n        x > 2,\n{\n}\n"
        lines = "pub trait Lines {\n    proof fn one(x: int)\n        ensures\n            x > %d,\n    ;\n\n    fn run(&self);\n}\npub trait Open {\n    fn walk(&self);\n}\n"
        run = " {\n                fn run(&self) {}\n            }\n"
        impl = "            impl $crate::a::Lines for $held" + run
        verus, end = "        $crate::a::verus! {\n", "        }\n"
        arm = lambda body, pattern="struct $held:ident;": f"    ({pattern}) => {{\n{body}    }};\n"  # noqa: E731
        macro = lambda *arms, name="gen": f"macro_rules! {name} {{\n{''.join(arms)}}}\n"  # noqa: E731
        good, call = macro(arm(verus + impl + end)), "gen! {\n    struct Held;\n}\n"
        listed = macro(arm("        $crate::gen!(@places $held, $($op),+);\n", "type $ops:ident = [$($op:ty),+]; struct $held:ident;"),
                       arm(verus + impl + end + "        $crate::gen!(@places $held $(, $rest)*);\n", "@places $held:ident, $op:ty $(, $rest:ty)*"), arm("", "@places $held:ident"))
        by, tests = macro(arm("        $crate::gen! {\n            struct $held;\n        }\n"), name="outer"), "#[cfg(test)]\nmod tests {\n    use super::*;\n%s}\n"
        other, use = {"coral/core/k/src/lib.rs": good}, "use crate::a::Lines;\n"
        proved, asked = set(), {"a::Lines::one"}
        for name, macros, calls, want in (
                ("control: the shape of operators!, which calls itself", listed, "gen! {\n    type Ops = [u8, u16];\n    struct Held;\n}\n", proved),
                ("control: one arm", good, call, proved),
                ("control: by its path", good, "crate::" + call, proved),
                ("control: under another name", good, "use crate::gen as made;\n" + call.replace("gen!", "made!"), proved),
                ("control: through another macro", good + by, call.replace("gen!", "outer!"), proved),
                ("control: in a verus! and a module of its own", good, f"pub mod inner {{\nverus! {{\n{call}}}\n}}\n", proved),
                ("control: tests there have another of that name", good, tests % "macro_rules! gen {\n    ($($t:tt)*) => {};\n}\n" + call, proved),
                ("control: once for each word, one at least", macro(arm(verus + "            $(\n" + impl + "            )+\n" + end, "$(struct $held:ident;)+")), call, proved),
                ("1 no verus! in it", macro(arm(impl)), call, asked),
                ("1 the call in a verus!, and none in it", macro(arm(impl)), f"verus! {{\n{call}}}\n", asked),
                ("1 its innermost macro is another", macro(arm(verus + "            stringify! {\n" + impl + "            }\n" + end)), call, asked),
                ("1 a verus! beside the impl", macro(arm(verus + end + impl)), call, asked),
                ("2 a module for tests calls it", good, tests % call, asked),
                ("2 the call is for tests", good, "#[cfg(test)]\n" + call, asked),
                ("2 tests call the macro that calls it", good + by, tests % call.replace("gen!", "outer!"), asked),
                ("2 a file for tests calls it", good, None, asked),
                ("3 nobody calls it", good, "", asked),
                ("3 a comment calls it", good, "// gen! { struct Held; }\n/* " + call + "*/\n", asked),
                ("3 a string does", good, 'pub const T: &str = "\n' + call + '";\n', asked),
                ("3 a macro that nobody calls does", good + by, "", asked),
                ("3 it calls itself alone", listed, "", asked),
                ("control: an earlier arm asks for a word that the call has not", macro(arm("", "$(#[$m:meta])* enum $h:ident $($r:tt)*"), arm(verus + impl + end)), call, proved),
                ("control: a re-export under another name, called from a file that does not hold the first", good, {"c": "pub use crate::gen as made;\n", "t": "crate::c::" + call.replace("gen!", "made!")}, proved),
                ("3 an earlier arm takes everything", macro("    ($($t:tt)*) => {};\n", arm(verus + impl + end)), call, asked),
                ("3 an earlier arm takes what stands there", macro(arm("", "$(#[$m:meta])* struct $h:ident $($r:tt)*"), arm(verus + impl + end)), call, asked),
                ("3 an arm that writes nothing takes the call before one that asks for a word more", macro(arm(""), arm(verus + impl + end, "struct $held:ident; proved")), call, asked),
                ("3 so, in the other order", macro(arm(verus + impl + end, "struct $held:ident; proved"), arm("")), call, asked),
                ("3 the impl's arm asks for a literal, and the next takes everything", macro(arm(verus + impl + end, "struct $held:ident; $n:literal"), "    ($($t:tt)*) => {};\n"), call, asked),
                ("3 so, for a name", macro(arm(verus + impl + end, "struct $held:ident; $why:ident"), "    ($($t:tt)*) => {};\n"), call, asked),
                ("3 so, in the other order", macro("    ($($t:tt)*) => {};\n", arm(verus + impl + end, "struct $held:ident; $why:ident")), call, asked),
                ("3 it asks for a sign that the call has not", macro(arm(verus + impl + end, "struct $held:ident => "), arm("")), call, asked),
                ("3 it wants a literal where a word stands", macro(arm(verus + impl + end, "struct $held:ident $n:literal"), "    ($($t:tt)*) => {};\n"), "gen! { struct Held Other }\n", asked),
                ("3 the arm of a call to itself asks for a type more", macro(arm("        $crate::gen!(@go $held);\n"), arm(verus + impl + end, "@go $held:ident, $op:ty"), arm("", "@go $held:ident")), call, asked),
                ("3 so, for a literal where a type stands", macro(arm("        $crate::gen!(@go $held, u8);\n"), arm(verus + impl + end, "@go $held:ident, $n:literal"), arm("", "@go $($t:tt)*")), call, asked),
                ("3 an arm asks for a doc comment, which is an attribute", macro(arm("", "#[doc = $d:literal] struct $held:ident;"), arm(verus + impl + end)), "gen! {\n    /// Held\n    struct Held;\n}\n", asked),
                ("control: a doc comment in the call, and the arm takes attributes", macro(arm(verus + impl + end, "$(#[$m:meta])* struct $held:ident;"), arm("", "@ $held:ident")), "gen! {\n    /// Held\n    struct Held;\n}\n", proved),
                ("control: another arm asks for a sign that the call has not", macro(arm("", "struct $h:ident => "), arm(verus + impl + end)), call, proved),
                ("3 another arm takes the call where a part of it may be empty", macro(arm(verus + impl + end, "struct $held:ident; struct $two:ident"), arm("", "$v:vis $(struct $h:ident);*")), "gen! { struct Held; struct Two }\n", asked),
                ("3 so, after a round that takes nothing", macro(arm(verus + impl + end, "; struct $held:ident"), arm("", "$( $( $h:ident )* );*")), "gen! { ; struct Held }\n", asked),
                ("3 a doc comment in the other arm asks for nothing", macro(arm("", "/// Held\n    struct $h:ident;"), arm(verus + impl + end)), call, asked),
                ("3 so, one of the inner kind", macro(arm("", "//! Held\n    struct $h:ident;"), arm(verus + impl + end)), call, asked),
                ("3 the call takes another arm", macro(arm("", "struct $held:ident;"), arm(verus + impl + end, "more $held:ident")), call, asked),
                ("3 the impl stands in the arm's pattern", "macro_rules! gen {\n    (verus! {\n" + impl.replace("$crate", "crate").replace("$held", "Held") + "    } $held:ident) => {};\n}\n", call, asked),
                ("3 once for each word, and there may be none", macro(arm(verus + "            $(\n" + impl + "            )*\n" + end, "$(struct $held:ident;)*")), "gen! {}\n", asked),
                ("some builds call it", good, F + call, asked),
                ("some builds have the impl", macro(arm(verus + "            " + F + impl + end)), call, asked),
                ("some builds have its verus!", macro(arm("        " + F + verus + impl + end)), call, asked),
                ("some builds have the macro", F + good, call, asked),
                ("another crate's macro of that name is called", good, "use k::gen;\n" + call, asked),
                ("so, by its path", good, "k::" + call, asked),
                ("another macro of that name in the call's own file is", good, "pub mod q {\nmacro_rules! gen {\n    ($($t:tt)*) => {};\n}\n}\n" + call, asked),
                ("two of that name, and the text does not say which is", good, {"c": "macro_rules! gen {\n    ($($t:tt)*) => {};\n}\n", "t": call}, asked),
                ("the trait is a parameter", macro(arm(verus + "            impl $t for $held" + run + end, "$t:ident $held:ident")), "gen! { Lines Held }\n", asked),
                ("it is of another trait of that name", macro(arm(verus + impl.replace("a::Lines", "c::Lines") + end)), call, asked),
                ("it is for what meets the trait", macro(arm(verus + impl.replace("impl", "impl<T: $crate::a::Lines>") + end)), call, asked),
                ("so, by the call", macro(arm(verus + impl.replace("impl", "impl<T: $b>") + end, "$held:ident $b:path")), use + "gen! { Held Lines }\n", asked),
                ("it is for what meets an open one, by the call", macro(arm(verus + impl.replace("impl", "impl<T: $b>") + end, "$held:ident $b:path")), "use crate::a::Open;\ngen! { Held Open }\n", asked)):
            with self.subTest(name):
                self.put(other)
                lib = "#[macro_use]\npub mod b;\npub mod top;\npub mod a;\npub mod c;\n" + ("#[cfg(test)]\nmod t;\n" if calls is None else "")
                files = calls if isinstance(calls, dict) else {"t": call} if calls is None else {"c": calls}
                b = self.commit({"lib": lib, "top": rs(thm, use), "a": rs(lines % 1), "b": macros, "t": "", **files, "c": rs("pub trait Lines {\n    fn run(&self);\n}") + files.get("c", "")})
                self.assertEqual({k.removeprefix("verify::") for k in needs_sign.measure(self.d, b, self.commit({"a": rs(lines % 0)}))[0]}, want)

    def test_what_a_macros_impl_holds_is_read_with_its_calls(self):
        """The other side: the claim names `Held`, which a call makes, and the walk goes on through the macro and into what the call names."""
        macro = ("#[macro_export]\nmacro_rules! gen {\n    (type $ops:ident = [$op:ty]; struct $held:ident;) => {\n        pub type $ops = $op;\n        $crate::a::verus! {\n            pub struct $held;\n"
                 "            impl $crate::a::Holds for $held {\n                type Place = $crate::a::At<{ $crate::a::low(1) }, $op>;\n            }\n        }\n    };\n}\n")
        holds = "pub trait Holds { type Place; }\npub struct At<const N: bool, T>(T);\npub open spec fn low(x: int) -> bool { x > %d }"
        rule = "pub struct SampleOne { pub n: int }\nimpl SampleOne {\n    pub open spec fn claim(&self) -> bool { self.n > %d }\n}"
        call = "use crate::b::%s;\ncrate::gen! {\n    type Ops = [SampleOne];\n    struct Held;\n}\n"
        by_held = rs("pub open spec fn root(h: Held, r: R) -> bool { r.claim() }", "use crate::c::Held;")
        by_place = rs("pub open spec fn root<H: Holds>(p: H::Place, r: R) -> bool { r.claim() }", "use crate::a::Holds;")
        more = "\npub struct Other;"
        again = "pub mod again {\n    pub use crate::gen as made;\n    pub use made as other;\n}\n"
        for what, f, text, want in (("a method of the type that the call names", "b", rs(rule % 1 + more), {"b::SampleOne::claim"}), ("a spec fn that the impl alone reads", "a", rs(holds % 1) + macro + again, {"a::low"}),
                                    ("the macro's text", "a", rs(holds % 0) + macro.replace("low(1)", "low(2)") + again, {"a::gen!", "a::_::Place"})):
            for name in ("made", "other"):
                base = {"top": by_held, "a": rs(holds % 0) + macro + again, "b": rs(rule % 0 + more), "c": (call % "SampleOne").replace("crate::gen!", f"crate::a::again::{name}!")}
                self.check({f"by a call under another name, {name}: {what}": (base, {f: text}, want)})
        for name, top in (("by the type that the call makes", by_held), ("by what the impl holds", by_place)):
            base = {"top": top, "a": rs(holds % 0) + macro, "b": rs(rule % 0 + more), "c": call % "SampleOne"}
            tried = {**base, "b": rs(rule % 0 + more), "c": call % "{Other, SampleOne}" + "#[cfg(test)]\ncrate::gen! {\n    type More = [Other];\n    struct Tried;\n}\n"}
            self.check({f"control: {name}: what a test's call names": (tried, {"b": rs(rule % 0 + "\npub struct Other { pub n: int }")}, set())})
            self.check({f"{name}: {what}": (base, head, want) for what, head, want in (
                ("a method of the type that the call names", {"b": rs(rule % 1 + more)}, {"b::SampleOne::claim"}),
                ("a spec fn that the impl alone reads", {"a": rs(holds % 1) + macro}, {"a::low"}),
                ("the call names another type", {"c": (call % "{Other, SampleOne}").replace("[SampleOne]", "[Other]")}, {"c::gen!()", "c::Ops"}),
                ("the call's import does", {"b": rs(rule % 0 + "\npub mod two {\n    pub struct SampleOne;\n}"), "c": call % "two::SampleOne"}, {"c::gen!()", "c::Ops", "b::two::SampleOne"}),
                ("the macro's text", {"a": rs(holds % 0) + macro.replace("low(1)", "low(2)")}, {"a::gen!", "a::_::Place"}),
                ("control: a definition that none of them names", {"b": rs(rule % 0 + "\npub struct Other { pub n: int }")}, set()))})
        noted = macro.replace("struct $held:ident;) =>", "$(#[$m:meta])* struct $held:ident;) =>")
        self.check({"a doc comment before the item, on its line": ({"top": by_held, "a": rs(holds % 0) + noted, "b": rs(rule % 0), "c": (call % "SampleOne").replace("struct Held;", "/** Held */ struct Held;")}, {"a": rs(holds % 1) + noted}, {"a::low"})})
        # A doc line in a macro's call that is wrapped into two says the same.
        said = lambda doc, ty="SampleOne": (call % "SampleOne").replace("[SampleOne]", f"[{ty}]").replace("    struct Held;", doc + "    struct Held;")  # noqa: E731
        short, wrapped, thrice = "    /// Held, for a law that needs it.\n", "    /// Held, for a law that needs\n    /// it.\n", "    /// Held,\n    // no doc\n    /// for a law\n    /// that needs it.\n"
        base = {"top": by_held, "a": rs(holds % 0) + noted, "b": rs(rule % 0 + more)}
        self.check({f"control: {name}": ({**base, "c": said(old)}, {"c": said(new)}, set()) for name, old, new in (
            ("a doc line of the call is wrapped", short, wrapped), ("two become one", wrapped, short), ("three, a comment between them", short, thrice))})
        self.check({"a doc line is wrapped and a word of the call is another": ({**base, "c": said(short)}, {"c": said(wrapped, "u8")}, {"c::gen!()", "c::Ops"}),
                    "the call's first doc line": ({**base, "c": said("")}, {"c": said(short)}, {"c::gen!()"})})
        arm = noted[noted.index("    (type"):noted.rindex("}\n")]
        by_number = noted.replace(arm, arm.replace("$(#[$m:meta])*", "#[$m:meta]") + arm.replace("$(#[$m:meta])*", "#[$m:meta] #[$n:meta]").replace("low(1)", "low(2)"))
        self.check({"another arm takes the call when it has two doc lines": ({**base, "a": rs(holds % 0) + by_number, "c": said(short)}, {"c": said(wrapped)}, {"c::gen!()"})})
        reads = lambda k: macro.replace("type Place =", f"open spec fn at() -> bool {{ $crate::a::low({k}) }}\n                type Place =")  # noqa: E731
        self.check({"a method that the impl writes is refused, as in any macro": (
            {"top": by_held, "a": rs(holds % 0) + reads(1), "b": rs(rule % 0), "c": call % "SampleOne"}, {"a": rs(holds % 1) + reads(1)}, "the macro `gen!`, which writes a spec fn whose name its call does not give")})

    def test_what_is_not_followed_is_refused(self):
        self.check(REFUSED)

    def test_control_the_same_meaning_asks_nothing(self):
        self.check(SAME)

    def test_the_answer_says_which_name(self):
        base, head, _ = NAMES["32 an import names another ok"]
        b, h = self.commit({"lib": LIB, "c": "", **base}), self.commit(head)
        self.assertIn("verify::top::root says the same and means another thing: ok: verify::a::ok -> verify::b::ok", needs_sign.measure(self.d, b, h)[2])

    def test_a_sign_does_not_outlive_an_import(self):
        """Two heads that write the same new text and import another `ok` for it make two changes."""
        body = ROOT.replace("ok(x)", "x > 5 ==> ok(x)")
        b = self.commit({"lib": LIB, "c": "", "top": rs(ROOT.replace("ok(x)", "x > 5")), **AB})
        one, two = (self.commit({"top": rs(body, f"use crate::{m}::ok;")}) for m in "ab")
        got = [needs_sign.measure(self.d, b, h)[0] for h in (one, two)]
        self.assertEqual([set(g) for g in got], [{"verify::top::root"}] * 2)
        self.assertNotEqual(*got)
