#!/usr/bin/env python3
"""Planted controls of verus-lint-impls (tools/bar.sh, impls_check): an impl that Verus skips is refused by name, however it was written.

Run in the CI image: ci/in-image.sh python3 coral/tools/test_impls.py. The crates are written to a temporary workspace with
coral's pinned vstd and built by the real `cargo verus`. Every impl of BAD returns 2 where its trait promises 1. Of most, Verus proves a
caller that says 1 and prints no error, which is the hole; those of REFUSED it refuses itself. IMPLS_TOOL names another build of the program than the pinned one.
"""
# A new Verus release, Rust toolchain or build of the program runs these again:
# bar-reads: ci/verus-oracle
# bar-reads: rust-toolchain.toml
# bar-reads: coral/Cargo.toml
# bar-reads: coral/tools/lint-tools.env

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

TRAITS = """
pub trait Dev { fn run(&self) -> (r: u64) ensures r == 1; }
pub fn call<D: Dev>(d: &D) -> (r: u64) ensures r == 1 { d.run() }
// A trait of plain Rust whose specification promises 1 of every impl.
#[verifier::external_trait_specification]
pub trait ExLent { type ExternalTraitSpecificationFor: wire::Lent; fn lent(&self) -> (r: u64) ensures r == 1; }
pub fn borrow<D: wire::Lent>(d: &D) -> (r: u64) ensures r == 1 { d.lent() }
"""
WRITERS = """use proc_macro::TokenStream;
fn text(name: String) -> TokenStream { format!("impl t::Dev for {name} {{ fn run(&self) -> u64 {{ 2 }} }}").parse().unwrap() }
#[proc_macro] pub fn write(input: TokenStream) -> TokenStream { text(input.to_string()) }
#[proc_macro_derive(Dev)] pub fn derive(input: TokenStream) -> TokenStream {
    text(input.into_iter().skip_while(|t| t.to_string() != "struct").nth(1).unwrap().to_string())
}
"""
TWO, ONE = "impl t::Dev for A { fn run(&self) -> u64 { 2 } }", "impl t::Dev for A { fn run(&self) -> (r: u64) { 1 } }"
PLAIN = "macro_rules! m { ($x:ident) => { impl t::Dev for $x { fn run(&self) -> u64 { 2 } } } }"
OWN = "macro_rules! m { ($x:ident) => { verus! { impl t::Dev for $x { fn run(&self) -> (r: u64) { 1 } } } } }"
ID = "macro_rules! id { ($($t:tt)*) => { $($t)* } }"
STRUCT, CALLED = "verus! { pub struct A; }", "verus! { fn h(a: &A) { let x = t::call(a); assert(x == 1); } }"
SPECIFIED = """#[verifier::external_trait_specification] {} trait ExL {{ type ExternalTraitSpecificationFor: L; fn l(&self) {}; }}
    fn b<D: L>(d: &D) -> (r: u64) ensures r == 1 {{ d.l() }} fn h(a: &A) {{ let x = b(a); assert(x == 1); }}"""
# Each form is a module of the crate `bad`; the program names its impl by that module.
BAD = {
    "by_hand": f"{STRUCT} {TWO} {CALLED}",
    "called_inside": f"{STRUCT} {PLAIN} verus! {{ m!(A); }} {CALLED}",
    "called_outside": f"{STRUCT} {PLAIN} m!(A); {CALLED}",
    "macro_in_macro": f"{STRUCT} {ID} verus! {{ id! {{ {TWO} }} }} {CALLED}",
    "as_an_item": f"{STRUCT} macro_rules! i {{ ($i:item) => {{ $i }} }} verus! {{ i! {{ {TWO} }} }} {CALLED}",
    "proc_macro": f"{STRUCT} verus! {{ pm::write!(A); }} {CALLED}",
    "derived": "#[derive(pm::Dev)] pub struct A;",  # a type Verus does not know: its own list has no word of the impl
    "renamed": f"{STRUCT} mod a {{ {PLAIN} pub(crate) use m; }} use a::m as other; verus! {{ other!(A); }} {CALLED}",
    "by_callback": f"{STRUCT} {PLAIN} macro_rules! each {{ ($c:ident) => {{ verus! {{ $c!(A); }} }} }} each!(m); {CALLED}",
    "macro_inside_its_own_verus": f"{STRUCT} {ID} macro_rules! o {{ () => {{ verus! {{ id! {{ {TWO} }} }} }} }} o!(); {CALLED}",
    "macro_writes_the_macro": f"{STRUCT} macro_rules! mk {{ ($n:ident) => {{ macro_rules! $n {{ () => {{ {TWO} }} }} }} }} mk!(z); verus! {{ z!(); }} {CALLED}",
    "verus_dropped": f"{STRUCT} macro_rules! d {{ (verus ! {{ $($t:tt)* }}) => {{ $($t)* }} }} d! {{ verus! {{ {TWO} }} }} {CALLED}",
    "another_verus": f"{STRUCT} mod q {{ macro_rules! verus {{ ($($t:tt)*) => {{ $($t)* }} }} use super::A; verus! {{ {TWO} }} }} {CALLED}",
    "marked_external": f"{STRUCT} verus! {{ #[verifier::external] {TWO} }} {CALLED}",
    "own_marked_external": f"{STRUCT} macro_rules! e {{ () => {{ verus! {{ #[verifier::external] {TWO} }} }} }} e!(); {CALLED}",
    "in_a_const": f"{STRUCT} macro_rules! c {{ () => {{ const _: () = {{ {TWO} }}; }} }} verus! {{ c!(); }} {CALLED}",
    "in_a_function": f"pub fn f() {{ struct A; {TWO} }}",
    "generic": f"verus! {{ pub struct A<T>(pub T); }} impl<T> t::Dev for A<T> {{ fn run(&self) -> u64 {{ 2 }} }} {CALLED.replace('&A', '&A<u8>')}",
    # The bound is a trait Verus does not know: Verus proves the caller all the same.
    "bound_unknown_to_verus": "verus! { pub struct A<T>(pub T); } impl<T: std::fmt::UpperHex> t::Dev for A<T> { fn run(&self) -> u64 { 2 } } "
                              f"{CALLED.replace('&A', '&A<u8>')}",
    "assumed": f"{STRUCT} {TWO} verus! {{ pub assume_specification [<A as t::Dev>::run] (a: &A) -> (r: u64); }} {CALLED}",
    # Two impls of one path, `one_name::x`: Verus lists only the good one, and only the bad one is refused.
    "one_name": f"pub mod x {{ use vstd::prelude::*; {STRUCT} verus! {{ {ONE} }} }} pub fn x() {{ struct B; {TWO.replace('for A', 'for B')} }}",
    # Traits of others. The first is as `PartialEq` with its switch on; the second has a specification without a switch.
    "eq_switched_on": """verus! { pub struct A(pub u8);
        impl vstd::std_specs::cmp::PartialEqSpecImpl for A { open spec fn obeys_eq_spec() -> bool { true } open spec fn eq_spec(&self, o: &Self) -> bool { self.0 == o.0 } }
        fn h() { let r = A(1) == A(2); assert(!r); } }
        impl PartialEq for A { fn eq(&self, _: &Self) -> bool { true } }""",
    "outside_without_switch": f"{STRUCT} impl wire::Lent for A {{ fn lent(&self) -> u64 {{ 2 }} }} verus! {{ fn h(a: &A) {{ let x = t::borrow(a); assert(x == 1); }} }}",
    # A plain trait of the crate itself, whose specification says it with `returns`; and one that is private, so that Verus' file has no method of it.
    "outside_with_returns": f"{STRUCT} pub trait L {{ fn l(&self) -> u64; }} impl L for A {{ fn l(&self) -> u64 {{ 2 }} }} verus! {{ {SPECIFIED.format('pub', '-> u64 returns 1u64')} }}",
    "outside_private": f"{STRUCT} trait L {{ fn l(&self) -> u64; }} impl L for A {{ fn l(&self) -> u64 {{ 2 }} }} verus! {{ {SPECIFIED.format('', '-> (r: u64) ensures r == 1')} }}",
}
# Those that Verus refuses itself, each kind with its words in a crate of its own: Verus says the second kind only where none of the first stands, and no crate with one is built.
REFUSED = {
    # an impl that a macro called inside `verus!` writes as plain Rust
    "refused_macros": ("produced by a macro call inside `verus!`, but Verus would not verify it",
                       ("called_inside", "macro_in_macro", "as_an_item", "proc_macro", "renamed", "by_callback", "macro_inside_its_own_verus", "macro_writes_the_macro", "in_a_const")),
    # what a type's equality means, beside an equality that Verus does not read
    "refused_equality": ("is not verified, so the specifications in this impl are unverified assumptions about it", ("eq_switched_on",)),
}
SKIPPED = {name: text for name, text in BAD.items() if not any(name in forms for _, forms in REFUSED.values())}
# What the program says of some: one of each reason that it can have here. The others say "Verus skipped it".
WHY = {"derived": "Verus does not list it", "in_a_function": "Verus does not list it", "one_name": "Verus does not list it",
       "marked_external": "it is marked `verifier::external`", "own_marked_external": "it is marked `verifier::external`",
       "assumed": "its contract is only assumed (assume_specification)"}
GOOD = {
    "by_hand": f"{STRUCT} verus! {{ {ONE} }} {CALLED}",
    "own_called_outside": f"{STRUCT} {OWN} m!(A); {CALLED}",
    "own_called_inside": f"{STRUCT} {OWN} verus! {{ m!(A); }} {CALLED}",
    "own_in_a_function": f"{STRUCT} {OWN} fn f() {{ m!(A); }} {CALLED}",
    "own_by_callback": f"{STRUCT} {OWN} macro_rules! each {{ ($c:ident) => {{ $c!(A); }} }} each!(m); {CALLED}",
    "verus_in_verus": f"{STRUCT} verus! {{ verus! {{ {ONE} }} }} {CALLED}",
    "verus_as_argument": f"{STRUCT} {ID} id! {{ verus! {{ {ONE} }} }} {CALLED}",
    "verus_as_inner_argument": f"{STRUCT} {ID} verus! {{ id! {{ verus! {{ {ONE} }} }} }} {CALLED}",
    "in_a_const": f"{STRUCT} const _: () = {{ verus! {{ {ONE} }} }}; {CALLED}",
    "only_in_tests": f"{STRUCT} #[cfg(test)] mod tests {{ use super::A; {TWO} }}",
    "body_not_read": f"{STRUCT} verus! {{ impl t::Dev for A {{ #[verifier::external_body] fn run(&self) -> (r: u64) {{ 2 }} }} }} {CALLED}",
    # Verus' file has no word of a private type's method: rustc's has.
    "body_not_read_private": "verus! { struct A; impl t::Dev for A { #[verifier(external_body)] fn run(&self) -> (r: u64) { 2 } } }",
    # Derives and plain traits: nothing is promised of them.
    "eq_without_switch": f"verus! {{ #[derive(Clone, Copy, Debug, PartialEq, Eq)] pub struct A; {ONE} }} impl std::fmt::Display for A {{ fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {{ Ok(()) }} }}",
}
PLAIN_CRATE = f"pub struct A; {TWO}"  # verify = false
VERIFIED = {"t": ["wire"], "bad": ["wire", "t", "pm"], "good": ["wire", "t"], "user": ["t", "plain"], "proved-program": []}
REFUSING = {crate: ["wire", "t", "pm"] for crate in REFUSED}  # checked too, and never built
UNVERIFIED = {"wire": [], "pm": [], "plain": ["t"], "unseen": ["t"], "server": ["good", "user", "unseen"], "program": ["t"]}
PROGRAMS = ("proved-program", "program")  # a main.rs and no library


def modules(forms: dict[str, str]) -> str:
    """One module a line, so that a refusal's line number is the form's."""
    head = "#![allow(unused, non_local_definitions, non_camel_case_types)]\n"
    return head + "\n".join(f"pub mod {n} {{ use vstd::prelude::*; {' '.join(text.split())} }}" for n, text in forms.items()) + "\n"


@unittest.skipUnless(shutil.which("cargo-verus"), "needs the CI image's Verus")
class Planted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.addClassCleanup(shutil.rmtree, cls.tmp, ignore_errors=True)
        cls.tool = os.environ.get("IMPLS_TOOL")
        if not cls.tool:
            r = subprocess.run(["bash", str(HERE / "lint.sh"), "tools", "verus-lint-impls"], capture_output=True, text=True)
            cls.tool = dict(ln.split("=", 1) for ln in r.stdout.splitlines()).get("VERUS_LINT_IMPLS")
            if not cls.tool:
                raise RuntimeError(f"lint.sh tools verus-lint-impls: exit {r.returncode}\n{r.stderr}")
        cls.ws = cls.tmp / "ws"
        vstd = re.search(r"^vstd = .*$", (ROOT / "coral/Cargo.toml").read_text(), re.M).group(0)
        text = {"wire": "pub trait Lent { fn lent(&self) -> u64; }\n", "pm": WRITERS, "plain": PLAIN_CRATE, "unseen": PLAIN_CRATE,
                "server": "pub use good as g; pub use user as u; pub use unseen as s;\n", "bad": modules(SKIPPED), "good": modules(GOOD),
                "t": f"use vstd::prelude::*;\nverus! {{\n{TRAITS}\n}}\n", "user": "use vstd::prelude::*;\npub mod more;\npub use plain as p;\nverus! { fn one() -> (r: u8) ensures r == 1 { 1 } }\n"}
        text |= {crate: modules({n: BAD[n] for n in forms}) for crate, (_, forms) in REFUSED.items()}
        text |= {"proved-program": "use vstd::prelude::*;\nverus! { fn one() -> (r: u8) ensures r == 1 { 1 } }\nfn main() { one(); }\n", "program": "fn main() {}\n"}
        for name, uses in {**VERIFIED, **REFUSING, **UNVERIFIED}.items():
            (cls.ws / name / "src").mkdir(parents=True)
            (cls.ws / name / "src" / ("main.rs" if name in PROGRAMS else "lib.rs")).write_text(text[name])
            if name == "user":
                (cls.ws / name / "src/more.rs").write_text("use vstd::prelude::*;\nverus! { pub fn two() -> (r: u8) ensures r == 2 { 2 } }\n")
            deps = "".join(f'{u} = {{ path = "../{u}" }}\n' for u in uses)
            (cls.ws / name / "Cargo.toml").write_text(
                f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n' + ("[lib]\nproc-macro = true\n" if name == "pm" else "")
                + f"[dependencies]\n{deps}" + (f"{vstd}\n[package.metadata.verus]\nverify = true\n" if name in VERIFIED or name in REFUSING else ""))
        (cls.ws / "Cargo.toml").write_text(f'[workspace]\nresolver = "2"\nmembers = {json.dumps([*VERIFIED, *REFUSING, *UNVERIFIED])}\n')
        # beside the caller's target directory when it has one: vstd's build is then warm from the last run
        target = os.environ.get("CARGO_TARGET_DIR")
        cls.env = {**os.environ, "CARGO_TARGET_DIR": f"{target}/impls-test" if target else str(cls.tmp / "target")}
        cls.built = cls.tmp / "built.jsonl"
        cls.said = cls.verus()
        found = re.findall(r'"filenames":\["([^"]*/lib(\w+)-\w+\.rmeta)"\]', cls.built.read_text())
        cls.file = {name: Path(f) for f, name in found}

    @classmethod
    def verus(cls) -> str:
        r = subprocess.run(["cargo-verus", "verus", "focus", *(a for n in (*VERIFIED, "program") for a in ("-p", n)), "--message-format=json"], cwd=cls.ws,
                           env=cls.env, capture_output=True, text=True)
        cls.built.write_text(r.stdout)
        if r.returncode:
            raise RuntimeError(f"cargo verus focus: exit {r.returncode}\n{r.stderr}\n{r.stdout[-3000:]}")
        return r.stdout + r.stderr

    def judge(self, *args: str) -> tuple[int, str]:
        out = self.tmp / "out"
        out.mkdir(exist_ok=True)
        r = subprocess.run([self.tool, "--out", str(out), "--artifacts", str(self.built), *args], env=self.env, capture_output=True, text=True)
        return r.returncode, r.stdout + r.stderr

    def refused(self, out: str) -> list[str]:
        return [ln for ln in out.splitlines() if ln.startswith("refused: ")]

    def test_every_planted_impl_is_refused_by_name(self):
        self.assertEqual(re.findall(r"(\d+) errors", self.said), ["0"] * len(VERIFIED))  # the hole: Verus says nothing
        rc, out = self.judge("bad")
        lines = self.refused(out)
        self.assertEqual(rc, 1, out)
        for at, name in enumerate(SKIPPED, 2):
            with self.subTest(name):
                mine = [ln for ln in lines if re.search(rf"\bbad/src/lib\.rs:{at}:\d+", ln)]
                self.assertEqual(len(mine), 1, out)
                self.assertRegex(mine[0], rf"^refused: crate bad: impl \S+ for bad::{name}::\S+ at ")
                self.assertIn(f": {WHY.get(name, 'Verus skipped it')}, so the trait's contract is believed of it, not proved", mine[0])
        self.assertEqual(len(lines), len(SKIPPED), out)

    def test_what_verus_refuses_itself(self):
        """Each form at its own line, and by Verus's words for it: one that Verus skips again belongs back among SKIPPED, where the program is asked."""
        for crate, (words, forms) in REFUSED.items():
            r = subprocess.run(["cargo-verus", "verus", "focus", "-p", crate, "--message-format=json"], cwd=self.ws, env=self.env, capture_output=True, text=True)
            told = [m["message"] for m in map(json.loads, (ln for ln in r.stdout.splitlines() if ln.startswith("{"))) if m.get("reason") == "compiler-message"]
            errors = {(at["file_name"], at["line_start"]): m["message"] for m in told if m["level"] == "error" for at in m["spans"] if at["is_primary"]}
            with self.subTest(crate):
                self.assertNotEqual(r.returncode, 0, r.stderr)
                self.assertEqual(sorted(errors), [(f"{crate}/src/lib.rs", at) for at in range(2, len(forms) + 2)], r.stderr)
                for said in errors.values():
                    self.assertIn(words, said)
        self.assertEqual(len(SKIPPED) + sum(len(forms) for _, forms in REFUSED.values()), len(BAD))  # none is asked of nobody

    def test_what_verus_judged_passes(self):
        rc, out = self.judge("good", "t")
        self.assertEqual((rc, self.refused(out)), (0, []), out)
        dev = len(GOOD) - 1  # `only_in_tests` is not in this build
        self.assertRegex(out, r"(?m)^impls of good: \d+ compared, (\d+) judged, 0 refused, 2 methods with external_body; not judged, of traits specified from outside: core::fmt::Display 1;")
        rc, out = self.judge("--list", "good")
        self.assertEqual(len(re.findall(r"(?m)^judged: crate good: impl t::Dev for ", out)), dev, out)
        for name in ("body_not_read", "body_not_read_private"):
            self.assertRegex(out, rf"(?m)^external_body: crate good: run of impl t::Dev for good::{name}::A at ")

    def test_a_crate_that_verus_does_not_compile(self):
        """A plain crate under a checked one is looked at with the program's list; one that nothing loaded is named."""
        meta = self.tmp / "metadata.json"
        meta.write_text(subprocess.run(["cargo", "metadata", "--format-version", "1"], cwd=self.ws, env=self.env, capture_output=True, text=True, check=True).stdout)
        rc, out = self.judge("--program", "server", "--metadata", str(meta), "good", "user")
        self.assertEqual((rc, [ln.split(" at ")[0] for ln in self.refused(out)]), (1, ["refused: crate plain: impl t::Dev for plain::A"]), out)
        self.assertIn("Verus did not compile this crate", out)
        self.assertRegex(out, r"(?m)^not looked at: 2 of the 4 crates of server that Verus does not compile: server, unseen$")
        self.assertEqual(self.judge("--program", "nobody", "--metadata", str(meta), "good")[0], 2)

    def test_a_package_without_a_library(self):  # a sweep builds plain ones beside the verified crates
        rc, out = self.judge("good", "program")
        self.assertEqual((rc, self.refused(out)), (0, []), out)
        self.assertIn("impls of program: not looked at: it has programs and no library", out)
        self.assertIn("impls of good: ", out)
        self.assertIn("proved-program: Verus compiled a program of it", self.undecided("good", "proved-program"))

    def undecided(self, *names: str) -> str:
        rc, out = self.judge(*names)
        self.assertEqual((rc, self.refused(out)), (2, []), out)
        self.assertIn("verus-lint-impls: not checked: ", out)
        return out

    def test_two_files_that_are_not_of_one_run_are_no_verdict(self):
        """A missing, cut or foreign .vir file, one of an earlier run, and one of other sources: exit 2, never a pass."""
        vir, t = (self.file[n].with_suffix(".vir") for n in ("good", "t"))
        kept = {f: (f.read_bytes(), f.stat()) for f in (vir, t)}

        def back() -> None:
            for f, (data, st) in kept.items():
                f.write_bytes(data)
                os.utime(f, (st.st_atime, st.st_mtime))
        self.addCleanup(back)
        old = time.time() - 7200
        os.utime(vir, (old, old))
        self.assertIn("good: its .vir file is older than its .rmeta file", self.undecided("good"))
        vir.write_bytes(kept[t][0])
        self.assertIn("good: its .vir file is of another crate", self.undecided("good"))
        vir.write_bytes(kept[vir][0][:1000])
        self.assertIn("not a .vir file of Verus", self.undecided("good"))
        back()
        t.unlink()  # the trait's crate: nothing says whose the trait is
        self.assertIn("no .vir file lists this trait", self.undecided("good"))
        back()
        self.assertEqual(self.judge("good")[0], 0)
        self.assertIn("nobody: cargo built no library or program of it", self.undecided("nobody"))

    def test_a_file_of_other_sources_is_no_verdict(self):
        """The edit moves every line, so that rustc writes another .rmeta. Of one that changes nothing there, such as a comment at the end, an
        incremental build gives the .rmeta of the build before, byte for byte: the old .vir is then of its run, and 0 is right (main's runners;
        the pool builds without incremental)."""
        rmeta, src = self.file["user"], self.ws / "user/src/lib.rs"
        vir = rmeta.with_suffix(".vir")
        old, was, text = vir.read_bytes(), rmeta.read_bytes(), src.read_text()
        self.addCleanup(self.verus)
        self.addCleanup(src.write_text, text)
        src.write_text("// an edit\n" + text)
        self.verus()
        self.assertNotEqual(rmeta.read_bytes(), was, "rustc gave the .rmeta of the build before")
        self.assertEqual(self.judge("user")[0], 0)  # the two files of the new run
        vir.write_bytes(old)
        self.assertRegex(self.undecided("user"), r"user: its \.vir file is of another run: Verus read another \S*user/src/lib\.rs")

    def test_an_old_file_is_no_verdict_though_rustc_s_did_not_change(self):
        """A comment changes nothing that rustc records: an incremental build then gives the .rmeta of the build before. The old .vir names the
        hashes that this .rmeta has, and only the sources on the disk tell. With and without incremental builds, in the library's root and in a
        module of its own file."""
        vir = self.file["user"].with_suffix(".vir")
        for name in ("lib.rs", "more.rs"):
            src = self.ws / "user/src" / name
            old, text = vir.read_bytes(), src.read_text()
            with self.subTest(name):
                src.write_text(text + "// an edit\n")
                self.verus()
                vir.write_bytes(old)
                self.assertRegex(self.undecided("user"), rf"user: (\S*user/src/{name} is not as Verus read it|its \.vir file is of another run)")
            src.write_text(text)
            self.verus()

    def test_a_build_of_another_checkout_is_built_again(self):
        """The pool copies main's build into the target directory of another checkout. Verus writes the checkout's path into what cargo knows of a crate
        (its package's id), so cargo builds it again there, and its .vir names the sources here."""
        here = self.ws.with_name("moved")
        self.ws.rename(here)
        try:
            with mock.patch.object(type(self), "ws", here):
                self.verus()
                told = [json.loads(ln) for ln in self.built.read_text().splitlines() if ln.startswith("{")]
                fresh = {m["target"]["name"]: m["fresh"] for m in told if m.get("reason") == "compiler-artifact"}
                self.assertFalse(fresh["user"], "cargo took it from the other checkout: is it judged by the sources here?")
                self.assertEqual(self.judge("user")[0], 0, self.judge("user")[1])
                more = here / "user/src/more.rs"
                text = more.read_text()
                more.write_text(text + "// an edit\n")
                self.assertRegex(self.undecided("user"), r"\S*moved/user/src/more\.rs is not as Verus read it")
                more.write_text(text)
        finally:
            here.rename(self.ws)
            self.verus()

    def test_a_source_that_is_gone_is_no_verdict(self):
        src = self.ws / "user/src/more.rs"
        self.addCleanup(src.write_text, src.read_text())
        self.assertEqual(self.judge("user")[0], 0, "the files are of one run before")
        src.unlink()
        self.assertRegex(self.undecided("user"), r"a source that Verus read, \S*user/src/more\.rs: No such file")


if __name__ == "__main__":
    unittest.main()
