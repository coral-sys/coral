#!/usr/bin/env python3
"""Tests for contract_items.py (which verification contracts an edit changes) and affected.py's contract_dependents
(pure: no cargo). Run: python3 coral/tools/test_contract_items.py"""

from __future__ import annotations

import concurrent.futures
import os
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import affected  # noqa: E402
import contract_items as ci  # noqa: E402

BASE = """use vstd::prelude::*;
verus! {
/// A device.
pub struct Device { pub rank: u64, pub calls: u64 }

impl Device {
    #[verifier::type_invariant]
    spec fn inv(&self) -> bool { self.rank < 8 }

    /// Issue a call.
    pub fn issue(&mut self, n: u64) -> (r: Result<u64, u64>)
        requires
            old(self).rank < 4,
        ensures
            r matches Ok(f) ==> { let c = n; f == c },
            final(self).rank == old(self).rank,
    {
        let x = n + 1;
        Ok(n)
    }

    pub fn new(rank: u64) -> Self { Device { rank, calls: 0 } }

    fn helper(&self) -> u64 { 1 }
}

pub open spec fn fits(n: u64) -> bool { n < 10 }
pub closed spec fn hidden(n: u64) -> bool { n < 10 }
spec fn private_spec(n: u64) -> bool { n < 10 }
pub(crate) open spec fn crate_only(n: u64) -> bool { n < 10 }
pub proof fn lemma_fits(n: u64) requires n < 5 ensures fits(n) { }

pub trait Launch {
    fn go(&self) -> u64 ensures true;
}
} // verus!
"""


def edit(old: str, new: str, src: str = BASE) -> str:
    assert src.count(old) == 1, old
    return src.replace(old, new)


class Judge(unittest.TestCase):
    def j(self, new: str, old: str = BASE):
        return ci.changed_contracts(old, new)

    def test_new_requires_selects_the_method(self):
        self.assertEqual(self.j(edit("old(self).rank < 4,", "old(self).rank < 4,\n            n > 0,")),
                         {"Device.issue"})

    def test_ensures_change_after_a_braced_clause(self):
        self.assertEqual(self.j(edit("f == c }", "f == c + 0 }")), {"Device.issue"})

    def test_exec_body_only_selects_nothing(self):  # negative control: callers do not see a body
        self.assertEqual(self.j(edit("let x = n + 1;", "let x = n + 2;")), set())

    def test_proof_body_only_selects_nothing(self):
        self.assertEqual(self.j(edit("ensures fits(n) { }", "ensures fits(n) { assert(n < 5); }")), set())

    def test_comments_and_layout_select_nothing(self):
        self.assertEqual(self.j(edit("/// Issue a call.", "/// Issue one call.").replace(
            "requires\n            old(self).rank < 4,", "requires old(self).rank < 4,")), set())

    def test_visible_spec_body_selects_it(self):  # a widened spec fn
        self.assertEqual(self.j(edit("bool { n < 10 }\npub closed", "bool { n < 11 }\npub closed")), {"fits"})

    def test_hidden_bodies_select_nothing(self):  # closed, private, open(crate)
        for old in ("pub closed spec fn hidden(n: u64) -> bool { n < 10 }",
                    "spec fn private_spec(n: u64) -> bool { n < 10 }",
                    "pub(crate) open spec fn crate_only(n: u64) -> bool { n < 10 }"):
            with self.subTest(old=old):
                self.assertEqual(self.j(edit(old, old.replace("10", "11"))), set())

    def test_associated_fn_and_signature(self):
        self.assertEqual(self.j(edit("pub fn new(rank: u64)", "pub fn new(rank: u32)")), {"Device::new"})

    # Verus's constant with a promise ends with its block, without a `;`: read otherwise it takes the rest of the file with it.
    EXEC_CONST = ("pub exec const NAMES: [&'static str; 2]\n    ensures\n        NAMES@.len() == 2,\n        ({ let n = 1; n == 1 }),\n"
                  "{\n    [\"a\", \"b\"]\n}\npub open spec fn after(n: u64) -> bool { n < 10 }\n")

    def test_a_constant_with_a_promise_is_one_item_and_the_next_one_is_read(self):
        got = [(i.kind, i.name) for i in ci.items(ci.tokens(self.EXEC_CONST + "pub const PLAIN: u8 = { 1 };\n"))]
        self.assertEqual(got, [("const", "NAMES"), ("spec", "after"), ("const", "PLAIN")])
        for old, new, want in (('"b"', '"c"', {"NAMES"}), ("len() == 2", "len() <= 2", {"NAMES"}), ("n < 10", "n < 11", {"after"})):
            with self.subTest(edit=new):
                self.assertEqual(self.j(edit(old, new, self.EXEC_CONST), self.EXEC_CONST), want)

    def test_a_constant_with_a_promise_and_no_value_is_refused(self):  # negative control: what is not whole fails closed
        with self.assertRaises(ci.ParseError):
            ci.items(ci.tokens("pub exec const N: u8 ensures N == 1,\n"))

    def test_private_type_invariant_selects_the_type(self):
        self.assertEqual(self.j(edit("self.rank < 8", "self.rank < 7")), {"Device"})

    def test_struct_field_change(self):
        self.assertEqual(self.j(edit("pub calls: u64 }", "pub calls: u32 }")), {"Device", ".calls"})
        self.assertEqual(self.j(edit("pub calls: u64 }", "pub calls: u64, pub more: u64 }")), {"struct+ Device"})

    def test_struct_gaining_fields_only_is_struct_plus(self):
        old = ("pub struct S<T> {\n    #[cfg_attr(x, allow(dead_code))]\n    runtime: Ghost<nat>,\n"
               "    of: Ghost<spec_fn(nat, u64) -> Seq<u8>>,\n    pub kernels: Vec<T>,\n    pub m: HashMap<K, V>,\n}\n")
        add = old.replace("    pub kernels", "    #[allow(dead_code)]\n    entry_of: Ghost<spec_fn(nat) -> u8>,\n"
                                          "    pub kernels")
        self.assertEqual(ci.changed_contracts(old, add), {"struct+ S"})
        self.assertEqual(list(ci._fields(ci.items(ci.tokens(old))[0].header)), ["runtime", "of", "kernels", "m"])
        # negative controls: a removed, retyped, renamed or narrowed field keeps the plain name and its `.field`
        for new, field in ((add.replace("    pub kernels: Vec<T>,\n", ""), ".kernels"),
                           (add.replace("HashMap<K, V>", "HashMap<K, W>"), ".m"),
                           (add.replace("pub kernels:", "pub kernel_rows:"), ".kernels"),
                           (add.replace("pub kernels:", "kernels:"), ".kernels")):
            with self.subTest(new=new):
                self.assertEqual(ci.changed_contracts(old, new), {"S", field})

    def test_deleted_struct_fields_need_its_name(self):  # `.args` of another type is no use of it
        old = "pub struct StateWrite {\n    pub args: Vec<u8>,\n    pub pos: u64,\n    region: u32,\n}\npub fn keep() {}\n"
        fields = {"StateWrite", "StateWrite.args", "StateWrite.pos", "StateWrite.region"}
        self.assertEqual(ci.changed_contracts(old, "pub fn keep() {}\n"), fields)
        self.assertEqual(ci.changed_contracts(old, None), fields | {"keep"})
        self.assertIsNone(ci.find(fields, "fn g(l: &Launch) -> usize { l.args.len() }"))  # unrelated `.args`
        self.assertEqual(ci.find(fields, "fn g(w: StateWrite) -> u64 { w.pos }"), "StateWrite")  # control
        # control: a field retyped in a struct that stays still counts as `.field` alone (a removed one: struct-)
        self.assertEqual(ci.changed_contracts(old, old.replace("pub pos: u64", "pub pos: u32")), {"StateWrite", ".pos"})

    def test_struct_losing_fields_only_is_struct_minus(self):
        old = "pub ghost struct CallRec {\n    pub a: nat,\n    pub writes: Seq<nat>,\n    pub b: nat,\n}\n"
        self.assertEqual(ci.changed_contracts(old, old.replace("    pub writes: Seq<nat>,\n", "")),
                         {"struct- CallRec", "CallRec.writes"})
        self.assertIsNone(ci.find({"struct- CallRec", "CallRec.writes"}, "fn g(l: &Launch) -> nat { l.writes.len() }"))
        # negative controls: a retyped kept field, or a removed and an added field, re-shape the struct
        self.assertEqual(ci.changed_contracts(old, old.replace("pub b: nat", "pub b: int")), {"CallRec", ".b"})
        self.assertEqual(ci.changed_contracts(old, old.replace("pub writes: Seq<nat>", "pub reads: Seq<nat>")),
                         {"CallRec", ".writes"})

    def test_new_items(self):  # a new free item has no caller; a new method can capture calls
        self.assertEqual(self.j(edit("pub open spec fn fits", "pub open spec fn brand_new(n: u64) -> bool { true }\n"
                                     "pub open spec fn fits")), set())
        self.assertEqual(self.j(edit("    fn helper", "    pub fn rank(&self) -> u64 { 0 }\n    fn helper")),
                         {"Device.rank"})

    def test_removed_item(self):
        self.assertEqual(self.j(edit("pub proof fn lemma_fits(n: u64) requires n < 5 ensures fits(n) { }\n", "")),
                         {"lemma_fits"})

    def test_trait_item(self):
        self.assertEqual(self.j(edit("ensures true;", "ensures false;")), {"trait Launch::go"})

    def test_private_header_selects_nothing(self):
        self.assertEqual(self.j(edit("fn helper(&self) -> u64", "fn helper(&self) -> u32")), set())

    def test_unjudgeable_changes_fail_closed(self):  # negative controls: every dependent
        for what, new in {"unbalanced": BASE + "\npub fn broken( {\n",
                          "macro invocation": BASE + "\nmy_macro! { pub fn made() {} }\n",
                          "global": BASE + "\nverus! { global size_of usize == 8; }\n",
                          "outside functions": BASE + '\nextern "C" { fn kill(p: i32, s: i32) -> i32; }\n',
                          "unknown item": BASE + "\nverus! { pub mystery thing; }\n"}.items():
            with self.subTest(what=what):
                self.assertIsNone(self.j(new))
        self.assertIsNone(ci.changed_contracts("pub fn f() {\n", None))  # a deleted side that does not parse

    def test_an_edited_use_list_counts_only_the_names_it_rebinds(self):
        """One name added to a `pub use` list does not make every name in it a changed item. Only added, removed or repointed names count."""
        old = "pub use crate::runner::{fits, pick_count};\n"
        self.assertEqual(ci.changed_contracts(old, "pub use crate::runner::{fits, pick_count, row_placed};\n"),
                         {"row_placed"})
        self.assertEqual(ci.changed_contracts(old, "pub use crate::runner::fits;\n"), {"pick_count"})
        # negative controls: a repointed name counts, a private list counts nothing, a changed glob fails closed
        self.assertEqual(ci.changed_contracts(old, "pub use crate::runner::pick_count;\npub use crate::other::fits;\n"),
                         {"fits"})
        self.assertEqual(ci.changed_contracts("use crate::r::{a};\n", "use crate::r::{a, b};\n"), set())
        self.assertIsNone(ci.changed_contracts("pub use crate::r::*;\n", "pub use crate::q::*;\n"))

    def test_an_unchanged_block_of_outside_functions_is_fine(self):  # the rest of its file is judged as any other
        src = BASE + '\nunsafe extern "C" {\n    fn kill(p: i32, s: i32) -> i32;\n}\nextern "C" fn heard(_: i32) {}\n'
        self.assertEqual(ci.changed_contracts(src, edit("let x = n + 1;", "let x = n + 2;", src)), set())
        self.assertEqual(ci.changed_contracts(src, src.replace("pub trait Launch", "fn extra() {}\npub trait Launch")), set())
        self.assertIsNone(ci.changed_contracts(src, src.replace("s: i32) -> i32;", "s: u32) -> i32;")))

    def test_unchanged_macro_is_fine(self):
        src = BASE + "\nmy_macro! { pub fn made() {} }\n"
        self.assertEqual(ci.changed_contracts(src, edit("let x = n + 1;", "let x = n + 2;", src)), set())

    def test_item_added_above_an_unchanged_macro(self):  # the macro keeps its key: not a change of it
        src = BASE + "\nmy_macro! { pub fn made() {} }\n"
        self.assertEqual(ci.changed_contracts(src, src.replace("pub trait Launch", "fn extra() {}\npub trait Launch")),
                         set())

    def test_crate_root_compile_error_guard_is_judged(self):  # the planted-control guard of a new crate
        guard = ('\n#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]\n'
                 '::core::compile_error!("mut-* features are planted Verus negative controls");\n')
        self.assertEqual(self.j(BASE + guard), set(), "a new guard names nothing")
        self.assertEqual(ci.changed_contracts(None, BASE + guard), {"trait Launch::go", "Device.issue", "Device::new",
                                                                    "Device"})
        # negative control: any other macro stays unjudged, and a guard inside a module is not a crate-root guard
        self.assertIsNone(self.j(BASE + "\nmod m { compile_error!(\"x\"); }\n"))

    def test_new_and_deleted_files(self):
        self.assertEqual(ci.changed_contracts(None, BASE), {"trait Launch::go", "Device.issue", "Device::new", "Device"})
        self.assertIn("fits", ci.changed_contracts(BASE, None))


class AddedVariants(unittest.TestCase):
    """A pub enum whose only change is added variants is `enum+ Name` (tools/main_drift.py then counts only an
    exhaustive match of it, not a new test that names the old
    variants); any other variant change stays the plain name."""
    OLD = "#[derive(Debug)]\npub enum E<T> { A, B(u8), C { y: T } }\n"

    def j(self, new: str):
        return ci.changed_contracts(self.OLD, new)

    def test_added_variants_are_enum_plus(self):
        for new in ("#[derive(Debug)]\npub enum E<T> { A, B(u8), C { y: T }, D }\n",
                    "#[derive(Debug)]\npub enum E<T> { A, X(T), B(u8), C { y: T } }\n"):
            with self.subTest(new=new):
                self.assertEqual(self.j(new), {"enum+ E"})

    def test_other_variant_changes_stay_the_plain_name(self):  # negative controls: renamed, removed, retyped, more
        for new in ("#[derive(Debug)]\npub enum E<T> { A2, B(u8), C { y: T }, D }\n",
                    "#[derive(Debug)]\npub enum E<T> { A, C { y: T }, D }\n",
                    "#[derive(Debug)]\npub enum E<T> { A, B(u16), C { y: T }, D }\n",
                    "#[derive(Debug)]\npub enum E<T> { B(u8), A, C { y: T }, D }\n",
                    "#[derive(Debug, Clone)]\npub enum E<T> { A, B(u8), C { y: T }, D }\n",
                    "#[derive(Debug)]\npub enum E<T: Copy> { A, B(u8), C { y: T }, D }\n"):
            with self.subTest(new=new):
                self.assertEqual(self.j(new), {"E"})

    def test_find_reads_enum_plus_as_the_name(self):  # dependents-check still compiles a crate naming the enum
        self.assertIsNotNone(ci.find({"enum+ E"}, "fn f(e: E) {}"))
        self.assertIsNone(ci.find({"enum+ E"}, "fn f(e: EE) {}"))


class Find(unittest.TestCase):
    def test_forms(self):
        cases = [("Device.issue", "use x::Device; fn f(d: &mut Device) { d.issue(1); }", True),
                 ("Device.issue", "fn f(d: &mut D) { d.issue(1); }", False),  # never names the type
                 ("Device.issue", "fn issue() {} fn f() { issue(); } struct Device;", False),  # a local fn
                 ("Device::new", "let d = Device::new(1);", True),
                 ("Device::new", "let d = Device::<B>::new(1);", True),
                 ("Device::new", "let v = Vec::new(); let d: Device = mk();", False),
                 ("trait Launch::go", "impl Launch for K { fn go(&self) -> u64 { 0 } }", True),
                 ("trait Launch::go", "fn go() {}", False),
                 (".calls", "let n = d.calls;", True),
                 ("fits", "ensures fits(n)", True),
                 ("fits", "ensures misfits(n)", False)]
        for name, text, hit in cases:
            with self.subTest(name=name, text=text):
                self.assertEqual(ci.find({name}, text) is not None, hit)


def crate(name: str, rel: str, deps: list[str], src: str, verify: bool = True) -> dict:
    d = Path(tempfile.mkdtemp())
    (d / "src").mkdir()
    (d / "src" / "lib.rs").write_text(src)
    return {"name": name, "rel": rel, "dir": d, "deps": deps, "verify": verify, "reads": []}


class Dependents(unittest.TestCase):
    """affected.contract_dependents on a fake workspace: dev (edited), its verified callers, a plain crate."""

    def setUp(self):
        v = "verus! { }\n"
        self.cs = [crate("dev", "core/dev", ["vstd"], BASE),
                   crate("probes", "tests/probes", ["vstd", "facade"], v + "fn t(d: &mut Device) { d.issue(1); }"),
                   crate("facade", "core/facade", ["vstd", "dev"], v + "pub use dev::*;"),
                   crate("other", "std/other", ["vstd", "dev"], v + "fn f() { fits(1); }"),
                   crate("plain", "std/plain", ["dev"], "fn t(d: &mut Device) { d.issue(1); }", verify=False),
                   crate("apart", "std/apart", ["vstd"], v + "fn t(d: &mut Device) { d.issue(1); }")]
        self.path = "coral/core/dev/src/lib.rs"

    def run_on(self, new: str, judge=None, path: str | None = None):
        p = path or self.path
        items, deps = affected.contract_dependents(self.cs, "coral", [p], [self.cs[0]], lambda _: (BASE, new), judge)
        self.assertEqual(affected.contract_dependents(self.cs, "coral", [p], [self.cs[0]], lambda _: (BASE, new), judge,
                                                      items_only=True), (items, []))
        return items, [c["name"] for c in deps]

    def test_requires_change_selects_the_caller(self):
        new = edit("old(self).rank < 4,", "old(self).rank < 4,\n            n > 0,")
        self.assertEqual(self.run_on(new), (["dev:Device.issue"], ["probes"]))  # through the facade, not plain/apart

    def test_body_only_change_selects_nothing(self):  # negative control
        self.assertEqual(self.run_on(edit("let x = n + 1;", "let x = n + 2;")), ([], []))

    def test_unparsable_change_selects_every_verified_dependent(self):  # negative control: fail closed
        self.assertEqual(self.run_on(BASE + "\npub fn broken( {\n"), (["dev:*"], ["facade", "other", "probes"]))

    def test_judge_error_fails_closed(self):
        def boom(old, new):
            raise ValueError("planted")
        self.assertEqual(self.run_on(BASE, judge=boom)[1], ["facade", "other", "probes"])

    def test_missing_module_fails_closed(self):
        def gone(path=affected.CONTRACT_ITEMS, from_main=None):
            raise ImportError("planted")
        real, affected._contract_items = affected._contract_items, gone
        try:
            self.assertEqual(self.run_on(BASE)[1], ["facade", "other", "probes"])
        finally:
            affected._contract_items = real

    def test_module_from_main_copy(self):  # a tree predating contract_items.py loads origin/main's copy
        mod = affected._contract_items(Path("/nonexistent/contract_items.py"), lambda p: ci.__loader__.get_data(
            ci.__file__).decode())
        self.assertEqual(mod.changed_contracts(BASE, BASE), set())
        with self.assertRaises(ImportError):
            affected._contract_items(Path("/nonexistent/contract_items.py"), lambda p: None)

    def test_tests_dir_and_other_crates_files_are_not_judged(self):
        self.assertEqual(self.run_on("garbage {", path="coral/core/dev/tests/t.rs"), ([], []))
        self.assertEqual(self.run_on("garbage {", path="coral/std/other/src/lib.rs"), ([], []))


# Cut down from a real file: `landed_as` is reached by callers only through `copy`'s ensures.
COPY_HOST = """verus! {
impl<D2: HostAccessible> CopyHandleHost<D2> {
    pub fn copy(self, arena: &mut Arena) -> (r: Result<MemCap<D2, Mut>, Self>)
        ensures
            r matches Ok(m) ==> self.landed_as(m),
    {
        Ok(self.land(arena))
    }

    /// `m` is the landed destination: the destination's range, labeled like the source.
    pub open spec fn landed_as(&self, m: MemCap<D2, Mut>) -> bool {
        &&& m.off() == self.dst().off() && m.len() == self.dst().len()
        &&& m.same_origin(&self.dst())
        &&& m.info() == self.dst_info()
    }
}

pub broadcast group group_copy_laws { lemma_landed, crate::math::lemma_off }

pub broadcast proof fn lemma_landed(m: u64) ensures #[trigger] f(m) { }
} // verus!
"""


class Narrowings(unittest.TestCase):
    """contract_items.spec_narrowings: the edits that make a spec fn, broadcast lemma or group member less visible."""

    def n(self, new: str, old: str = COPY_HOST, extra=()):
        return ci.spec_narrowings([(old, new), *extra])

    def test_open_to_open_crate_is_a_narrowing(self):  # the real edit, verbatim
        self.assertEqual(self.n(edit("pub open spec fn landed_as", "pub open(crate) spec fn landed_as", COPY_HOST)),
                         ["CopyHandleHost::landed_as (pub open spec -> pub open(crate) spec)"])

    def test_each_narrowing_form(self):
        f = "pub open spec fn landed_as"
        cases = [(f, "pub open(super) spec fn landed_as", "pub open(super) spec"),
                 (f, "pub open(in crate::memory) spec fn landed_as", "pub open(in crate::memory) spec"),
                 (f, "pub closed spec fn landed_as", "pub closed spec"),
                 (f, "pub(crate) open spec fn landed_as", "pub(crate) open spec"),
                 (f, "open spec fn landed_as", "open spec"),
                 (f, "#[verifier::opaque]\n    pub open spec fn landed_as", "#[verifier::opaque] pub open spec"),
                 ("pub broadcast proof fn lemma_landed", "pub proof fn lemma_landed", "pub proof"),
                 ("pub broadcast proof fn lemma_landed", "broadcast proof fn lemma_landed", "broadcast proof")]
        for old, new, want in cases:
            with self.subTest(new=new):
                got = self.n(edit(old, new, COPY_HOST))
                self.assertEqual(len(got), 1, got)
                self.assertIn(f"-> {want})", got[0])

    def test_broadcast_group_member_removed(self):
        self.assertEqual(self.n(edit("lemma_landed, crate", "crate", COPY_HOST)),
                         ["group group_copy_laws (members removed: lemma_landed)"])
        self.assertEqual(self.n(edit("pub broadcast group", "broadcast group", COPY_HOST)),
                         ["group group_copy_laws (pub broadcast group -> not pub)"])

    def test_removed_spec_fn_is_a_narrowing_but_a_move_between_files_is_not(self):
        k = COPY_HOST.index("    /// `m` is")
        j = COPY_HOST.index("}\n\npub broadcast")
        gone = COPY_HOST[:k] + COPY_HOST[j:]
        self.assertEqual(self.n(gone), ["CopyHandleHost::landed_as (pub open spec -> removed)"])
        moved_to = "verus! {\nimpl<D2: HostAccessible> CopyHandleHost<D2> {\n" + COPY_HOST[k:j] + "}\n}\n"
        self.assertEqual(self.n(gone, extra=[(None, moved_to)]), [])

    def test_widening_and_body_edits_are_not_narrowings(self):  # negative controls
        self.assertEqual(self.n(edit("m.info() == self.dst_info()", "m.info() == self.src_info()", COPY_HOST)), [])
        self.assertEqual(self.n(COPY_HOST, old=edit("pub open spec", "pub closed spec", COPY_HOST)), [])
        self.assertEqual(self.n(edit("Ok(self.land(arena))", "Ok(self.land2(arena))", COPY_HOST)), [])
        self.assertEqual(self.n(edit("impl<D2: HostAccessible>", "impl<D2: HostAccessible + Copy>", COPY_HOST)), [])
        self.assertEqual(self.n(edit("lemma_landed, crate", "lemma_landed, lemma_new, crate", COPY_HOST)), [])

    def test_unparsable_side_is_unknown(self):
        self.assertIsNone(self.n(COPY_HOST + "\npub fn broken( {\n"))


class NarrowedDependents(unittest.TestCase):
    """affected.contract_dependents keeps every verified dependent when the diff narrows spec visibility."""

    def setUp(self):
        v = "verus! { }\n"
        self.cs = [crate("core", "core/rt", ["vstd"], COPY_HOST),
                   crate("tiered", "std/tiered", ["vstd", "core"], v + "fn t(h: CopyHandleHost) { h.copy(a); }"),
                   crate("quiet", "std/quiet", ["vstd", "core"], v + "fn t() {}"),
                   crate("plain", "std/plain", ["core"], "fn t() {}", verify=False),
                   crate("apart", "std/apart", ["vstd"], v)]
        self.path = "coral/core/rt/src/lib.rs"

    def run_on(self, new: str, narrow=None):
        got: list = []
        items, deps = affected.contract_dependents(self.cs, "coral", [self.path], [self.cs[0]],
                                                   lambda _: (COPY_HOST, new), narrowed=got, narrow=narrow)
        return items, [c["name"] for c in deps], got

    def test_narrowing_keeps_a_dependent_that_never_names_the_fn(self):  # the real miss
        new = edit("pub open spec fn landed_as", "pub open(crate) spec fn landed_as", COPY_HOST)
        self.assertIsNone(ci.find({"CopyHandleHost.landed_as"}, "fn t(h: CopyHandleHost) { h.copy(a); }"))
        items, deps, got = self.run_on(new)
        self.assertEqual(items, ["core:CopyHandleHost.landed_as"])
        self.assertEqual(deps, ["quiet", "tiered"])  # every verified dependent; not plain (unverified), not apart
        self.assertEqual(got, [("core", ["CopyHandleHost::landed_as (pub open spec -> pub open(crate) spec)"],
                                ["quiet", "tiered"])])

    def test_body_edit_keeps_only_callers_by_name(self):  # negative control: no widening
        new = edit("m.info() == self.dst_info()", "m.info() == self.src_info()", COPY_HOST)
        self.assertEqual(self.run_on(new), (["core:CopyHandleHost.landed_as"], [], []))

    def test_planted_narrowing_is_seen_by_the_real_judge(self):  # negative control: the detector is not blind
        planted = edit("pub broadcast group", "broadcast group", COPY_HOST)
        self.assertEqual(self.run_on(planted)[2][0][1], ["group group_copy_laws (pub broadcast group -> not pub)"])

    def test_missing_or_failing_visibility_judge_fails_closed(self):
        new = edit("m.info() == self.dst_info()", "m.info() == self.src_info()", COPY_HOST)

        def boom(pairs):
            raise ValueError("planted")
        self.assertEqual(self.run_on(new, narrow=boom)[1:], (["quiet", "tiered"],
                                                             [("core", ["(visibility change not judged)"],
                                                               ["quiet", "tiered"])]))
        self.assertEqual(self.run_on(new, narrow=lambda pairs: None)[1], ["quiet", "tiered"])


SITE_BASE = """verus! {
pub open spec fn node_form(x: int) -> bool { x > 0 }

pub open spec fn kept(x: int) -> bool { x > 1 }
}
"""
SITE_HEAD = """verus! {
pub open spec fn kept(x: int) -> bool { x > 1 }
}
"""
USER_BASE = "verus! { proof fn u() { assert(spec::site::node_form(1)); } }\n"
USER_HEAD = "verus! { proof fn u() { assert(spec::site::kept(2)); } }\n"
# Same-named items that are not the deleted fn: a local fn, a fn of another module, a method, a module segment.
OTHER = """verus! {
pub open spec fn node_form(x: int) -> bool { x > 5 }
proof fn o(g: Graph) {
    assert(node_form(6));
    assert(unroll::node_form(1));
    assert(g.node_form());
    let y = node_form::sub::f();
}
}
"""


def crate_files(name: str, rel: str, deps: list[str], files: dict[str, str], verify: bool = True) -> dict:
    d = Path(tempfile.mkdtemp())
    for sub, text in files.items():
        (d / sub).parent.mkdir(parents=True, exist_ok=True)
        (d / sub).write_text(text)
    return {"name": name, "rel": rel, "dir": d, "deps": deps, "verify": verify, "reads": []}


class RemovalBound(unittest.TestCase):
    """affected.contract_dependents on a deleted pub spec fn (spec::site::node_form): when no source of the tree can
    still resolve to it, only the crates naming it at the base are kept, not every verified dependent."""

    def setUp(self):
        self.cs = [crate_files("spec", "core/spec", ["vstd"], {"src/lib.rs": "pub mod site;\n",
                                                               "src/site.rs": SITE_HEAD}),
                   crate_files("user", "std/user", ["vstd", "spec"], {"src/lib.rs": USER_HEAD}),
                   crate_files("other", "std/other", ["vstd", "spec"], {"src/lib.rs": OTHER}),
                   crate_files("quiet", "std/quiet", ["vstd", "spec"], {"src/lib.rs": "verus! { }\n"}),
                   crate_files("plain", "std/plain", ["spec"], {"src/lib.rs": "fn t() {}\n"}, verify=False)]
        self.texts = {"coral/core/spec/src/site.rs": (SITE_BASE, SITE_HEAD),
                      "coral/std/user/src/lib.rs": (USER_BASE, USER_HEAD)}

    def run_on(self, extra: dict[str, tuple[str, str]] = {}):  # noqa: B006 -- read only
        for name, (sub, text) in extra.items():
            c = next(c for c in self.cs if c["name"] == name)
            (c["dir"] / sub).parent.mkdir(parents=True, exist_ok=True)
            (c["dir"] / sub).write_text(text)
        got: list = []
        items, deps = affected.contract_dependents(self.cs, "coral", sorted(self.texts), [self.cs[0]],
                                                   lambda p: self.texts[p], narrowed=got)
        alone = affected.contract_dependents(self.cs, "coral", sorted(self.texts), [self.cs[0]],
                                             lambda p: self.texts[p], items_only=True)
        self.assertEqual(alone, (items, []))  # --build-scope: the same items, no search for dependents
        return items, [c["name"] for c in deps], got

    def test_deletion_with_no_remaining_reference_keeps_only_base_namers(self):
        items, deps, got = self.run_on()
        self.assertEqual(items, ["spec:node_form"])
        self.assertEqual(deps, ["user"])  # named it at the base; not other (same-named items), not quiet
        self.assertEqual(got, [])

    def test_remaining_qualified_reference_keeps_every_dependent(self):  # negative control
        q = "verus! { proof fn q() { assert(spec::site::node_form(1)); } }\n"
        _, deps, got = self.run_on({"quiet": ("src/lib.rs", q)})
        self.assertEqual(deps, ["other", "quiet", "user"])
        self.assertEqual(got[0][1], ["node_form (pub open spec -> removed)"])

    def test_remaining_import_keeps_every_dependent(self):  # negative control: a use tree importing it
        _, deps, _ = self.run_on({"quiet": ("src/lib.rs", "use spec::{site::{node_form, kept}};\nverus! { }\n")})
        self.assertEqual(deps, ["other", "quiet", "user"])

    def test_glob_import_of_the_module_keeps_every_dependent(self):  # negative control
        # other's bare node_form() is its own local fn, but with the module glob-imported the reader does not decide.
        _, deps, _ = self.run_on({"other": ("src/lib.rs", "use spec::site::*;\n" + OTHER)})
        self.assertEqual(deps, ["other", "quiet", "user"])

    def test_glob_reexport_keeps_every_dependent(self):  # negative control: a facade's pub glob is a new path to it
        self.cs.append(crate_files("facade", "core/facade", ["spec"], {"src/lib.rs": "pub use spec::site::*;\n"}))
        self.cs[3]["deps"].append("facade")
        q = "verus! { proof fn q() { assert(facade::node_form(1)); } }\n"
        _, deps, _ = self.run_on({"quiet": ("src/lib.rs", q)})
        self.assertEqual(deps, ["other", "quiet", "user"])

    def test_aliased_module_keeps_every_dependent(self):  # negative control: `site as s` then `s::node_form`
        _, deps, _ = self.run_on({"quiet": ("src/lib.rs", "use spec::site as s;\nverus! { proof fn q() { "
                                                          "assert(s::node_form(1)); } }\n")})
        self.assertEqual(deps, ["other", "quiet", "user"])

    def test_macro_built_name_keeps_every_dependent(self):  # negative control: paste! builds identifiers
        _, deps, _ = self.run_on({"quiet": ("src/lib.rs", "paste::paste! { fn q() { [<node _form>](1); } }\n")})
        self.assertEqual(deps, ["other", "quiet", "user"])

    def test_macro_built_path_keeps_every_dependent(self):  # negative control: a macro pastes a name into the module
        body = "macro_rules! call { ($f:ident) => { spec::site::$f(1) }; }\nfn q() { call!(kept); }\n"
        _, deps, _ = self.run_on({"quiet": ("src/lib.rs", body)})
        self.assertEqual(deps, ["other", "quiet", "user"])

    def add_proc_macro(self, user_verify: bool = False, user_src: str = "use pm::contract;\nfn t() {}\n"):
        """A proc-macro crate `pm` and its one direct dependent `pmuser`, which also depends on spec."""
        self.cs.append(crate_files("pm", "std/pm", [], {"Cargo.toml": "[lib]\nproc-macro = true\n",
                                                        "src/lib.rs": "pub fn contract() {}\n"}, verify=False))
        deps = ["pm", "spec"] + (["vstd"] if user_verify else [])
        self.cs.append(crate_files("pmuser", "std/pmuser", deps, {"src/lib.rs": user_src}, verify=user_verify))

    def test_proc_macro_used_only_by_plain_crates_keeps_the_bound(self):
        # The kernel contract shape: an unverified crate invokes the macro, and a verified crate (boot) reaches that
        # crate, which does not re-export the macro: no crate with Verus code can invoke it.
        self.add_proc_macro()
        self.cs.append(crate_files("boot", "engines/boot", ["vstd", "pmuser", "spec"], {"src/lib.rs": "verus! { }\n"}))
        _, deps, got = self.run_on()
        self.assertEqual((deps, got), (["user"], []))

    def test_proc_macro_invoked_by_a_verified_crate_keeps_every_dependent(self):  # negative control
        self.add_proc_macro(user_verify=True, user_src="use pm::contract;\nverus! { }\n")
        _, deps, _ = self.run_on()
        self.assertEqual(deps, ["other", "pmuser", "quiet", "user"])

    def test_proc_macro_reexported_to_a_verified_crate_keeps_every_dependent(self):  # negative control
        self.add_proc_macro(user_src="pub use pm::contract;\n")
        self.cs.append(crate_files("boot", "engines/boot", ["vstd", "pmuser", "spec"], {"src/lib.rs": "verus! { }\n"}))
        _, deps, _ = self.run_on()
        self.assertEqual(deps, ["boot", "other", "quiet", "user"])

    def test_a_use_that_ends_inside_the_crate_is_no_reexport(self):  # control: the `pub use` test above
        for inner in ("pub(crate)", "pub(super)", "pub (in crate::a)"):
            with self.subTest(inner):
                self.setUp()
                self.add_proc_macro(user_src=f"{inner} use pm::contract;\n")
                self.cs.append(crate_files("boot", "engines/boot", ["vstd", "pmuser", "spec"], {"src/lib.rs": "verus! { }\n"}))
                self.assertIsNone(affected.proc_macro_reach(self.cs))

    def test_renamed_proc_macro_keeps_every_dependent(self):  # negative control: its library name is unknown
        self.add_proc_macro()
        (self.cs[-1]["dir"] / "Cargo.toml").write_text('[dependencies]\nm = { package = "pm", path = "../pm" }\n')
        _, deps, _ = self.run_on()
        self.assertEqual(deps, ["other", "quiet", "user"])

    def test_either_mark_of_verus_code_counts(self):  # negative controls: `verify` alone, a Verus dependency alone
        self.add_proc_macro()
        self.cs[-1]["verify"] = True  # verify = true, no Verus dependency or block
        self.assertIn("pmuser has Verus code", affected.proc_macro_reach(self.cs) or "")
        self.cs[-1]["verify"], self.cs[-1]["deps"] = False, ["pm", "spec", "vstd"]  # a Verus dependency, verify false
        self.assertIn("pmuser has Verus code", affected.proc_macro_reach(self.cs) or "")

    def test_reexport_under_a_custom_library_name_keeps_every_dependent(self):  # negative control
        self.add_proc_macro(user_src="pub use kcm::contract;\n")
        (self.cs[-2]["dir"] / "Cargo.toml").write_text('[lib]\ncrate-type = ["proc-macro"]\nname = "kcm"\nproc-macro = true\n')
        self.cs.append(crate_files("boot", "engines/boot", ["vstd", "pmuser", "spec"], {"src/lib.rs": "verus! { }\n"}))
        self.assertIn("boot has Verus code", affected.proc_macro_reach(self.cs) or "")

    def test_two_hop_reexport_keeps_every_dependent(self):  # negative control: pm -> pmuser -> facade -> boot
        self.add_proc_macro(user_src="pub use pm::contract;\n")
        self.cs.append(crate_files("facade", "std/facade", ["pmuser"], {"src/lib.rs": "pub use pmuser::contract;\n"},
                                   verify=False))
        self.cs.append(crate_files("boot", "engines/boot", ["vstd", "facade", "spec"], {"src/lib.rs": "verus! { }\n"}))
        self.assertIn("boot has Verus code", affected.proc_macro_reach(self.cs) or "")

    def test_only_a_library_dependency_named_in_src_is_reexported(self):  # controls: the two-hop test above
        self.add_proc_macro(user_src="use pm::contract;\npub use other::thing;\n")
        self.cs.append(crate_files("boot", "engines/boot", ["vstd", "pmuser", "spec"], {"src/lib.rs": "verus! { }\n"}))
        self.cs[-2]["lib_deps"] = ["spec"]  # pm only under [dev-dependencies]
        self.assertIsNone(affected.proc_macro_reach(self.cs))
        self.cs[-2]["lib_deps"] = ["pm", "spec"]  # a library dependency, but named only by a test file
        (self.cs[-2]["dir"] / "src/lib.rs").write_text("pub use other::thing;\n")
        (self.cs[-2]["dir"] / "tests").mkdir()
        (self.cs[-2]["dir"] / "tests/t.rs").write_text("use pm::contract;\n")
        self.assertIsNone(affected.proc_macro_reach(self.cs))

    def test_renamed_reexporter_keeps_every_dependent(self):  # negative control: a rename in the middle of the chain
        self.add_proc_macro(user_src="pub use pm::contract;\n")
        self.cs.append(crate_files("plain", "std/plain2", ["pmuser"], {
            "Cargo.toml": '[dependencies]\nf = { package = "pmuser", path = "../pmuser" }\n',
            "src/lib.rs": "pub use f::contract;\n"}, verify=False))
        self.assertIn("renames pmuser", affected.proc_macro_reach(self.cs) or "")

    def test_proc_macro_that_can_emit_an_exported_macro_reaches_through_invokers(self):  # negative control
        self.add_proc_macro()  # pmuser re-exports nothing
        self.cs.append(crate_files("boot", "engines/boot", ["vstd", "pmuser", "spec"], {"src/lib.rs": "verus! { }\n"}))
        self.assertIsNone(affected.proc_macro_reach(self.cs))
        (self.cs[-3]["dir"] / "src/lib.rs").write_text('pub fn contract() -> &\'static str { "#[macro_export]" }\n')
        self.assertIn("boot has Verus code", affected.proc_macro_reach(self.cs) or "")

    def test_a_macro_of_the_proc_macro_crates_own_reaches_nobody(self):
        """A `macro_rules!` that stands as an item of the crate cannot leave it; one that the crate writes for others can, wherever it stands."""
        own = "macro_rules! numbers { ($($t:ty)*) => { $(impl Read for $t {})* } }\nnumbers! { u8 }\n/// Not a `macro_rules!` of others.\nmod a {}\n"
        for text, reaches in ((own, False), (own + "const Q: char = '\"';\n" + own, False),
                              (own + 'fn f() -> &\'static str { "macro_rules! x { () => {} }" }\n', True), (own + 'const T: &str = r#"\nmacro_rules! x { () => {} }"#;\n', True),
                              (own + "fn f() -> TokenStream { quote! {\nmacro_rules! x { () => {} }\n} }\n", True), (own + "fn f() { quote! { #[macro_export] } }\n", True),
                              ("macro_rules! outer { () => { quote! {\nmacro_rules! x { () => {} } } } }\n", True)):
            with self.subTest(text[-60:]):
                self.setUp()
                self.add_proc_macro()
                self.cs.append(crate_files("boot", "engines/boot", ["vstd", "pmuser", "spec"], {"src/lib.rs": "verus! { }\n"}))
                (self.cs[-3]["dir"] / "src/lib.rs").write_text(text)
                self.assertEqual("boot has Verus code" in (affected.proc_macro_reach(self.cs) or ""), reaches)

    def test_a_kept_spec_fn_narrowed_stays_wide(self):  # negative control: only deletions are bounded
        self.texts["coral/core/spec/src/site.rs"] = (SITE_BASE, SITE_HEAD.replace("pub open spec fn kept",
                                                                                  "pub closed spec fn kept"))
        _, deps, got = self.run_on()
        self.assertEqual(deps, ["other", "quiet", "user"])
        self.assertIn("kept (pub open spec -> pub closed spec)", got[0][1])


# A crate split: `spec` moves its `ops::lora` module to the new
# crate `fam`, rewriting `crate::core::..` as `spec::core::..`; `rules` repoints its import, `kern` repoints a path
# inside a macro invocation; `namer` and `quiet` depend on `spec` and are not edited; `kuser` depends on `kern`.
LORA_A = """use vstd::prelude::*;
use crate::core::Vector;
verus! {
pub struct Adapter { pub rank: nat }
pub use crate::core::Vector as Vec2;

pub open spec fn shrink(a: Adapter, v: Vector) -> Vector { crate::core::scale(v, a.rank) }

pub broadcast proof fn lemma_shrink_len(a: Adapter, v: Vector)
    ensures #[trigger] shrink(a, v).len() == v.len()
{ }
}
"""
LORA_B = (LORA_A.replace("use crate::core::Vector;", "use spec::core::Vector;")
          .replace("crate::core::scale", "spec::core::scale").replace("pub use crate::core", "pub use spec::core"))
RULES_A = ("use spec::ops::lora::{shrink, lemma_shrink_len};\n"
           "verus! { proof fn r(a: Adapter) { assert(shrink(a, v) == v); } }\n")
RULES_B = RULES_A.replace("spec::ops::lora::", "fam::lora::")
KERN_A = "sig! { fn k(x: u8) implements spec::ops::lora::shrink; }\nverus! { }\n"
KERN_B = KERN_A.replace("spec::ops::lora::shrink", "fam::lora::shrink")


class Moves(unittest.TestCase):
    """contract_items.moves through affected.contract_dependents: an item deleted from one crate and added unchanged to
    another is neither a narrowing nor a searched name, and a path repointed to its new crate is no change; any other
    edit of it (signature, ensures, open body, no matching addition) widens exactly as without move recognition."""

    def setUp(self):
        v = "verus! { }\n"
        self.cs = [crate_files("spec", "core/spec", ["vstd"], {"src/lib.rs": "pub mod core;\npub mod ops;\n",
                                                               "src/core.rs": "verus! { }\n", "src/ops/mod.rs": ""}),
                   crate_files("fam", "core/fam", ["vstd", "spec"], {"src/lib.rs": "pub mod lora;\n"}),
                   crate_files("rules", "std/rules", ["vstd", "spec", "fam"], {"src/lib.rs": RULES_B}),
                   crate_files("kern", "core/kern", ["vstd", "spec", "fam"], {"src/lib.rs": KERN_B}),
                   crate_files("namer", "std/namer", ["vstd", "spec"], {"src/lib.rs": v + "fn n(a: Adapter) {}\n"}),
                   crate_files("quiet", "std/quiet", ["vstd", "spec"], {"src/lib.rs": v}),
                   crate_files("kuser", "std/kuser", ["vstd", "kern"], {"src/lib.rs": v})]
        self.texts = {"coral/core/spec/src/ops/lora.rs": (LORA_A, None),
                      "coral/core/fam/src/lora.rs": (None, LORA_B),
                      "coral/std/rules/src/lib.rs": (RULES_A, RULES_B),
                      "coral/core/kern/src/lib.rs": (KERN_A, KERN_B)}

    def run_on(self, fam: str | None = None, moves: bool = True):
        if fam is not None:
            self.texts["coral/core/fam/src/lora.rs"] = (None, fam)
        load = affected._contract_items

        def no_moves(*a, **k):  # the same module without moves()
            mod = load(*a, **k)
            del mod.moves
            return mod
        got: list = []
        with unittest.mock.patch.object(affected, "_contract_items", load if moves else no_moves):
            items, deps = affected.contract_dependents(self.cs, "coral", sorted(self.texts), self.cs[:4],
                                                       lambda p: self.texts[p], narrowed=got)
        return items, [c["name"] for c in deps], got

    def test_crate_split_keeps_no_dependent(self):
        items, deps, got = self.run_on()
        self.assertEqual((items, deps, got), ([], [], []))
        _, wide, _ = self.run_on(moves=False)  # without move recognition: every verified dependent
        self.assertEqual(wide, ["kuser", "namer", "quiet"])

    def assert_widens_as_today(self, fam: str, item: str):
        items, deps, got = self.run_on(fam)
        _, today, _ = self.run_on(fam, moves=False)
        self.assertEqual(deps, today)
        self.assertIn("namer", deps)
        self.assertIn("quiet", deps)
        self.assertTrue(any(item in x for _, xs, _ in got for x in xs), got)

    def test_signature_change_is_not_a_move(self):  # negative control (1)
        self.assert_widens_as_today(edit("v: Vector) -> Vector {", "v: Vector, k: nat) -> Vector {", LORA_B),
                                    "shrink (pub open spec -> removed)")

    def test_ensures_change_is_not_a_move(self):  # negative control (2)
        self.assert_widens_as_today(edit(".len() == v.len()", ".len() >= v.len()", LORA_B),
                                    "lemma_shrink_len (pub broadcast proof -> removed)")

    def test_open_body_change_is_not_a_move(self):  # negative control (3)
        self.assert_widens_as_today(edit("a.rank)", "a.rank + 1)", LORA_B), "shrink (pub open spec -> removed)")

    def test_removal_without_addition_is_not_a_move(self):  # negative control (4)
        gone = LORA_B[:LORA_B.index("pub broadcast")] + "}\n"
        self.assert_widens_as_today(gone, "lemma_shrink_len (pub broadcast proof -> removed)")

    def test_new_item_the_moved_body_names_is_not_a_move(self):  # negative control: `scale` could mean another fn
        shadow = edit("verus! {\n", "verus! {\npub open spec fn scale(v: Vector, k: nat) -> Vector { v }\n",
                      LORA_B.replace("spec::core::scale", "scale"))
        self.assert_widens_as_today(shadow, "shrink (pub open spec -> removed)")

    def test_new_import_the_moved_item_names_is_not_a_move(self):  # negative control: `Vector` rebound
        other = LORA_B.replace("use spec::core::Vector;", "use other::Vector;")
        self.assert_widens_as_today(other, "shrink (pub open spec -> removed)")

    def test_respell_only_repoints_moved_names_between_their_crates(self):
        r = {("spec", "fam", "shrink")}

        def sp(src, side):
            return ci.respell(tuple(t for t, _ in ci.tokens(src)), r, side)
        a = sp("implements spec::ops::lora::shrink;", 0)
        self.assertEqual(a, sp("implements fam::lora::shrink;", 1))
        self.assertNotEqual(a, sp("implements spec::ops::lora::shrink;", 1))  # each side keeps its own crate
        self.assertNotEqual(sp("spec::ops::other;", 0), sp("fam::other;", 1))  # not a moved name


# iface's kernel ABI types move verbatim into the Core crate `kern`, iface re-exports the
# module (`pub use kern::abi;`) and one type by name (`pub use kern::ext::LaunchExt;`); `runner` depends on iface and
# names the types' fields and methods.
ABI = """use vstd::prelude::*;
verus! {
pub enum ArgKind { Ptr, Scalar }

pub struct AbiArg { pub kind: ArgKind, pub nullable: bool }

impl AbiArg {
    pub fn is_ptr(&self) -> bool { self.kind is Ptr }
}
}
"""
EXT = "verus! {\npub ghost struct LaunchExt { pub writes: nat, pub reads: nat }\n}\n"
CODEC_A = "use crate::abi::AbiArg;\n" + EXT + "verus! {\npub open spec fn width(a: AbiArg) -> nat { 1 }\n}\n"
CODEC_B = ("use crate::abi::AbiArg;\npub use kern::ext::LaunchExt;\n"
           "verus! {\npub open spec fn width(a: AbiArg) -> nat { 1 }\n}\n")
RUNNER = "verus! { }\nfn t(a: &AbiArg, e: LaunchExt) { a.kind; a.is_ptr(); e.writes; }\n"


class ReexportedMoves(unittest.TestCase):
    """affected.shape_dependents (tools/bar.sh's dependents-check and main-drift input, shape_items=): an item moved
    verbatim to another edited crate and re-exported under its old path changes no shape, not as a type, not its fields
    or methods; a move with an edit of the item, or without the re-export, counts as before."""

    def setUp(self):
        self.files = {"kern": {"src/lib.rs": "pub mod abi;\npub mod ext;\n", "src/abi.rs": ABI, "src/ext.rs": EXT},
                      "iface": {"src/lib.rs": "pub use kern::abi;\npub mod codec;\n", "src/codec.rs": CODEC_B}}
        self.texts = {"coral/core/kern/src/lib.rs": ("", "pub mod abi;\npub mod ext;\n"),
                      "coral/core/kern/src/abi.rs": (None, ABI),
                      "coral/core/kern/src/ext.rs": (None, EXT),
                      "coral/engines/iface/src/lib.rs": ("pub mod abi;\npub mod codec;\n",
                                                         "pub use kern::abi;\npub mod codec;\n"),
                      "coral/engines/iface/src/abi.rs": (ABI, None),
                      "coral/engines/iface/src/codec.rs": (CODEC_A, CODEC_B)}

    def head(self, path: str, text: str | None):
        self.texts[path] = (self.texts[path][0], text)
        crate_name = "kern" if "/kern/" in path else "iface"
        sub = path.split(f"/{crate_name}/", 1)[1]
        if text is None:
            self.files[crate_name].pop(sub, None)
        else:
            self.files[crate_name][sub] = text

    def run_on(self):
        cs = [crate_files("kern", "core/kern", ["vstd"], self.files["kern"]),
              crate_files("iface", "engines/iface", ["vstd", "kern"], self.files["iface"]),
              crate_files("runner", "engines/runner", ["vstd", "iface"], {"src/lib.rs": RUNNER})]
        items, deps = affected.shape_dependents(cs, "coral", sorted(self.texts), cs[:2], lambda p: self.texts[p])
        return items, [c["name"] for c in deps]

    def test_verbatim_move_with_reexport_changes_no_shape(self):  # (1)
        self.assertEqual(self.run_on(), ([], []))

    def test_retyped_field_counts(self):  # (2) negative control: the same move, one field retyped
        self.head("coral/core/kern/src/abi.rs", ABI.replace("pub nullable: bool", "pub nullable: u8"))
        items, deps = self.run_on()
        self.assertIn("iface:AbiArg", items)
        self.assertIn("iface:AbiArg.nullable", items)  # found where AbiArg is named
        self.assertNotIn("iface:LaunchExt", items)  # the other move still holds
        self.assertEqual(deps, ["runner"])

    def test_move_without_reexport_counts(self):  # (3) negative control: iface drops `pub use kern::abi;`
        self.head("coral/engines/iface/src/lib.rs", "pub mod codec;\n")
        items, deps = self.run_on()
        self.assertTrue({"iface:AbiArg", "iface:AbiArg.kind", "iface:AbiArg.nullable", "iface:ArgKind",
                         "iface:AbiArg.is_ptr"} <= set(items), items)
        self.assertNotIn("iface:LaunchExt", items)
        self.assertEqual(deps, ["runner"])

    def test_name_reexport_missing_counts(self):  # negative control: codec.rs loses `pub use kern::ext::LaunchExt;`
        self.head("coral/engines/iface/src/codec.rs", CODEC_B.replace("pub use kern::ext::LaunchExt;\n", ""))
        items, _ = self.run_on()
        self.assertTrue({"iface:LaunchExt", "iface:LaunchExt.writes", "iface:LaunchExt.reads"} <= set(items), items)
        self.assertNotIn("iface:AbiArg", items)

    def test_private_reexport_counts(self):  # negative control: a visibility change of the old path
        self.head("coral/engines/iface/src/codec.rs", CODEC_B.replace("pub use kern::ext", "pub(crate) use kern::ext"))
        self.assertIn("iface:LaunchExt", self.run_on()[0])

    def test_feature_gated_reexport_counts(self):  # negative control: the old path resolves only under a feature
        self.head("coral/engines/iface/src/codec.rs", CODEC_B.replace("pub use kern::ext",
                                                                      '#[cfg(feature = "x")]\npub use kern::ext'))
        self.assertIn("iface:LaunchExt", self.run_on()[0])

    def test_ghost_type_reexport_gated_on_verus_counts(self):  # negative control: plain code names a ghost type
        self.head("coral/engines/iface/src/codec.rs", CODEC_B.replace("pub use kern::ext",
                                                                      "#[cfg(verus_keep_ghost)]\npub use kern::ext"))
        self.assertIn("iface:LaunchExt", self.run_on()[0])

    def test_method_edit_counts_only_the_method(self):  # negative control: the type moves, its edited method does not
        self.head("coral/core/kern/src/abi.rs", ABI.replace("pub fn is_ptr(&self) -> bool",
                                                            "pub fn is_ptr(&self, k: u8) -> bool"))
        items, _ = self.run_on()
        self.assertIn("iface:AbiArg.is_ptr", items)
        self.assertNotIn("iface:AbiArg", items)
        self.assertNotIn("iface:.kind", items)

    def test_reexport_through_a_glob_in_an_inline_module_resolves(self):
        self.head("coral/engines/iface/src/lib.rs", "pub mod abi {\n    pub use kern::abi::*;\n}\npub mod codec;\n")
        self.assertEqual(self.run_on(), ([], []))
        self.head("coral/engines/iface/src/lib.rs", "mod abi {\n    pub use kern::abi::*;\n}\npub mod codec;\n")
        self.assertIn("iface:AbiArg", self.run_on()[0])  # negative control: the module is private now


class ReplayOfANarrowedSpec(unittest.TestCase):
    """A real merge commit (COMMIT) through affected.py --edited: its narrowings widen the selection to coral-mem-tiered,
    the crate that went red on main. Needs the commit in the clone's history and cargo (affected.py reads cargo
    metadata); skipped otherwise (the fixture tests above cover the logic)."""
    COMMIT = "75e20f33d42a95aa28808b6b18158c096463387d"

    def test_replay_widens_to_coral_mem_tiered(self):
        import shutil
        import subprocess
        ws = HERE.parent
        if shutil.which("cargo") is None or subprocess.run(["git", "-C", str(ws), "cat-file", "-e", f"{self.COMMIT}^"],
                                                            capture_output=True).returncode:
            self.skipTest("the replayed commit or cargo is not available here")
        if not (ws / "std/memory/tiered/Cargo.toml").is_file():
            self.skipTest("coral-mem-tiered is gone from the workspace; the fixtures cover the logic")
        # CORAL_PARKED=1: parked crates stay in the selection, as main kept them.
        out = subprocess.run([sys.executable, str(HERE / "affected.py"), "--workspace", str(ws), "--base",
                              f"{self.COMMIT}^", "--head", self.COMMIT, "--edited"], capture_output=True, text=True,
                             timeout=300, env=dict(os.environ, CORAL_PARKED="1")).stdout
        fields = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
        self.assertIn("coral-runtime-core:CopyHandleHost::landed_as (pub open spec -> pub open(crate) spec)",
                      fields["visibility_narrowed"])
        self.assertIn("coral-mem-tiered", fields["visibility_dependents"].split())
        self.assertIn("coral-mem-tiered=std/memory/tiered", fields["contract_dependents"].split())


def parses(path: Path) -> bool:
    try:
        ci.items(ci.tokens(path.read_text(encoding="utf-8", errors="replace")))
    except (ci.ParseError, IndexError, RecursionError):
        return False
    return True


class Live(unittest.TestCase):
    """The reader on the real workspace."""

    def test_every_tracked_source_parses_but_known_exceptions(self):  # the reader keeps up with the code's forms
        import subprocess
        ws = HERE.parent
        files = subprocess.run(["git", "-C", str(ws), "ls-files", "*.rs"], capture_output=True, text=True,
                               check=True).stdout.split()
        with concurrent.futures.ProcessPoolExecutor() as ex:  # every bar that changes a .rs file runs it: 15 s on one core
            bad = [f for f, ok in zip(files, ex.map(parses, [ws / f for f in files], chunksize=32)) if not ok]
        self.assertEqual(bad, [])

    def test_no_crate_with_verus_code_can_invoke_a_proc_macro(self):
        # A proc-macro crate of the workspace keeps the removal bound live only while this holds: were a crate
        # with Verus code to reach one directly or through a re-export, every deletion would keep every verified
        # dependent. The control is RemovalBound's test_proc_macro_invoked_by_a_verified_crate_keeps_every_dependent.
        cs = affected.crates(HERE.parent)
        self.assertIsNone(affected.proc_macro_reach(cs, HERE.parent))


if __name__ == "__main__":
    unittest.main(verbosity=2)
