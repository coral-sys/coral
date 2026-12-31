#!/usr/bin/env python3
"""Tests for main_drift.py (bar.sh's main-drift judge) on scratch git repositories: the crate reach (--reach) and the
added-variants rule (`enum+ E`). The end-to-end cases through bar.sh are bar_tests/test_bar_main_drift.py.
Run: python3 coral/tools/test_main_drift.py"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contract_items as ci  # noqa: E402
import main_drift  # noqa: E402


class Repo:
    """A scratch repository: base, then main (from the base) writes `main_files`. Returns (ws, base, now)."""

    def __init__(self, base_files: dict[str, str], main_files: dict[str, str]):
        self.td = tempfile.TemporaryDirectory()
        self.ws = self.td.name
        self.git("init", "-q")
        self.write(base_files)
        self.git("add", "-A")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD")
        self.write(main_files)
        self.git("add", "-A")
        self.git("commit", "-qm", "main")
        self.now = self.git("rev-parse", "HEAD")

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", self.ws, "-c", "user.name=t", "-c", "user.email=t@t",
                               "-c", "commit.gpgsign=false", *args],
                              check=True, capture_output=True, text=True).stdout.strip()

    def write(self, files: dict[str, str]) -> None:
        for rel, text in files.items():
            p = Path(self.ws) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)


class ExhaustiveUses(unittest.TestCase):
    """main_drift.exhaustive_uses: does main's added code break when enum E gains a variant?"""
    BASE = "pub fn base() {}\n"

    def uses(self, added: str, before: str = "") -> bool:
        r = Repo({"m.rs": before + self.BASE}, {"m.rs": before + self.BASE + added})
        self.addCleanup(r.td.cleanup)
        n0 = (before + self.BASE).count("\n")
        lines = set(range(n0 + 1, n0 + added.count("\n") + 1))
        return main_drift.exhaustive_uses(r.ws, r.now, "m.rs", lines, "E")

    def test_exhaustive_match_breaks(self):  # negative controls: these must count
        for added in ("fn f(e: E) -> u8 { match e { E::A => 1, E::B(_) => 2 } }\n",
                      "fn f(e: &E) -> u8 {\n    match e {\n        E::A => 1,\n        E::B(x) if *x > 0 => 2,\n"
                      "        _ if true => 3,\n        E::B(_) => 4,\n    }\n}\n",
                      "fn f(e: E) -> u8 { match (e, 1) { (E::A, _) => 1, (E::B(_), _) => 2 } }\n",
                      "fn f(e: E) -> u8 { match e { E::A => { 1 } E::B(_) => 2, } }\n",
                      "fn f(e: E, n: u8) -> u8 { match e { E::B(w) if w == n => 1, E::A => 2, E::B(_) => 3 } }\n",
                      "fn f(e: E) { let E::B(x) = e; }\n",
                      "use crate::E::*;\n"):
            with self.subTest(added=added):
                self.assertTrue(self.uses(added))

    def test_self_and_imported_variant_arms_break(self):  # `Self::A` in a file naming E; bare `A` after `use E::*`
        self.assertTrue(self.uses("impl E { fn f(&self) -> u8 { match self { Self::A => 1, Self::B(_) => 2 } } }\n"))
        self.assertTrue(self.uses("fn f(e: E) -> u8 { match e { A => 1, B(_) => 2 } }\n", before="use crate::E::*;\n"))

    def test_mentions_without_an_exhaustive_match_pass(self):  # tests naming existing variants
        for added in ("fn f() -> E { E::A }\n",
                      "fn f(e: E) -> bool { matches!(e, E::A) }\n",
                      "fn f(e: E) -> u8 { match e { E::A => 1, _ => 2 } }\n",
                      "fn f(e: E) -> u8 { match e { E::A => 1, other => { drop(other); 2 } } }\n",
                      "fn f(e: E) -> u8 { if let E::B(x) = e { x } else { 0 } }\n",
                      "fn f(e: E) -> u8 { let E::B(x) = e else { return 0 }; x }\n",
                      "fn f(e: E) { assert_eq!(e, E::A); let v: Vec<E> = vec![E::A]; }\n",
                      "fn f(r: Result<u8, E>) -> u8 { match r { Ok(v) => v, Err(_) => 0 } }\n",
                      "use crate::E;\n",
                      "fn f(e: E) -> u8 { match e { E::A => if true { 1 } else { 2 }\n E::B(_) => unsafe { 3 }\n"
                      " _ => 4 } }\n"):
            with self.subTest(added=added):
                self.assertFalse(self.uses(added))

    def test_an_old_exhaustive_match_main_does_not_touch_passes(self):  # only main's own lines count
        old = "fn g(e: E) -> u8 { match e { E::A => 1, E::B(_) => 2 } }\n"
        self.assertFalse(self.uses("fn f() -> E { E::A }\n", before=old))


class LiteralUses(unittest.TestCase):
    """main_drift.literal_uses: does main's added code break when struct S gains a field? (Not where they name
    another field of that name, as in `p.kernels[k]`.)"""
    BASE = "pub struct S { pub a: u8 }\n"

    def uses(self, added: str, before: str = "") -> bool:
        r = Repo({"m.rs": before + self.BASE}, {"m.rs": before + self.BASE + added})
        self.addCleanup(r.td.cleanup)
        n0 = (before + self.BASE).count("\n")
        return main_drift.literal_uses(r.ws, r.now, "m.rs", set(range(n0 + 1, n0 + added.count("\n") + 1)), "S")

    def test_literals_and_full_patterns_break(self):  # negative controls: these must count
        for added in ("fn f() -> S { S { a: 1 } }\n",
                      "fn f() -> S {\n    crate::S {\n        a: 1,\n    }\n}\n",
                      "fn f(s: S) -> u8 { let S { a } = s; a }\n",
                      "fn f(s: S) -> u8 { match s { S { a: 0 } => 1, S { a } => a } }\n",
                      "impl S { fn new() -> Self { Self { a: 1 } } }\n",
                      "impl<T> Tr<T> for S { fn new() -> Self { Self { a: 1 } } }\n"):
            with self.subTest(added=added):
                self.assertTrue(self.uses(added))

    def test_field_uses_and_open_forms_pass(self):  # unchanged fields, `..`, type positions
        for added in ("fn f(s: &S) -> u8 { s.a }\n",
                      "fn f(s: S) -> S { S { a: 2, ..s } }\n",
                      "fn f(s: S) -> u8 { let S { a, .. } = s; a }\n",
                      "fn f(s: S) -> bool { matches!(s, S { a: 0, .. }) }\n",
                      "impl S {\n    fn get(&self) -> u8 { self.a }\n}\n",
                      "impl Tr for S {}\nfn f() -> S {\n    mk()\n}\n",
                      "struct T { a: u8 }\nimpl T { fn new() -> Self { Self { a: 1 } } }\n"):
            with self.subTest(added=added):
                self.assertFalse(self.uses(added))

    def test_an_old_literal_main_does_not_touch_passes(self):
        self.assertFalse(self.uses("fn g(s: &S) -> u8 { s.a }\n", before="fn f() -> S { S { a: 1 } }\n"))


class Reach(unittest.TestCase):
    """main_drift.py --reach: a changed item counts only in its crate and the crates that depend on it: a dropped
    field `kernel` says nothing of a new `kernel` in a crate that cannot see it."""

    def run_drift(self, main_files: dict[str, str], reach: str | None, items: str = "alpha:f",
                  base_files: dict[str, str] | None = None) -> str:
        base = {"alpha/src/lib.rs": "pub fn f() {}\n", "beta/src/lib.rs": "// beta\n", "gamma/src/lib.rs": "// gamma\n",
                "gamma/Cargo.toml": "[package]\nname = \"gamma\"\n", **(base_files or {})}
        r = Repo(base, main_files)
        self.addCleanup(r.td.cleanup)
        args = [sys.executable, str(HERE / "main_drift.py"), "--ws", r.ws, "--base", r.base, "--head", r.base,
                "--now", r.now, "--shape-items", items, "--crate", "alpha=alpha", "--crate", "beta=beta",
                "--crate", "gamma=gamma"]
        if reach is not None:
            args += ["--reach", reach]
        out = subprocess.run(args, check=True, capture_output=True, text=True)
        return out.stdout.strip()

    CALL_BETA = {"beta/src/x.rs": "fn g() { alpha::f(); }\n"}
    CALL_GAMMA = {"gamma/src/x.rs": "fn g() { f(); }\n"}

    def test_a_dependent_crates_mention_fails(self):  # negative control: beta depends on alpha
        self.assertIn("main adds lines in beta naming a changed pub item (f)",
                      self.run_drift(self.CALL_BETA, "alpha=alpha,beta"))

    def test_the_items_own_crates_mention_fails(self):  # negative control: alpha itself, even if --reach omits it
        self.assertIn("main adds lines in alpha naming a changed pub item (f)",
                      self.run_drift({"alpha/src/x.rs": "fn g() { f(); }\n"}, "alpha=beta"))

    def test_a_non_dependent_crates_mention_passes(self):  # gamma cannot see alpha
        self.assertEqual(self.run_drift(self.CALL_GAMMA, "alpha=alpha,beta"), "")

    def test_without_reach_or_an_unmapped_crate_every_crate_counts(self):  # fail closed
        self.assertIn("main adds lines in gamma", self.run_drift(self.CALL_GAMMA, None))
        self.assertIn("main adds lines in gamma", self.run_drift(self.CALL_GAMMA, ""))
        self.assertIn("main adds lines in gamma", self.run_drift(self.CALL_GAMMA, "delta=delta"))

    def test_a_crate_whose_manifest_main_edits_counts(self):  # main may add gamma's dependency on alpha
        manifest = "[package]\nname = \"gamma\"\n[dependencies]\nalpha = 1\n"
        files = dict(self.CALL_GAMMA, **{"gamma/Cargo.toml": manifest})
        self.assertIn("main adds lines in gamma", self.run_drift(files, "alpha=alpha,beta"))

    def test_added_variants_count_only_an_exhaustive_match(self):
        mention = {"beta/src/x.rs": "fn g() -> alpha::E { alpha::E::A }\n"}
        exhaustive = {"beta/src/x.rs": "fn g(e: alpha::E) -> u8 { match e { alpha::E::A => 1, alpha::E::B => 2 } }\n"}
        self.assertEqual(self.run_drift(mention, "alpha=alpha,beta", "alpha:enum+ E"), "")
        self.assertIn("main adds lines in beta naming a changed pub item (E)",
                      self.run_drift(exhaustive, "alpha=alpha,beta", "alpha:enum+ E"))
        self.assertIn("main adds lines in beta naming a changed pub item (E)",  # a re-shaped enum: any mention
                      self.run_drift(mention, "alpha=alpha,beta", "alpha:E"))

    def test_added_fields_count_only_a_literal_or_full_pattern(self):
        field = {"beta/src/x.rs": "fn g(p: &P) -> u8 { p.kernels[0] }\n"}
        literal = {"beta/src/x.rs": "fn g() -> alpha::S { alpha::S { kernels: vec![] } }\n"}
        self.assertEqual(self.run_drift(field, "alpha=alpha,beta", "alpha:struct+ S"), "")
        self.assertIn("main adds lines in beta naming a changed pub item (S)",
                      self.run_drift(literal, "alpha=alpha,beta", "alpha:struct+ S"))
        self.assertIn("main adds lines in beta naming a changed pub item (kernels)",  # a retyped field: any use
                      self.run_drift(field, "alpha=alpha,beta", "alpha:S, alpha:.kernels"))

    def test_a_deleted_structs_field_counts_only_beside_its_name(self):  # StateWrite
        old = "pub struct StateWrite {\n    pub args: Vec<u8>,\n    pub pos: u64,\n}\npub fn f() {}\n"
        items = ",".join(f"alpha:{n}" for n in sorted(ci.changed_contracts(old, "pub fn f() {}\n")))
        unrelated = {"beta/src/x.rs": "fn g(l: &Launch) -> usize { l.args.len() }\n"}
        self.assertEqual(self.run_drift(unrelated, "alpha=alpha,beta", items), "")
        # controls: a line naming the deleted struct, and `.args` in a file that names it, still fail
        named = {"beta/src/x.rs": "fn g() -> alpha::StateWrite { todo!() }\n"}
        self.assertIn("main adds lines in beta naming a changed pub item (StateWrite)",
                      self.run_drift(named, "alpha=alpha,beta", items))
        had = {"beta/src/x.rs": "use alpha::StateWrite;\n"}  # on the base: main adds only the `.args` line
        beside = {"beta/src/x.rs": "use alpha::StateWrite;\nfn g(w: &W) -> usize { w.args.len() }\n"}
        self.assertIn("main adds lines in beta naming a changed pub item (args)",
                      self.run_drift(beside, "alpha=alpha,beta", items, had))

    def test_a_struct_losing_fields_counts_only_literals_patterns_and_its_fields(self):  # CallRec
        old = "pub struct CallRec {\n    pub a: u64,\n    pub writes: Vec<u64>,\n}\n"
        new = old.replace("    pub writes: Vec<u64>,\n", "")
        items = ",".join(f"alpha:{n}" for n in sorted(ci.changed_contracts(old, new)))
        mention = {"beta/src/x.rs": "fn g() -> Vec<alpha::CallRec> { Vec::<alpha::CallRec>::new() }\n"
                                    "fn h(c: &alpha::CallRec) -> u64 { c.a }\n"}
        self.assertEqual(self.run_drift(mention, "alpha=alpha,beta", items), "")
        # controls: a pattern naming the removed field (even with `..`), a full literal, `.writes` beside the type
        pat = {"beta/src/x.rs": "fn g(c: alpha::CallRec) -> u64 { let alpha::CallRec { a, writes, .. } = c; a }\n"}
        self.assertIn("main adds lines in beta naming a changed pub item (CallRec)",
                      self.run_drift(pat, "alpha=alpha,beta", items))
        lit = {"beta/src/x.rs": "fn g() -> alpha::CallRec { alpha::CallRec { a: 1, writes: vec![] } }\n"}
        self.assertIn("main adds lines in beta naming a changed pub item (CallRec)",
                      self.run_drift(lit, "alpha=alpha,beta", items))
        had = {"beta/src/x.rs": "use alpha::CallRec;\n"}  # on the base: main adds only the `.writes` line
        field = {"beta/src/x.rs": "use alpha::CallRec;\nfn g(r: &R) -> usize { r.writes.len() }\n"}
        self.assertIn("main adds lines in beta naming a changed pub item (writes)",
                      self.run_drift(field, "alpha=alpha,beta", items, had))


if __name__ == "__main__":
    unittest.main()
