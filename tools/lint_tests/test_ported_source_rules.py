"""Lint controls: class PortedSourceRules (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from lint_harness import WS, vla_cmd


class PortedSourceRules(unittest.TestCase):
    """Rules over Rust source (config/lint-rules/): each rule instance refuses a planted violation
    in a scratch workspace laid out like coral, and passes the clean variant."""

    def run_rule(self, rule: str, files: dict[str, str]) -> list[str]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            crates = sorted({rel.split("/src/", 1)[0] for rel in files if "/src/" in rel})
            members = ", ".join(f'"{c}"' for c in crates)
            (root / "Cargo.toml").write_text(f"[workspace]\nmembers = [{members}]\nresolver = \"2\"\n", encoding="utf-8")
            for c in crates:
                (root / c).mkdir(parents=True, exist_ok=True)
                name = c.replace("/", "-")
                (root / c / "Cargo.toml").write_text(f'[package]\nname = "{name}"\nversion = "0.1.0"\nedition = "2021"\n',
                                                     encoding="utf-8")
            for rel, text in files.items():
                (root / rel).parent.mkdir(parents=True, exist_ok=True)
                (root / rel).write_text(text, encoding="utf-8")
            out = subprocess.run([*vla_cmd(), "--config", str(WS / "verus-lint.toml"),
                                  "--workspace", td, "--rule", rule], capture_output=True, text=True)
            self.assertIn(out.returncode, (0, 1), out.stdout + out.stderr)
            return [ln for ln in (out.stdout + out.stderr).splitlines() if ln.startswith(f"error[{rule}]")]

    def refused(self, rule: str, files: dict[str, str], needle: str) -> None:
        errs = self.run_rule(rule, files)
        self.assertTrue(any(needle in e for e in errs), f"expected {rule} to refuse ({needle!r}), got {errs}")
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def passes(self, rule: str, files: dict[str, str]) -> None:
        self.assertEqual(self.run_rule(rule, files), [])

    def test_scalar_id_alias(self):
        rel = "engines/demo/src/ids.rs"
        self.refused("no-scalar-id-alias", {rel: "pub type PlantedFooId = u64;\n"}, "type alias `PlantedFooId`")
        self.refused("no-scalar-id-alias", {rel: "verus! { pub type PlantedRank = u32; }\n"}, "type alias `PlantedRank`")
        self.passes("no-scalar-id-alias",
                    {rel: "pub type PlantedCount = u64;\ntype LocalId = u64;\npub struct PlantedFooId(u64);\n"})
        self.refused("no-scalar-id-alias", {rel: "pub type PlantedPageIx = u64;\n"}, "type alias `PlantedPageIx`")
        self.passes("no-scalar-id-alias", {rel: "pub type PlantedNodeIx = NodeIx;\npub type PlantedPrefix = u64;\n"})
        for made in ("std/kernels/h100-rows", "std/kernels/mi210-declarations", "support/sha256"):
            self.refused("no-scalar-id-alias", {f"{made}/src/ids.rs": "pub type PlantedFooId = u64;\n"}, "type alias `PlantedFooId`")
        self.passes("no-scalar-id-alias", {"std/drivers/ffi/src/ids.rs": "pub type PlantedFooId = u64;\n"})  # the vendors' C interface

    def test_ghost_id_alias(self):
        rule, rel = "no-ghost-id-alias", "graph/demo/src/ids.rs"
        self.refused(rule, {rel: "verus! { pub type PlantedNodeId = nat; }\n"}, "type alias `PlantedNodeId`")
        self.refused(rule, {rel: "verus! { pub type PlantedStepIx = int; }\n"}, "type alias `PlantedStepIx`")
        self.passes(rule, {rel: "verus! { pub type PlantedCount = nat; pub type PlantedNodeId = NodeIx; pub struct PlantedStepId(pub nat); }\n"})
        self.passes(rule, {"core/spec/src/execution/run.rs": "verus! { pub type PlantedSessionId = nat; }\n"})  # the file of `SessionId`

    CAP = "std/kernels/manifest/src/demo.rs"
    INV = "impl {n} {{ #[verifier::type_invariant] spec fn inv(self) -> bool {{ true }} }}\n"

    def test_capability_pub_field_and_copy(self):
        inv = self.INV.format(n="PlantedBad")
        self.refused("capability-hygiene", {self.CAP: f"verus! {{\npub struct PlantedBad {{ pub inner: u64 }}\n{inv}}}\n"},
                     "must not expose `pub` field `inner`")
        self.refused("capability-hygiene",
                     {self.CAP: f"verus! {{\n#[derive(Clone)]\npub struct PlantedBad {{ inner: DevAddr }}\n{inv}}}\n"},
                     "must not implement `Clone`")
        self.refused("capability-hygiene",
                     {self.CAP: "verus! {\n#[derive(Default)]\npub struct PlantedHolder { p: Tracked<Submitted> }\n}\n"},
                     "must not implement `Default`")
        self.refused("capability-hygiene",
                     {self.CAP: "verus! {\n#[derive(Clone)]\npub struct PlantedCells<T> { cells: Vec<Option<T>> }\n"
                                + self.INV.format(n="PlantedCells<T>").replace("impl ", "impl<T> ") + "}\n"},
                     "must not implement `Clone`")

    def test_capability_plain_and_owned_values_pass(self):
        src = ("verus! {\n#[derive(Clone, Copy)]\npub struct PlantedRange { start: u64, len: u64 }\n"
               + self.INV.format(n="PlantedRange")
               + "pub struct PlantedRows<T> { offsets: Vec<usize>, data: Vec<T> }\n"
               + self.INV.format(n="PlantedRows<T>").replace("impl ", "impl<T> ")
               + "#[derive(Clone)]\npub tracked struct GridRef { r: u64 }\n" + self.INV.format(n="GridRef") + "}\n"
               + "impl<T: Clone> Clone for PlantedRows<T> { fn clone(&self) -> Self { todo!() } }\n")
        self.passes("capability-hygiene", {self.CAP: src})
        # A capability in a test file is not judged.
        self.passes("capability-hygiene", {"core/runtime/core/tests/t.rs": "pub struct PlantedH { pub p: Tracked<Submitted> }\n",
                                           "std/kernels/manifest/src/lib.rs": ""})


    def test_a_listed_capability_is_itself_never_copied(self):
        # The submission token itself: a copy of a `Done` would be evidence nobody observed, and a pub ghost field lets
        # any proof write one.
        token = "pub tracked struct Done { ghost num: nat }\n"
        self.passes("capability-hygiene", {self.CAP: "verus! {\n" + token + "}\n"})
        self.refused("capability-hygiene", {self.CAP: "verus! {\n#[derive(Clone)]\n" + token + "}\n"},
                     "capability struct `Done` must not implement `Clone`")
        self.refused("capability-hygiene",
                     {self.CAP: "verus! {\n" + token + "impl Clone for Done { fn clone(&self) -> Self { todo!() } }\n}\n"},
                     "capability struct `Done` must not implement `Clone`")
        self.refused("capability-hygiene", {self.CAP: "verus! {\n" + token.replace("ghost num", "pub ghost num") + "}\n"},
                     "capability struct `Done` must not expose `pub` field `num`")

    def test_a_carrier_may_be_built_and_never_copied(self):
        held = "pub struct PlantedHeld { pub dones: Tracked<Seq<Done>> }\n"
        self.passes("capability-hygiene", {self.CAP: "verus! {\n" + held + "}\n"})
        self.refused("capability-hygiene", {self.CAP: "verus! {\n#[derive(Clone)]\n" + held + "}\n"},
                     "capability struct `PlantedHeld` must not implement `Clone`")
        self.refused("capability-hygiene",  # with an invariant, a caller could build one that breaks it
                     {self.CAP: "verus! {\n" + held + self.INV.format(n="PlantedHeld") + "}\n"},
                     "capability struct `PlantedHeld` must not expose `pub` field `dones`")

    def test_a_new_type_with_ghost_state_in_the_trusted_crates_is_listed(self):
        for c in ("support/sha256/planted", "runtime/plugin"):
            for field in ("n: Ghost<nat>", "ghost n: nat"):
                self.refused("capability-hygiene", {f"{c}/src/registration.rs": "verus! {\npub struct PlantedAuthority { " + field + " }\n}\n"},
                             "`PlantedAuthority` holds ghost state (`n`) and is in neither `tracked_types` nor `exempt`")
        self.passes("capability-hygiene", {self.CAP: "verus! {\npub struct PlantedAuthority { n: Ghost<nat> }\n}\n"})

    def test_capability_ghost_fields_are_plain(self):
        # A ghost field is erased, so a value with an invariant whose only non-scalar fields are `Ghost` may be `Copy`
        # (the limits carry the ring plan's groups this way); a `Tracked` permission field still refuses `Copy`.
        src = ("verus! {\n#[derive(Clone, Copy)]\npub struct PlantedLim { n: u64, groups: Ghost<Seq<nat>> }\n"
               + self.INV.format(n="PlantedLim") + "}\n")
        self.passes("capability-hygiene", {self.CAP: src})
        self.refused("capability-hygiene",
                     {self.CAP: "verus! {\n#[derive(Clone, Copy)]\npub struct PlantedHolder { n: u64, p: Tracked<Submitted> }\n}\n"},
                     "must not implement `Copy`")
        self.refused("capability-hygiene",
                     {self.CAP: "verus! {\n#[derive(Clone, Copy)]\npub struct PlantedLim { n: u64, g: Ghost<Seq<nat>>, r: &'static u64 }\n"
                                + self.INV.format(n="PlantedLim") + "}\n"},
                     "must not implement `Copy`")
    def test_trivial_ensures(self):
        rel = "std/kernels/manifest/src/demo.rs"
        for src, needle in (("verus! { pub proof fn f() ensures true {} }", "trivial `ensures true`"),
                            ("verus! { pub proof fn f(x: int) ensures x == x {} }", "trivial tautology `X == X`"),
                            ("verus! { pub proof fn f(p: bool, s: Seq<int>) ensures p ==> s =~= s {} }", "`X =~= X`")):
            self.refused("trivial-ensures", {rel: src + "\n"}, needle)
        self.passes("trivial-ensures", {rel: "verus! { pub proof fn f(a: int, b: int) requires a == b ensures a == b, "
                                             "old(a) == a { let ensures = true; } }\n"})

    CLAIM_LEDGER = {
        "trust/README.md": "- `frame_ok`: ok\n",
        "trust/assumptions/net.md": "| Crate | Premise |\n| --- | --- |\n| `core/tcb/http` | **net-adapter**: ok |\n",
        "trust/assumptions/cuda.md": "| Crate | Premise |\n| --- | --- |\n| `std/drivers/cuda` | **cuda-vendor**: ok |\n",
        "trust/assumptions/hip.md": "| Crate | Premise |\n| --- | --- |\n| `std/drivers/hip` | **hip-vendor**: ok |\n",
        "trust/assumptions/open-once.md": "| Name | File |\n| --- | --- |\n| `open-once` | `f` |\n",
        "trust/assumptions/facade-open.md": "| Name | File | Function | Authorized call sites | Premise |\n"
                                             "| --- | --- | --- | --- | --- |\n"
                                             "| `facade-open` | `x` | `cuda_ffi::open` | `engines/demo/src/serve.rs` | p |\n",
    }
