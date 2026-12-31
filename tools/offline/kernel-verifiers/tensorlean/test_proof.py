#!/usr/bin/env python3
"""Controls for proof.py, the pinned TensorLean proof reader. `make_bundle` builds one accepted demonstration bundle
(a small PTX entry, a Lean file that includes it and states one theorem per obligation, and OUR PTX index naming the
same entry PTX), bound to a real deployed kernel's digests and contract; it is a fixture outside the serving path,
never a certificate. Each control plants one defect, re-lists the file digests so the listing is not what refuses it,
and checks the reader refuses the bundle for the intended reason.
Run: python3 coral/tools/offline/kernel-verifiers/tensorlean/test_proof.py"""
# bar-reads: coral/tools/offline/kernel-verifiers/verifiers.json coral/tools/offline/kernel-verifiers/schema/contracts.json
# bar-reads: coral/tools/offline/kernel-verifiers/schema/kv_schema.py coral/tools/offline/kernel-verifiers/sentryward/ptx.py

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "schema"))
sys.path.insert(0, str(HERE.parent / "schema" / "kv_schema_tests"))
sys.path.insert(0, str(HERE.parent / "sentryward"))
import kv_schema as kv  # noqa: E402
import kv_verifiers  # noqa: E402
import proof  # noqa: E402
import ptx as ptxmod  # noqa: E402
from kv_schema_harness import REPORT  # noqa: E402

ROOT = HERE.parent
KID = "h100-live/gdn_post_conv_bf16_h16_hv32_k128@gdn_chunk"
OBS = ("frame_ok", "exec_ok", "read_ok", "rho_ok")


def ptx_text(symbol: str, body: str = "ret;") -> str:
    return (f"//\n// demonstration PTX\n//\n.version 9.1\n.target sm_90\n.address_size 64\n\n"
            f".visible .entry {symbol}(\n\t.param .u64 p0\n)\n{{\n\t{body}\n}}\n")


def lean_text(symbol: str) -> str:
    thms = "\n".join(f"theorem {o}_holds : True := trivial" for o in OBS)
    return (f"import PtxSem\n\nnamespace Demo\n\n/-- the compiled PTX. -/\nprivate def ptx : String :=\n"
            f"  include_str \"kernel.ptx\"\n\nprivate def entry : String := \"{symbol}\"\n\n{thms}\n\n"
            f"end Demo\n")


def relist(root: Path) -> None:
    """Rewrite bundle.json's `files` to the bundle's current files and digests."""
    b = json.loads((root / "bundle.json").read_text())
    b["files"] = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in sorted(root.rglob("*")) if p.is_file() and p.name != "bundle.json"}
    (root / "bundle.json").write_text(json.dumps(b, indent=1))


def make_bundle(root: Path, ours_dir: Path, m: kv.Manifest, pins: dict) -> None:
    k = m.kernels[KID]
    sym = k.row["symbol"]
    text = ptx_text(sym)
    root.mkdir(parents=True)
    (root / "kernel.ptx").write_text(text)
    (root / "Proof.lean").write_text(lean_text(sym))
    tl = pins["tensorlean"]
    b = {"schema": proof.SCHEMA, "kernel_id": KID, "symbol": sym, "binary_sha256": k.binary_sha256,
         "contract_sha256": k.contract_sha256, "tensorlean_commit": tl["commit"],
         "proofs_commit": tl["proofs_commit"], "lean_toolchain": tl["lean_toolchain"],
         "instance": "Demo/gdn_post_conv/0000000000",
         "ptx": {"file": "kernel.ptx", "entry_ptx_sha256": ptxmod.entry_ptx_sha256(text, sym)},
         "theorems": {o: [f"Demo.{o}_holds"] for o in OBS},
         "axioms": {f"Demo.{o}_holds": ["propext"] for o in OBS},
         "tolerance": proof.contract_relations(k), "files": {}}
    (root / "bundle.json").write_text(json.dumps(b, indent=1))
    relist(root)
    ours_dir.mkdir(parents=True)
    (ours_dir / "image.ptx").write_text(text)
    (ours_dir / "ptx.json").write_text(json.dumps({"schema": ptxmod.PTX_SCHEMA, "images": {"image": {
        "ptx": "image.ptx", "ptx_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "code_sha256": k.binary_sha256, "compiler": "nvcc", "kernels": "fixture"}}}))


class TensorLeanProof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = kv.Manifest.load(ROOT, deployed=REPORT)
        cls.pins = kv_verifiers.load(ROOT / "verifiers.json")

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root, self.ours = self.tmp / "bundle", self.tmp / "ours"
        make_bundle(self.root, self.ours, self.m, self.pins)

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def bundle(self) -> dict:
        return json.loads((self.root / "bundle.json").read_text())

    def put(self, b: dict) -> None:
        (self.root / "bundle.json").write_text(json.dumps(b, indent=1))

    def edit_lean(self, old: str, new: str) -> None:
        p = self.root / "Proof.lean"
        text = p.read_text()
        self.assertIn(old, text)
        p.write_text(text.replace(old, new, 1))
        relist(self.root)

    def read(self) -> tuple[list[str], list[str]]:
        return proof.read(self.root, self.m, self.pins, proof.our_ptx_digests(self.ours))

    def refused(self, why: str) -> None:
        obs, errs = self.read()
        self.assertEqual(obs, [])
        self.assertTrue(any(why in e for e in errs), f"expected a refusal naming {why!r}, got {errs}")

    # -- accepted
    def test_demonstration_bundle_discharges_all_four(self):
        self.assertEqual(self.read(), (sorted(OBS), []))

    # -- the PTX, the proof and the tolerance
    def test_tampered_ptx(self):
        # the proved PTX is another entry body: the bundle's own digest is updated, ours is not
        text = ptx_text(self.m.kernels[KID].row["symbol"], "exit;")
        (self.root / "kernel.ptx").write_text(text)
        b = self.bundle()
        b["ptx"]["entry_ptx_sha256"] = ptxmod.entry_ptx_sha256(text, b["symbol"])
        self.put(b)
        relist(self.root)
        self.refused("is not our pinned PTX entry")

    def test_tampered_ptx_digest_field(self):
        b = self.bundle()
        b["ptx"]["entry_ptx_sha256"] = "3" * 64
        self.put(b)
        self.refused("is not the entry's own PTX digest")

    def test_sorry_present(self):
        self.edit_lean("theorem rho_ok_holds : True := trivial", "theorem rho_ok_holds : True := by sorry")
        self.refused("Proof.lean uses `sorry`")

    def test_sorry_in_a_comment_is_not_a_use(self):
        self.edit_lean("/-- the compiled PTX. -/", "/-- the compiled PTX; no sorry here. -/ -- nor admit")
        self.assertEqual(self.read(), (sorted(OBS), []))

    def test_extra_axiom_declared(self):
        self.edit_lean("end Demo", "axiom ptx_is_fine : True\n\nend Demo")
        self.refused("declares axiom `ptx_is_fine`")

    def test_extra_axiom_recorded(self):
        b = self.bundle()
        b["axioms"]["Demo.exec_ok_holds"] = ["propext", "Lean.ofReduceBool"]
        self.put(b)
        self.refused("depends on axioms outside verifiers.json's: Lean.ofReduceBool")

    def test_loosened_tolerance(self):
        b = self.bundle()
        b["tolerance"] = {"y": {"rel": 0.0078125}}
        self.put(b)
        self.refused("is not the contract's")

    # -- the other pins
    def test_wrong_tensorlean_commit(self):
        b = self.bundle()
        b["tensorlean_commit"] = "e" * 40
        self.put(b)
        self.refused("tensorlean_commit")

    def test_wrong_lean_toolchain(self):
        b = self.bundle()
        b["lean_toolchain"] = "leanprover/lean4:v4.0.0"
        self.put(b)
        self.refused("lean_toolchain")

    def test_tampered_binary_hash(self):
        b = self.bundle()
        b["binary_sha256"] = "1" * 64
        self.put(b)
        self.refused("binary_sha256 does not match")

    def test_tampered_contract_hash(self):
        b = self.bundle()
        b["contract_sha256"] = "2" * 64
        self.put(b)
        self.refused("contract_sha256 does not match")

    def test_missing_and_unknown_member(self):
        b = self.bundle()
        del b["tolerance"]
        b["note"] = "x"
        self.put(b)
        self.refused("missing member tolerance")
        self.refused("unknown member note")

    def test_unlisted_file(self):
        (self.root / "Extra.lean").write_text("theorem x : True := trivial\n")
        self.refused("file Extra.lean is in the bundle but not listed")

    def test_edited_file_without_relisting(self):
        p = self.root / "Proof.lean"
        p.write_text(p.read_text() + "\n")
        self.refused("does not match its listed SHA-256")

    def test_theorem_not_declared(self):
        b = self.bundle()
        b["theorems"]["exec_ok"] = ["Demo.drf_holds"]
        b["axioms"]["Demo.drf_holds"] = b["axioms"].pop("Demo.exec_ok_holds")
        self.put(b)
        self.refused("theorem `Demo.drf_holds` is not declared")

    def test_ptx_not_included(self):
        self.edit_lean('include_str "kernel.ptx"', '""')
        self.refused("no listed Lean file includes the PTX file kernel.ptx")

    def test_skip_kernel_typecheck(self):
        self.edit_lean("namespace Demo", "set_option debug.skipKernelTC true\n\nnamespace Demo")
        self.refused("uses `skipKernelTC`")

    def test_no_pinned_ptx_of_ours(self):
        (self.ours / "ptx.json").write_text(json.dumps({"schema": ptxmod.PTX_SCHEMA, "images": {
            "image": {"refused": "the rebuilt cubin is not the pinned one"}}}))
        self.refused("no pinned PTX of ours builds")


if __name__ == "__main__":
    unittest.main(verbosity=2)
