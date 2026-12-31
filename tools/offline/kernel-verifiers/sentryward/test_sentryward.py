#!/usr/bin/env python3
"""Negative controls for the SentryWard adapter. Run: python3 tools/offline/kernel-verifiers/sentryward/test_sentryward.py"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "schema"))
sys.path.insert(0, str(HERE.parent / "schema" / "kv_schema_tests"))
import adapter as sw  # noqa: E402
import pipeline  # noqa: E402
import kv_schema as kv  # noqa: E402
# The real tree's deployed report (`kv-export deployed`, built from the checked-in contract rows without cargo):
# the manifest needs it once it has deployed rows.
from kv_schema_harness import REPORT  # noqa: E402

ROOT = HERE.parent
PIN = "c" * 40
OBJ = "ab" * 32
SYM = "embed_gather_bf16"
KID = "h100/embed_gather_bf16"
FLAGS = {"race_free": True, "footprint_passed": True, "writes_contained": True, "reads_contained": True,
         "no_limitations": True, "assumptions_pinned": True, "no_atomics": True, "no_inter_cta": True}


def pinned_manifest() -> kv.Manifest:
    contracts = json.loads((ROOT / "schema" / "contracts.json").read_text())
    return kv.Manifest(contracts, {"schema": kv.CODE_OBJECTS_SCHEMA, "backends": {"h100": {SYM: OBJ}}})


def evidence(rows=(1, 2), commit=PIN, entry=SYM, **flag_overrides) -> dict:
    """A coral-evidence/1 record in the layout the SentryWard runs wrote (one entry per checked shape)."""
    return {"schema": "coral-evidence/1", "decl": "gnorm", "entry": entry, "entries": [
        {"verifier": "sentryward", "kind": "footprint", "shape": {"dims": [r, 16, 128]}, "input": f"{r:064x}",
         "tool_commit": commit, "report": {**FLAGS, **flag_overrides}, "run": f"rows-{r}"} for r in rows]}


class SentryWard(unittest.TestCase):
    def setUp(self):
        self.m = pinned_manifest()

    def test_decls_cover_the_ptx_backend(self):
        m = kv.Manifest.load(ROOT, deployed=REPORT)
        d = sw.decls(m, "h100", PIN)
        self.assertEqual(d["schema"], sw.DECLS_SCHEMA)
        self.assertEqual(len(d["kernels"]), sum(1 for k in m.kernels if k.startswith("h100/")))
        for k in d["kernels"]:
            self.assertEqual(k["contract_sha256"], m.kernels[k["kernel_id"]].contract_sha256)
            self.assertEqual(k["binary_sha256"], m.kernels[k["kernel_id"]].binary_sha256)

    def test_decls_refuse_amdgcn(self):
        with self.assertRaisesRegex(ValueError, "no PTX front end"):
            sw.decls(kv.Manifest.load(ROOT, deployed=REPORT), "mi210", PIN)

    def test_record_pass(self):
        c = sw.record(self.m, KID, evidence(), "frame_ok", PIN)
        self.assertEqual(c["status"], "pass")
        self.assertEqual(c["verifier_version"], f"sentryward@{PIN}")
        self.assertEqual(kv.cert_errors(c, self.m), [])

    def test_record_exec_ok_needs_race_freedom(self):
        c = sw.record(self.m, KID, evidence(race_free=False), "exec_ok", PIN)
        self.assertEqual(c["status"], "fail")
        self.assertIn("race_free", c["evidence"]["reason"])
        self.assertEqual(kv.cert_errors(c, self.m), [])
        # the same record still establishes the frame
        self.assertEqual(sw.record(self.m, KID, evidence(race_free=False), "frame_ok", PIN)["status"], "pass")

    def test_record_uncontained_write_fails(self):
        c = sw.record(self.m, KID, evidence(writes_contained=False), "frame_ok", PIN)
        self.assertEqual(c["status"], "fail")
        self.assertIn("writes_contained", c["evidence"]["reason"])

    def test_record_from_another_commit(self):
        with self.assertRaisesRegex(ValueError, "the pin is"):
            sw.record(self.m, KID, evidence(commit="d" * 40), "frame_ok", PIN)

    def test_record_for_another_binary(self):
        with self.assertRaisesRegex(ValueError, "record is for entry"):
            sw.record(self.m, KID, evidence(entry="fla_gnorm_decode_bf16_hv16_v128"), "frame_ok", PIN)

    def test_record_rho_refused(self):
        with self.assertRaisesRegex(ValueError, "not rho_ok"):
            sw.record(self.m, KID, evidence(), "rho_ok", PIN)

    def test_record_unsupported(self):
        ev = {"schema": "coral-evidence/1", "entry": SYM, "unsupported": "wgmma is not modeled at the pin"}
        c = sw.record(self.m, KID, ev, "frame_ok", PIN)
        self.assertEqual(c["status"], "unsupported")
        self.assertEqual(kv.cert_errors(c, self.m), [])

    def test_pass_against_unpinned_binary_is_refused(self):
        # Every device binary is pinned, so the control removes the pin from the code-object map itself.
        contracts = json.loads((ROOT / "schema" / "contracts.json").read_text())
        m = kv.Manifest(contracts, {"schema": kv.CODE_OBJECTS_SCHEMA, "backends": {"h100": {}}})
        c = sw.record(m, KID, evidence(), "frame_ok", PIN)
        errs = kv.cert_errors(c, m)
        self.assertTrue(any("pinned code object" in e for e in errs), errs)

    def test_pass_recorded_before_a_rebuild_is_refused(self):
        c = sw.record(self.m, KID, evidence(), "frame_ok", PIN)
        contracts = json.loads((ROOT / "schema" / "contracts.json").read_text())
        rebuilt = kv.Manifest(contracts, {"schema": kv.CODE_OBJECTS_SCHEMA, "backends": {"h100": {SYM: "cd" * 32}}})
        errs = kv.cert_errors(c, rebuilt)
        self.assertTrue(any("binary_sha256 does not match" in e for e in errs), errs)


CONTROL = HERE / "fixtures" / "control"
SWIGLU = {"kernel_id": "h100-live/q_swiglu_bf16", "symbol": "q_swiglu_bf16"}


# The Triton control: vLLM's GDN post-conv split (a Triton build, its PTX kept by ptx.py and posed from its family
# ABI, GDN_POST_CONV) at rows 2 of the FLA chain role.
POST_CONV = {"kernel_id": "h100-live/gdn_post_conv_bf16_h16_hv32_k128@gdn_fla_chain",
             "symbol": "gdn_post_conv_bf16_h16_hv32_k128"}


def control_run(name: str) -> dict:
    """One recorded SentryWard run of a control (pool run at the pin: `pipeline.py check` on the input)."""
    dims = {"rows": 2, "R": 2, "X": 8192} if name.startswith("gdn_post_conv") else {"rows": 2, "act": 2, "inter": 512}
    return {"run": "rows-2", "dims": dims, "input": (CONTROL / f"{name}.input").read_bytes(),
            "output": json.loads((CONTROL / f"{name}.output").read_text()), "seconds": 0.1}


class Pipeline(unittest.TestCase):
    """The certificate pipeline's verdicts, replayed on recorded SentryWard runs (SentryWard itself needs its native
    build, which CI does not have)."""

    def setUp(self):
        self.m = kv.Manifest.load(ROOT, deployed=REPORT)

    def test_planted_narrowed_output_fails(self):
        # Negative control: q_swiglu_bf16's `out` footprint narrowed by one bf16 (2 bytes) below the declared extent;
        # SentryWard finds the kernel's stores to the last element outside it, and the certificate is `fail`.
        ev = pipeline.kernel_evidence(SWIGLU, PIN, [control_run("swiglu.narrowed")])
        c = pipeline.certify(self.m, ev, PIN)
        self.assertEqual(c["status"], "fail")
        self.assertIn("writes violated", c["evidence"]["reason"])
        self.assertEqual(kv.cert_errors(c, self.m), [])

    def test_planted_narrowed_triton_output_fails(self):
        # Negative control, Triton path: the post-conv split's `q_ptr` footprint narrowed by one bf16 (2 bytes) below
        # the extent its family ABI gives; SentryWard finds the kernel's 16-byte stores to the last row's tail outside
        # it (constant offsets), and the certificate is `fail`. The declared extent passes.
        c = pipeline.certify(self.m, pipeline.kernel_evidence(POST_CONV, PIN, [control_run("gdn_post_conv.narrowed")]),
                             PIN)
        self.assertEqual(c["status"], "fail")
        self.assertIn("writes violated", c["evidence"]["reason"])
        self.assertIn("q_ptr", c["evidence"]["reason"])
        self.assertEqual(kv.cert_errors(c, self.m), [])
        c = pipeline.certify(self.m, pipeline.kernel_evidence(POST_CONV, PIN, [control_run("gdn_post_conv")]), PIN)
        self.assertEqual(c["status"], "pass")
        self.assertEqual(kv.cert_errors(c, self.m), [])

    def test_triton_control_differs_only_in_the_narrowed_extent(self):
        a, b = (json.loads((CONTROL / f"{n}.input").read_text()) for n in ("gdn_post_conv", "gdn_post_conv.narrowed"))
        out_a = next(f for f in a["footprints"] if f["object"] == "q_ptr")
        out_b = next(f for f in b["footprints"] if f["object"] == "q_ptr")
        self.assertEqual(out_a["extent_bytes"] - out_b["extent_bytes"], 2)
        out_b["extent_bytes"] = out_a["extent_bytes"]
        self.assertEqual(a, b)
        # the input is the one pipeline.py poses: the Triton symbol, block 512 x 1 x 1, null scratch pointers
        self.assertEqual(a["entry"], "_fused_post_conv_kernel")
        self.assertIn({"parameter": len(a["declarations"]) + len(a["arguments"]) - 1, "type": "pointer", "value": None},
                      a["arguments"])

    def test_symbolic_violation_under_an_unpassed_premise_is_unsupported(self):
        r = control_run("swiglu.narrowed")
        fp = r["output"]["evidence"]["footprint"]
        fp["violations"] = [{**v, "offset_kind": "symbolic"} for v in fp["violations"]]
        k = {**SWIGLU, "premises": ["ids_below_vocab"]}
        c = pipeline.certify(self.m, pipeline.kernel_evidence(k, PIN, [r]), PIN)
        self.assertEqual(c["status"], "unsupported")
        self.assertIn("ids_below_vocab", c["evidence"]["reason"])
        # with no declared premise the same violation is a finding against the contract
        c = pipeline.certify(self.m, pipeline.kernel_evidence(SWIGLU, PIN, [r]), PIN)
        self.assertEqual(c["status"], "fail")

    def test_declared_extent_passes(self):
        ev = pipeline.kernel_evidence(SWIGLU, PIN, [control_run("swiglu")])
        c = pipeline.certify(self.m, ev, PIN)
        self.assertEqual(c["status"], "pass")
        self.assertEqual(kv.cert_errors(c, self.m), [])

    def test_control_differs_only_in_the_narrowed_extent(self):
        a, b = (json.loads((CONTROL / f"{n}.input").read_text()) for n in ("swiglu", "swiglu.narrowed"))
        out_a = next(f for f in a["footprints"] if f["object"] == "out")
        out_b = next(f for f in b["footprints"] if f["object"] == "out")
        self.assertEqual(out_a["extent_bytes"] - out_b["extent_bytes"], 2)
        out_b["extent_bytes"] = out_a["extent_bytes"]
        self.assertEqual(a, b)

    def test_undecided_run_is_unsupported_not_pass(self):
        r = control_run("swiglu")
        r["output"] = {**r["output"], "result": "memory_budget_exceeded", "checks": {"footprint": "incomplete"},
                       "evidence": {}}
        c = pipeline.certify(self.m, pipeline.kernel_evidence(SWIGLU, PIN, [r]), PIN)
        self.assertEqual(c["status"], "unsupported")
        self.assertIn("memory_budget_exceeded", c["evidence"]["reason"])

    def test_a_limitation_is_unsupported(self):
        r = control_run("swiglu")
        r["output"] = {**r["output"], "verification_limitations": ["a qualified pass"]}
        c = pipeline.certify(self.m, pipeline.kernel_evidence(SWIGLU, PIN, [r]), PIN)
        self.assertEqual(c["status"], "unsupported")
        self.assertIn("no_limitations", c["evidence"]["reason"])

    def test_unposed_kernel_is_unsupported_with_its_reason(self):
        k = {**SWIGLU, "unsupported": "dims inter are bound by no fix"}
        c = pipeline.certify(self.m, pipeline.kernel_evidence(k, PIN, []), PIN)
        self.assertEqual((c["status"], c["evidence"]["reason"]), ("unsupported", "dims inter are bound by no fix"))

    def test_sizes(self):
        env = {"rows": 3, "inter": 512}
        self.assertEqual(pipeline.evaluate("mul(mul(rows,2),inter)", env), 3072)
        self.assertEqual(pipeline.evaluate("ceil(mul(rows,inter),256)", env), 6)
        self.assertEqual(pipeline.evaluate("add(min(mul(rows,8),256),ceil(rows,32))", env), 25)
        with self.assertRaises(KeyError):
            pipeline.evaluate("mul(rows,hidden)", env)

    def test_unbound_dim_is_named(self):
        fam = {"dims": ["rows", "inter"], "grid": ["1", "1", "1"], "params": [], "rels": []}
        why = pipeline.shapes({"rows_lo": 1, "rows_hi": 8}, fam, {"act": 2})
        self.assertIsInstance(why, str)
        self.assertIn("inter", why)
        envs = pipeline.shapes({"rows_lo": 1, "rows_hi": 8}, fam, {"inter": 512})
        self.assertEqual([e["rows"] for e in envs], [1, 2, 8])

    def test_triton_dims_follow_the_planners(self):
        # The fused-MoE family's EM is vLLM's padded pick count at rows x top_k picks over E experts in BLOCK_SIZE_M
        # tiles; the GDN chunk families pad their chunk programs to rows / 64 + lanes and take lanes + 2 cu_seqlens.
        moe = {"dims": ["M", "N", "K", "E", "EM"], "grid": ["1", "1", "1"], "params": [], "rels": []}
        consts = {"top_k": 8, "BLOCK_SIZE_M": 16}
        envs = pipeline.shapes({"rows_lo": 1, "rows_hi": 128}, moe, {"N": 1024, "K": 2048, "E": 256}, consts)
        self.assertEqual([(e["rows"], e["EM"]) for e in envs], [(1, 4112), (2, 4112), (16, 4224), (128, 5120)])
        chunk = {"dims": ["R", "C", "U"], "grid": ["C", "H", "1"], "params": [], "rels": [["Least", "R 1"]]}
        envs = pipeline.shapes({"rows_lo": 17, "rows_hi": 8192}, chunk, {"H": 32}, {})
        self.assertEqual([(e["rows"], e["C"], e["U"]) for e in envs], [(17, 1, 3), (128, 3, 3)])
        # a dim no fix and no planner rule binds is named
        why = pipeline.shapes({"rows_lo": 1, "rows_hi": 8}, {**moe, "dims": ["M", "W"]}, {}, consts)
        self.assertIsInstance(why, str)
        self.assertIn("W", why)

    def test_triton_family_block_poses_the_launch(self):
        # A family block as `kv-export triton-families` renders it: a null scratch pointer, a fixed f32 and an alias
        # into a later buffer at an element offset.
        fam = pipeline.parse_family("\n".join([
            "family dims R", "family grid R 1 1",
            "family param x buf read bf16 contiguous mul(R,8)",
            "family param xk alias x 4",
            "family param y buf write f32 contiguous R",
            "family param scale f32 fixed 1065353216",
            "family param T i32 R",
            "family param global_scratch null",
            "family end"]))
        ptx = (".visible .entry k(.param .u64 .ptr .global .align 1 k_0, .param .u64 k_1, .param .u64 k_2, "
               ".param .f32 k_3, .param .u32 k_4, .param .u64 k_5)\n{ ret; }")
        inp = pipeline.pose({"ins": [0], "outs": [0]}, fam, "block 128\nshared 0\n", ptx, "k", {"R": 3, "rows": 3})
        self.assertEqual(inp["launch"]["block_dim"], [128, 1, 1])
        self.assertEqual(inp["launch"]["grid_dim"], [3, 1, 1])
        self.assertIn({"parameter": 1, "type": "pointer", "space": "global", "object": "x+8"}, inp["declarations"])
        self.assertEqual([(f["object"], f["extent_bytes"]) for f in inp["footprints"]],
                         [("x", 48), ("x+8", 40), ("y", 12)])
        self.assertIn({"parameter": 3, "type": "f32", "value": 1.0}, inp["arguments"])
        self.assertIn({"parameter": 5, "type": "pointer", "value": None}, inp["arguments"])

    def test_optional_buffers_follow_the_row(self):
        params = [["W", "buf", "read"], ["y", "opt", "write"], ["resid", "opt", "readwrite"]]
        self.assertEqual(pipeline.opt_choice(params, {"ins": [0], "outs": [0]}), {"y"})
        self.assertEqual(pipeline.opt_choice(params, {"ins": [0, 0], "outs": [0]}), {"resid"})
        self.assertIsNone(pipeline.opt_choice(params, {"ins": [0, 0, 0], "outs": [0]}))


# A two-entry module in nvcc's PTX layout: the gnorm entry reaches a helper function and a table; `other` reaches
# neither. One kernel's edit rebuilds the whole module (a new cubin digest) but changes only its own entry PTX.
MODULE = """//
// Generated by NVIDIA NVVM Compiler
.version 8.5
.target sm_90
.address_size 64

\t// .globl\tSYM
.global .align 4 .b8 tbl[8] = {1, 0, 0, 0, 2};
.func  (.param .b32 func_retval0) helper(
\t.param .b32 helper_param_0
)
{
\tHELPER_BODY
\tret;
}
.visible .entry SYM(
\t.param .u64 SYM_param_0
)
{
\tmov.u64 %rd1, tbl;
\tcall.uni (retval0), helper, (param0);
\tret;
}
\t// .globl\tother
.visible .entry other(
\t.param .u64 other_param_0
)
{
\tOTHER_BODY
\tret;
}
"""
OLD_OBJ = "cd" * 32


def module(helper="add.s32 %r1, %r1, 1;", other="mov.u32 %r2, 0;", table="1, 0, 0, 0, 2") -> str:
    return (MODULE.replace("SYM", SYM).replace("HELPER_BODY", helper).replace("OTHER_BODY", other)
            .replace("1, 0, 0, 0, 2", table))


class Rebind(unittest.TestCase):
    """pipeline.py rebind: a stale pass or fail is carried to the rebuilt module only when its entry's own PTX and
    every posed input are byte-identical; otherwise it stays stale and kv_schema refuses it (fail closed)."""

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.work, self.ptx, self.old = t / "run", t / "ptx", t / "old"
        for d in (self.work / "inputs", self.ptx, self.old):
            d.mkdir(parents=True)
        self.inputs = {r: f'{{"entry":"{SYM}","rows":{r}}}' for r in (1, 2)}
        self.write(module(), module())
        contracts = json.loads((ROOT / "schema" / "contracts.json").read_text())
        pins = lambda obj: {"schema": kv.CODE_OBJECTS_SCHEMA, "backends": {"h100": {SYM: obj}}}
        self.m = kv.Manifest(contracts, pins(OBJ))           # the tree now: the module rebuilt as OBJ
        old_m = kv.Manifest(contracts, pins(OLD_OBJ))        # the build the verdict was recorded on
        ev = evidence()
        for e, r in zip(ev["entries"], (1, 2)):
            e["input"] = pipeline.hashlib.sha256(self.inputs[r].encode()).hexdigest()
        self.cert = sw.record(old_m, KID, ev, "frame_ok", PIN)
        self.assertEqual(self.cert["status"], "pass")

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, old_ptx: str, new_ptx: str, inputs: dict | None = None) -> None:
        (self.old / "m.ptx").write_text(old_ptx)
        (self.old / "ptx.json").write_text(json.dumps({"images": {"m": {"ptx": "m.ptx", "code_sha256": OLD_OBJ}}}))
        (self.ptx / "m.ptx").write_text(new_ptx)
        shapes = []
        for r, body in (inputs or self.inputs).items():
            (self.work / "inputs" / f"rows-{r}.json").write_text(body)
            shapes.append({"run": f"rows-{r}", "input": f"inputs/rows-{r}.json"})
        plan = {"kernels": [{"kernel_id": KID, "symbol": SYM, "ptx": "m.ptx", "shapes": shapes}]}
        (self.work / "plan.json").write_text(json.dumps(plan))

    def rebind(self):
        return pipeline.rebind(self.m, [self.cert], self.work, self.ptx, self.old)

    def test_stale_pass_is_refused(self):
        errs = kv.cert_errors(self.cert, self.m)
        self.assertTrue(any("binary_sha256 does not match" in e for e in errs), errs)
        self.assertTrue(any("pipeline.py rebind" in e for e in errs), errs)

    def test_unchanged_entry_is_rebound(self):
        # Only the other entry changed: the module (and so the cubin) differs, the gnorm entry's own PTX does not.
        self.write(module(), module(other="mov.u32 %r2, 7;"))
        certs, refused, n = self.rebind()
        self.assertEqual((n, refused), (1, []))
        self.assertEqual(kv.cert_errors(certs[0], self.m), [])
        self.assertEqual(certs[0]["binary_sha256"], OBJ)
        self.assertEqual(certs[0]["evidence"]["entry_ptx_sha256"],
                         pipeline.ptxmod.entry_ptx_sha256(module(), SYM))
        # The rebound certificate now carries its entry digest: a second rebuild needs no old PTX.
        self.cert = certs[0]
        self.m = kv.Manifest(json.loads((ROOT / "schema" / "contracts.json").read_text()),
                             {"schema": kv.CODE_OBJECTS_SCHEMA, "backends": {"h100": {SYM: "ef" * 32}}})
        certs, refused, n = pipeline.rebind(self.m, [self.cert], self.work, self.ptx, None)
        self.assertEqual((n, refused), (1, []))

    def test_changed_callee_is_refused(self):
        # Negative control: the helper the entry calls changed, so its entry PTX changed: no rebind, still refused.
        self.write(module(), module(helper="add.s32 %r1, %r1, 2;"))
        certs, refused, n = self.rebind()
        self.assertEqual(n, 0)
        self.assertIn("entry PTX changed", refused[0])
        self.assertTrue(any("binary_sha256 does not match" in e for e in kv.cert_errors(certs[0], self.m)))

    def test_changed_table_is_refused(self):
        # Negative control: a module variable the entry addresses changed.
        self.write(module(), module(table="1, 0, 0, 0, 3"))
        _, refused, n = self.rebind()
        self.assertEqual(n, 0)
        self.assertIn("entry PTX changed", refused[0])

    def test_changed_input_is_refused(self):
        # Negative control: same PTX, but the posed launch (a footprint from the contract or manifest) changed.
        self.write(module(), module(), {**self.inputs, 2: f'{{"entry":"{SYM}","rows":3}}'})
        _, refused, n = self.rebind()
        self.assertEqual(n, 0)
        self.assertIn("posed launch inputs changed (rows-2)", refused[0])

    def test_no_old_ptx_is_refused(self):
        certs, refused, n = pipeline.rebind(self.m, [self.cert], self.work, self.ptx, None)
        self.assertEqual(n, 0)
        self.assertIn("no entry PTX digest recorded", refused[0])

    def test_entry_ptx_ignores_comments_and_other_entries(self):
        a = pipeline.ptxmod.entry_ptx(module(), SYM)
        self.assertNotIn("other", a)
        self.assertIn("helper", a)
        self.assertIn("tbl[8]", a)
        with self.assertRaisesRegex(ValueError, "no entry missing"):
            pipeline.ptxmod.entry_ptx(module(), "missing")


class StaleUnsupported(unittest.TestCase):
    """An unsupported certificate states no evidence: a rebuilt binary or a changed contract leaves it report-only
    (stale_unbound counts it), never refused; a pass on the same rebuilt binary is refused."""

    def test_stale_unsupported_is_report_only(self):
        contracts = json.loads((ROOT / "schema" / "contracts.json").read_text())
        old_m = kv.Manifest(contracts, {"schema": kv.CODE_OBJECTS_SCHEMA, "backends": {"h100": {SYM: OLD_OBJ}}})
        m = kv.Manifest(contracts, {"schema": kv.CODE_OBJECTS_SCHEMA, "backends": {"h100": {SYM: OBJ}}})
        u = sw.record(old_m, KID, {"schema": "coral-evidence/1", "entry": SYM, "unsupported": "wgmma"}, "frame_ok", PIN)
        self.assertEqual(kv.cert_errors(u, m), [])
        self.assertEqual(len(kv.stale_unbound([u], m)), 1)
        self.assertEqual(kv.stale_unbound([u], old_m), [])
        p = sw.record(old_m, KID, evidence(), "frame_ok", PIN)
        self.assertTrue(any("binary_sha256 does not match" in e for e in kv.cert_errors(p, m)))
        self.assertEqual(kv.stale_unbound([p], m), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
