"""kv_schema.py controls: class Schema (schema/test_kv_schema.py runs every control file; this one
also runs alone). Shared helpers: kv_schema_harness.py."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from kv_schema_harness import FAKE_OBJECT, REPORT, ROOT, kv, real_contracts


def checked_in_pin() -> str:
    doc = json.loads((ROOT / "certs" / "h100.seed.json").read_text())
    return next(c["verifier_version"].split("@", 1)[1] for c in doc["certificates"] if c["discharger"] == "sentryward")


class Schema(unittest.TestCase):
    def setUp(self):
        self.m = kv.Manifest.load(ROOT, deployed=REPORT)
        self.pin = checked_in_pin()

    def refused(self, cert: dict, needle: str, m: kv.Manifest | None = None) -> None:
        errs = kv.cert_errors(cert, m or self.m)
        self.assertTrue(errs, f"expected a refusal mentioning {needle!r}")
        self.assertTrue(any(needle in e for e in errs), f"no error mentions {needle!r}: {errs}")
        print(f"  [{self._testMethodName}] refused as expected: {errs[0]}")

    def seed(self, kid="h100/gemm_qkv", ob="frame_ok") -> dict:
        disc, ver = kv.default_discharger(self.m.kernels[kid], ob, self.pin)
        return kv.make_cert(self.m, kid, ob, disc, ver, "pending")

    def test_seeds_cover_every_kernel_and_obligation(self):
        # Every (kernel, obligation) of the manifest has exactly one seed, unless a verifier's result is recorded
        # for it; derived from the manifest, so adding or deleting a kernel does not strand the test.
        keys = [(c["kernel_id"], c["obligation"]) for p in (ROOT / "certs").glob("*.seed.json")
                for c in json.loads(p.read_text())["certificates"]]
        self.assertEqual(len(keys), len(set(keys)), "a kernel and obligation is seeded twice")
        recorded = {(kid, ob) for kid, ob, _ in kv.recorded_keys(ROOT)}
        self.assertEqual(set(keys) | recorded, {(kid, ob) for kid in self.m.kernels for ob in kv.OBLIGATIONS})
        self.assertTrue(self.m.kernels)

    def test_checked_in_seeds_are_regenerated_not_edited(self):
        docs = kv.seed_docs(self.m, self.pin, kv.recorded_keys(ROOT))
        for name, doc in docs.items():
            self.assertEqual(json.loads((ROOT / "certs" / name).read_text()), doc, name)

    def test_seed_pin_is_the_submodule_gitlink(self):
        try:
            pin = kv.sentryward_pin(ROOT)
        except (subprocess.CalledProcessError, FileNotFoundError, ValueError):
            self.skipTest("no git checkout here")
        self.assertEqual(self.pin, pin)

    def test_well_formed_certificate_passes(self):
        self.assertEqual(kv.cert_errors(self.seed(), self.m), [])

    # -- digest mismatches
    def test_contract_sha_mismatch(self):
        c = self.seed()
        c["contract_sha256"] = self.m.kernels["h100/gemm_out"].contract_sha256
        self.refused(kv.seal(c), "contract_sha256 does not match")

    def test_binary_sha_mismatch(self):
        c = self.seed()
        c["binary_sha256"] = "0" * 64
        self.refused(kv.seal(c), "binary_sha256 does not match")

    def test_contract_change_invalidates_its_certificates(self):
        contracts = real_contracts()
        contracts["backends"][0]["kernels"][0]["outs"][0]["step"][0] += 2   # gemm_qkv writes 2 more bytes per row
        m2 = kv.Manifest(contracts)
        self.refused(self.seed(), "contract_sha256 does not match", m2)
        self.assertEqual(kv.cert_errors(self.seed("h100/gemm_out"), m2), [])

    def test_shape_change_invalidates_every_certificate(self):
        contracts = real_contracts()
        contracts["shape"]["page_rows"] = 128
        self.refused(self.seed("mi210/attn_bf16"), "contract_sha256 does not match", kv.Manifest(contracts))

    def test_recompiled_width_changes_the_binary(self):
        contracts = real_contracts()
        contracts["backends"][0]["kernels"][0]["fixes"] = [["Qkv", 4096]]
        errs = kv.cert_errors(self.seed(), kv.Manifest(contracts))
        self.assertTrue(any("binary_sha256 does not match" in e for e in errs), errs)

    def test_renamed_symbol(self):
        contracts = real_contracts()
        contracts["backends"][0]["kernels"][0]["symbol"] = "cublaslt_gemm_qkv_n4608_v2"
        errs = kv.cert_errors(self.seed(), kv.Manifest(contracts))
        self.assertTrue(any("symbol" in e for e in errs) and any("binary_sha256" in e for e in errs), errs)

    def test_pinning_a_code_object_invalidates_descriptor_certificates(self):
        pins = {"backends": {"h100": {"cublaslt_gemm_qkv_n4608": FAKE_OBJECT}}, "schema": kv.CODE_OBJECTS_SCHEMA}
        m2 = kv.Manifest(real_contracts(), pins)
        self.assertEqual(m2.kernels["h100/gemm_qkv"].binary_sha256, FAKE_OBJECT)
        self.refused(self.seed(), "binary_sha256 does not match", m2)

    def test_pins_come_from_the_build_manifests(self):
        self.assertEqual(self.m.kernels["mi210/rmsnorm_bf16"].binary_basis, "code_object")
        self.assertEqual(self.m.kernels["h100/gemm_qkv"].binary_basis, "descriptor")
        with tempfile.TemporaryDirectory() as t:
            d = Path(t) / "mi210" / "kernels" / "gfx90a" / "manifests"
            d.mkdir(parents=True)
            (d / "rmsnorm_bf16.manifest").write_text(f"code-sha256 {FAKE_OBJECT}\n")
            self.assertEqual(kv.adopted_pins(real_contracts(), Path(t))["backends"],
                             {"mi210": {"rmsnorm_bf16": FAKE_OBJECT}})
            self.refused(self.seed("mi210/rmsnorm_bf16", "exec_ok"), "binary_sha256 does not match",
                         kv.Manifest.load(ROOT, Path(t), deployed=REPORT))
            (d / "rmsnorm_bf16.manifest").write_text("code-sha256 pending\n")
            with self.assertRaisesRegex(ValueError, "records no code-sha256"):
                kv.adopted_pins(real_contracts(), Path(t))
            other = d.parent.parent / "other" / "manifests"
            other.mkdir(parents=True)
            (other / "rmsnorm_bf16.manifest").write_text(f"code-sha256 {FAKE_OBJECT}\n")
            with self.assertRaisesRegex(ValueError, "has 2 build manifests"):
                kv.adopted_pins(real_contracts(), Path(t))

    def test_pin_for_unknown_symbol(self):
        with self.assertRaises(ValueError):
            kv.Manifest(real_contracts(), {"schema": kv.CODE_OBJECTS_SCHEMA, "backends": {"h100": {"nope": FAKE_OBJECT}}})

    def test_row_outside_the_row_form_is_refused(self):
        # Negative controls: a stale `family` member (an older row form) and a row missing `exact` are refused
        # when the manifest loads, not hashed into contract digests.
        contracts = real_contracts()
        contracts["backends"][0]["kernels"][0]["family"] = "Linear"
        with self.assertRaisesRegex(ValueError, r"h100/gemm_qkv is not in the row form: unknown members \['family'\]"):
            kv.Manifest(contracts)
        contracts = real_contracts()
        del contracts["backends"][0]["kernels"][0]["exact"]
        with self.assertRaisesRegex(ValueError, r"missing members \['exact'\]"):
            kv.Manifest(contracts)

    def test_wrong_manifest_schema(self):
        contracts = real_contracts()
        contracts["schema"] = "coral-kernel-contracts/0"
        with self.assertRaises(ValueError):
            kv.Manifest(contracts)

    # -- sealing
    def test_edit_without_reseal(self):
        c = self.seed("mi210/gemm_qkv", "rho_ok")
        c["verifier_version"] = "litmus@mi210-live2"
        self.refused(c, "cert_sha256 does not match")

    # -- field values
    def test_bad_obligation(self):
        c = self.seed()
        c["obligation"] = "race_ok"
        self.refused(kv.seal(c), "obligation `race_ok`")

    def test_bad_discharger(self):
        c = self.seed()
        c["discharger"] = "hopeful"
        self.refused(kv.seal(c), "discharger `hopeful`")

    def test_bad_status(self):
        c = self.seed()
        c["status"] = "probably"
        self.refused(kv.seal(c), "status `probably`")

    def test_unknown_kernel(self):
        c = self.seed()
        c["kernel_id"] = "h100/gemm_qkv_v2"
        self.refused(kv.seal(c), "not a kernel of the contract manifest")

    def test_missing_and_unknown_fields(self):
        c = self.seed()
        del c["status"]
        self.refused(c, "missing field(s) status")
        c = self.seed()
        c["note"] = "trust me"
        self.refused(c, "unknown field(s) note")

    def test_sentryward_on_amdgcn(self):
        self.refused(kv.make_cert(self.m, "mi210/gemm_qkv", "frame_ok", "sentryward", self.pin, "pending"),
                     "no PTX front end")

    def test_sentryward_cannot_discharge_rho(self):
        self.refused(kv.make_cert(self.m, "h100/gemm_qkv", "rho_ok", "sentryward", self.pin, "pending"),
                     "sentryward cannot discharge rho_ok")

    def test_sentryward_version_must_be_a_commit(self):
        self.refused(kv.make_cert(self.m, "h100/gemm_qkv", "frame_ok", "sentryward", "main", "pending"),
                     "verifier_version `sentryward@main`")

    def test_version_names_another_discharger(self):
        c = self.seed("mi210/gemm_qkv", "exec_ok")
        c["verifier_version"] = "tensorlean@1.0"
        self.refused(kv.seal(c), "is not `litmus@<version>`")

    # -- status evidence
    def test_pass_on_unpinned_binary(self):
        ev = {"runs": [{"input": "1" * 64, "report": {f: True for f in kv.SENTRYWARD_FLAGS["frame_ok"]}}]}
        self.refused(kv.make_cert(self.m, "h100/gemm_qkv", "frame_ok", "sentryward", self.pin, "pass", ev),
                     "needs a pinned code object")

    def test_pass_with_pinned_binary_and_full_report(self):
        m2 = kv.Manifest(real_contracts(), {"schema": kv.CODE_OBJECTS_SCHEMA,
                                            "backends": {"h100": {"cublaslt_gemm_qkv_n4608": FAKE_OBJECT}}})
        ev = {"runs": [{"input": "1" * 64, "report": {f: True for f in kv.SENTRYWARD_FLAGS["frame_ok"]}}]}
        c = kv.make_cert(m2, "h100/gemm_qkv", "frame_ok", "sentryward", self.pin, "pass", ev)
        self.assertEqual(kv.cert_errors(c, m2), [])
        ev["runs"][0]["report"]["writes_contained"] = False
        self.refused(kv.make_cert(m2, "h100/gemm_qkv", "frame_ok", "sentryward", self.pin, "pass", ev),
                     "writes_contained not true", m2)

    def test_cpu_reference_cannot_pass(self):
        m2 = kv.Manifest(real_contracts(), {"schema": kv.CODE_OBJECTS_SCHEMA,
                                            "backends": {"mi210": {"lt_gemm_qkv_n4608": FAKE_OBJECT}}})
        c = kv.make_cert(m2, "mi210/gemm_qkv", "frame_ok", "litmus", "cpu-reference", "pass",
                         {"report_sha256": "2" * 64, "cases": ["rows_1"]})
        self.refused(c, "never runs the binary", m2)

    def test_litmus_pass_records_its_cases(self):
        m2 = kv.Manifest(real_contracts(), {"schema": kv.CODE_OBJECTS_SCHEMA,
                                            "backends": {"mi210": {"lt_gemm_qkv_n4608": FAKE_OBJECT}}})
        ev = {"report_sha256": "2" * 64, "cases": ["rows_1", "rows_4096"]}
        self.assertEqual(kv.cert_errors(kv.make_cert(m2, "mi210/gemm_qkv", "read_ok", "litmus", "mi210-live", "pass",
                                                     ev), m2), [])
        for bad in ([], [""], "rows_1", None):
            c = kv.make_cert(m2, "mi210/gemm_qkv", "read_ok", "litmus", "mi210-live", "pass", ev | {"cases": bad})
            self.refused(c, "needs evidence.cases", m2)

    def test_fail_and_unsupported_need_a_reason(self):
        for status in ("fail", "unsupported"):
            self.refused(kv.make_cert(self.m, "h100/gemm_qkv", "frame_ok", "sentryward", self.pin, status, {}),
                         "needs evidence.reason")

if __name__ == "__main__":
    unittest.main(verbosity=2)
