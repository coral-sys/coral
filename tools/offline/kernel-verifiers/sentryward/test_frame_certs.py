#!/usr/bin/env python3
"""Controls for frame_certs.py, the pinned SentryWard frame_ok reader. Each control plants one defect in a real pass
certificate (re-sealed, so the seal is not what refuses it) and checks the reader refuses it for the intended reason;
the checked-in certificate file discharges exactly its pass certificates.
Run: python3 coral/tools/offline/kernel-verifiers/sentryward/test_frame_certs.py"""
# bar-reads: coral/tools/offline/kernel-verifiers/certs coral/tools/offline/kernel-verifiers/verifiers.json
# bar-reads: coral/tools/offline/kernel-verifiers/schema/kv_schema.py coral/tools/offline/kernel-verifiers/schema/contracts.json

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "schema"))
sys.path.insert(0, str(HERE.parent / "schema" / "kv_schema_tests"))
import frame_certs as fc  # noqa: E402
import kv_schema as kv  # noqa: E402
import kv_verifiers  # noqa: E402
from kv_schema_harness import REPORT  # noqa: E402

ROOT = HERE.parent
CERTS = ROOT / "certs" / "h100-live.sentryward.json"
KID = "h100-live/gdn_post_conv_bf16_h16_hv32_k128@gdn_chunk"


class FrameCerts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = kv.Manifest.load(ROOT, deployed=REPORT)
        cls.pins = kv_verifiers.load(ROOT / "verifiers.json")
        cls.doc = json.loads(CERTS.read_text())

    def good(self) -> dict:
        return copy.deepcopy(next(c for c in self.doc["certificates"] if c["kernel_id"] == KID))

    def refused(self, cert: dict, why: str) -> None:
        errs = fc.discharge_errors(cert, self.m, self.pins)
        self.assertTrue(any(why in e for e in errs), f"expected a refusal naming {why!r}, got {errs}")

    # -- accepted
    def test_real_pass_certificate_discharges(self):
        self.assertEqual(fc.discharge_errors(self.good(), self.m, self.pins), [])

    def test_checked_in_file_discharges_exactly_its_pass_certificates(self):
        out, refused = fc.read(self.doc, self.m, self.pins)
        passes = {c["kernel_id"] for c in self.doc["certificates"] if c["status"] == "pass"}
        self.assertEqual({d.kernel_id for d in out}, passes)
        self.assertTrue(passes)
        self.assertEqual({s for _, _, s, _ in refused}, {"unsupported"})
        d = next(d for d in out if d.kernel_id == KID)
        row = self.m.kernels[KID].row["deployed"]
        self.assertEqual((d.obligation, d.key_sha256, d.binary_sha256), ("frame_ok", row["key_sha256"],
                                                                         row["key"]["code_sha256"]))

    # -- the code, the contract and the verifier version
    def test_tampered_binary_hash(self):
        c = self.good()
        c["binary_sha256"] = "1" * 64
        self.refused(kv.seal(c), "binary_sha256 does not match")

    def test_tampered_contract_hash(self):
        c = self.good()
        c["contract_sha256"] = "2" * 64
        self.refused(kv.seal(c), "contract_sha256 does not match")

    def test_wrong_verifier_version(self):
        # A well-formed SentryWard commit that is not the pinned one: kv_schema accepts it, the pin refuses it.
        c = self.good()
        c["verifier_version"] = "sentryward@" + "d" * 40
        c = kv.seal(c)
        self.assertEqual(kv.cert_errors(c, self.m), [])
        self.refused(c, "is not the pinned sentryward@")

    def test_status_unsupported(self):
        c = self.good()
        c["status"], c["evidence"] = "unsupported", {"reason": "SentryWard did not decide the footprint"}
        self.refused(kv.seal(c), "status `unsupported` discharges nothing")

    def test_status_fail(self):
        c = self.good()
        c["status"], c["evidence"] = "fail", {"reason": "footprint violated"}
        self.refused(kv.seal(c), "status `fail` discharges nothing")

    def test_missing_field(self):
        for f in kv.REQUIRED:
            c = self.good()
            del c[f]
            self.refused(c, "missing field(s)")

    # -- the other pins
    def test_unresealed_edit(self):
        c = self.good()
        c["evidence"]["runs"][0]["run"] = "rows-18"
        self.refused(c, "edited without re-sealing")

    def test_obligation_sentryward_does_not_discharge(self):
        c = self.good()
        c["obligation"] = "exec_ok"
        c = kv.seal(c)
        self.assertEqual(kv.cert_errors(c, self.m), [])
        self.refused(c, "SentryWard does not discharge exec_ok")

    def test_unknown_evidence_member(self):
        c = self.good()
        c["evidence"]["note"] = "extra"
        self.refused(kv.seal(c), "unknown evidence member note")

    def test_unknown_run_member(self):
        c = self.good()
        c["evidence"]["runs"][0]["seconds"] = 3.0
        self.refused(kv.seal(c), "unknown member evidence.runs[0].seconds")

    def test_missing_report_flag(self):
        c = self.good()
        del c["evidence"]["runs"][0]["report"]["no_atomics"]
        self.refused(kv.seal(c), "is missing flag no_atomics")

    def test_unknown_report_flag(self):
        c = self.good()
        c["evidence"]["runs"][0]["report"]["no_inter_cta"] = True
        self.refused(kv.seal(c), "has unknown flag no_inter_cta")

    def test_non_boolean_flag(self):
        c = self.good()
        c["evidence"]["runs"][1]["report"]["race_free"] = 1
        self.refused(kv.seal(c), "report.race_free is not a boolean")

    def test_bad_shape(self):
        c = self.good()
        c["evidence"]["runs"][0]["shape"] = {"dims": {"R": "17"}}
        self.refused(kv.seal(c), "shape is not exactly")

    def test_duplicate_certificate_refuses_both(self):
        doc = {"schema": kv.CERTS_SCHEMA, "certificates": [self.good(), self.good()]}
        out, refused = fc.read(doc, self.m, self.pins)
        self.assertEqual(out, [])
        self.assertEqual({i for i, _, _, e in refused if "certified 2 times" in e}, {0, 1})

    def test_document_with_unknown_member(self):
        doc = {"schema": kv.CERTS_SCHEMA, "certificates": [self.good()], "note": "x"}
        out, refused = fc.read(doc, self.m, self.pins)
        self.assertEqual(out, [])
        self.assertIn("not exactly", refused[0][3])

    def test_cli_exits_nonzero_on_a_refused_pass(self):
        import tempfile
        c = self.good()
        c["verifier_version"] = "sentryward@" + "d" * 40
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"schema": kv.CERTS_SCHEMA, "certificates": [kv.seal(c)]}, f)
        try:
            self.assertEqual(fc.main(["--deployed", str(REPORT), "--certs", f.name]), 1)
            self.assertEqual(fc.main(["--deployed", str(REPORT)]), 0)
        finally:
            Path(f.name).unlink()


if __name__ == "__main__":
    unittest.main(verbosity=2)
