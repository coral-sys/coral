"""kv_schema.py controls: class Receipts (schema/test_kv_schema.py runs every control file; this one
also runs alone). Shared helpers: kv_schema_harness.py."""

from __future__ import annotations

import copy
import unittest

from kv_schema_harness import CLEAN_KEY_LINE, CLEAN_RESULT, kv, v, with_arms

import kv_clean

ALL_PDL_PASS = {c: v("pass", ["rows4"]) for c in kv.PDL_CHECKS}
# A value differing from the canary key's in each of the seven key fields.
OTHER_KEY_VALUE = {
    "entry": "add_rms_bf16_h_n2048@other",
    "code_sha256": "ef" * 32,
    "target": "cuda:sm_100:32",
    "launch_config": {"grid": "rows", "block": [128, 1, 1], "shared": 0},
    "vendor_config_bytes": "01",
    "output_match_summary": {"mode": "exact", "cases": 26},
    "rel_spec_runtime_encoding": kv.canonical({"extents": {}, "written": {}, "relations": {
        "y": {"kind": "fn", "oracle": "exact", "accept": "bitwise"}}}).hex(),
}


def base() -> dict:
    """The canary's sealed receipt with every admissible arm passing: it backs the canary's deployed line."""
    return kv.result_receipt(with_arms(CLEAN_RESULT), "ef" * 32)[0]


def resealed(r: dict) -> dict:
    return kv.seal_receipt({k: x for k, x in r.items() if k != "receipt_sha256"})


def row_of(key: dict) -> kv_clean.CleanRow:
    return kv_clean.parse_line(1, f"{key['target']} {key['entry']} {kv.canonical(key).hex()}")


def pdl_key() -> dict:
    k = copy.deepcopy(base()["key"])
    k["launch_config"]["pdl"] = {"enabled": True, "early_reads": [1]}
    return k


class Receipts(unittest.TestCase):
    """The receipt checks of the one backing rule (kv_clean.clean_receipt_gaps, behind boot's compiled receipt table
    and trust/README.md's counts): a deployed line counts only with a sealed receipt keyed by its key byte for byte, with
    `pass` for all four obligations (and every PDL early-start check when PDL is on) over the cases the run checked.
    Each test plants one defect in the canary's otherwise backing receipt."""

    def backing_gaps(self, r: dict, row: kv_clean.CleanRow | None = None) -> list[str]:
        return kv_clean.clean_receipt_gaps(r, row or kv_clean.parse_line(1, CLEAN_KEY_LINE))

    def refused(self, errs: list[str], needle: str) -> None:
        self.assertTrue(any(needle in e for e in errs), (needle, errs))

    def test_the_canary_receipt_backs_its_line(self):  # positive control
        self.assertEqual(self.backing_gaps(base()), [])
        r = base()
        r["key"] = pdl_key()
        r["pdl"] = ALL_PDL_PASS
        self.assertEqual(self.backing_gaps(resealed(r), row_of(pdl_key())), [])

    def test_missing_obligation(self):
        for ob in kv.OBLIGATIONS:
            r = base()
            del r["obligations"][ob]
            self.refused(self.backing_gaps(resealed(r)), "obligations must map exactly")

    def test_pending_fail_unsupported_are_refused(self):
        for ob in kv.OBLIGATIONS:
            for st in ("pending", "fail", "unsupported"):
                r = base()
                r["obligations"][ob] = v(st, [])
                self.refused(self.backing_gaps(resealed(r)), f"{ob} is `{st}`, not `pass`")

    def test_key_mismatch_in_each_field(self):
        self.assertEqual(set(OTHER_KEY_VALUE), set(kv.RECEIPT_KEY))
        for f, x in OTHER_KEY_VALUE.items():
            r = base()
            r["key"] = r["key"] | {f: x}
            self.refused(self.backing_gaps(resealed(r)), "not the deployed key byte for byte")

    def test_tampered_receipt(self):
        r = base()
        r["report_sha256"] = "ee" * 32  # an edit after sealing
        self.refused(self.backing_gaps(r), "edited without re-sealing")
        r = base()
        r["receipt_sha256"] = "00" * 32
        self.refused(self.backing_gaps(r), "edited without re-sealing")

    def test_pdl_without_early_start_checks(self):
        k = pdl_key()
        r = base()
        r["key"] = k
        self.refused(self.backing_gaps(resealed(r), row_of(k)), "PDL is enabled: pdl must map exactly")
        for c in kv.PDL_CHECKS:
            r = base()
            r["key"] = k
            r["pdl"] = ALL_PDL_PASS | {c: v("pending", [])}
            self.refused(self.backing_gaps(resealed(r), row_of(k)), f"PDL early-start check {c} is `pending`")

    def test_pass_without_cases(self):
        for ob in kv.OBLIGATIONS:
            r = base()
            r["obligations"][ob] = v("pass", [])
            self.refused(self.backing_gaps(resealed(r)), f"obligations.{ob}: a `pass` with no cases")

    def test_malformed_verdict(self):
        for bad in ("pass", {"status": "pass"}, {"status": "ok", "cases": ["a"]}, v("pass", ["a", "a"]),
                    v("pass", [""])):
            r = base()
            r["obligations"]["exec_ok"] = bad
            self.refused(self.backing_gaps(resealed(r)), "obligations.exec_ok:")

    def test_pdl_enabled_without_its_read_set(self):
        k = pdl_key()
        del k["launch_config"]["pdl"]["early_reads"]
        r = base()
        r["key"] = k
        r["pdl"] = ALL_PDL_PASS
        self.refused(self.backing_gaps(resealed(r), row_of(k)), "without its early-start read set")

    def test_pdl_checks_on_a_non_pdl_launch(self):
        r = base()
        r["pdl"] = ALL_PDL_PASS
        self.refused(self.backing_gaps(resealed(r)), "without PDL enabled")

    def test_cpu_reference_runner_cannot_pass(self):
        r = base()
        r["runner"] = kv.LITMUS_CPU_RUNNER
        self.refused(self.backing_gaps(resealed(r)), "never runs the binary")


if __name__ == "__main__":
    unittest.main(verbosity=2)
