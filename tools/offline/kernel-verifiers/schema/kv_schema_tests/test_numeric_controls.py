"""kv_schema.py controls: class NumericControls (schema/test_kv_schema.py runs every control file; this one also runs
alone). Shared helpers: kv_schema_harness.py."""

from __future__ import annotations

import json
import unittest

from kv_schema_harness import GateCase, deployed_key, kv, receipt


def numeric_key() -> dict:
    """deployed_key() judging a bf16 admissible output `out` (litmus `LitmusRho::Admissible`), a bitwise output `ids`
    and a top-k output `top`."""
    rel = {"relations": {"out": {"kind": "rel", "oracle": "f64_ref", "accept": "admissible", "elem": "bf16", "row": 64,
                                 "ulps": 1.0, "rel_row": "2^-6"},
                         "ids": {"kind": "fn", "oracle": "exact", "accept": "bitwise"},
                         "top": {"kind": "rel", "oracle": "exact", "accept": "topk_within", "n": 8, "k": 2}}}
    return deployed_key() | {"rel_spec_runtime_encoding": json.dumps(rel).encode("utf-8").hex()}


def control(output: str, plant: str, status: str = "refused", shape: str = "rows_1") -> dict:
    """One measured.numeric_controls entry as litmus numeric_controls::NumericControl serializes it."""
    return {"output": output, "plant": plant, "shape": shape, "status": status, "why": "planted", "share": 3.0}


# The shapes receipt() names in rho_ok's cases (kv_schema_harness.v).
SHAPES = ("rows_1", "rows_4096")
ALL_REFUSED = [control(o, p, shape=sh) for sh in SHAPES for o, p in
               [("out", "one_off"), ("out", "drift"), ("ids", "discrete"), ("top", "discrete"), ("top", "off_by_one")]]


def numeric_receipt(controls: list | None, rho_hw: dict | None = None, key: dict | None = None) -> dict:
    """receipt(numeric_key()) measuring `controls` (None: no numeric_controls record) and out's `rho_hw`."""
    key = key or numeric_key()
    r = {k: x for k, x in receipt(key).items() if k != "receipt_sha256"}
    meas = {"outputs": {"out": {"max_err_over_bound": 0.4} | (
        {"rho_hw": rho_hw} if rho_hw is not None else {})}}
    if controls is not None:
        meas["numeric_controls"] = controls
    r["measured"] = meas
    return kv.seal_receipt(r)


HW = {"abs": 0.01, "rel_row": 0.002}


class NumericControls(GateCase):
    """A row counts only when its receipt shows its relations refuse planted numeric defects on every judged
    output (litmus numeric_controls.rs; no_result never counts) and records rho_hw on each value output. Every clean
    receipt is judged so, in any family (kv_clean.clean_receipt_gaps; test_clean_rows pins it on the table and the
    counts)."""

    def test_all_refused_passes(self):  # positive control
        self.assertEqual(kv.numeric_control_gaps(numeric_receipt(ALL_REFUSED, HW)), [])

    def test_every_accept_rule_is_listed_once(self):
        """The plant lists cover exactly the accept rules a litmus relation encodes (DERIVED_ACCEPTS and the admissible
        marker), each once; act8 is decided by its `values`."""
        listed = list(kv.VALUE_ACCEPTS) + list(kv.INDEX_ACCEPTS) + list(kv.BITWISE_ACCEPTS) + ["act8"]
        self.assertEqual(sorted(listed), sorted(set(kv.DERIVED_ACCEPTS) | {kv.ADMISSIBLE_ACCEPT}))
        self.assertEqual(kv.required_plants({"accept": "act8", "values": "operand"}), (kv.BITWISE_PLANTS, False))
        self.assertEqual(kv.required_plants({"accept": "act8", "values": "b+1ulp(bf16)"}), (kv.VALUE_PLANTS, True))

    def test_an_unlisted_accept_rule_is_a_gap_not_a_weaker_check(self):
        key = numeric_key()
        rel = json.loads(bytes.fromhex(key["rel_spec_runtime_encoding"]))
        rel["relations"]["tol"] = {"kind": "rel", "oracle": "exact", "accept": "atol", "atol": 0.1}
        key = key | {"rel_spec_runtime_encoding": json.dumps(rel).encode("utf-8").hex()}
        # Even a byte flip refused on it does not count: the rule names no plants.
        plants = ALL_REFUSED + [control("tol", "discrete", shape=sh) for sh in SHAPES]
        self.refused(kv.numeric_control_gaps(numeric_receipt(plants, HW, key=key)),
                     "output tol: accept rule 'atol' names no planted numeric controls")

    def test_zero_small_is_not_applicable_only_on_a_one_element_row(self):
        """A key whose output `out` has rows of one element may record zero_small `not_applicable` (why
        single_element_row); controls: the same record on a 64-wide key, a wrong why on the 1-wide key, a one_off
        marked not_applicable on the 1-wide key (one_off and drift still must be refused), and a missing one_off."""
        def key_row(row) -> dict:
            key = numeric_key()
            rel = json.loads(bytes.fromhex(key["rel_spec_runtime_encoding"]))
            rel["relations"]["out"]["row"] = row
            return key | {"rel_spec_runtime_encoding": json.dumps(rel).encode("utf-8").hex()}

        def na(plant: str, why: str = kv.SINGLE_ELEMENT_WHY) -> list:
            return [control("out", plant, "not_applicable", sh) | {"why": why, "share": None} for sh in SHAPES]

        one = key_row(1)
        self.assertEqual(kv.numeric_control_gaps(numeric_receipt(ALL_REFUSED + na("zero_small"), HW, key=one)), [])
        self.refused(kv.numeric_control_gaps(numeric_receipt(ALL_REFUSED + na("zero_small"), HW, key=numeric_key())),
                     "its key's relation states rows of 64 elements, not 1")
        self.refused(kv.numeric_control_gaps(numeric_receipt(ALL_REFUSED + na("zero_small", "no small entry"), HW,
                                                             key=one)),
                     "its why is 'no small entry', not 'single_element_row'")
        swapped = [c for c in ALL_REFUSED if c["plant"] != "one_off"] + na("one_off")
        self.refused(kv.numeric_control_gaps(numeric_receipt(swapped, HW, key=one)),
                     "only `zero_small` may be not_applicable")
        self.refused(kv.numeric_control_gaps(numeric_receipt(swapped, HW, key=one)),
                     "plant `one_off` (shape rows_1) is 'not_applicable', not refused")
        missing = [c for c in ALL_REFUSED if c["plant"] != "one_off"] + na("zero_small")
        self.refused(kv.numeric_control_gaps(numeric_receipt(missing, HW, key=one)),
                     "output out: no `one_off` plant was run at shape rows_1")

    def test_a_plant_missing_at_one_shape_is_refused(self):
        rest = [c for c in ALL_REFUSED if not (c["plant"] == "drift" and c["shape"] == "rows_4096")]
        self.refused(kv.numeric_control_gaps(numeric_receipt(rest, HW)),
                     "output out: no `drift` plant was run at shape rows_4096")

    def test_no_numeric_control_record_is_refused(self):
        self.refused(kv.numeric_control_gaps(numeric_receipt(None, HW)), "records no planted numeric controls")

    def test_an_output_with_no_plant_is_refused(self):
        for gone in ALL_REFUSED:
            rest = [c for c in ALL_REFUSED if c is not gone]
            self.refused(kv.numeric_control_gaps(numeric_receipt(rest, HW)),
                         f"output {gone['output']}: no `{gone['plant']}` plant was run at shape {gone['shape']}")

    def test_an_accepted_plant_is_refused(self):
        plants = ALL_REFUSED + [control("out", "drift", "accepted", shape="rows_1")]
        self.refused(kv.numeric_control_gaps(numeric_receipt(plants, HW)),
                     "plant `drift` (shape rows_1) was accepted: the relation is too loose to show the op")

    def test_a_no_result_plant_never_counts(self):
        plants = [c if c["plant"] != "one_off" else control("out", "one_off", "no_result", c["shape"])
                  for c in ALL_REFUSED]
        self.refused(kv.numeric_control_gaps(numeric_receipt(plants, HW)), "is 'no_result', not refused")

    def test_missing_rho_hw_is_refused(self):
        self.refused(kv.numeric_control_gaps(numeric_receipt(ALL_REFUSED)), "records no rho_hw")
        self.refused(kv.numeric_control_gaps(numeric_receipt(ALL_REFUSED, {"abs": 0.1})), "records no rho_hw")

    def test_a_failing_rho_ok_adds_no_numeric_gap(self):
        r = {k: x for k, x in numeric_receipt(None).items() if k != "receipt_sha256"}
        r["obligations"]["rho_ok"] = {"status": "fail", "cases": []}
        self.assertEqual(kv.numeric_control_gaps(kv.seal_receipt(r)), [])


if __name__ == "__main__":
    unittest.main()
