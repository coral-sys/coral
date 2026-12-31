"""kv_schema.py controls: class Admissible (schema/test_kv_schema.py runs every control file; this one
also runs alone). Shared helpers: kv_schema_harness.py."""

from __future__ import annotations

import unittest


from kv_schema_harness import (
    GateCase, kv, v,
)


def relation(**over) -> dict:
    """An output relation as litmus `LitmusRho::Admissible` encodes it (entry.rs), with `over` changed."""
    return {"kind": "rel", "oracle": "f64_ref", "accept": "admissible", "elem": "bf16", "row": 64, "ulps": 1.0,
            "rel_row": "2^-6"} | over


def measured(**over) -> dict:
    """A receipt's `measured.admissible` record (litmus admissible::record_json) with every arm passing."""
    lists = {"unowned": [], "unperturbed": [], "shared": [{"operand": "kv_b", "reason": "fixed_span"}], "held": []}
    return {arm: v() for arm in kv.ADMISSIBLE_ARMS} | lists | {"ulps": 1.0, "rel_row": "2^-6"} | over


class Admissible(GateCase):
    """The production gate on the AdmissibleOracle tier, open to every family: an admissible row counts only when its
    builds' compiler records read (flags recorded, never refused), and its receipt passes both planted controls
    (refused by the threshold), locality and NaN/Inf strictness with every operand owned. A missing field is a gap.
    Each test plants one defect in an otherwise all-pass admissible deployment."""

    def test_the_manifest_carries_the_one_formulas_constants(self):
        adm = self.manifest(None).admissible
        self.assertEqual((adm["accept"], adm["ulps"], adm["rel_row"]), ("admissible", 1.0, "2^-6"))

if __name__ == "__main__":
    unittest.main(verbosity=2)
