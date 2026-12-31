"""kv_schema.py controls: class EnsuresArm (schema/test_kv_schema.py runs every control file; this one
also runs alone). Shared helpers: kv_schema_harness.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kv_schema_harness import (
    ENTRY, GROUP_BACKEND, ROW_FORM, SYMBOL, deployed_key, kv, live_pins, real_contracts, receipt,
    v,
)


# The code objects of ensures_contracts()'s rows, by symbol (one per entry: an entry's configurations share it).
ENSURES_PINS = {"prod": "ab" * 32, "cons": "ef" * 32}


def ensures_contracts(listed=("rel_x",)) -> dict:
    """The real manifest with the deployed backend's rows replaced by a writer `prod` at two launch configurations
    (`prod@a`, `prod@b`, each listing `listed` in ensures) and a consumer `cons` whose precondition `routing`
    (relation `rel_x`) the kernel `prod` guarantees; each keyed as a well-formed deployed row."""
    contracts = real_contracts()
    live = next(b for b in contracts["backends"] if b["backend"] == GROUP_BACKEND)
    rel = kv.canonical({"extents": {}, "written": {}, "relations": {
        "out": {"kind": "fn", "oracle": "exact", "accept": "bitwise"}}}).hex()
    dep = lambda role, sym, bl: {"deployments": ["qwen36-35b-a3b-tp1"], "key": {
        "entry": role, "code_sha256": ENSURES_PINS[sym], "target": "cuda:sm_90:32",
        "launch_config": {"block": [bl, 1, 1]},
        "vendor_config_bytes": "", "output_match_summary": {"mode": "exact", "outputs": {"out": "bitwise"}},
        "rel_spec_runtime_encoding": rel}}
    rows = [{"id": i + 1, "role": role, "symbol": "prod", **ROW_FORM, "ensures": list(listed),
             "deployed": dep(role, "prod", 128 * (i + 1))} for i, role in enumerate(("prod@a", "prod@b"))]
    pre = {"id": "routing", "expr": "rel_x", "kind": "value", "on": "x",
           "guarantors": [{"writer": "kernel:prod", "kind": "kernel", "by": "prod"}]}
    rows.append({"id": 3, "role": "cons", "symbol": "cons", **ROW_FORM, "pre": [pre],
                 "deployed": dep("cons", "cons", 128)})
    live["kernels"] = rows
    return contracts


def ensures_manifest(contracts: dict, discharges: list | None = None) -> kv.Manifest:
    """`contracts` (ensures_contracts) with its pins; with `discharges`, a group row `grp` of `prod@a` and `cons`
    carrying them (set on the loaded row)."""
    live = next(b for b in contracts["backends"] if b["backend"] == GROUP_BACKEND)
    pins = {GROUP_BACKEND: live_pins(live["kernels"], ENSURES_PINS)}
    m = kv.Manifest(contracts, {"schema": kv.CODE_OBJECTS_SCHEMA, "backends": pins})
    if discharges is not None:
        m.kernels[f"{GROUP_BACKEND}/cons"].row["discharges"] = discharges
    return m


class EnsuresArm(unittest.TestCase):
    """A precondition a kernel guarantees counts only when every deployed configuration of that kernel lists the
    relation in ensures and its sealed receipt passes the relation by name (the litmus run's host check on its own
    outputs); a launch group's discharge is held to the same rule by the same function. One defect per control."""

    def errs(self, verdicts: dict, contracts: dict | None = None, discharges: list | None = None,
             edit: dict | None = None) -> list[str]:
        """kernel_guarantor_errors of `cons` with the writer receipts carrying `verdicts` ({role: {relation: status},
        None for no ensures field, or "missing" for no receipt}), and with `discharges` on its row when given; `edit`
        ({role: function}) changes a writer's receipt before it is sealed."""
        m = ensures_manifest(contracts or ensures_contracts(), discharges)
        live = kv.live_rows(m)
        with tempfile.TemporaryDirectory() as t:
            for role, ens in verdicts.items():
                if ens == "missing":
                    continue
                k = live[f"{GROUP_BACKEND}/{role}"]
                r = {**receipt(k.row["deployed"]["key"]), "entry": role}
                if ens is not None:
                    r["ensures"] = {rel: v(st) if st == "pass" else v(st, []) for rel, st in ens.items()}
                if edit and role in edit:
                    edit[role](r)
                path = kv.receipt_path(Path(t), k.kernel_id)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(kv.seal_receipt(r)))
            return kv.kernel_guarantor_errors(m, Path(t), live[f"{GROUP_BACKEND}/cons"])

    def test_a_result_lines_ensures_become_the_receipts(self):
        """record: a RESULT line's ensures map becomes the receipt's (no_result recorded as pending, the reason kept);
        an unknown status is refused."""
        res = {"entry": ENTRY, "symbol": SYMBOL, "key": deployed_key(), "runner": "litmus@h100-live",
               "device": "host", "detector": "none",
               "obligations": {ob: {"status": "pass", "cases": ["rows1"]} for ob in kv.OBLIGATIONS},
               "ensures": {"rel_x": {"status": "pass", "cases": ["rows1"]},
                           "rel_y": {"status": "no_result", "cases": [], "why": "shape rows1: off its span"}}}
        r, why = kv.result_receipt("RESULT " + json.dumps(res), "ab" * 32)
        self.assertEqual(r["ensures"], {"rel_x": {"status": "pass", "cases": ["rows1"]},
                                        "rel_y": {"status": "pending", "cases": []}})
        self.assertEqual(why, {"ensures.rel_y": "shape rows1: off its span"})
        self.assertEqual(kv.receipt_errors(r), [])
        res["ensures"]["rel_x"]["status"] = "maybe"
        with self.assertRaises(ValueError):
            kv.result_receipt("RESULT " + json.dumps(res))


if __name__ == "__main__":
    unittest.main(verbosity=2)
