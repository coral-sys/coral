"""kv_schema.py controls: class DeployedRows (schema/test_kv_schema.py runs every control file; this one
also runs alone). Shared helpers: kv_schema_harness.py."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from kv_schema_harness import (
    ENTRY, GROUP_BACKEND, GateCase, KID, LIVE, REPORT, ROOT, deployed_key, kv, real_contracts,
    write_report,
)


class DeployedRows(GateCase):
    """The production gate's view of the deployed rows and the deployed report: which rows count, how a gap is
    reported, and the check command's --production flag. Each test plants one defect in an otherwise all-pass
    deployment."""

    def test_the_planted_row_is_not_on_a_deployed_backend(self):
        """The fixture plants KID on backends[0] and drops the deployed backends' rows: that only isolates the planted
        row if backends[0] is not itself a deployed backend."""
        b0 = real_contracts()["backends"][0]
        self.assertIsNot(b0.get("deployed"), True, f"backends[0] ({b0['backend']}) is a deployed backend")
        self.assertEqual(f"{b0['backend']}/{ENTRY}", KID)

    def test_pins_are_keyed_by_target_program_and_symbol(self):
        """The pin key is (backend, target, program, symbol) (deployed_pins). Two programs shipping one symbol from
        different images (DeepSeek's and Gemma's rule_pick) pin separately; one program's symbol at two targets pins
        separately; an entry its program lists undeclared pins nothing. Controls: one (backend, target, program)
        pinning a symbol to two code objects, and a report row naming no target, are refused."""
        b, t, t2, a, g = GROUP_BACKEND, "cuda:sm_90:32", "cuda:sm_100:32", "a" * 64, "b" * 64
        row = lambda p, s, at=t: {"program": p, "backend": b, "target": at, "symbol": "pick", "code_sha256": s}
        rep = lambda rows, **kw: write_report({"schema": kv.DEPLOYED_REPORT_SCHEMA, "backends": LIVE, "rows": rows, **kw})
        self.assertEqual(kv.deployed_pins(rep([row("ds", a), row("g3", g), row("g3", a, t2)]))[b],
                         {(t, "ds", "pick"): a, (t, "g3", "pick"): g, (t2, "g3", "pick"): a})
        undeclared = [{"program": "g3", "entry": "pick"}]
        self.assertEqual(kv.deployed_pins(rep([row("ds", a), row("g3", g)], undeclared=undeclared))[b],
                         {(t, "ds", "pick"): a})
        with self.assertRaisesRegex(ValueError, "pinned to two code objects"):
            kv.deployed_pins(rep([row("g3", a), row("g3", g)]))
        with self.assertRaisesRegex(ValueError, "names no target"):
            kv.deployed_pins(rep([{k: v for k, v in row("ds", a).items() if k != "target"}]))

    def test_report_names_its_backends(self):
        """Controls: a report without `backends`, or with a row on a backend it does not name, is refused."""
        with tempfile.TemporaryDirectory() as t:
            for rep, why in (({"schema": kv.DEPLOYED_REPORT_SCHEMA, "rows": []}, "`backends`"),
                             ({"schema": kv.DEPLOYED_REPORT_SCHEMA, "backends": LIVE,
                               "rows": [{"program": "p", "backend": "tpu-live", "symbol": "s",
                                         "code_sha256": "ab" * 32}]}, "tpu-live")):
                path = Path(t) / "deployed.json"
                path.write_text(json.dumps(rep), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, why):
                    kv.deployed_report(path)

    def test_deployed_marker_is_not_part_of_the_contract(self):
        self.assertEqual(self.manifest(deployed_key()).kernels[KID].contract_sha256,
                         kv.Manifest.load(ROOT, deployed=REPORT).kernels[KID].contract_sha256)

if __name__ == "__main__":
    unittest.main(verbosity=2)
