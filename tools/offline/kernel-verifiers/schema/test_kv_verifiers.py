#!/usr/bin/env python3
"""Controls for kv_verifiers.py, the strict reader of the pinned external verifiers (verifiers.json): the checked-in
file is accepted, and each planted defect refuses the whole file for the intended reason.
Run: python3 coral/tools/offline/kernel-verifiers/schema/test_kv_verifiers.py"""
# bar-reads: coral/tools/offline/kernel-verifiers/verifiers.json

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kv_verifiers as kvv  # noqa: E402


class Verifiers(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads(kvv.PATH.read_text())

    def refused(self, doc, why: str) -> None:
        errs = kvv.errors(doc)
        self.assertTrue(any(why in e for e in errs), f"expected a refusal naming {why!r}, got {errs}")

    def test_checked_in_file_is_accepted(self):
        self.assertEqual(kvv.errors(self.doc), [])
        self.assertEqual(kvv.load()["sentryward"]["discharges"], ["frame_ok"])

    def test_sentryward_pin_is_the_certificates_version(self):
        certs = json.loads((HERE.parent / "certs" / "h100-live.sentryward.json").read_text())["certificates"]
        self.assertEqual({c["verifier_version"] for c in certs}, {f"sentryward@{self.doc['sentryward']['commit']}"})

    def test_missing_member(self):
        d = copy.deepcopy(self.doc)
        del d["tensorlean"]["axioms"]
        self.refused(d, "missing member tensorlean.axioms")

    def test_unknown_member(self):
        d = copy.deepcopy(self.doc)
        d["sentryward"]["branch"] = "main"
        self.refused(d, "unknown member sentryward.branch")

    def test_short_commit(self):
        d = copy.deepcopy(self.doc)
        d["sentryward"]["commit"] = "c8858129"
        self.refused(d, "sentryward.commit is not a 40-hex commit")

    def test_unknown_obligation(self):
        d = copy.deepcopy(self.doc)
        d["sentryward"]["discharges"] = ["frame_ok", "fast_ok"]
        self.refused(d, "names fast_ok, not an obligation")

    def test_wrong_schema(self):
        d = copy.deepcopy(self.doc)
        d["schema"] = "coral-kernel-verifiers/0"
        self.refused(d, "schema is")

    def test_load_raises(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({**self.doc, "litmus": {}}, f)
        try:
            with self.assertRaisesRegex(ValueError, "unknown member litmus"):
                kvv.load(Path(f.name))
        finally:
            Path(f.name).unlink()


if __name__ == "__main__":
    unittest.main(verbosity=2)
