"""kv_schema.py controls: class Record (schema/test_kv_schema.py runs every control file; this one
also runs alone). Shared helpers: kv_schema_harness.py."""

from __future__ import annotations

import copy
import unittest

from kv_schema_harness import ENTRY, KID, deployed_key, kv, real_contracts, receipt


class Record(unittest.TestCase):
    """A receipt's own fields (receipt_errors) and the contract digest a manifest row carries."""

    def test_a_receipt_without_a_run_log_digest_does_not_count(self):
        """Controls: a receipt missing log_sha256, and one whose digest is malformed (not 64 lowercase hex), are each
        refused with "receipt has no run-log digest", by receipt_errors and so by the clean backing rule."""
        good = receipt(deployed_key())
        self.assertEqual(kv.receipt_errors(good), [])
        missing = kv.seal_receipt({f: x for f, x in good.items() if f not in ("log_sha256", "receipt_sha256")})
        for bad in (missing, kv.seal_receipt({**good, "log_sha256": "AB" * 32}),
                    kv.seal_receipt({**good, "log_sha256": "ab" * 31})):
            errs = kv.receipt_errors(bad)
            self.assertIn(kv.NO_LOG_DIGEST, errs)
            self.assertTrue(any("receipt has no run-log digest" in e for e in errs), errs)
            print(f"  [{self._testMethodName}] refused as expected: {errs[0]}")

    def test_a_key_mode_must_agree_with_its_relations(self):
        """relation_mode_errors, run by key_errors (so by receipt_errors and the clean backing rule): a key that judges no
        output (no relation) must say mode `member`, never `exact` or `approximate`; a `member` key must judge none; an
        encoding that is not a JSON relation spec is refused. Control: the fixture key (one relation, `approximate`) and
        a member key with no relations pass."""
        no_rel = kv.canonical({"extents": {}, "relations": {}, "written": {}}).hex()
        self.assertEqual(kv.key_errors(deployed_key()), [])
        member = deployed_key() | {"output_match_summary": {"mode": "member", "group": "grp"},
                                   "rel_spec_runtime_encoding": no_rel}
        self.assertEqual(kv.key_errors(member), [])
        for mode in ("exact", "approximate"):
            k = deployed_key() | {"output_match_summary": {"mode": mode, "cases": 1}, "rel_spec_runtime_encoding": no_rel}
            self.assertTrue(any("judges no output" in e for e in kv.key_errors(k)), (mode, kv.key_errors(k)))
        k = member | {"rel_spec_runtime_encoding": deployed_key()["rel_spec_runtime_encoding"]}
        self.assertTrue(any("mode is `member` but it judges outputs" in e for e in kv.key_errors(k)), kv.key_errors(k))
        k = deployed_key() | {"rel_spec_runtime_encoding": "0a0b0c"}
        self.assertTrue(any("not hex of a JSON relation spec" in e for e in kv.key_errors(k)), kv.key_errors(k))
        r = kv.seal_receipt({**receipt(deployed_key()), "key": member | {"rel_spec_runtime_encoding":
                                                                          deployed_key()["rel_spec_runtime_encoding"]}})
        self.assertTrue(any("judges outputs" in e for e in kv.receipt_errors(r)), "receipt_errors runs it")

    def test_group_members_only_on_a_judging_key(self):
        """key_errors on `group_members` (a launch group's member order): a judging key may record it as a list of
        entries; refused on a member key (mode `member`) and when it is not a list of entries (negative controls)."""
        no_rel = kv.canonical({"extents": {}, "relations": {}, "written": {}}).hex()
        self.assertEqual(kv.key_errors(deployed_key() | {"group_members": ["a", "b", "a"]}), [])
        self.assertEqual(kv.key_errors(deployed_key() | {"group_members": []}), [])
        member = deployed_key() | {"output_match_summary": {"mode": "member", "group": "grp"},
                                   "rel_spec_runtime_encoding": no_rel}
        errs = kv.key_errors(member | {"group_members": ["a"]})
        self.assertTrue(any("group_members on a member key" in e for e in errs), errs)
        for bad in ("a", [1], [""], None):
            errs = kv.key_errors(deployed_key() | {"group_members": bad})
            self.assertTrue(any("not a list of entries" in e for e in errs), (bad, errs))

    def test_symbol_is_a_term_of_the_contract(self):
        """The contract digest binds the row's symbol and not its id: a changed symbol changes it (control), a
        changed id does not."""
        contracts = real_contracts()
        base = kv.Manifest(contracts).kernels[KID].contract_sha256
        sym, num = copy.deepcopy(contracts), copy.deepcopy(contracts)
        next(r for r in sym["backends"][0]["kernels"] if r["role"] == ENTRY)["symbol"] = "renamed_symbol"
        next(r for r in num["backends"][0]["kernels"] if r["role"] == ENTRY)["id"] = 9999
        self.assertNotEqual(kv.Manifest(sym).kernels[KID].contract_sha256, base)
        self.assertEqual(kv.Manifest(num).kernels[KID].contract_sha256, base)

    def test_entry_names_take_one_config_tag(self):
        """A receipt entry may carry one `@config` tag (a launch configuration's row role), never two or an empty
        one."""
        for entry, ok in ((f"{ENTRY}@a", True), (f"{ENTRY}@a@b", False), (f"{ENTRY}@", False), ("@a", False)):
            r = kv.seal_receipt({**receipt(deployed_key()), "entry": entry})
            errs = kv.receipt_errors(r)
            self.assertEqual(errs == [], ok, f"{entry}: {errs}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
