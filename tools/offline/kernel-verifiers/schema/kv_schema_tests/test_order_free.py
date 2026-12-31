"""kv_schema.py controls: class OrderFree (schema/test_kv_schema.py runs every control file; this one also runs
alone). Shared helpers: kv_schema_harness.py."""

from __future__ import annotations

import copy
import json
import unittest

from kv_schema_harness import kv, v

# The permuted run's sorted_run_order_free verdict exactly as the kernel-litmus runner emits it: the JSON its test
# order_free_verdict_json_is_pinned (tests/hardware/kernel-litmus, support/fused_moe_group/live.rs) pins. One case per
# shape (EntryShape name `rows<r>`), and per shape the sorted_ids slots each planted run of the align changed.
PINNED = json.loads('{"status": "pass", "cases": ["order_free_permute_rows16", "order_free_permute_rows128"], '
                    '"planted_moved": {"rows16": [23, 23, 23], "rows128": [770, 770, 770]}}')
PERMUTED, MOVED = PINNED["cases"], PINNED[kv.PLANTED_MOVED_PATH[-1]]


def of(status: str = "pass", moved: dict | None = MOVED) -> dict:
    """A group receipt's extra fields: a sorted_run_order_free verdict `status` over PERMUTED, and planted_moved
    `moved` at kv.PLANTED_MOVED_PATH (None: absent)."""
    fields = {"ensures": {kv.ORDER_FREE: v(status, PERMUTED)}}
    if moved is not None:
        *head, last = kv.PLANTED_MOVED_PATH
        at = fields
        for step in head:
            at = at.setdefault(step, {})
        at[last] = moved
    return fields


class OrderFree(unittest.TestCase):
    """order_free_errors: a deployed row listing sorted_run_order_free counts only as a launch-group member whose
    group's sealed receipt passes rho_ok and carries a passing sorted_run_order_free verdict from a run that permuted
    the routing table (a case starting `order_free_permute`). One planted defect per refusal; each asserts the exact
    line."""

    def test_planted_moved_is_recorded_and_must_be_well_formed(self):
        """record keeps planted_moved on the sorted_run_order_free verdict (the receipt the rule reads); a malformed
        map is refused at record and in a sealed receipt."""
        res = {"entry": "grp@g", "key": {}, "runner": "litmus@h100-live", "obligations": {},
               "ensures": {kv.ORDER_FREE: copy.deepcopy(PINNED)}}
        r, _ = kv.result_receipt(kv.RESULT_PREFIX + json.dumps(res))
        self.assertEqual(kv.at_path(r, kv.PLANTED_MOVED_PATH), MOVED)
        self.assertFalse([e for e in kv.receipt_errors(r) if e.startswith("ensures.")], kv.receipt_errors(r))
        for bad in ({"rows16": []}, {"rows16": [-1]}, {"rows16": [True]}, {"rows16": 3}, [3]):
            with self.subTest(bad=bad):
                for d in (res, r):
                    kv.at_path(d, kv.PLANTED_MOVED_PATH[:-1])[kv.PLANTED_MOVED_PATH[-1]] = bad
                with self.assertRaises(ValueError):
                    kv.result_receipt(kv.RESULT_PREFIX + json.dumps(res))
                self.assertTrue([e for e in kv.receipt_errors(r) if e.startswith(f"{kv.PLANTED_MOVED_AT}: ")])


if __name__ == "__main__":
    unittest.main(verbosity=2)
