#!/usr/bin/env python3
"""CPU tests of ceilings_check.py: a ceiling raised (or a floor lowered, or a key removed) without a re-recorded
_basis is refused; with one it passes; tightening and new profiles pass; and the checked-in file passes against its
merge base."""
# bar-reads: coral/tools/trace/ceilings.json

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import ceilings_check as cc  # noqa: E402

OLD = {"profiles": {"p": {"_basis": {"trace": "a.sqlite sha256 1", "rule": "measured"}, "gap.inter_step.p50_us": 400,
                          "streams": 1, "overlap.collective": 0.8}}}


def with_(**vals) -> dict:
    d = copy.deepcopy(OLD)
    d["profiles"]["p"].update(vals)
    return d


class CeilingsCheck(unittest.TestCase):
    def test_negctl_a_raised_ceiling_without_a_new_basis_is_refused(self):
        errs = cc.rise_errors(OLD, with_(**{"gap.inter_step.p50_us": 500}))
        self.assertTrue(any("gap.inter_step.p50_us loosened 400 -> 500" in e for e in errs), errs)

    def test_negctl_a_lowered_floor_and_a_removed_key_are_refused(self):
        self.assertTrue(cc.rise_errors(OLD, with_(**{"overlap.collective": 0.5})))
        gone = copy.deepcopy(OLD)
        del gone["profiles"]["p"]["streams"]
        self.assertTrue(any("streams removed" in e for e in cc.rise_errors(OLD, gone)))

    def test_negctl_a_dropped_profile_is_refused_unless_droppable(self):
        errs = cc.rise_errors(OLD, {"profiles": {}})
        self.assertTrue(any("profile p removed" in e for e in errs), errs)
        orig = cc.DROPPABLE
        try:
            cc.DROPPABLE = frozenset({"p"})
            self.assertEqual(cc.rise_errors(OLD, {"profiles": {}}), [])
        finally:
            cc.DROPPABLE = orig

    def test_negctl_a_number_replaced_by_a_non_number_is_refused(self):
        for bad in ("500", [500], {"v": 500}, True, None):
            errs = cc.rise_errors(OLD, with_(**{"streams": bad}))
            self.assertTrue(any("streams loosened" in e for e in errs), (bad, errs))
        # Even a "smaller" non-number (False is 0 in Python) is a loosening, and a bool base value is not a bound.
        self.assertTrue(cc.rise_errors(OLD, with_(**{"gap.inter_step.p50_us": False})))
        self.assertEqual(cc.rise_errors(with_(**{"flag": True}), with_(**{"flag": 7})), [])

    def test_a_new_trace_alone_or_a_new_rule_alone_is_not_a_re_recording(self):
        for basis in ({"trace": "b.sqlite sha256 2", "rule": "measured"}, {"trace": "a.sqlite sha256 1", "rule": "+20%"}):
            new = with_(**{"gap.inter_step.p50_us": 500, "_basis": basis})
            self.assertTrue(cc.rise_errors(OLD, new), basis)

    def test_a_re_recorded_basis_tightening_and_new_profiles_pass(self):
        new = with_(**{"gap.inter_step.p50_us": 500, "_basis": {"trace": "b.sqlite sha256 2", "rule": "re-measured"}})
        self.assertEqual(cc.rise_errors(OLD, new), [])
        self.assertEqual(cc.rise_errors(OLD, with_(**{"gap.inter_step.p50_us": 300, "overlap.collective": 0.9})), [])
        more = copy.deepcopy(OLD)
        more["profiles"]["q"] = {"streams": 9}
        self.assertEqual(cc.rise_errors(OLD, more), [])

    def test_the_checked_in_file_against_its_merge_base(self):
        self.assertIn(cc.main([]), (0,), "ceilings.json loosens a value without re-recording it")


if __name__ == "__main__":
    unittest.main(verbosity=2)
