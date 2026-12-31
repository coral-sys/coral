"""kv_schema.py controls: class LaunchGroups (schema/test_kv_schema.py runs every control file; this one
also runs alone). Shared helpers: kv_schema_harness.py."""

from __future__ import annotations

import copy
import unittest

from kv_schema_harness import (
    GROUP_BACKEND, ROW_FORM, group_contracts,
    group_controls, group_manifest, kv,
)


class LaunchGroups(unittest.TestCase):
    """Launch groups in the deployed rows: members keyed mode member naming their group, the group's key made from its
    members' keys in launch order. One planted defect per control."""

    def live(self, c: dict) -> list:
        return next(b for b in c["backends"] if b["backend"] == GROUP_BACKEND)["kernels"]

    def test_member_mode_needs_its_group(self):
        """Control: a member key with no group is malformed."""
        c = group_contracts()
        del self.live(c)[0]["deployed"]["key"]["output_match_summary"]["group"]
        self.assertIn("key.output_match_summary has mode member without the group that judges it",
                      kv.key_errors(self.live(c)[0]["deployed"]["key"]))

    def test_unknown_mode_is_refused(self):
        c = group_contracts()
        self.live(c)[0]["deployed"]["key"]["output_match_summary"] = {"mode": "loose"}
        self.assertIn("key.output_match_summary is not an object with mode exact | approximate | member",
                      kv.key_errors(self.live(c)[0]["deployed"]["key"]))

    def repeating(self) -> dict:
        """group_contracts() with a repeated segment: member k_c@g run N times (count function ctx_chunks)."""
        c = group_contracts()
        live = self.live(c)
        mkey = copy.deepcopy(live[1]["deployed"]["key"]) | {"entry": "k_c@g", "code_sha256": "ef" * 32}
        live.insert(2, {"id": 9, "role": "k_c@g", "symbol": "k_c", **ROW_FORM,
                        "deployed": {"deployments": ["deepseek-v2-lite-tp1"], "key": mkey}})
        g = live[3]
        g["repeat"] = {"count": "ctx_chunks", "members": ["k_c@g"], "after": "k_b@g"}
        g["deployed"]["key"]["launch_config"]["repeat"] = {
            "count": "ctx_chunks", "members": [{"entry": "k_c@g", "code_sha256": mkey["code_sha256"],
                                                 "launch_config": mkey["launch_config"]}], "stages": []}
        return c

    def test_a_group_with_no_members_runs_no_pinned_bytes(self):
        """A group row with an empty member list names no bytes, so it runs no pinned bytes (an empty `all` must not
        read as pinned)."""
        c = group_contracts()
        m = group_manifest(c)
        k = m.kernels["h100-live/grp@g"]
        self.assertTrue(kv.has_pinned_bytes(m, k), "the well-formed group")
        k.row["members"] = []
        self.assertFalse(kv.has_pinned_bytes(m, k))
        # A repeated segment alone is not a member list either.
        r = self.repeating()
        mr = group_manifest(r, pinned=("k_a", "k_b", "k_c"))
        kr = mr.kernels["h100-live/grp@g"]
        kr.row["members"] = []
        kr.row["deployed"]["key"]["launch_config"]["members"] = []
        self.assertTrue(kr.row["repeat"]["members"], "the segment is still there")
        self.assertEqual(mr.kernels["h100-live/k_c@g"].binary_basis, "code_object", "the segment's member is pinned")
        self.assertFalse(kv.has_pinned_bytes(mr, kr))

class MemberCovers(unittest.TestCase):
    """A judged member's `covers` (its internal act8 scales judged inside its own act8 relation):
    a well-formed map passes beside the verdict; a malformed one is refused."""

    def errs(self, covers) -> list[str]:
        ver = {"status": "pass", "cases": ["rows_1"], "covers": covers}
        return kv.member_rho_field_errors({"member_rho": {"k_a@g": ver}, "key": {}, "obligations": {}})

    def test_covers(self):
        self.assertEqual(self.errs({"acts": "act8 of act8"}), [])
        for bad in ({}, {"acts": "exact"}, ["acts"], {"acts": 1}):
            self.assertTrue(any("covers is not a map" in e for e in self.errs(bad)), bad)


class GroupControls(unittest.TestCase):
    """The runner's count and oracle controls on a passing group receipt: a receipt without them, or with one
    malformed, is refused, one field at a time."""

    KEY = {"launch_config": {"stages": [{"depth_fn": "seq(row:row_lens_i32)"}],
                             "repeat": {"count": "rep_n", "stages": [{"depth_fn": "tree(row:rep_n)"}]}}}

    def receipt(self, **over) -> dict:
        r = {"key": self.KEY, **group_controls(self.KEY)}
        r.update(over)
        return r

    def test_a_complete_record_passes(self):
        r = self.receipt()
        self.assertEqual(sorted(r["count_controls"]), ["rep_n", "row_lens_i32"])
        self.assertEqual(kv.group_control_errors(r), [])

    def test_each_missing_or_malformed_field_is_refused(self):
        cc = group_controls(self.KEY)["count_controls"]
        drop = {k: v for k, v in cc.items() if k != "row_lens_i32"}
        cases = [
            (self.receipt(count_controls=None), "without count_controls"),
            (self.receipt(count_controls=drop), "no entry with a class for count row_lens_i32"),
            (self.receipt(count_controls={**cc, "rep_n": {"class": "footprint", "shifted": {"-1": "pass", "+1": "not_pass"}}}),
             "the repeat count is a footprint count"),
            (self.receipt(count_controls={**cc, "row_lens_i32": dict(kv.FOOTPRINT_CONTROL)}),
             "a depth-only count shows its depth moved under each shift"),
            (self.receipt(count_controls={**cc, "row_lens_i32": {**cc["row_lens_i32"], "depth_moved": {"-1": True}}}),
             "a depth-only count shows its depth moved under each shift"),
            (self.receipt(count_controls={**cc, "other": cc["row_lens_i32"]}), "count_controls names other"),
            (self.receipt(oracle_control=None), "oracle_control is None"),
            (self.receipt(oracle_control={"status": "passed", "output": "out", "element": 0}), "not `refused`"),
        ]
        for r, why in cases:
            errs = kv.group_control_errors(r)
            self.assertTrue(any(why in e for e in errs), (why, errs))

if __name__ == "__main__":
    unittest.main(verbosity=2)
