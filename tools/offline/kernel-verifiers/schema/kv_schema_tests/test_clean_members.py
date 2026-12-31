"""kv_schema.py controls: class CleanMembers (schema/test_kv_schema.py runs every control file; this one also runs
alone). Launch-group members on the clean deployed rows (kv_clean.py): a member line (key output_match_summary
{"mode": "member", "group": G}, no relations) is backed by a receipt whose rho_ok is `not_applicable` and whose other
obligations and admissible arms pass, and only while its group's line G on the same target is backed. Negative
controls, each refused by name: the group's line has no receipt, the group has no deployed line, a member its group's
recorded member order does not list, a member reporting
rho_ok `pass`, a non-member reporting rho_ok `not_applicable`, and a member whose frame_ok fails. An entry that is a
member of two groups has two lines, two receipts at two group-named paths and two table entries; a judging entry
with two member orders (group_members) likewise; the same (entry, group, member order) keyed twice is still refused."""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from kv_schema_harness import CLEAN_RESULT, kv, with_arms

import kv_clean

TARGET = "hip:gfx90a:64"
GROUP, MEMBERS = "rule_pick_select", ("rule_pick_top", "rule_pick_mass")
NO_RELATIONS = json.dumps({"extents": {}, "relations": {}, "written": {}}, sort_keys=True,
                          separators=(",", ":")).encode().hex()


def line_of(res: dict) -> str:
    return kv.RESULT_PREFIX + json.dumps(res, sort_keys=True, separators=(",", ":"))


def group_result() -> dict:
    """The group's RESULT: the clean canary's (every arm passing) under the group's entry. It judges outputs, so its
    receipt is an ordinary entry's."""
    res = json.loads(with_arms(CLEAN_RESULT)[len(kv.RESULT_PREFIX):])
    res["entry"] = res["key"]["entry"] = GROUP
    return res


def member_result(entry: str, rho: str = "not_applicable", group: str = GROUP, member: bool = True) -> dict:
    """A member's RESULT: key mode `member` naming `group`, no relations, no outputs, rho_ok `rho`; frame_ok, exec_ok,
    read_ok and every admissible arm `pass`. With member=False the key is an ordinary `approximate` key instead."""
    res = group_result()
    res["entry"] = res["key"]["entry"] = entry
    if member:
        res["key"]["output_match_summary"] = {"mode": "member", "group": group}
        res["key"]["rel_spec_runtime_encoding"] = NO_RELATIONS
    res["obligations"]["rho_ok"] = {"status": rho, "cases": ["rows4"] if rho == "pass" else []}
    res["measured"]["outputs"] = {}
    del res["measured"]["numeric_controls"]
    return res


def key_line(res: dict) -> str:
    return f"{TARGET} {res['entry']} {kv.canonical(res['key']).hex()}"


class CleanMembers(unittest.TestCase):
    def setUp(self) -> None:
        self.t = Path(tempfile.mkdtemp(prefix="kv-clean-members."))
        self.addCleanup(shutil.rmtree, self.t)

    def record(self, keyed: list[dict], logged: list[dict]) -> tuple[int, str, list[str], list[str]]:
        """Write deployed lines for `keyed` and a run log of `logged`, record it, and return (record's exit code, its
        output, the table entries' key digests, the table's refusals)."""
        keys, log = self.t / "receipt_keys.txt", self.t / "run.log"
        keys.write_text("".join(f"{key_line(x)}\n" for x in keyed), encoding="utf-8")
        log.write_text("".join(f"{line_of(x)}\n" for x in logged), encoding="utf-8")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            rc = kv.main(["record", str(log), "--deployed", str(keys), "--root", str(self.t)])
        entries, refused = kv_clean.receipt_table_clean(kv_clean.clean_rows(keys), self.t)
        return rc, out.getvalue(), [e[0] for e in entries], refused

    @staticmethod
    def ksha(res: dict) -> str:
        return kv_clean.parse_line(1, key_line(res)).key_sha256

    def test_members_are_backed_through_their_backed_group(self):
        lines = [group_result(), *(member_result(m) for m in MEMBERS)]
        rc, out, entries, refused = self.record(lines, lines)
        self.assertEqual(rc, 0, out)
        self.assertIn("recorded 3 receipt(s), refused 0", out)
        self.assertEqual(refused, [])
        self.assertEqual(sorted(entries), sorted(self.ksha(x) for x in lines), "the group and both members")
        summary = kv_clean.clean_summary(kv_clean.clean_rows(self.t / "receipt_keys.txt"), self.t)
        self.assertEqual(summary[("mi210", "rho_ok", "litmus")]["pass"], 3, "a backed member counts pass")

    def test_a_member_whose_group_has_no_receipt_is_refused(self):
        group, mem = group_result(), member_result(MEMBERS[0])
        rc, out, entries, refused = self.record([group, mem], [mem])
        self.assertEqual(rc, 0, out)
        self.assertEqual(entries, [])
        self.assertEqual(refused, [f"{TARGET} {MEMBERS[0]}: member of group {GROUP}, whose line is not backed"])
        summary = kv_clean.clean_summary(kv_clean.clean_rows(self.t / "receipt_keys.txt"), self.t)
        self.assertEqual(summary[("mi210", "frame_ok", "litmus")]["pass"], 0, "an unbacked member counts no pass")
        print("  [group line has no receipt] refused as expected")

    def test_a_member_its_groups_member_order_does_not_list_is_refused(self):
        # The group's backed line records the order [top]: mass is keyed a member of the group but no order the group
        # runs launches it, so it is refused; top is backed. Control: the same lines with no recorded order back both.
        group, top, mass = group_result(), member_result(MEMBERS[0]), member_result(MEMBERS[1])
        group["key"][kv.RECEIPT_KEY_GROUP_MEMBERS] = [MEMBERS[0]]
        rc, out, entries, refused = self.record([group, top, mass], [group, top, mass])
        self.assertEqual(rc, 0, out)
        self.assertEqual(sorted(entries), sorted(self.ksha(x) for x in (group, top)), "the group and top")
        self.assertEqual(refused, [f"{TARGET} {MEMBERS[1]}: member of group {GROUP}, whose backed member order(s) do "
                                   "not list it"])
        print("  [member not in the group's order] refused as expected")

    def test_a_member_whose_group_line_does_not_pass_is_refused(self):
        group, mem = group_result(), member_result(MEMBERS[0])
        group["obligations"]["read_ok"] = {"status": "fail", "cases": [], "why": "a byte outside the read set"}
        rc, out, entries, refused = self.record([group, mem], [group, mem])
        self.assertEqual(rc, 0, out)
        self.assertEqual(entries, [])
        self.assertIn(f"{TARGET} {MEMBERS[0]}: member of group {GROUP}, whose line is not backed", refused)
        print("  [group line does not pass] refused as expected")

    def test_a_member_whose_group_has_no_deployed_line_is_refused(self):
        mem = member_result(MEMBERS[0])
        rc, out, entries, refused = self.record([mem], [mem])
        self.assertEqual(rc, 0, out)
        self.assertEqual(entries, [])
        self.assertEqual(refused, [f"{TARGET} {MEMBERS[0]}: member of group {GROUP}, which has no deployed line"])
        print("  [group has no deployed line] refused as expected")

    def test_a_member_whose_group_is_a_member_is_refused(self):
        a, b = member_result(MEMBERS[0], group=MEMBERS[1]), member_result(MEMBERS[1], group=MEMBERS[0])
        rc, out, entries, refused = self.record([a, b], [a, b])
        self.assertEqual(rc, 0, out)
        self.assertEqual(entries, [], "two members naming each other back nothing")
        self.assertEqual(len(refused), 2, refused)
        self.assertTrue(all("whose line is not backed" in x for x in refused), refused)
        print("  [group is itself a member] refused as expected")

    def test_a_member_reporting_rho_ok_pass_is_refused(self):
        group, mem = group_result(), member_result(MEMBERS[0], rho="pass")
        rc, out, entries, _ = self.record([group, mem], [group, mem])
        self.assertEqual(rc, 1, out)
        self.assertIn("a launch-group member reports no rho_ok of its own", out)
        self.assertEqual(entries, [self.ksha(group)], "the group alone")
        print("  [member reports rho_ok pass] refused as expected")

    def test_a_non_member_with_rho_ok_not_applicable_is_refused(self):
        lone = member_result(MEMBERS[0], member=False)
        rc, out, entries, _ = self.record([lone], [lone])
        self.assertEqual(rc, 1, out)
        self.assertIn("obligations.rho_ok is `not_applicable` but the key is not a launch-group member's", out)
        self.assertEqual(entries, [])
        # A sealed receipt planted straight into the evidence tree is still no backing.
        r = kv.seal_receipt({**kv.result_receipt(line_of(lone), "ab" * 32)[0]})
        row = kv_clean.parse_line(1, key_line(lone))
        self.assertTrue(any("not a launch-group member's" in x for x in kv_clean.clean_receipt_gaps(r, row)))
        print("  [non-member rho_ok not_applicable] refused as expected")

    def test_a_member_whose_frame_ok_fails_is_refused(self):
        group, mem = group_result(), member_result(MEMBERS[0])
        mem["obligations"]["frame_ok"] = {"status": "fail", "cases": [], "why": "a write outside the frame"}
        rc, out, entries, refused = self.record([group, mem], [group, mem])
        self.assertEqual(rc, 0, out)
        self.assertEqual(entries, [self.ksha(group)], "the group alone")
        self.assertEqual(refused, [f"{TARGET} {MEMBERS[0]}: frame_ok is `fail`, not `pass`"])
        print("  [member frame_ok fails] refused as expected")

    def test_a_member_with_an_arm_not_passing_is_refused(self):
        group = group_result()
        line = with_arms(line_of(member_result(MEMBERS[0])), {"controls": "no_result"})
        mem = json.loads(line[len(kv.RESULT_PREFIX):])
        rc, out, entries, refused = self.record([group, mem], [group, mem])
        self.assertEqual(rc, 0, out)
        self.assertEqual(entries, [self.ksha(group)])
        self.assertTrue(any("arm controls is 'no_result'" in x for x in refused), refused)
        print("  [member arm controls no_result] refused as expected")

    def test_an_entry_in_two_groups_has_two_lines_receipts_and_entries(self):
        group2 = group_result()
        group2["entry"] = group2["key"]["entry"] = GROUP2 = "rule_pick_select_k8"
        group2["key"]["code_sha256"] = "ee" * 32
        mem1, mem2 = member_result(MEMBERS[0]), member_result(MEMBERS[0], group=GROUP2)
        lone = member_result(MEMBERS[1])
        lines = [group_result(), group2, mem1, mem2, lone]
        rc, out, entries, refused = self.record(lines, lines)
        self.assertEqual(rc, 0, out)
        self.assertIn("recorded 5 receipt(s), refused 0", out)
        self.assertEqual(refused, [])
        self.assertEqual(sorted(entries), sorted(self.ksha(x) for x in lines), "both of the entry's member lines")
        rows = kv_clean.clean_rows(self.t / "receipt_keys.txt")
        paths = {(r.entry, r.group): kv_clean.clean_receipt_path(self.t, r).name for r in rows}
        self.assertEqual(paths, {(GROUP, ""): f"{GROUP}.litmus", (GROUP2, ""): f"{GROUP2}.litmus",
                                 (MEMBERS[0], GROUP): f"{MEMBERS[0]}@{GROUP}.litmus",
                                 (MEMBERS[0], GROUP2): f"{MEMBERS[0]}@{GROUP2}.litmus",
                                 (MEMBERS[1], GROUP): f"{MEMBERS[1]}.litmus"},
                         "a one-group entry keeps its plain path; a two-group entry's members name their group")
        for p in paths.values():
            self.assertTrue((self.t / "evidence" / "clean" / TARGET.replace(":", "-") / p).is_file(), p)
        self.assertEqual(kv_clean.clean_check(rows, self.t, True), [])
        # A receipt left at the plain path of a now two-group entry is misplaced, by name.
        d = self.t / "evidence" / "clean" / TARGET.replace(":", "-")
        (d / f"{MEMBERS[0]}@{GROUP}.litmus").rename(d / f"{MEMBERS[0]}.litmus")
        errs = kv_clean.clean_check(rows, self.t, True)
        self.assertTrue(any(f"belongs at evidence/clean/{d.name}/{MEMBERS[0]}@{GROUP}.litmus" in e for e in errs),
                        errs)
        print("  [plain path of a two-group entry] refused as expected")

    def test_a_judging_entry_with_two_member_orders_has_two_lines_and_receipts(self):
        # A MoE sum judges each call variant under its own line (group_members: that variant's launch order); boot
        # follows one backed judging line's order per run, so both lines are deployed, recorded and tabled, each
        # receipt at a path naming its order, and a member is backed through either.
        orders = (list(MEMBERS), [MEMBERS[1], MEMBERS[0]])
        judges = []
        for order in orders:
            g = group_result()
            g["key"][kv.RECEIPT_KEY_GROUP_MEMBERS] = order
            judges.append(g)
        mem = member_result(MEMBERS[0])
        lines = [*judges, mem]
        rc, out, entries, refused = self.record(lines, lines)
        self.assertEqual(rc, 0, out)
        self.assertIn("recorded 3 receipt(s), refused 0", out)
        self.assertEqual(refused, [])
        self.assertEqual(sorted(entries), sorted(self.ksha(x) for x in lines))
        rows = kv_clean.clean_rows(self.t / "receipt_keys.txt")
        names = sorted(kv_clean.clean_receipt_path(self.t, r).name for r in rows if r.entry == GROUP)
        self.assertEqual(len(names), 2, names)
        self.assertTrue(all(n.startswith(f"{GROUP}~") and n.endswith(".litmus") for n in names), names)
        self.assertEqual(kv_clean.clean_receipt_path(self.t, next(r for r in rows if r.entry == MEMBERS[0])).name,
                         f"{MEMBERS[0]}.litmus", "a member with one line keeps its plain path")
        self.assertEqual(kv_clean.clean_check(rows, self.t, True), [])
        # Control: the same member order keyed twice with two different keys is refused by name.
        other = json.loads(json.dumps(judges[0]))
        other["key"]["code_sha256"] = "ee" * 32
        keys = self.t / "receipt_keys.txt"
        keys.write_text(f"{key_line(judges[0])}\n{key_line(other)}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, f"{GROUP} is keyed again with members"):
            kv_clean.clean_rows(keys)
        print("  [one judging entry, one member order keyed twice] refused as expected")

    def test_one_entry_keyed_twice_in_one_group_is_refused(self):
        mem, other = member_result(MEMBERS[0]), member_result(MEMBERS[0])
        other["key"]["code_sha256"] = "ee" * 32
        keys = self.t / "receipt_keys.txt"
        keys.write_text(f"{key_line(group_result())}\n{key_line(mem)}\n{key_line(other)}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, f"{MEMBERS[0]} is keyed again in group {GROUP}"):
            kv_clean.clean_rows(keys)
        print("  [one (entry, group) keyed twice] refused as expected")


if __name__ == "__main__":
    unittest.main()
