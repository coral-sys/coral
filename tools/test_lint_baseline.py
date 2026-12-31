#!/usr/bin/env python3
"""Controls for tools/lint_baseline.py: main's own whole-tree lint findings, a generated table that may only shrink.
Run: python3 coral/tools/test_lint_baseline.py"""
from __future__ import annotations

import collections
import contextlib
import datetime as dt
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cap_delta as cd  # noqa: E402
import lint_baseline as lb  # noqa: E402

F1 = "error[one-name-one-type]: std/kernels/manifest/x/src/a.rs:12:5: `pub struct CommId` is also defined in core/y/src/b.rs:40"
K1 = "error[one-name-one-type]: std/kernels/manifest/x/src/a.rs:N:N: `pub struct CommId` is also defined in core/y/src/b.rs:N"
F2 = "error[choose]: std/kernels/manifest/footprint/src/c.rs:3:1: choose| outside a proof"


BEFORE = dt.datetime.fromisoformat(lb.BL_FRI) - dt.timedelta(minutes=1)
AFTER = dt.datetime.fromisoformat(lb.BL_FRI) + dt.timedelta(minutes=1)


class _Clock:
    """lint_baseline's `dt` module with the clock fixed at `now`."""

    def __init__(self, now: dt.datetime):
        self.datetime = type("datetime", (dt.datetime,), {"now": staticmethod(lambda tz=None: now)})
        self.timezone = dt.timezone


def table(*keys: str) -> str:
    return lb.bl_render([lb.bl_key(k) for k in keys])


class Keys(unittest.TestCase):
    def test_line_and_quoted_locations_read_as_n(self):
        self.assertEqual(lb.bl_key(F1), K1)
        self.assertEqual(lb.bl_key(F1.replace(":12:5:", ":99:1:").replace("b.rs:40", "b.rs:41")), K1)  # a moved finding

    def test_the_json_form_has_the_text_forms_key(self):
        d = {"level": "deny", "rule": "one-name-one-type", "file": "std/kernels/manifest/x/src/a.rs", "line": 12, "col": 5,
             "message": "`pub struct CommId` is also defined in core/y/src/b.rs:40"}
        self.assertEqual(lb.bl_key_of(d), K1)

    def test_another_message_is_another_key(self):
        self.assertNotEqual(lb.bl_key(F1), lb.bl_key(F1.replace("CommId", "Phase")))


class Drop(unittest.TestCase):
    def test_each_row_excuses_one_finding(self):
        t = collections.Counter([lb.bl_key(F1)])
        kept, n = lb.bl_drop([F1, F1.replace(":12:", ":80:"), F2], lb.bl_key, t)
        self.assertEqual(n, 1)
        self.assertEqual(kept, [F1.replace(":12:", ":80:"), F2])  # a second copy of a listed finding is new

    def test_no_table_excuses_nothing(self):
        kept, n = lb.bl_drop([F1], lb.bl_key, collections.Counter())
        self.assertEqual((kept, n), ([F1], 0))


class Shrink(unittest.TestCase):
    def test_an_added_row_is_refused_and_a_removed_one_passes(self):
        base = table(F1, F2)
        self.assertEqual(lb.bl_added_rows(table(F1), base), [])
        self.assertEqual(lb.bl_added_rows(table(F1, F2, F2), base), [lb.bl_key(F2)])
        self.assertEqual(lb.bl_added_rows(table(F1, F1.replace("CommId", "Read")), base),
                         [lb.bl_key(F1.replace("CommId", "Read"))])

    def test_check_reads_the_base_from_git(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            (ws / "tools").mkdir()
            git = ["git", "-C", d]
            subprocess.run(git + ["init", "-q"], check=True)
            subprocess.run(git + ["config", "user.email", "t@t"], check=True)
            subprocess.run(git + ["config", "user.name", "t"], check=True)
            (ws / lb.BL_TABLE_REL).write_text(table(F1))
            subprocess.run(git + ["add", "-A"], check=True)
            subprocess.run(git + ["commit", "-qm", "base"], check=True)
            self.assertEqual(lb.bl_check(ws, "HEAD"), [])
            (ws / lb.BL_TABLE_REL).write_text(table(F1, F2))
            errs = lb.bl_check(ws, "HEAD")
            self.assertEqual(len(errs), 1, errs)
            self.assertIn("adds a row or raises a ceiling over its base HEAD", errs[0])
            (ws / lb.BL_TABLE_REL).write_text(table())
            self.assertEqual(lb.bl_check(ws, "HEAD"), [])

    def test_a_malformed_row_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            (ws / "tools").mkdir()
            (ws / lb.BL_TABLE_REL).write_text(table(F1) + "error[x]: a.rs:3:1: a line number, not N\n")
            errs = lb.bl_check(ws)
            self.assertTrue(errs and "row" in errs[0], errs)

    def test_generate_keeps_only_rows_still_on_the_tree_and_never_adds(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            (ws / "tools").mkdir()
            (ws / lb.BL_TABLE_REL).write_text(table(F1, F2))
            out = lb.bl_generate(ws, False, collections.Counter([lb.bl_key(F2), lb.bl_key(F1.replace("CommId", "New"))]))
            self.assertEqual(lb.bl_parse(out)[0], [lb.bl_key(F2)])  # F1 fixed: dropped; the new finding: never added
            with self.assertRaises(SystemExit):
                lb.bl_generate(ws, True, collections.Counter([lb.bl_key(F1)]))  # --seed only creates the table

    def test_seed_names_one_owner_and_due_time_per_path_group(self):
        with tempfile.TemporaryDirectory() as d:
            out = lb.bl_generate(Path(d), True, collections.Counter([lb.bl_key(F1), lb.bl_key(F2)]))
            self.assertEqual(lb.bl_parse(out), (sorted([lb.bl_key(F1), lb.bl_key(F2)]), []))
            self.assertIn(f"#   std/kernels/manifest/: v3-std-proofs, due {lb.BL_FRI}\n", out)
            self.assertEqual(lb.bl_owner_counts(lb.bl_parse(out)[0], BEFORE),
                             [f"lint_baseline: std/kernels/manifest/: v3-std-proofs, due {lb.BL_FRI}, 2 row(s)"])

    def test_a_group_past_due_is_warned_and_one_before_is_not(self):
        rows = [lb.bl_key(F1), lb.bl_key(F2), "error[choose]: tools/x.py:N:N: choose|"]
        self.assertFalse([x for x in lb.bl_owner_counts(rows, BEFORE) if "warning" in x])  # control: not yet due
        warns = [x for x in lb.bl_owner_counts(rows, AFTER) if "warning" in x]
        self.assertEqual(warns, [f"lint_baseline: warning: 2 row(s) under std/kernels/manifest/ past due {lb.BL_FRI} "
                                 "(owner v3-std-proofs)",
                                 f"lint_baseline: warning: 1 row(s) under tools/ past due {lb.BL_FRI} (owner v3-velocity)"])

    def test_past_due_never_fails_check(self):  # a warning, not a failure: exit 0 with an overdue, well-formed table
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            (ws / "tools").mkdir()
            (ws / lb.BL_TABLE_REL).write_text(table(F1))
            real, lb.dt = lb.dt, _Clock(AFTER)
            try:
                self.assertEqual(lb.bl_main(["check", "--workspace", d]), 0)
            finally:
                lb.dt = real

    def test_the_first_matching_path_names_the_owner(self):
        owner = lambda path: lb.bl_owner_group(f"error[x]: {path}:N:N: m")[1]
        self.assertEqual(owner("std/drivers/cuda/src/a.rs"), "v3-boot-tcb")
        self.assertEqual(owner("std/kernels/manifest/src/a.rs"), "v3-std-proofs")
        self.assertEqual(owner("tools/cli/src/a.rs"), "v3-velocity")
        # control: a broader path listed first would take the row
        real = lb.BL_OWNERS
        self.addCleanup(setattr, lb, "BL_OWNERS", real)
        lb.BL_OWNERS = (("std/", "broad", lb.BL_FRI), *real)
        self.assertEqual(owner("std/drivers/cuda/src/a.rs"), "broad")
        lb.BL_OWNERS = real
        self.assertEqual(owner("other/a.rs"), "v3-std-proofs")

    def test_a_row_no_finding_matches_is_stale(self):  # a fixed finding: the table must shrink
        t = collections.Counter([lb.bl_key(F1), lb.bl_key(F2)])
        self.assertEqual(lb.bl_stale(t, collections.Counter([lb.bl_key(F2)])), [lb.bl_key(F1)])
        self.assertEqual(lb.bl_stale(t, t), [])


class ThisTree(unittest.TestCase):
    def test_the_checked_in_table_is_well_formed(self):
        if not lb.BL_TABLE.exists():
            self.skipTest("no table in this tree")
        text = lb.BL_TABLE.read_text()
        rows, bad = lb.bl_parse(text)
        self.assertEqual(bad, [])
        self.assertEqual(text, lb.bl_render(rows), "the table is not in generated form (sorted, header): regenerate it")

    def test_this_tree_only_removes_rows(self):
        base = subprocess.run(["git", "-C", str(HERE), "merge-base", "HEAD", "origin/main"], capture_output=True,
                              text=True).stdout.strip()
        if not base:
            self.skipTest("no origin/main to compare with (lint.sh's ast gate checks it against the PR base)")
        self.assertEqual(lb.bl_check(HERE.parent, base), [])


class Generate(unittest.TestCase):
    def test_current_passes_only_valid_run_options(self):  # else `generate` could die on an option of run() that Popen does not take
        import inspect
        popen = inspect.signature(subprocess.Popen.__init__)
        calls = []

        def run(args, *, capture_output=False, text=False, check=False, **kw):
            popen.bind(None, args, **kw)  # TypeError on an option Popen does not take
            calls.append(args)
            out = "VERUS_LINT_AST=/bin/vla\n" if len(calls) == 1 else '[{"level": "deny", "message": "x"}]'
            return subprocess.CompletedProcess(args, 0, out, "")

        real, lb.subprocess.run = lb.subprocess.run, run
        real_key, lb.bl_key_of = lb.bl_key_of, lambda d: d["message"]
        try:
            self.assertEqual(lb.bl_current(Path("/ws")), collections.Counter(["x"]))
        finally:
            lb.subprocess.run, lb.bl_key_of = real, real_key
        self.assertEqual([a[0] for a in calls], ["bash", "/bin/vla"])


def size(n: int, path: str = "engines/x/src/a.rs", ceiling: bool = False) -> str:
    """A size finding key (`ceiling`: its table row form)."""
    return f"error[size]: {path}: file has {'at most ' if ceiling else ''}{n} lines (cap 1500)"


def main_ok(rows: list[str], found: list[str]) -> bool:
    """The main watcher's verdict on the table (cap_delta.main without a base): every finding listed, no row stale."""
    t = collections.Counter(rows)
    kept, _ = lb.bl_drop(found, lambda k: k, t)
    return not kept and not lb.bl_stale(t, collections.Counter(found))


def merged(base: str, ours: str, theirs: str) -> tuple[int, str]:
    """git merge-file of two edits of one text: (conflict count, merged text)."""
    with tempfile.TemporaryDirectory() as d:
        paths = []
        for name, text in (("ours", ours), ("base", base), ("theirs", theirs)):
            (Path(d) / name).write_text(text)
            paths.append(str(Path(d) / name))
        p = subprocess.run(["git", "merge-file", "-p", *paths], capture_output=True, text=True)
        return p.returncode, p.stdout


class SizeCeiling(unittest.TestCase):
    """A size row is keyed by rule and path, and its count is a ceiling: the finding is listed while its count is at
    most the ceiling. Each check has a negative control."""
    ROW = size(3614, ceiling=True)

    def test_two_changes_to_one_over_cap_file_leave_main_passing_in_either_order(self):
        # Base 3614 lines. A drops 10 lines and regenerates (ceiling 3604); B drops 5 and leaves the table alone. Each
        # PR passes alone; either order lands 3599 lines with the tables merged: listed, nothing stale. With counts
        # as exact keys, whichever landed second would leave main with a count no row names.
        base = b_table = lb.bl_render([self.ROW])
        a_table = lb.bl_render([size(3604, ceiling=True)])
        self.assertEqual(lb.bl_added_rows(a_table, base), [])
        self.assertEqual(lb.bl_added_rows(b_table, base), [])
        self.assertTrue(main_ok(lb.bl_parse(a_table)[0], [size(3604)]))
        self.assertTrue(main_ok(lb.bl_parse(b_table)[0], [size(3609)]))
        for first, second in ((a_table, b_table), (b_table, a_table)):
            rc, landed = merged(base, first, second)
            self.assertEqual(rc, 0, landed)
            self.assertTrue(main_ok(lb.bl_parse(landed)[0], [size(3599)]))

    def test_a_shrink_needs_no_table_edit(self):
        self.assertTrue(main_ok([self.ROW], [size(3500)]))
        self.assertTrue(main_ok([self.ROW], [size(3614)]))

    def test_growth_past_the_ceiling_fails(self):  # negative control
        self.assertEqual(lb.bl_drop([size(3615)], lambda k: k, collections.Counter([self.ROW]))[0], [size(3615)])
        self.assertFalse(main_ok([self.ROW], [size(3615)]))

    def test_another_path_or_rule_is_not_listed(self):  # negative control: the row is keyed by rule and path
        self.assertFalse(main_ok([self.ROW], [size(10, path="engines/x/src/b.rs")]))
        self.assertFalse(main_ok([self.ROW], [size(10).replace("[size]", "[size-core-spec]")]))

    def test_a_file_under_its_cap_or_gone_makes_its_row_stale(self):
        self.assertEqual(lb.bl_stale(collections.Counter([self.ROW]), collections.Counter()), [self.ROW])
        self.assertEqual(lb.bl_stale(collections.Counter([self.ROW]), collections.Counter([size(10, "b.rs")])),
                         [self.ROW])
        self.assertEqual(lb.bl_stale(collections.Counter([self.ROW]), collections.Counter([size(3000)])), [])  # control

    def test_one_row_lists_one_finding(self):  # negative control: two findings of one path need two rows
        kept, n = lb.bl_drop([size(3000), size(3000)], lambda k: k, collections.Counter([self.ROW]))
        self.assertEqual((kept, n), ([size(3000)], 1))

    def test_a_row_without_at_most_reads_as_the_same_ceiling(self):
        self.assertTrue(main_ok([size(3614)], [size(3600)]))
        self.assertEqual(lb.bl_added_rows(lb.bl_render([self.ROW]), lb.bl_render([size(3614)])), [])

    def test_a_change_may_lower_or_drop_a_ceiling(self):
        base = lb.bl_render([self.ROW])
        self.assertEqual(lb.bl_added_rows(lb.bl_render([size(3500, ceiling=True)]), base), [])
        self.assertEqual(lb.bl_added_rows(lb.bl_render([]), base), [])

    def test_raising_a_ceiling_or_adding_a_size_row_fails(self):  # negative controls
        base = lb.bl_render([self.ROW])
        up = size(3700, ceiling=True)
        self.assertEqual(lb.bl_added_rows(lb.bl_render([up]), base), [up])
        other = size(3000, path="engines/x/src/b.rs", ceiling=True)
        self.assertEqual(lb.bl_added_rows(lb.bl_render([self.ROW, other]), base), [other])
        second = size(3000, ceiling=True)
        self.assertEqual(lb.bl_added_rows(lb.bl_render([self.ROW, second]), base), [second])

    def test_generate_writes_the_current_count_as_the_ceiling(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            (ws / "tools").mkdir()
            (ws / lb.BL_TABLE_REL).write_text(lb.bl_render([self.ROW]))
            out = lb.bl_generate(ws, False, collections.Counter([size(3500)]))
            self.assertEqual(lb.bl_parse(out)[0], [size(3500, ceiling=True)])
            out = lb.bl_generate(ws, False, collections.Counter([size(3700)]))  # control: growth is never listed
            self.assertEqual(lb.bl_parse(out)[0], [])

    def test_check_refuses_a_raised_ceiling_against_the_base_in_git(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d) / "coral"
            (ws / "tools").mkdir(parents=True)
            run = lambda *a: subprocess.run(["git", "-C", str(ws), *a], check=True, capture_output=True)
            run("init", "-q")
            run("config", "user.email", "t@t")
            run("config", "user.name", "t")
            (ws / lb.BL_TABLE_REL).write_text(lb.bl_render([self.ROW]))
            run("add", "-A")
            run("commit", "-qm", "base")
            (ws / lb.BL_TABLE_REL).write_text(lb.bl_render([size(3600, ceiling=True)]))
            self.assertEqual(lb.bl_check(ws, "HEAD"), [])
            (ws / lb.BL_TABLE_REL).write_text(lb.bl_render([size(3615, ceiling=True)]))  # negative control
            self.assertEqual(len(lb.bl_check(ws, "HEAD")), 1)


class Header(unittest.TestCase):
    """The header holds no counts, so two changes that each drop a different row merge cleanly."""

    def test_two_branches_dropping_different_rows_merge_cleanly(self):
        rows = [lb.bl_key(F1), lb.bl_key(F2), size(3614, ceiling=True), "error[choose]: tools/x.py:N:N: choose|"]
        base = lb.bl_render(rows)
        # sorted: F2, tools/x, F1, size; one branch drops F2, the other the size row (rows apart, as in a real table)
        drop = lambda r: lb.bl_render([k for k in rows if k != r])
        rc, out = merged(base, drop(rows[1]), drop(rows[2]))
        self.assertEqual(rc, 0, out)
        self.assertEqual(out, lb.bl_render([rows[0], rows[3]]))

    def test_the_same_row_dropped_and_kept_beside_an_edit_is_a_control(self):  # negative control: merge-file works
        rows = [lb.bl_key(F1), lb.bl_key(F2)]
        rc, _ = merged(lb.bl_render(rows), lb.bl_render([rows[0], size(1, ceiling=True)]),
                       lb.bl_render([rows[0], size(2, ceiling=True)]))
        self.assertNotEqual(rc, 0)


# A crate split: engines/clean/lower/src/catalog.rs moves to the new crate coral-clean-lower-core.
OLD, NEW = "engines/clean/lower/src/catalog.rs", "engines/clean/lower-core/src/catalog.rs"
PLAN = "core/runtime/plan/src/graph_exec/lowering.rs"


def finding(rule: str, file: str, message: str, line: int = 7) -> dict:
    return {"level": "deny", "rule": rule, "file": file, "line": line, "col": 1, "message": message}


def catalog_findings(path: str, crate: str) -> list[dict]:
    """main's 3 excused findings with catalog.rs at `path` in crate `crate`."""
    return [finding("no-nested-vec", path, "`Vec<Vec<_>>` in type alias `Size`"),
            finding("one-name-one-type", path, "`pub struct KernelEntry` is also defined in coral-runtime-plan"),
            finding("one-name-one-type", PLAN, f"`pub struct KernelEntry` is also defined in {crate}")]


BASE_FINDINGS = catalog_findings(OLD, "coral-clean-lower")
MOVED_FINDINGS = catalog_findings(NEW, "coral-clean-lower-core")


class Moves(unittest.TestCase):
    """A change that moves a file keeps its excused findings excused (the same rule, the same count, a message that
    differs only by the path and crate mapping); a new finding beside a move, or a message changed otherwise, is new;
    a change with no move is judged exactly as before."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="test-bl-moves-")
        self.repo = Path(self.tmp.name)
        self.ws = self.repo / "coral"  # a workspace below the repository top, as in llm-eq
        for rel, text in {
            "engines/clean/lower/Cargo.toml": '[package]\nname = "coral-clean-lower"\n',
            "engines/clean/lower/src/lib.rs": "pub mod catalog;\n",
            OLD: "pub type Size = Vec<Vec<usize>>;\npub struct KernelEntry;\n" + "// catalog\n" * 20,
            "core/runtime/plan/Cargo.toml": '[package]\nname = "coral-runtime-plan"\n',
            PLAN: "pub struct KernelEntry;\n",
            "verus-lint.toml": "",
        }.items():
            self.write(rel, text)
        (self.ws / "tools").mkdir()
        (self.ws / lb.BL_TABLE_REL).write_text(lb.bl_render([lb.bl_key_of(d) for d in BASE_FINDINGS]))
        self.git("init", "-q")
        self.base = self.commit("base")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write(self, rel: str, text: str) -> None:
        p = self.ws / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                              capture_output=True, text=True, check=True).stdout.strip()

    def commit(self, msg: str) -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", msg)
        return self.git("rev-parse", "HEAD")

    def split(self) -> None:
        """The pull request: catalog.rs moves, unchanged, into the new crate coral-clean-lower-core."""
        self.write("engines/clean/lower-core/Cargo.toml", '[package]\nname = "coral-clean-lower-core"\n')
        (self.ws / NEW).parent.mkdir(parents=True)
        (self.ws / OLD).rename(self.ws / NEW)
        self.commit("split")

    def ren(self):
        return cd.renames(self.ws, self.base)

    def test_renames_reads_paths_and_crates_from_the_merge_base(self):
        self.split()
        self.assertEqual(self.ren(), ({OLD: NEW}, {"coral-clean-lower": ["coral-clean-lower-core"]}))
        self.assertEqual(cd.renames(self.ws, ""), ({}, {}))

    def test_a_move_keeps_excused_findings_excused_before_merge(self):
        self.split()
        kept, notes = cd.only_new(MOVED_FINDINGS, BASE_FINDINGS, self.ren())
        self.assertEqual(kept, [], notes)
        self.assertTrue(any("moved with a file this change renames" for n in notes), notes)
        kept, _ = cd.only_new(MOVED_FINDINGS, BASE_FINDINGS)  # control: without the renames all 3 are new
        self.assertEqual(kept, MOVED_FINDINGS)

    def test_the_table_follows_the_move_through_generate_and_check(self):
        self.split()
        found = collections.Counter(lb.bl_key_of(d) for d in MOVED_FINDINGS)
        out = lb.bl_generate(self.ws, False, found, self.ren())
        self.assertEqual(sorted(lb.bl_parse(out)[0]), sorted(found.elements()))
        self.assertEqual(lb.bl_parse(lb.bl_generate(self.ws, False, found))[0], [])  # control: without the renames all 3 are dropped
        (self.ws / lb.BL_TABLE_REL).write_text(out)
        self.commit("regenerate")
        self.assertEqual(lb.bl_check(self.ws, self.base), [])
        self.assertEqual(len(lb.bl_added_rows(out, lb.bl_base_text(self.ws, self.base))), 3)  # control: no renames

    def test_a_move_plus_a_new_finding_still_fails(self):  # negative controls
        self.split()
        new = [finding("no-nested-vec", NEW, "`Vec<Vec<_>>` in type alias `Other`"),  # another message
               finding("one-name-one-type", NEW, "`pub struct KernelEntry` is also defined in coral-runtime-foo"),
               finding("choose", NEW, "`Vec<Vec<_>>` in type alias `Size`"),  # another rule, same message
               finding("no-nested-vec", NEW, "`Vec<Vec<_>>` in type alias `Size`", line=40)]  # a second copy
        kept, _ = cd.only_new(MOVED_FINDINGS + new, BASE_FINDINGS, self.ren())
        self.assertEqual(kept, new)
        found = collections.Counter(lb.bl_key_of(d) for d in MOVED_FINDINGS + new)
        out = lb.bl_generate(self.ws, False, found, self.ren())
        self.assertEqual(sorted(lb.bl_parse(out)[0]), sorted(lb.bl_key_of(d) for d in MOVED_FINDINGS))
        # A head table that adds a row for the new finding is refused even beside the move.
        extra = lb.bl_key_of(new[0])
        self.assertEqual(lb.bl_added_rows(lb.bl_render(lb.bl_parse(out)[0] + [extra]),
                                          lb.bl_base_text(self.ws, self.base), self.ren()), [extra])

    def test_a_crate_name_is_mapped_only_as_a_whole_name(self):  # negative control
        self.split()
        base = [finding("one-name-one-type", PLAN, "`pub struct K` is also defined in coral-clean-lower-x")]
        head = [finding("one-name-one-type", PLAN, "`pub struct K` is also defined in coral-clean-lower-core-x")]
        self.assertEqual(cd.only_new(head, base, self.ren())[0], head)

    def test_a_moved_size_row_keeps_its_ceiling(self):
        self.split()
        row = f"error[size]: {OLD}: file has at most 40 lines (cap 30)"
        ren = self.ren()
        self.assertEqual(lb.bl_match_moved([f"error[size]: {NEW}: file has 38 lines (cap 30)"],
                                           collections.Counter([row]), ren)[0], [row])
        self.assertEqual(lb.bl_match_moved([f"error[size]: {NEW}: file has 41 lines (cap 30)"],  # control: grew
                                           collections.Counter([row]), ren)[0], [None])
        self.assertEqual(lb.bl_added_rows(f"error[size]: {NEW}: file has at most 45 lines (cap 30)\n", row + "\n",
                                          ren), [f"error[size]: {NEW}: file has at most 45 lines (cap 30)"])

    def test_a_change_with_no_move_is_unchanged(self):
        self.write(OLD, (self.ws / OLD).read_text() + "// edit\n")
        self.commit("edit")
        self.assertEqual(self.ren(), ({}, {}))
        head = BASE_FINDINGS + [finding("no-nested-vec", OLD, "`Vec<Vec<_>>` in type alias `Other`")]
        self.assertEqual(cd.only_new(head, BASE_FINDINGS, self.ren()), cd.only_new(head, BASE_FINDINGS))
        self.assertEqual(cd.only_new(head, BASE_FINDINGS)[0], head[3:])

    def gate(self, head: list[dict]) -> tuple[int, str]:
        """cap_delta.main on the pull request (base: the base commit), verus-lint replaced by the given findings on
        the head and BASE_FINDINGS on the base."""
        def run_vla(vla, config, ws, rules, extra=()):
            return 1, (head if Path(ws) == self.ws else BASE_FINDINGS), ""
        out = io.StringIO()
        sizes = {"non_test": 0, "total": 0}
        with mock.patch.object(cd, "run_vla", run_vla), mock.patch.object(cd, "tcb_counts", lambda *a: (sizes, "")), \
                mock.patch.object(cd, "load_generated_refresh", lambda: mock.Mock()), \
                mock.patch.object(cd, "hand_changes", lambda *a: 0), \
                mock.patch.dict(os.environ, {cd.NEW_ONLY_ENV: "1"}), contextlib.redirect_stdout(out):
            rc = cd.main(["--vla", "vla", "--workspace", str(self.ws), "--base", self.base])
        return rc, out.getvalue()

    def test_the_gate_names_the_regenerate_command_then_passes(self):
        self.split()
        rc, out = self.gate(MOVED_FINDINGS)
        self.assertEqual(rc, 1, out)  # the table must follow the move, or main fails after the merge
        self.assertEqual(out.count("row moved with a file this change renames"), 3, out)
        self.assertIn(f"generate --base {self.base}", out)
        self.assertNotRegex(out, r"(?m)^error\[(no-nested-vec|one-name-one-type)\]")  # not also reported as new
        found = collections.Counter(lb.bl_key_of(d) for d in MOVED_FINDINGS)
        (self.ws / lb.BL_TABLE_REL).write_text(lb.bl_generate(self.ws, False, found, self.ren()))
        self.commit("regenerate")
        rc, out = self.gate(MOVED_FINDINGS)
        self.assertEqual(rc, 0, out)
        rc, out = self.gate(MOVED_FINDINGS + [finding("no-nested-vec", NEW, "`Vec<Vec<_>>` in type alias `T`")])
        self.assertEqual(rc, 1, out)  # negative control: a new finding beside the move
        self.assertRegex(out, r"(?m)^error\[no-nested-vec\]: " + re.escape(NEW) + ".*`T`")


if __name__ == "__main__":
    unittest.main(verbosity=2)
