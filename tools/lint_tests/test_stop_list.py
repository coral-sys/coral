"""Lint controls: classes StopList, StopListKinds, StopListGit, StopListDay0 (run by tools/test_lint.py; shared harness in
lint_harness.py).

tools/stop_list.py (lint.sh gate stoplist) refuses a change that adds a stop-list form: (a) a variant of a watched
closed enum (found by name wherever it is defined, so a move is free), (b) a per-kind `calls_<kind>_held` retire
clause, (c) a world-1-only specialization in a theorem/proof file, (d) a per-family boot reader file item_<name>.rs,
(e)-(j) a Day-0 anti-copy form over its file's base count (class StopListDay0), and (k), (l) a closed list of model
kinds or one more group mark in shared code (class StopListKinds). Each planted control must be
refused for its reason; the passing controls keep an existing occurrence untouched, move one, or carry the
`stop-list-ok:` body line. StopList and StopListDay0 judge in-memory changes (no git, no lint tool); StopListGit runs
the gate's main() on a real git repository.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from lint_harness import HERE, WS


def stop_list():
    """tools/stop_list.py as a module, loaded once. Loaded here, not at module level, so that test_lint.py's plan()
    pins an edit of it to the tests that call this."""
    if "coral_stop_list" not in sys.modules:
        spec = importlib.util.spec_from_file_location("coral_stop_list", HERE / "stop_list.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["coral_stop_list"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["coral_stop_list"]


# Fixture paths sit under a root the workspace does not have (fx/), and the boot directory is built from parts, so no
# literal here names a real file or crate: test_lint.py's anchor_sites() would make such a file select this suite.
LIST = "tools/stop_list_enums.txt"  # stop_list.LIST_REL (test_the_real_list_is_current checks it)
BOOT = "/".join(("runtime", "plugin", "src"))  # where (d) looks for item_ files
ENUM = "fx/kinds/src/fam.rs"
RUNNER = "fx/runner/src/retire.rs"
PROOF = "fx/iface/src/mesh.rs"
PROOF2 = "fx/iface/src/other.rs"
EXEC = "fx/backend/src/lib.rs"  # no verus!: not a theorem/proof file
ITEMS = f"{BOOT}/item_rows.rs"
SIGNED = "Adds a kind.\n\nstop-list-ok: Core lead, the generic reader lands next week (tracked in #1)\n"

BASE = {
    LIST: "# watched\nPlantedFam\n",
    ENUM: "pub enum PlantedFam {\n    A,\n    B(u8),\n}\n",
    RUNNER: "verus! {\npub open spec fn calls_staged_held(n: nat) -> bool { true }\n"
            "pub open spec fn calls_synced_held(n: nat) -> bool { true }\n}\n",
    PROOF: "verus! {\n/// vacuous at world 1.\nproof fn p(world: nat) requires world == 1 {}\n}\n",
    PROOF2: "verus! {\nproof fn q() {}\n}\n",
    EXEC: "pub fn f(world: u32) -> bool { world == 1 }\n",
    ITEMS: "pub fn rows() {}\n",
}


class Fake:
    """A change from two {path: text} sides, as stop_list.judge reads one (stop_list.Change); renames are (old, new)
    pairs."""

    def __init__(self, head: dict[str, str], base: dict[str, str] | None = None,
                 renames: tuple[tuple[str, str], ...] = ()):
        self.b, self.h = dict(BASE if base is None else base), head
        moved = {o for o, _ in renames} | {n for _, n in renames}
        entry = stop_list().Entry
        self.entries = [entry("R", n, o) for o, n in renames]
        for p in sorted(set(self.b) | set(self.h)):
            if p in moved or self.b.get(p) == self.h.get(p):
                continue
            self.entries.append(entry("A" if p not in self.b else "D" if p not in self.h else "M", p))

    def read(self, side, path):
        return (self.b if side == "base" else self.h).get(path)

    def base_names(self, keys):
        return {k for k in keys if any(k in t for p, t in self.b.items() if p.endswith(".rs"))}

    def base_items(self):
        return {m.group(1) for p in self.b if (m := stop_list().ITEM.match(p))}

    def grep(self, side, pattern):
        r = re.compile(pattern.replace("[[:space:]]", r"\s"))
        return sorted(p for p, t in (self.b if side == "base" else self.h).items() if p.endswith(".rs") and r.search(t))

    def enum_defs(self, side, names):
        return stop_list().defs_in(self.b if side == "base" else self.h, names)


def head_with(**changes: str | None) -> dict[str, str]:
    """BASE with each path (keyword: a key of PATHS) replaced, or removed when None."""
    head = dict(BASE)
    for k, v in changes.items():
        p = PATHS[k]
        if v is None:
            head.pop(p, None)
        else:
            head[p] = v
    return head


PATHS = {"lst": LIST, "enum": ENUM, "runner": RUNNER, "proof": PROOF, "proof2": PROOF2, "exec": EXEC, "items": ITEMS,
         "moe": f"{BOOT}/item_moe.rs", "moedir": f"{BOOT}/item_moe/mod.rs",
         "moved_enum": "fx/kinds/src/moved.rs", "other_enum": "fx/other/src/fam.rs",
         "test": "fx/iface/src/mesh_tests.rs", "test_enum": "fx/kinds/tests/fam.rs"}


class StopList(unittest.TestCase):
    def run_judge(self, c: Fake, body: str | None = "") -> tuple[bool, list, list[str], str]:
        hits, errors = stop_list().judge(c)
        ok, lines = stop_list().verdict(hits, errors, "test", read_body=lambda: (body, "test body"))
        return ok, hits, errors, "\n".join(lines)

    def assert_refused(self, c: Fake, kind: str, needle: str) -> str:
        ok, hits, errors, out = self.run_judge(c)
        self.assertFalse(ok, out)
        self.assertEqual([h.kind for h in hits], [kind], out)
        self.assertIn(needle, out)
        self.assertEqual(errors, [], out)
        # the same hit with the signed body line passes, and names the line
        ok, _, _, out = self.run_judge(c, SIGNED)
        self.assertTrue(ok, out)
        self.assertIn("accepted by `stop-list-ok: Core lead", out)
        print(f"  [{self._testMethodName}] rejected as expected")
        return out

    def assert_passes(self, c: Fake) -> None:
        ok, hits, errors, out = self.run_judge(c, None)  # no body needed: nothing was added
        self.assertTrue(ok, out)
        self.assertEqual((hits, errors), ([], []), out)

    # (a) closed enums
    def test_new_variant_of_a_watched_enum_is_refused(self):  # planted control
        self.assert_refused(Fake(head_with(enum="pub enum PlantedFam {\n    A,\n    B(u8),\n    Moe { e: u8 },\n}\n")), "enum",
                     "adds variant `PlantedFam::Moe` to closed enum `PlantedFam`")

    def test_a_variant_swap_is_refused(self):  # names, not a count: one out and one in still adds one
        self.assert_refused(Fake(head_with(enum="pub enum PlantedFam {\n    B(u8),\n    Gdn,\n}\n")), "enum", "`PlantedFam::Gdn`")

    def test_dropping_the_list_line_while_the_enum_exists_is_refused(self):  # planted control
        self.assert_refused(Fake(head_with(lst="# watched\n")), "enum",
                            f"drops `PlantedFam` from the watched list while `enum PlantedFam` is still defined ({ENUM})")
        # moved and dropped in one change: still refused, naming where it lives now
        self.assert_refused(Fake(head_with(lst="# watched\n", enum=None, moved_enum=BASE[ENUM])), "enum",
                            "still defined (fx/kinds/src/moved.rs)")

    def test_existing_variants_untouched_and_removed_pass(self):  # passing controls
        self.assert_passes(Fake(head_with(enum="pub enum PlantedFam {\n    A,\n    B(u8),\n}\n// a comment\n")))
        self.assert_passes(Fake(head_with(enum="pub enum PlantedFam {\n    A,\n}\n")))
        # a newly listed enum: its variants are the baseline
        self.assert_passes(Fake(head_with(lst=BASE[LIST] + "PlantedNew\n", moved_enum="pub enum PlantedNew { X, Y }\n")))
        # a definition in a test file or under #[cfg(test)] is not one
        self.assert_passes(Fake(head_with(test_enum="pub enum PlantedFam { Z }\n",
                                          exec=BASE[EXEC] + "#[cfg(test)]\nmod t { enum PlantedFam { Q } }\n")))

    def test_an_enum_moved_to_another_file_passes_with_no_list_edit(self):
        moved = head_with(enum=None, moved_enum=BASE[ENUM])
        self.assert_passes(Fake(moved, renames=((ENUM, PATHS["moved_enum"]),)))
        self.assert_passes(Fake(moved))  # git may report it as a delete and an add
        # the move rewrote the variants in the new file's style: names are compared, not text
        self.assert_passes(Fake(head_with(enum=None, moved_enum="pub(crate) enum PlantedFam { B(u8), A }\n")))

    def test_a_move_plus_a_new_variant_is_refused(self):  # planted control
        out = self.assert_refused(Fake(head_with(enum=None, moved_enum=BASE[ENUM].replace("A,", "A,\n    Mla,"))),
                                  "enum", "adds variant `PlantedFam::Mla`")
        self.assertIn("(enum) fx/kinds/src/moved.rs:", out)

    def test_a_deleted_enum_with_its_line_kept_is_an_error_the_body_cannot_pass(self):  # planted control
        c = Fake(head_with(enum="pub enum PlantedOther { A }\n"))
        for body in ("", SIGNED):
            ok, _, errors, out = self.run_judge(c, body)
            self.assertFalse(ok, out)
            self.assertEqual(len(errors), 1, out)
            self.assertIn("no `enum PlantedFam` in the workspace's non-test .rs files; drop the line with the enum",
                          errors[0])
        self.assert_passes(Fake(head_with(enum="pub enum PlantedOther { A }\n", lst="# watched\n")))

    def test_two_definitions_need_a_path_hint(self):  # planted control
        two = head_with(other_enum="pub enum PlantedFam { A, Moe }\n")
        for body in ("", SIGNED):
            ok, _, errors, out = self.run_judge(Fake(two), body)
            self.assertFalse(ok, out)
            self.assertEqual(len(errors), 1, out)
            self.assertIn(f"2 definitions of `enum PlantedFam` ({ENUM}, fx/other/src/fam.rs); add a path hint", errors[0])
        # a hint naming the watched file, or its directory, picks one: the unrelated enum's variants are not judged
        for hint in (ENUM, "fx/kinds", "fx/kinds/"):
            with self.subTest(hint=hint):
                self.assert_passes(Fake(dict(two, **{LIST: f"PlantedFam {hint}\n"})))
        # a hint picking the other one compares that one with the base's watched enum, and refuses its new variant
        self.assert_refused(Fake(dict(two, **{LIST: "PlantedFam fx/other\n"})), "enum", "`PlantedFam::Moe`")
        # a hint picking none, or both, is still an error
        for hint in ("fx/none.rs", "fx"):
            with self.subTest(hint=hint):
                ok, _, errors, out = self.run_judge(Fake(dict(two, **{LIST: f"PlantedFam {hint}\n"})), "")
                self.assertFalse(ok, out)
                self.assertIn(f"the hint `{hint}` picks", out)

    def test_a_malformed_list_line_is_an_error(self):
        ok, _, errors, out = self.run_judge(Fake(head_with(lst="PlantedFam a b\n9Bad\nPlantedFam\n")), "")
        self.assertFalse(ok, out)
        self.assertEqual(len(errors), 2, out)

    # (b) per-kind retire clauses
    def test_a_new_per_kind_clause_is_refused(self):  # planted control
        self.assert_refused(Fake(head_with(runner=BASE[RUNNER].replace("}\n}", "}\npub open spec fn calls_picks_held(n: nat) -> "
                                                                   "bool { true }\n}"))),
                     "clause", "adds the per-kind retire clause `calls_picks_held`")

    def test_a_lemma_naming_a_new_clause_is_refused(self):
        self.assert_refused(Fake(head_with(proof2="verus! {\nproof fn lemma_calls_gdn_held_intro() {}\n}\n")), "clause",
                     "`calls_gdn_held`")

    def test_existing_clause_uses_and_the_synced_form_pass(self):  # passing controls: existing occurrence, allowed form
        self.assert_passes(Fake(head_with(proof2="verus! {\nproof fn q() { assert(calls_staged_held(0)); }\n"
                                     "proof fn lemma_calls_synced_held_kept() {}\n}\n")))
        self.assert_passes(Fake(head_with(proof2="verus! {\n// calls_gdn_held in a comment is no clause\nproof fn q() {}\n}\n")))

    # (c) world-1-only specializations
    def test_a_new_world_1_guard_is_refused(self):  # planted control
        for guard in ("world == 1", "self.world() == 1", "m.world <= 1", "world < 2", "1 == world"):
            with self.subTest(guard=guard):
                self.assert_refused(Fake(head_with(proof2=f"verus! {{\nproof fn q(world: nat) requires {guard} {{}}\n}}\n")),
                             "world1", "a world-1 guard")

    def test_new_world_1_prose_is_refused(self):  # planted control
        for doc in ("/// Holds at world 1.", "// the world-1 case only", "//! world 1 only"):
            with self.subTest(doc=doc):
                self.assert_refused(Fake(head_with(proof2=f"verus! {{\n{doc}\nproof fn q() {{}}\n}}\n")), "world1",
                             "world-1-only prose")

    def test_a_world1_name_is_refused(self):  # planted control
        self.assert_refused(Fake(head_with(proof2="verus! {\nproof fn lemma_retire_world1() {}\n}\n")), "world1",
                     "`lemma_retire_world1` names a world-1-only specialization")

    def test_world_1_n_moves_exec_and_tests_pass(self):  # passing controls
        self.assert_passes(Fake(head_with(proof2="verus! {\n/// Holds for world 1..N, at world 10 too.\n"
                                     "proof fn q(world: nat) requires world >= 1, world == 10 {}\n}\n")))
        # the guard and the prose moved to another file: the counts do not grow
        self.assert_passes(Fake(head_with(proof="verus! {\nproof fn p() {}\n}\n", proof2=BASE[PROOF])))
        self.assert_passes(Fake(head_with(exec="pub fn f(world: u32) -> bool { world == 1 || world <= 1 }\n")))
        self.assert_passes(Fake(head_with(test="verus! {\n// at world 1\nfn t(world: u32) { assert(world == 1); }\n}\n")))

    def test_the_hit_list_names_the_new_line(self):
        out = self.assert_refused(Fake(head_with(proof=BASE[PROOF].replace("{}\n}", "{}\nproof fn r(world: nat) requires "
                                                                       "world == 1 {}\n}"))), "world1", "from 1 to 2")
        self.assertIn(f"{PROOF}:4: proof fn r(world: nat) requires world == 1 {{}}", out)

    # (d) per-family boot reader files
    def test_a_new_item_file_is_refused(self):  # planted control
        self.assert_refused(Fake(head_with(moe="pub fn moe() {}\n")), "item", "adds the per-family boot reader `item_moe`")
        self.assert_refused(Fake(head_with(moedir="pub fn moe() {}\n")), "item", "`item_moe`")

    def test_editing_or_renaming_an_item_file_passes(self):  # passing controls
        self.assert_passes(Fake(head_with(items="pub fn rows() {}\npub fn more() {}\n")))
        head = head_with(items=None)
        head[f"{BOOT}/item_rowsets.rs"] = BASE[ITEMS]
        self.assert_passes(Fake(head, renames=((ITEMS, f"{BOOT}/item_rowsets.rs"),)))

    # the body line
    def test_the_body_line_must_be_well_formed(self):
        c = Fake(head_with(moe="pub fn moe() {}\n"))
        for body in ("stop-list-ok: fine by me", "stop-list-ok: Core lead,", "no line here"):
            with self.subTest(body=body):
                ok, _, _, out = self.run_judge(c, body)
                self.assertFalse(ok, out)
                self.assertIn("stop-list-ok: <Name> lead, <reason>", out)
        ok, _, _, out = self.run_judge(c, "`stop-list-ok: Orchestrator, one-off`")
        self.assertTrue(ok, out)

    def test_an_unreadable_body_fails_only_with_a_hit(self):  # fail closed, and say so
        ok, _, _, out = self.run_judge(Fake(head_with(moe="pub fn moe() {}\n")), None)
        self.assertFalse(ok, out)
        self.assertIn("cannot be read (test body)", out)
        self.assert_passes(Fake(head_with(items="pub fn rows() {}\n// edit\n")))

    def test_the_real_list_is_current(self):  # every watched enum has one definition on this tree
        self.assertEqual(stop_list().LIST_REL, LIST)
        self.assertEqual(stop_list().list_only(WS), [])


# Shared code, and a model's own crate, as (k) and (l) tell them apart.
SHARED = "/".join(("runtime", "planted", "src", "a.rs"))
WIRE = "/".join(("runtime", "requests", "planted", "src", "a.rs"))
SHARED2 = "/".join(("core", "planted", "src", "b.rs"))
OWN = "/".join(("std", "models", "planted", "src", "a.rs"))
OWN_MACRO = "/".join(("std", "models", "planted", "src", "m.rs"))
STATES = "pub enum PlantedHome {\n    PagedKv,\n    SlidingKv { window: u32 },\n    RecurrentSlot,\n}\n"
MARKED = "verus! {\npub open spec fn kept(k: ItemKey) -> bool { k.group == -4 }\n}\n"
KINDS_MACRO = "macro_rules! kinds { ($n:ident: $($v:ident),*) => { pub enum $n { $($v),* } } }\n"


class StopListKinds(unittest.TestCase):
    """(k) a closed list of model kinds and (l) a new group mark, in core/ and runtime/."""

    def judge(self, head: dict, base: dict | None = None, body: str = "", renames=()) -> tuple[bool, list, str]:
        hits, errors = stop_list().judge(Fake(head, base or {}, renames))
        self.assertEqual(errors, [])
        ok, lines = stop_list().verdict(hits, errors, "test", read_body=lambda: (body, "test body"))
        return ok, hits, "\n".join(lines)

    def refused(self, head: dict, base: dict | None, kind: str, needle: str) -> None:
        ok, hits, out = self.judge(head, base)
        self.assertFalse(ok, out)
        self.assertEqual([h.kind for h in hits], [kind], out)
        self.assertIn(needle, out)
        print(f"  [{self._testMethodName}] rejected as expected: {hits[0].where}: {hits[0].what[:90]}")

    def passes(self, head: dict, base: dict | None = None, renames=()) -> None:
        ok, hits, out = self.judge(head, base, renames=renames)
        self.assertEqual((ok, hits), (True, []), out)

    # (k) enums
    def test_a_new_list_of_kinds_is_refused(self):  # planted controls: state, operators, decode rules, models
        for text, name in ((STATES, "PlantedHome"), ("enum Mixer { Attention, Gdn, Other }\n", "Mixer"),
                           ("pub(crate) enum Pick<T> where T: Copy { Greedy, TopK(T) }\n", "Pick"),
                           ("enum Family { Llama3, Qwen, }\n", "Family"),
                           ("enum RopeForm { Whole, Sliding }\n", "RopeForm"),  # one, and a word in the name
                           ("enum Held { A(PagedKv), B(RecurrentRows) }\n", "Held"), ("enum Op { GatedDelta, Lora, Other }\n", "Op")):  # the types they carry
            for path in (SHARED, SHARED2, WIRE):
                for whole in (text, "verus! {\n#[derive(Clone)]\n" + text + "}\n"):
                    with self.subTest(name=name, path=path, whole=whole):
                        self.refused({path: whole}, {}, "kind", f"enum `{name}` is a closed list of model kinds")

    def test_shared_code_in_a_folder_of_the_layout_is_judged(self):  # planted controls: a list of kinds and a group mark in each
        for top in ("support", "graph", "plan", "runtime"):
            at = f"{top}/planted/src/a.rs"
            with self.subTest(top):
                self.refused({at: STATES}, {}, "kind", "enum `PlantedHome` is a closed list of model kinds")
                self.assertFalse(self.judge({at: MARKED}, {})[0])
        self.passes({"server/planted/src/a.rs": STATES})  # no shared code

    def test_the_lists_of_the_state_bank_are_refused(self):  # planted control: two enums as an engine would write them
        engine = """//! One owner.
mod kinds {
    verus! {

    /// How a store keeps what requests have between records.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum PlantedTable {
        /// Pages that a request only adds to.
        PagedKv,
        /// Pages of which a request keeps those that the last `window` rows lie in.
        SlidingKv { window: u32 },
        /// One unit of `1 + max_k` states for a request, never unit 0.
        RecurrentSlot { max_k: u32 },
        /// Pages whose last rows, `max_k` at most, may be taken back.
        PagedTail { max_k: u32 },
    }

    } // verus!
}
"""
        wire = """#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlantedTableWire {
    /// Pages that a request only adds to.
    PagedKv,
    SlidingKv {
        /// The rows that a step reads, its own the last.
        window: u32,
    },
    RecurrentSlot {
        /// The most rows that may be taken back.
        max_k: u32,
    },
    PagedTail {
        max_k: u32,
    },
}
"""
        for path, text, name in ((SHARED, engine, "PlantedTable"), (WIRE, wire, "PlantedTableWire")):
            self.refused({path: text}, {}, "kind", f"enum `{name}` is a closed list of model kinds")
            self.refused({path: text.replace(name, "PlantedShape")}, {}, "kind", "enum `PlantedShape` is")  # the entries decide
        ok, hits, _ = self.judge({SHARED: engine, WIRE: wire})
        self.assertEqual((ok, len(hits)), (False, 2))

    def test_a_list_is_known_by_its_name_too(self):  # planted controls: entries in words the rule lacks
        for text, name in (("enum StoreShape { Pages, Trailing, Slots, Narrow }\n", "StoreShape"),
                           ("enum StateKind { Pages, Cache, Scan, Rwkv }\n", "StateKind"),
                           ("enum StoreBank { One, Two }\n", "StoreBank"), ("enum StoreShapeWire { Pages { n: u32 }, Slots }\n", "StoreShapeWire")):
            for path in (SHARED, SHARED2, WIRE):
                with self.subTest(name=name, path=path):
                    self.refused({path: text}, {}, "kind", f"enum `{name}` ")
            self.passes({OWN: text})
            self.passes({SHARED2: text}, {SHARED: text})
        # an old one that its name alone tells may gain an entry, with a note; in words of kinds it may not
        two, notes = "enum StoreShape { Pages, Slots }\n", []
        self.assertEqual(stop_list().judge(Fake({SHARED: two.replace("Slots", "Slots, Third")}, {SHARED: two}), notes), ([], []))
        self.assertIn("enum `StoreShape` gains Third: does it list model kinds?", notes[0])
        self.refused({SHARED: two.replace("Slots", "Latent, PagedKv")}, {SHARED: two}, "kind", "(Latent, PagedKv)")
        self.passes({SHARED: "enum FaultKind { Late, Lost }\nenum UnresolvedKind { NoParam }\nenum Shaped { A, B }\nstruct StoreShape { n: u32 }\n"})

    def test_a_new_enum_in_other_words_is_a_note(self):
        notes: list[str] = []
        head = {SHARED: "pub enum PlantedForm { Whole, Moving, Single }\n", WIRE: "enum LeaveFault { Late, Lost }\n"}
        self.assertEqual(stop_list().judge(Fake(head, {}), notes), ([], []))
        self.assertEqual(len(notes), 1, notes)
        self.assertIn("new enum `PlantedForm` in shared code (Whole, Moving, Single)", notes[0])
        for base in ({SHARED: head[SHARED]}, {SHARED2: head[SHARED]}):  # there before, or moved
            notes = []
            stop_list().judge(Fake({SHARED: head[SHARED] + "// an edit\n"}, base), notes)
            self.assertEqual(notes, [])

    def test_a_list_that_a_macro_writes_is_refused(self):  # planted controls
        call = "kinds!(PlantedHome: PagedKv, SlidingKv);\n"
        self.refused({SHARED: KINDS_MACRO + call}, {}, "kind", "the enum that `kinds!` writes is a closed list")
        # the macro stands in another crate, there before this change
        self.refused({OWN_MACRO: KINDS_MACRO, SHARED: call}, {OWN_MACRO: KINDS_MACRO}, "kind", "`kinds!`")
        # the variants stand in the macro's own rules
        self.refused({SHARED: "macro_rules! k { ($n:ident) => { enum $n { PagedKv, SlidingKv } } }\n"}, {}, "kind", "closed list")
        # one more in a call that is there
        self.refused({SHARED: KINDS_MACRO + call.replace("SlidingKv", "SlidingKv, Latent")}, {SHARED: KINDS_MACRO + call},
                     "kind", "adds to a closed list of model kinds in shared code (Latent)")
        self.passes({SHARED: KINDS_MACRO + "kinds!(Side: Left, Right);\n"})
        self.passes({SHARED: "macro_rules! log { ($($v:ident),*) => {} }\nlog!(PagedKv, SlidingKv);\n"})  # writes no enum

    def test_a_list_as_integers_is_refused(self):  # planted controls: an alias, a wrapper, a plain integer, in an impl
        alias = "pub type PlantedKind = u8;\npub const PAGED_KV: PlantedKind = 0;\npub const SLIDING_KV: PlantedKind = 1;\n"
        self.refused({SHARED: alias}, {}, "kind", "the constants of type `PlantedKind` is a closed list")
        self.refused({SHARED: "pub const PAGED: StateRole = StateRole(0);\npub const LATENT: StateRole = StateRole(1);\n"}, {}, "kind",
                     "`StateRole`")
        self.refused({SHARED: "const OP_ATTENTION: u32 = 0;\nconst OP_MOE: u32 = 1;\n"}, {}, "kind", "`u32`")
        self.refused({SHARED: "impl Role { pub const KV: Self = Self(0); pub const LATENT: Self = Self(1); }\n"}, {}, "kind", "`Self`")
        self.refused({SHARED: alias + "pub const RECURRENT: PlantedKind = 2;\n"}, {SHARED: alias}, "kind", "(RECURRENT)")
        self.passes({SHARED: "const KV_PAGE: usize = 64;\nconst ROWS: usize = 8;\nconst ROPE: &str = \"rope\";\n"})
        self.passes({SHARED: "const ERR_EMBED: u32 = 1;\nconst ERR_TOPK: u32 = 2;\n"})  # codes of errors

    def test_integers_in_hex_and_as_flags_are_a_list_too_and_sizes_are_none(self):  # planted controls
        for a, b in (("0x1", "0x2"), ("0b01", "0b10"), ("1 << 0", "1 << 1"), ("1u32 << 0", "1u32 << 1"), ("Self(0x1)", "Self(0x2)")):
            with self.subTest(a=a):
                self.refused({SHARED: f"const F_KV: u32 = {a};\nconst F_LATENT: u32 = {b};\n"}, {}, "kind", "the constants of type `u32`")
        self.passes({SHARED: "const KV_PAGE: usize = 64;\nconst WINDOW: usize = 4096;\n"})
        self.passes({SHARED: "const MAX_TOPK: u32 = 64;\nconst MAX_TEMPERATURE: u32 = 2;\n"})

    def test_a_copy_beside_the_old_list_is_refused(self):  # planted control: a move leaves nothing behind
        self.refused({SHARED: STATES, SHARED2: STATES}, {SHARED: STATES}, "kind", "enum `PlantedHome` is one more copy of a closed list")
        self.refused({SHARED: STATES + "// an edit\n", SHARED2: STATES}, {SHARED: STATES}, "kind", "one more copy")
        self.passes({SHARED2: STATES, WIRE: STATES}, {SHARED: STATES, WIRE: STATES})  # one of two moves
        self.passes({SHARED: STATES + "// an edit\n", OWN: STATES}, {SHARED: STATES})  # a copy in a model's own crate

    def test_a_struct_with_a_field_a_kind_is_a_note(self):
        fields = "pub struct PlantedParts<T> where T: Copy { pub paged: Option<T>, recurrent: Option<T>, pub rows: u32 }\n"
        for head, base, found in (({SHARED: fields}, {}, 1), ({SHARED: fields + "// an edit\n"}, {SHARED: fields}, 0), ({OWN: fields}, {}, 0),
                                  ({SHARED: "struct S { kv: u32, rows: u32 }\nstruct T(Kv, Moe);\nstruct U;\n"}, {}, 0),
                                  ({SHARED: "#[cfg(test)]\nmod t { struct S { kv: u32, moe: u32 } }\n"}, {}, 0)):
            with self.subTest(head=head):
                notes: list[str] = []
                self.assertEqual(stop_list().judge(Fake(head, base), notes), ([], []))
                self.assertEqual(len(notes), found, notes)
        notes = []
        stop_list().judge(Fake({SHARED: fields}, {}), notes)
        self.assertIn("new struct `PlantedParts` in shared code has a field a kind (paged, recurrent)", notes[0])

    def test_one_more_entry_in_a_list_that_is_there_is_refused(self):  # planted control: no line in the list file
        more = STATES.replace("RecurrentSlot", "RecurrentSlot,\n    Latent")
        self.refused({SHARED: more}, {SHARED: STATES}, "kind", "enum `PlantedHome` adds to a closed list of model kinds in shared code (Latent)")
        self.refused({SHARED: STATES.replace("RecurrentSlot", "Other")}, {SHARED: STATES}, "kind", "(Other)")  # a swap, in any word
        self.refused({SHARED2: more}, {SHARED: STATES}, "kind", "(Latent)")  # moved and grown
        self.refused({SHARED2: more.replace("PlantedHome", "Home")}, {SHARED: STATES}, "kind", "enum `Home` is")  # renamed and grown
        # a list of a model's crate comes into shared code
        self.refused({SHARED: STATES}, {OWN: STATES}, "kind", "enum `PlantedHome` is a closed list")

    def test_a_watched_enum_is_judged_once(self):  # by (a), whose message names the list file's enum
        lst = {LIST: "PlantedHome\n"}
        self.refused({SHARED: STATES.replace("RecurrentSlot", "RecurrentSlot, Latent"), **lst}, {SHARED: STATES, **lst}, "enum",
                     "adds variant `PlantedHome::Latent`")
        # its line comes in the same change as its new entry: (a) takes the entries for the baseline, so (k) judges
        self.refused({SHARED: STATES.replace("RecurrentSlot", "RecurrentSlot, Latent"), **lst}, {SHARED: STATES, LIST: ""}, "kind", "(Latent)")

    def test_lists_that_name_no_kind_pass(self):  # passing controls
        for text in ("pub enum PlantedFault { NoPagedKv, SlidingShort, RecurrentTwice }\n",  # errors
                     "enum OpenRefused { Attention, Moe }\n", "enum FeedCause { Latent, Paged }\n",
                     "pub enum PlantedWait { Device, HostObserved }\n", "enum Coll { AllGather, ReduceScatter, Broadcast }\n",
                     "enum Extra { Nothing, Slot, Kv }\n",  # one word alone
                     "// enum PlantedHome { PagedKv, SlidingKv }\nconst S: &str = \"enum X { Paged, Kv }\";\n",
                     "#[cfg(test)]\nmod t { enum PlantedHome { PagedKv, SlidingKv } }\n"):
            with self.subTest(text=text):
                self.passes({SHARED: text})
        self.passes({OWN: STATES})  # a model's own crate
        self.passes({SHARED.replace("/src/", "/tests/"): STATES})
        self.passes({SHARED.replace("planted", "planted-tests"): STATES})

    def test_a_move_a_rename_and_a_shorter_list_pass(self):  # passing controls
        self.passes({SHARED2: STATES}, {SHARED: STATES})
        self.passes({SHARED2: STATES}, {SHARED: STATES}, renames=((SHARED, SHARED2),))
        self.passes({SHARED: STATES.replace("PlantedHome", "Home")}, {SHARED: STATES})
        self.passes({SHARED: STATES.replace("    RecurrentSlot,\n", "")}, {SHARED: STATES})
        self.passes({SHARED: STATES + "// an edit\n"}, {SHARED: STATES})
        # beside the old one, a renamed list is a second list
        self.refused({SHARED: STATES + STATES.replace("PlantedHome", "Home")}, {SHARED: STATES}, "kind", "enum `Home` is")

    # (l) group marks
    def test_a_new_group_mark_is_refused(self):  # planted controls, in each place a group is written or asked for
        for text in ("k.group == -5", "k.group != -5int", "-5 == k.group", "k == ItemKey { group: -5, index: 0 }", "k == key(-5, 0)",
                     "is_const(t.group.den(), -5)", "check_is_constant(&t.group, -5)", "t.group.linear.constant == -5",
                     "t == Target { group: term(-5, x), index: i }", "t == Target { group: k::term(-5, x) }"):
            with self.subTest(text=text):
                head = {SHARED: MARKED, SHARED2: "verus! { spec fn f() -> bool { " + text + " } }\n"}
                self.refused(head, {SHARED: MARKED}, "mark", "group number -5 is a new mark")
        self.refused({SHARED: MARKED + "const KEPT: i64 = -5;\nfn f(k: K) -> bool { k.group == KEPT }\n"}, {SHARED: MARKED}, "mark", "-5")

    def test_a_mark_that_went_may_not_come_back(self):  # planted control: the set only shrinks
        without = MARKED.replace("-4", "0")
        self.passes({SHARED: without}, {SHARED: MARKED})
        self.refused({SHARED: MARKED}, {SHARED: without}, "mark", "-4")
        self.refused({SHARED: MARKED}, {SHARED: "// k.group == -4\n" + without}, "mark", "-4")  # a comment has none
        self.refused({SHARED: MARKED}, {SHARED: without, OWN: MARKED}, "mark", "-4")  # nor has a model's crate

    def test_other_negative_numbers_and_known_marks_pass(self):  # passing controls
        more = MARKED + "verus! { spec fn g(k: ItemKey) -> bool { k.group == -4 && k == key(-4, 1) } }\n"
        self.passes({SHARED: more, SHARED2: MARKED}, {SHARED: MARKED})
        for text in ("k.index == -5", "k.group == 5", "k.group == n - 5", "lin(-5, x)", "k == ItemKey { group: 0, index: -5 }", "code == -5"):
            with self.subTest(text=text):
                self.passes({SHARED: "verus! { spec fn f(k: ItemKey) -> bool { " + text + " } }\n"})
        self.passes({SHARED: "#[cfg(test)]\nmod t { fn f(k: K) -> bool { k.group == -5 } }\n"})
        self.passes({OWN: MARKED})

    def test_only_the_core_leads_line_passes_a_closed_list(self):  # planted control: another lead's line
        cases = (({SHARED: STATES}, {}), ({SHARED: MARKED}, {}), ({LIST: "Two\n", ENUM: "enum Two { A, B }\n"}, {LIST: "Two\n", ENUM: "enum Two { A }\n"}))
        for head, base in cases:
            for body, passes in ((SIGNED, True), ("`stop-list-ok: core lead, one list, until the store lands`", True),
                                 ("stop-list-ok: Engine lead, ok", False), ("stop-list-ok: Orchestrator, ok", False),
                                 ("stop-list-ok: Score lead, ok", False), ("stop-list-ok: not the Core lead, ok", False)):
                with self.subTest(body=body, head=sorted(head)):
                    ok, _, out = self.judge(head, base, body)
                    self.assertEqual(ok, passes, out)
                    if not passes:
                        self.assertIn("which only the Core lead's line passes", out)


# Day-0 fixture paths, in the scopes of (e)-(i), built from parts (no literal names a real file).
CLEAN = "/".join(("engines", "clean", "planted", "src", "a.rs"))
CLEAN2 = "/".join(("engines", "clean", "planted", "src", "b.rs"))
RT = "/".join(("runtime", "planted", "src", "a.rs"))
TCBF = "/".join(("support", "sha256", "planted", "src", "a.rs"))
EDGE = "/".join(("std", "kernels", "manifest", "src", "planted.rs"))
PART = "/".join(("std", "kernels", "planted", "src", "a.rs"))
TESTCRATE = "/".join(("engines", "clean", "planted-tests", "src", "a.rs"))


def params(n: int, tag: str = "x") -> str:
    return ", ".join(f"{tag}{i}: u32" for i in range(n))


OLD8 = f"pub fn old8({params(8)}) {{}}\n"
NEW9 = f"pub fn new9({params(9)}) {{}}\n"
MUL = "verus! {\nproof fn lemma_planted_mul(a: nat, b: nat)\n    requires a <= b,\n    ensures a * 2 <= b * 2,\n{\n}\n}\n"
CLOSED = "verus! {\npub closed spec fn planted_pos(x: int) -> bool { x > 0 }\n"


class StopListDay0(unittest.TestCase):
    """(e)-(i): per-file counts of the Day-0 anti-copy forms, and (f) new def pass-through names."""

    def judge(self, head: dict, base: dict, renames=()) -> tuple[bool, list, str]:
        notes: list[str] = []
        hits, errors = stop_list().judge(Fake(head, base, renames), notes)
        ok, lines = stop_list().verdict(hits, errors, "test", read_body=lambda: ("", "test body"), notes=notes)
        self.assertEqual(errors, [])
        return ok, hits, "\n".join(lines)

    def refused(self, head: dict, base: dict, kind: str, needle: str) -> None:
        ok, hits, out = self.judge(head, base)
        self.assertFalse(ok, out)
        self.assertEqual({h.kind for h in hits}, {kind}, out)
        self.assertIn(needle, out)
        print(f"  [{self._testMethodName}] rejected as expected: {hits[0].where}: {hits[0].what}")

    def passes(self, head: dict, base: dict, renames=()) -> str:
        ok, hits, out = self.judge(head, base, renames)
        self.assertTrue(ok, out)
        self.assertEqual(hits, [], out)
        return out

    def test_the_three_crates_of_tests_that_hold_proofs_are_judged(self):  # planted controls: as those of std/; another crate of tests/ is not
        for at, more in (("tests/simulated-driver", {"intlemma"}), ("tests/simulated-backend", set()), ("tests/block-diffusion-plugins", set())):
            with self.subTest(at):
                f = f"{at}/src/a.rs"
                self.refused({CLEAN: OLD8, f: f"pub proof fn p8({params(8)}) {{}}\n"}, {CLEAN: OLD8}, "arity", f)
                self.assertEqual({k for k, (roots, _) in stop_list().SCOPES.items() if f.startswith(roots)}, {"arity", "lemma_def", "global", "family"} | more)
                self.assertEqual(stop_list().shared(f), bool(more))
        self.passes({CLEAN: OLD8, "tests/planted/src/a.rs": f"pub proof fn p8({params(8)}) {{}}\n"}, {CLEAN: OLD8})

    def test_each_folder_of_the_layout_is_judged(self):  # planted controls: a crate there is judged as one of core/ or std/
        for top in ("support", "graph", "plan", "runtime", "server"):
            at = f"{top}/fx/src/lib.rs"
            with self.subTest(top):
                self.refused({CLEAN: OLD8, at: f"pub proof fn p8({params(8)}) {{}}\n"}, {CLEAN: OLD8}, "arity", at)
                self.assertEqual({k for k, (roots, _) in stop_list().SCOPES.items() if at.startswith(roots)}, {"arity", "lemma_def", "global", "family"} | (set() if top == "server" else {"intlemma", "strdispatch"}))  # server/ is no shared code

    # (e) arity
    def test_arity_new_fn_with_eight_params_is_refused(self):  # planted control
        self.refused({CLEAN: OLD8 + NEW9}, {CLEAN: OLD8}, "arity", "`fn new9` takes 9 parameters")

    def test_arity_new_file_starts_at_zero(self):  # planted control: a file at 0 gains none
        self.refused({CLEAN: OLD8, CLEAN2: f"pub proof fn p8({params(8)}) {{}}\n"}, {CLEAN: OLD8}, "arity",
                     f"{CLEAN2}:1: `fn p8` takes 8 parameters")

    def test_arity_new_allow_is_refused(self):  # planted control
        self.refused({CLEAN: OLD8 + "#[allow(dead_code, clippy::too_many_arguments)]\npub fn f(a: u8) {}\n"},
                     {CLEAN: OLD8}, "arity", "allows clippy::too_many_arguments")

    def test_arity_self_test_tcb_move_and_edit_pass(self):
        seven = f"impl S {{\n    pub fn m(&mut self, {params(7)}) {{}}\n}}\n"
        test = f"#[cfg(test)]\nmod tests {{\n    fn t({params(9)}) {{}}\n}}\n"
        for name, head, base in [
                ("self is not a parameter", {CLEAN: OLD8 + seven}, {CLEAN: OLD8}),
                ("test code", {CLEAN: OLD8 + test}, {CLEAN: OLD8}),
                ("test crate", {TESTCRATE: NEW9}, {}),
                ("tcb", {TCBF: NEW9}, {}),
                ("move to another file", {CLEAN: "", CLEAN2: OLD8}, {CLEAN: OLD8}),
                ("edit in place", {CLEAN: OLD8.replace("{}", "{ let _ = x0; }")}, {CLEAN: OLD8})]:
            with self.subTest(name):
                self.passes(head, base)

    def test_arity_rename_keeps_the_count_and_a_drop_prints(self):
        self.passes({CLEAN2: OLD8}, {CLEAN: OLD8}, renames=((CLEAN, CLEAN2),))
        out = self.passes({CLEAN: ""}, {CLEAN: OLD8})
        self.assertIn(f"stop-list: (arity) {CLEAN}: 1 -> 0 (the count dropped)", out)

    WAS8 = f"pub fn was8({params(8)}) -> u32 {{\n    half(x0, x1) + x7\n}}\n"

    def test_arity_a_fn_that_only_gets_another_name_passes(self):
        now = self.WAS8.replace("was8", "sum_of_the_half")
        wrapped = now.replace("x7: u32", "x7: u32,\n")  # as the formatter breaks a longer line
        allowed = "#[allow(clippy::too_many_arguments)]\n"
        for name, head, base in [
                ("its name", now, self.WAS8),
                ("a comma of the formatter", wrapped, self.WAS8),
                ("what it calls and a parameter too", now.replace("half(", "midpoint(").replace("x0", "first"), self.WAS8),
                ("its allow goes with it", allowed + now, allowed + self.WAS8),
                ("two fns at once", now + NEW9.replace("new9", "later9"), self.WAS8 + NEW9)]:
            with self.subTest(name):
                self.passes({CLEAN: head}, {CLEAN: base})

    def test_arity_a_new_fn_beside_a_deleted_one_is_refused(self):  # planted controls: a deleted long fn pays for no new one
        now = self.WAS8.replace("was8", "new8")
        for name, head in [
                ("another body", now.replace("+ x7", "+ x6")),
                ("a number", now.replace("+ x7", "+ x7 + 1")),
                ("one more parameter", now.replace("x7: u32", "x7: u32, x8: u32")),
                ("two names become one", now.replace("x1", "x0")),
                ("another kind of fn", now.replace("u32 {", "u64 {")),
                ("the word of the language", now.replace("half(x0, x1)", "return(x0, x1)"))]:
            with self.subTest(name):
                self.refused({CLEAN: head}, {CLEAN: self.WAS8}, "arity", "`fn new8` takes")

    def test_arity_one_lost_fn_answers_for_one_new_fn(self):  # planted control: a copy under a second new name
        now = self.WAS8.replace("was8", "new8")
        self.refused({CLEAN: now + now.replace("new8", "copy8")}, {CLEAN: self.WAS8}, "arity", "`fn copy8` takes 8 parameters")

    def test_arity_a_copy_beside_the_old_fn_is_refused(self):  # planted control: nothing was lost
        self.refused({CLEAN: self.WAS8 + self.WAS8.replace("was8", "copy8")}, {CLEAN: self.WAS8}, "arity", "`fn copy8` takes 8 parameters")

    # (e) and the contract macros: the parameters of a kernel contract or a part are the kernel's buffers.
    OURS = "coral_kernel_contract_forms"

    def test_arity_of_a_contract_or_a_part_passes(self):
        use, fn = f"use {self.OURS}::", f"pub fn part9<const N: usize>({params(9)}) {{}}\n"
        for name, text in [
                ("a part", f"{use}part;\n#[part]\n{fn}"),
                ("a contract", f"{use}kernel_contract;\n#[kernel_contract({{ binary: B, on: [ONE] }}, {{ binary: C }})]\n{fn}"),
                ("a use of both", f"{use}{{part, kernel_contract}};\n#[part]\n{fn}"),
                ("beside doc and allow", f"{use}part;\n/// Text.\n#[allow(dead_code)]\n#[part]\n#[rustfmt::skip]\n{fn}"),
                ("by path", f"#[{self.OURS}::part]\n{fn}"),
                ("by path from the root", f"#[::{self.OURS}::kernel_contract(a)]\npub(crate) {fn.removeprefix('pub ')}"),
                ("beside a `use<..>` with no end", f"{use}part;\n#[part]\n{fn}fn g<'a>(x: &'a u8) -> impl Sized + use<'a> {{ x }}\n"),
                ("by an alias", f"{use}part as piece;\n#[piece]\n{fn}"),
                ("in a module of its own", f"mod m {{\n    {use}part;\n    #[part]\n    {fn}}}\n")]:
            with self.subTest(name):
                self.passes({PART: text}, {})

    def test_arity_without_our_attribute_right_on_the_fn_is_refused(self):  # planted controls
        use, fn = f"use {self.OURS}::part;\n", f"pub fn part9({params(9)}) {{}}\n"
        on = f"#[part]\n{fn}"
        for name, text in [
                ("no attribute", use + fn),
                ("the attribute on another fn", f"{use}#[part]\npub fn small(x: u8) {{}}\n{fn}"),
                ("a helper inside a contract", f"{use}#[part]\npub fn small(x: u8) {{\n    {fn}}}\n"),
                ("the module's attribute", f"#![{self.OURS}::part]\n{fn}"),
                ("another crate's macro", f"use other_macros::part;\n{on}"),
                ("another crate's macro by path", f"#[other_macros::part]\n{fn}"),
                ("no use line", on),
                ("a glob", f"use other_macros::*;\n{on}"),
                ("another name of our crate", f"use {self.OURS}::other;\n#[other]\n{fn}"),
                ("a name below our macro's", f"use {self.OURS}::part::other;\n#[other]\n{fn}"),
                ("the crate alone", f"use {self.OURS};\n#[{self.OURS}]\n{fn}"),
                ("a longer name", f"{use}#[my_part]\n{fn}"),
                ("the word inside another attribute", f"{use}#[cfg_attr(any(), part)]\n{fn}"),
                ("another macro under our name", f"{use.replace('part;', 'part as piece;')}use other_macros::part;\n{on}"),
                ("two uses of the name", f"{use}#[cfg(any())]\nuse other_macros::part;\n{on}"),
                ("a use that is compiled out", f"#[cfg(any())]\n{use}use other_macros::*;\n{on}"),
                ("a use in test code", f"#[cfg(test)]\n{use}use other_macros::*;\n{on}"),
                ("a use of another module", f"mod m {{\n    {use}}}\nuse other_macros::*;\n{on}"),
                ("a use of the outer module", f"{use}mod m {{\n    use other_macros::*;\n    {on}}}\n"),
                ("our crate's name for another crate", f"use other_macros as {self.OURS};\n#[{self.OURS}::part]\n{fn}"),
                ("our crate's name for a module", f"mod {self.OURS} {{\n    pub use other_macros::part;\n}}\n{use}{on}"),
                ("our crate's name from a use", f"use other::{self.OURS};\n#[{self.OURS}::part]\n{fn}"),
                ("our crate's name from a use list", f"use other::{{{self.OURS}, z}};\n{use}{on}"),
                ("our crate's name from a use of self", f"use other::{self.OURS}::{{self}};\n#[{self.OURS}::part]\n{fn}"),
                ("a module in a macro's braces", f"other! {{ mod m {{\n    {use}    {on}}} }}\n"),
                ("a module of our crate's name", f"use crate::{self.OURS}::part;\n{on}"),
                ("a macro's braces", f"other! {{\n    {use}    {on}}}\n"),
                ("a use in a macro's parentheses", f"other!( {use});\n{on}"),
                ("a macro's parentheses", f"other!( {use}{on});\n"),
                ("a method", f"{use}impl S {{\n    {on}}}\n")]:
            with self.subTest(name):
                self.refused({PART: text}, {}, "arity", "`fn part9` takes 9 parameters")

    def test_every_other_form_on_a_contract_is_still_refused(self):  # planted controls
        head = f"use {self.OURS}::part;\n#[part]\n"
        fn = f"pub fn part9({params(9)}) {{}}\n"
        self.refused({PART: head + "#[allow(clippy::too_many_arguments)]\n" + fn}, {}, "arity", "allows clippy::too_many_arguments")
        self.refused({PART: head + fn.replace("{}", "{ static PLANTED: AtomicU64 = AtomicU64::new(0); }")}, {}, "global", "PLANTED")
        self.refused({PART: head + fn.replace("{}", "{ family_of(&op.plugin) }")}, {}, "family", "`family_of(..)`")
        self.refused({CLEAN: head + fn.replace("{}", '{ x0 == "bf16" }')}, {}, "strdispatch", '`"bf16"`')

    # (g) global
    def test_global_new_static_atomic_or_mutex_is_refused(self):  # planted control
        for ty in ("std::sync::atomic::AtomicU64 = AtomicU64::new(0)", "Mutex<Vec<u8>> = Mutex::new(Vec::new())",
                   "std::sync::RwLock<u8> = RwLock::new(0)"):
            with self.subTest(ty):
                self.refused({RT: f"static PLANTED: {ty};\n"}, {RT: ""}, "global", "`static PLANTED:")

    def test_the_counters_that_are_let_out_are_these_two_and_stand_there(self):  # and no other static of their files, nor their name elsewhere
        landed = {("std/drivers/pjrt/src/library.rs", "NEXT"), ("std/backends/compiled/src/seam/life.rs", "NEXT_HANDLE")}
        self.assertEqual(set(stop_list().NUMBERS), landed)
        counter = "static {}: AtomicU64 = AtomicU64::new(0);\n"
        for file, name in sorted(landed):
            with self.subTest(file):
                source = (WS / file).read_text()
                self.assertEqual(len(re.findall(rf"\bstatic {name}: AtomicU64\b", source)), 1)
                self.assertEqual(len(re.findall(rf"\b{name}\b", source)), 2)  # it is declared and counted up: nobody else reads it
                self.passes({file: counter.format(name)}, {file: ""})
                self.refused({file: counter.format("PLANTED")}, {file: ""}, "global", "`static PLANTED:")
                other = file.replace(".rs", "_planted.rs")
                self.refused({other: counter.format(name)}, {other: ""}, "global", f"`static {name}:")

    def test_global_new_static_mutex_in_std_is_refused(self):  # planted control: std/ is in scope
        std = "/".join(("std", "backends", "planted", "src", "a.rs"))
        self.refused({std: "static PLANTED: Mutex<Vec<u8>> = Mutex::new(Vec::new());\n"}, {std: ""}, "global",
                     "`static PLANTED:")

    def test_global_new_static_mutex_in_core_an_application_or_the_binary_is_refused(self):  # planted control
        for path in ("core/spec/src/a.rs", "core/planted/src/a.rs", "engines/planted/mi210/src/a.rs", "cli/src/planted.rs"):
            with self.subTest(path):
                self.refused({path: "static PLANTED: Mutex<Vec<u8>> = Mutex::new(Vec::new());\n"}, {path: ""}, "global",
                             "`static PLANTED:")

    def test_global_plain_static_tcb_and_test_pass(self):
        for name, head in [("plain", {RT: "static PLANTED: u64 = 0;\n"}),
                           ("tcb", {TCBF: "static PLANTED: AtomicU64 = AtomicU64::new(0);\n"}),
                           ("test", {RT: "#[cfg(test)]\nstatic PLANTED: AtomicU64 = AtomicU64::new(0);\n"})]:
            with self.subTest(name):
                self.passes(head, {})

    # (h) local integer lemma
    def test_intlemma_outside_math_is_refused(self):  # planted control
        # An engine, a serving block, another core crate, and a core crate whose name only starts like the math base.
        for path in (CLEAN, "runtime/planted/src/a.rs", "core/planted/src/a.rs", "core/mathx/src/a.rs"):
            with self.subTest(path):
                self.refused({path: MUL}, {}, "intlemma", "`proof fn lemma_planted_mul` is an integer arithmetic lemma")

    def test_intlemma_in_math_non_int_and_linear_pass(self):
        for name, head in [("math base", {"support/math/src/a.rs": MUL}),
                           ("non-int param", {CLEAN: MUL.replace("b: nat", "b: Seq<nat>").replace("b * 2", "2")}),
                           ("method", {CLEAN: MUL.replace("lemma_planted_mul(", "lemma_planted_mul(self, ")}),
                           ("linear", {CLEAN: MUL.replace("a * 2 <= b * 2", "a + 2 <= b + 2")})]:
            with self.subTest(name):
                self.passes(head, {})

    # (i) string-literal dispatch
    def test_strdispatch_arm_and_comparison_are_refused(self):  # planted control
        arm = 'fn f(s: &str) -> u8 {\n    match s {\n        "bf16" => 1,\n        _ => 0,\n    }\n}\n'
        self.refused({RT: arm}, {}, "strdispatch", 'match arm `"bf16" =>`')
        self.refused({RT: 'fn g(s: &str) -> bool { s == "lm_head" }\n'}, {}, "strdispatch", '`"lm_head"`')

    def test_strdispatch_edge_test_and_message_pass(self):
        arm = 'fn f(s: &str) -> u8 {\n    match s {\n        "bf16" => 1,\n        _ => 0,\n    }\n}\n'
        for name, head in [("parser edge", {EDGE: arm}),
                           ("test", {RT: "#[cfg(test)]\nmod tests {\n" + arm + "}\n"}),
                           ("message", {RT: 'fn h() { panic!("a == b => bf16"); }\n'})]:
            with self.subTest(name):
                self.passes(head, {})

    # (j) family lookups by name
    def test_family_of_on_a_plugin_variable_is_refused(self):  # planted control: a form with no literal
        call = "fn planted(op: &OpUse) -> bool {\n    family_of(&op.plugin).is_some()\n}\n"
        self.refused({CLEAN: call}, {CLEAN: ""}, "family", f"{CLEAN}:2: `family_of(..)`")

    def test_each_retiring_lookup_is_refused(self):  # planted controls
        imp = "use coral_kernel_contract::item::{schema_table, FAMILIES};\n"
        for name, src, needle in [
                ("schema_table", imp + "fn f() { let _ = schema_table(); }\n", "`schema_table(..)`"),
                ("qualified", "fn f() { let _ = item::family_of(name); }\n", "`family_of(..)`"),
                ("NAMED", "fn f(n: &str) { SpecOp::NAMED.iter().find(|(m, _)| *m == n); }\n", "`SpecOp::NAMED`"),
                ("FAMILIES", imp + "fn f() { for x in FAMILIES {} }\n", "`FAMILIES`"),
                ("plugin ==", 'fn f(o: &OpUse, n: &str) -> bool { o.plugin.as_ref() == n }\n', "`.plugin`"),
                ("plugin contains", "fn f(o: &[OpUse], j: usize) -> bool { L.contains(&o[j].plugin.as_ref()) }\n",
                 "`.plugin`"),
                ("match plugin", 'fn f(o: &OpUse) -> u8 { match o.plugin.as_str() { _ => 0 } }\n', "`.plugin`")]:
            with self.subTest(name):
                self.refused({CLEAN: src}, {CLEAN: ""}, "family", needle)

    def test_family_lookup_unchanged_moved_dropped_and_others_pass(self):
        call = "fn planted(op: &OpUse) -> bool {\n    family_of(&op.plugin).is_some()\n}\n"
        self.passes({CLEAN: "// edited\n" + call}, {CLEAN: call})  # unchanged count
        self.passes({CLEAN: "", CLEAN2: call}, {CLEAN: call})  # moved with its fn to another file
        out = self.passes({CLEAN: ""}, {CLEAN: call})
        self.assertIn(f"stop-list: (family) {CLEAN}: 1 -> 0 (the count dropped)", out)
        for name, head in [
                ("another crate's family_of", {CLEAN: "fn f(b: &[u8]) -> u64 { family_of(&b) }\n"}),
                ("test code", {CLEAN: "#[cfg(test)]\nmod tests {\n" + call + "}\n"}),
                ("test crate", {TESTCRATE: call}),
                ("a plugin name read, not compared", {CLEAN: "fn f(o: &OpUse) -> String { o.plugin.to_string() }\n"})]:
            with self.subTest(name):
                self.passes(head, {})

    def test_aliased_import_is_refused(self):  # planted control: a rename cannot hide a new call
        for name, src, needle in [
                ("alias", "use coral_kernel_contract::item::family_of as fam;\n", "imports `family_of` as `fam`"),
                ("alias in a group", "use crate::x::{schema_table as st, Other};\n", "imports `schema_table` as `st`"),
                ("path import", "use coral_kernel_contract::item::{Family, FAMILIES};\n", "imports `FAMILIES`"),
                ("glob", "use coral_kernel_contract::item::*;\n", "`item::*`"),
                ("SpecOp alias", "use coral_spec::SpecOp as S;\n", "imports `SpecOp` as `S`")]:
            with self.subTest(name):
                self.refused({CLEAN: src}, {CLEAN: ""}, "family", needle)

    def test_a_call_through_an_existing_alias_is_refused(self):  # planted control: the import is old, the call new
        imp = "use coral_kernel_contract::item::family_of as fam;\n"
        self.refused({CLEAN: imp + "fn f(n: &str) -> bool { fam(n).is_some() }\n"}, {CLEAN: imp}, "family",
                     "`family_of(..)` through the alias `fam`")

    def test_unchanged_and_test_imports_pass(self):
        imp = "use coral_kernel_contract::item::{family_of as fam, schema_table};\n"
        self.passes({CLEAN: "// edited\n" + imp}, {CLEAN: imp})  # an existing import left unchanged
        for name, head in [
                ("test code", {CLEAN: "#[cfg(test)]\nmod tests {\n    " + imp + "}\n"}),
                ("test crate", {TESTCRATE: imp}),
                ("another module's family_of", {CLEAN: "use crate::key::family_of;\n"}),
                ("SpecOp without an alias", {CLEAN: "use coral_spec::SpecOp;\n"})]:
            with self.subTest(name):
                self.passes(head, {})

    # (f) def pass-throughs
    def test_lemma_def_name_is_refused(self):  # planted control
        self.refused({RT: CLOSED + "pub proof fn lemma_planted_pos_def(x: int) {}\n}\n"}, {RT: CLOSED + "}\n"},
                     "lemma_def", "`lemma_planted_pos_def` is a definition pass-through")

    def test_renamed_pass_through_is_refused(self):  # planted control: the same lemma under another name
        lemma = "pub proof fn lemma_planted_pos(x: int)\n    ensures planted_pos(x) == (x > 0),\n{\n}\n"
        self.refused({RT: CLOSED + lemma + "}\n"}, {RT: CLOSED + "}\n"}, "lemma_def", "`lemma_planted_pos`")
        iff = lemma.replace("planted_pos(x) == (x > 0)", "planted_pos(x) <==> x > 0")
        self.refused({RT: CLOSED + iff + "}\n"}, {RT: CLOSED + "}\n"}, "lemma_def", "`lemma_planted_pos`")

    def test_elim_lemma_proved_lemma_and_old_name_pass(self):
        lemma = "pub proof fn lemma_planted_pos(x: int)\n    ensures planted_pos(x) == (x > 0),\n{\n}\n"
        for name, head, base in [
                ("requires", lemma.replace("    ensures", "    requires x > 1,\n    ensures"), ""),
                ("body", lemma.replace("{\n}", "{\n    reveal(planted_pos);\n}"), ""),
                ("open spec", lemma, ""),
                # `==>` is an implication, not a comparison: no pass-through (it tokenizes as `==` then `>`)
                ("implication elim", lemma.replace("planted_pos(x) == (x > 0)", "planted_pos(x) ==> x > 0"), "")]:
            with self.subTest(name):
                closed = CLOSED.replace("closed", "open") if name == "open spec" else CLOSED
                self.passes({RT: closed + head + "}\n"}, {RT: closed + base + "}\n"})
        old = CLOSED + "pub proof fn lemma_planted_pos_def(x: int) {}\n}\n"
        self.passes({RT: old.replace("{}", "{ }") + "// edited\n"}, {RT: old})


class StopListGit(unittest.TestCase):
    """main() on a real repository (paths under coral/ as in llm-eq): base on `main`, the change on a branch."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "t@example.com")
        self.git("config", "user.name", "t")
        for p, t in BASE.items():
            self.write(p, t)
        self.commit("base")
        self.git("checkout", "-q", "-b", "pr")

    def tearDown(self):
        self._tmp.cleanup()

    def git(self, *args: str) -> str:
        return subprocess.run(["git", "-C", str(self.root), *args], check=True, capture_output=True,
                              text=True).stdout

    def write(self, path: str, text: str) -> None:
        p = self.root / "coral" / path
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)

    def commit(self, msg: str) -> None:
        self.git("add", "-A")
        self.git("commit", "-q", "-m", msg)

    def gate(self, body: str | None) -> tuple[int, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("CORAL_PR", "CORAL_PR_BODY")}
        if body is not None:
            env["CORAL_PR_BODY"] = body
        out = io.StringIO()
        with mock.patch.dict(os.environ, env, clear=True), contextlib.redirect_stdout(out):
            rc = stop_list().main(["--workspace", str(self.root / "coral"), "--base", "main"])
        return rc, out.getvalue()

    def test_each_form_is_refused_on_a_real_diff(self):  # planted controls, end to end
        self.write(ENUM, BASE[ENUM].replace("A,", "A,\n    Moe,"))
        self.write(RUNNER, BASE[RUNNER] + "verus! { pub open spec fn calls_picks_held() -> bool { true } }\n")
        self.write(PROOF2, "verus! {\n/// at world 1\nproof fn q(world: nat) requires world == 1 {}\n}\n")
        self.write(f"{BOOT}/item_moe.rs", "pub fn moe() {}\n")
        self.commit("change")
        rc, out = self.gate("")
        self.assertEqual(rc, 1, out)
        for needle in ("`PlantedFam::Moe`", "`calls_picks_held`", "a world-1 guard", "world-1-only prose", "`item_moe`"):
            self.assertIn(needle, out)
        rc, out = self.gate(SIGNED)
        self.assertEqual(rc, 0, out)
        self.assertIn("5 hit(s) accepted by", out)
        rc, out = self.gate(None)
        self.assertEqual(rc, 1, out)
        self.assertIn("cannot be read", out)
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_kinds_and_marks_on_a_real_diff(self):  # planted controls, end to end: the base is read with git grep
        self.git("checkout", "-q", "main")
        self.write(OWN_MACRO, KINDS_MACRO)
        self.write(SHARED, MARKED)
        self.commit("macro")
        self.git("checkout", "-q", "-B", "pr")
        self.write(SHARED2, "kinds!(PlantedHome: PagedKv, SlidingKv);\n" + MARKED + MARKED.replace("-4", "-5") + STATES)
        self.commit("change")
        rc, out = self.gate("")
        self.assertEqual(rc, 1, out)
        for needle in ("the enum that `kinds!` writes", "group number -5", "enum `PlantedHome` is"):
            self.assertIn(needle, out)
        self.assertNotIn("group number -4", out)  # an unchanged file of the base has it
        self.assertEqual(self.gate(SIGNED)[0], 0)
        self.assertEqual(self.gate("stop-list-ok: Engine lead, ok\n")[0], 1)
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_a_moved_enum_passes_on_a_real_diff_and_a_new_variant_does_not(self):  # end to end
        self.git("rm", "-q", f"coral/{ENUM}")
        self.write("fx/serve/src/sites.rs", "verus! {\n" + BASE[ENUM] + "}\n")
        self.commit("move")
        rc, out = self.gate(None)
        self.assertEqual(rc, 0, out)
        self.assertEqual(stop_list().list_only(self.root / "coral"), [])
        self.write("fx/serve/src/sites.rs", "verus! {\n" + BASE[ENUM].replace("A,", "A,\n    Mla,") + "}\n")
        self.commit("grow")
        rc, out = self.gate("")
        self.assertEqual(rc, 1, out)
        self.assertIn("(enum) fx/serve/src/sites.rs: adds variant `PlantedFam::Mla`", out)
        self.git("rm", "-q", "coral/fx/serve/src/sites.rs")
        self.commit("delete")
        rc, out = self.gate(SIGNED)
        self.assertEqual(rc, 1, out)
        self.assertIn("drop the line with the enum", out)
        self.assertIn("drop the line with the enum", stop_list().list_only(self.root / "coral")[0])
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_a_rename_and_main_moving_on_pass(self):  # passing controls: a renamed item file, main's own growth
        self.git("mv", f"coral/{ITEMS}", f"coral/{BOOT}/item_rowsets.rs")
        self.commit("rename")
        self.git("checkout", "-q", "main")
        self.write(f"{BOOT}/item_main.rs", "pub fn m() {}\n")  # lands on main meanwhile
        self.commit("main moves")
        self.git("checkout", "-q", "pr")
        rc, out = self.gate(None)
        self.assertEqual(rc, 0, out)
        self.assertIn("HEAD merged into main", out)
        self.assertIn("nothing on the stop list added", out)


if __name__ == "__main__":
    unittest.main()
