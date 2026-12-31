"""tools/needs_sign.py: the places that planned moves take trusted and signed code to are on the guard's lists before the moves. Run by tools/test_bar.py.

`HOMES` is the plan: each new place, the lists of the guard that have to name it, and the old places of what goes there. The planted cases are
changes of a small repository, judged with this tree's own lists: a file that moves, an edit and a new file at the new place ask; a comment and a
file elsewhere do not."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from bar_harness import HERE

import needs_sign

INVENTORY = "coral/config/lint-rules/tcb-inventory.toml"
ROOTS = "coral/tools/claim_roots.toml"
ASKS = {"PREMISE_PATHS", "sign"}  # what the claim reads there asks
TRUSTED = ASKS | {"STRICT", "BOUNDARY", INVENTORY}  # each file there asks: nothing proves it
LAYOUT = ("support", "graph", "plan", "runtime", "server")  # the folders of the accepted layout: each asks before a crate stands there
# {the new place: (the lists that have to name it, a file there, the old places)}. The path patterns for std/drivers and std/backends/<vendor> are test_bar_needs_sign.py's.
HOMES = {
    "runtime/submission/src/": (TRUSTED, "new.rs", ()),
    "support/real-axioms/src/": (TRUSTED, "new.rs", ("support/sha256/src/real",)),
    "core/theorems/src/": (ASKS, "new.rs", ("core/spec/src/",)),
    "plan/ir/src/": (ASKS, "model.rs", tuple("std/engine/plan-data/src/" + x for x in ("derived_links", "model", "plugin/law", "plugin/library", "plugin/op"))),
    "runtime/session/src/": (ASKS, "new.rs", ("runtime/execution/src/session/held_session",)),
    "runtime/executor/src/": (ASKS | {"LOCK_PATHS"}, "new.rs", ("runtime/serving/src/",)),
    "runtime/root-session/src/": (ASKS | {"LOCK_PATHS"}, "new.rs", ("engines/shared/mi210/src/session",)),
    "runtime/root-session/tests/": (ASKS | {"LOCK_PATHS"}, "new.rs", ("engines/shared/mi210/tests/gate_stays",)),
    "tests/simulated-driver/src/": (TRUSTED - {INVENTORY}, "new.rs", ()),  # believed in tests alone: it asks all the same
    "tests/simulated-backend/src/": ({"PREMISE_PATHS"}, "new.rs", ()),
    "tests/block-diffusion-plugins/src/": (ASKS | {"LOCK_PATHS"}, "new.rs", ()),
    **{f"{x}/fx/src/": (ASKS, "new.rs", ()) for x in LAYOUT},
    **{f"std/{x}/src/": (ASKS, "new.rs", ()) for x in ("drivers/hip", "drivers/cuda", "drivers/ffi", "backends/hip", "backends/cuda")},
}
# The lists of plugins that several serving roots name: what a server links.
SHARED_LISTS = ("std/formats/tensor/src/lists.rs", "std/kernels/host/src/weights.rs", "std/rewrites/deepseek4/src/lists.rs", "std/rewrites/quant/src/fp8.rs", "std/rewrites/dense/src/partition/laws.rs", "std/ops/dense/src/operators.rs")
# Trusted code that moves to a folder of its own. INVENTORY cannot name the place before a file is there (hygiene.py, rule-refs), so its line comes with the move, and
# `unlisted` says so if it does not.
MOVES_TRUSTED = ("std/drivers/", "std/backends/hip/", "std/backends/cuda/")
DEEP = "spec fn deep(r: R) -> bool { r.ok }"


def real(path: str) -> str:
    return (HERE.parent.parent / path).read_text()


def manifest(name: str) -> str:
    return f'[package]\nname = "{name}"\n[lints]\nworkspace = true\n'


def inventory_of(inventory: str) -> tuple[set[str], set[str]]:
    """What the list counts as trusted, and what it leaves out by name."""
    rule = tomllib.loads(inventory)["ast"]["rules"]["tcb-inventory"]
    counts, not_these = ({"coral/" + x.removesuffix("**") for x in rule[k]} for k in ("include", "exclude"))
    return counts, not_these


def unlisted(files: list[str], inventory: str) -> list[str]:
    """The source files at a place of MOVES_TRUSTED of which INVENTORY says nothing."""
    counts, not_these = inventory_of(inventory)
    there = [f for f in files if f.startswith(tuple("coral/" + x for x in MOVES_TRUSTED)) and "/src/" in f and f.endswith(".rs")]
    return [f for f in there if f not in not_these and not needs_sign.trusted(f, counts, not_these)]


def lists_of(path: str, roots: dict, inventory: str) -> set[str]:
    """The guard's lists that name `path`."""
    counts, not_these = inventory_of(inventory)
    on = {k for k in ("STRICT", "BOUNDARY", "LOCK_PATHS", "PREMISE_PATHS", "REPLAY_PATHS") if getattr(needs_sign, k).search(path)}
    return on | ({INVENTORY} if needs_sign.trusted(path, counts, not_these) else set()) | ({"sign"} if path.startswith((*roots["sign"], *roots["coming"])) else set())


class SignHomes(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="sign-homes."))
        self.addCleanup(shutil.rmtree, self.d)
        subprocess.run(["git", "init", "-q", str(self.d)], check=True)
        self.inventory = real(INVENTORY)
        self.roots = tomllib.loads(real(ROOTS))

    def commit(self, files: dict[str, str]) -> str:
        """A commit that holds `files` and no other."""
        for path in self.d.iterdir():
            if path.name != ".git":
                shutil.rmtree(path)
        for f, text in files.items():
            (self.d / f).parent.mkdir(parents=True, exist_ok=True)
            (self.d / f).write_text(text)
        git = ["git", "-C", str(self.d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false"]
        subprocess.run([*git, "add", "-A"], check=True)
        subprocess.run([*git, "commit", "-qm", "c", "--allow-empty"], check=True)
        return subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()

    def without(self, home: str) -> tuple[dict, str]:
        """This tree's lists as they would be if nobody had put `home` on them."""
        covers = lambda x: home.startswith(x) or x.startswith(home.removesuffix("src/"))  # noqa: E731
        roots = self.roots | {k: [x for x in self.roots[k] if not covers(x.removeprefix("coral/"))] for k in ("sign", "coming")}
        return roots, "".join(ln for ln in self.inventory.splitlines(True) if not ((m := re.match(r'  "([^"*]+)', ln)) and covers(m[1])))

    def claim_lists(self, home: str) -> list[tuple[str, dict]]:
        """(how `home` stands in the signed places, those of a small repository whose claim is `coral_e::claim`): as today, with the move landed (its line is
        up in `sign`), and left out."""
        mine = [x for k in ("sign", "coming") for x in self.roots[k] if f"coral/{home}".startswith(x)]
        out = []
        for how, sign, coming in (("today", [x for x in self.roots["sign"] if x in mine], self.roots["coming"]), ("landed", mine, [x for x in self.roots["coming"] if x not in mine]),
                                  ("left out", [], self.without(home)[0]["coming"])):
            out.append((how, self.roots | {k: [] for k in ("premises", "contracts", "ends")} | {"conclusions": ["coral_e::claim"], "sign": ["coral/core/spec/", *sign], "coming": coming}))
        return out

    def test_each_home_is_on_the_guards_lists(self):
        files = subprocess.run(["git", "-C", str(HERE), "ls-files", "-z", "--full-name", "--", ".."], capture_output=True, text=True, check=True).stdout.split("\0")
        self.assertEqual(needs_sign.INVENTORY, INVENTORY)
        for home, (wanted, sample, olds) in HOMES.items():
            with self.subTest(home):
                self.assertEqual(wanted - lists_of(f"coral/{home}{sample}", self.roots, self.inventory), set())
                roots, inventory = self.without(home)
                self.assertEqual(wanted - lists_of(f"coral/{home}{sample}", roots, inventory), wanted & {INVENTORY, "sign"})  # planted: nobody put it there
            for old in olds:
                there = [f for f in files if f.startswith(f"coral/{old}")]
                with self.subTest("each file, before it moves", old=old):
                    self.assertTrue(there or any(f.startswith(f"coral/{home}") for f in files), "the plan names a place that is not there")
                    folder = "coral/" + old.rpartition("/")[0] + "/"
                    self.assertEqual([(f, lost) for f in there if (lost := lists_of(f, self.roots, self.inventory) - lists_of(f"coral/{home}" + f.removeprefix(folder), self.roots, self.inventory))], [])

    def test_the_lists_that_the_roots_share_ask_as_a_root_does(self):
        """A root names its plugins, and each edit of a root asks. What several roots name stands in the crate that has the entries: each such file is on the same lists by its own name."""
        root = lists_of("coral/engines/shared/h100/src/lib.rs", self.roots, self.inventory)
        self.assertEqual(root, {"LOCK_PATHS", "PREMISE_PATHS", "sign"})
        for f in SHARED_LISTS:
            with self.subTest(f):
                self.assertTrue((HERE.parent / f).is_file())
                self.assertEqual(root - lists_of(f"coral/{f}", self.roots, self.inventory), set())
                beside = f"coral/{f.rpartition('/')[0]}/new.rs"  # a file beside it: nobody put that one on them
                self.assertIn(root - lists_of(beside, self.roots, self.inventory), ({"LOCK_PATHS", "sign"}, {"sign"}) if "/ops/" not in f else (set(),))

    def test_trusted_code_that_moves_is_in_the_inventory_from_its_first_file(self):
        files = subprocess.run(["git", "-C", str(HERE), "ls-files", "-z", "--full-name", "--", ".."], capture_output=True, text=True, check=True).stdout.split("\0")
        self.assertEqual(unlisted(files, self.inventory), [])
        # Planted: the move without its line, with it, and with a file that the list leaves out by name.
        moved, bare = ["coral/std/drivers/hip/src/graph.rs", "coral/std/backends/cuda/src/open.rs"], self.without("std/drivers/")[1]
        bare = "".join(ln for ln in bare.splitlines(True) if not ln.startswith('  "std/backends/cuda'))
        self.assertEqual(unlisted([*moved, "coral/std/backends/gpu/src/lib.rs", "coral/std/drivers/hip/README.md"], bare), moved)
        self.assertEqual(unlisted(moved, bare.replace("include = [\n", 'include = [\n  "std/drivers/**",\n')), moved[1:])
        self.assertEqual(unlisted(moved, bare.replace("exclude = [\n", 'exclude = [\n  "std/backends/cuda/src/open.rs",\n')), moved[:1])

    def test_trusted_code_asks_at_its_new_place(self):
        """A place that is a strict path alone, and not in the inventory, is armed by hand and asks for no sign: an axiom could change there and nobody would judge its text."""
        text = "/// Positive.\naxiom fn a() ensures exp() > 0;\n"
        for home in (h for h, (wanted, *_) in HOMES.items() if INVENTORY in wanted):
            # Where it comes from: a folder of the list, by the list, which any change may take a line from. One that goes on being trusted without the home's own line.
            folder = next(iter(re.findall(r'^  "([^"*]+/)\*\*"', self.without(home)[1], re.M)))
            old, new, more, far = f"coral/{folder}old.rs", f"coral/{home}lib.rs", f"coral/{home}more.rs", "coral/support/math/src/lib.rs"
            for name, inventory in (("on the list", self.inventory), ("left out", self.without(home)[1])):
                rest = {INVENTORY: inventory}
                there = self.commit(rest | {new: text})

                def asked(files: dict[str, str], base: str = there) -> tuple[set[str], list[str]]:
                    head = self.commit(rest | files)
                    asks, listed = needs_sign.lock_changes(self.d, base, head, needs_sign.changed_files(self.d, base, head))
                    return set(asks), listed
                with self.subTest(name, home=home):
                    on = name == "on the list"
                    self.assertEqual(asked({new: text}, self.commit(rest | {old: text}))[0], {old, new} if on else {old})  # the move
                    self.assertEqual(asked({new: text.replace("> 0", "> 1")}), ({new}, []) if on else (set(), []))
                    self.assertEqual(asked({new: text, more: "fn f() {}\n"}), ({more}, []) if on else (set(), []))
                    self.assertEqual(asked({}), ({new}, []) if on else (set(), []))  # it is gone
                    self.assertEqual(asked({new: text.replace("Positive", "Above zero")}), (set(), [new]) if on else (set(), []))
                    self.assertEqual(asked({new: text, far: "fn f() {}\n"}), (set(), []))

    def test_a_build_script_and_a_manifest_ask_in_each_folder_of_the_layout(self):
        """What a crate's build may put in its place: a build script, a build script that the manifest names, a vstd of its own."""
        for top in LAYOUT:
            at, plain = f"coral/{top}/fx", manifest("coral-fx")
            base = self.commit({INVENTORY: self.inventory, f"{at}/Cargo.toml": plain})
            for f, text, asks in ((f"{at}/build.rs", "fn main() {}\n", True), (f"{at}/Cargo.toml", plain.replace("[lints]", 'build = "x.rs"\n[lints]'), True), (f"{at}/Cargo.toml", plain + '[dependencies]\nvstd = "1"\n', True),
                                  (f"{at}/Cargo.toml", plain + "[dependencies]\nvstd.workspace = true\n", False), (f"{at}/README.md", "x\n", False)):
                with self.subTest(f, text=text):
                    head = self.commit({INVENTORY: self.inventory, f"{at}/Cargo.toml": plain, f: text})
                    self.assertEqual(set(needs_sign.lock_changes(self.d, base, head, needs_sign.changed_files(self.d, base, head))[0]), {f} if asks else set())

    def test_what_the_claim_reads_asks_at_its_new_place(self):
        """The same for homes of definitions (in runtime/executor each file asks, by LOCK_PATHS), whose move alone asks nothing: a definition with the same text means the same.
        A driver's file, and one of a vendor's backend, asks as what a compared replay rests on (REPLAY_PATHS) as well, on any list."""
        claim = "coral/std/engine/e/src/lib.rs"
        for home in ("core/theorems/src/", "runtime/session/src/", "std/drivers/hip/src/", "std/backends/hip/src/", *(f"{x}/fx/src/" for x in LAYOUT)):
            crate = "coral/" + home.split("/src/")[0]
            old, new, more = "coral/core/spec/src/old.rs", f"coral/{home}deep.rs", f"coral/{home}more.rs"
            replayed = {f for f in (new, more) if needs_sign.REPLAY_PATHS.search(f)}
            self.assertEqual(replayed, set() if "/hip/" not in home else {new, more})
            for how, roots in self.claim_lists(home):
                on = how != "left out"
                listing = "".join(f"{k} = {v!r}\n" for k, v in roots.items())
                rest = {ROOTS: listing, "coral/std/engine/e/Cargo.toml": manifest("coral-e"), "coral/core/spec/Cargo.toml": manifest("coral-spec"),
                        "coral/core/spec/src/lib.rs": "pub mod old;\n", f"{crate}/Cargo.toml": manifest("coral-home"), f"{crate}/src/lib.rs": "pub mod deep;\npub mod more;\n"}
                before = rest | {claim: "use coral_spec::old::deep;\npub open spec fn claim(r: R) -> bool { deep(r) }\n", old: f"/// How.\npub open {DEEP}\n"}
                after = rest | {claim: before[claim].replace("coral_spec::old", "coral_home::deep"), old: "\n", new: before[old]}
                with self.subTest(how, home=home), mock.patch.object(needs_sign, "ROOTS", roots):
                    was, there = self.commit(before), self.commit(after)

                    def asked(files: dict[str, str], base: str) -> tuple[set[str], list[str]]:
                        asks, listed, _ = needs_sign.measure(self.d, base, self.commit(files))
                        if files == after:
                            self.assertEqual(set(asks) & {new, more}, replayed & {new})
                        return set(asks) - replayed, [x for x in listed if x not in replayed]
                    deep, extra = "coral_home::deep::deep", "coral_home::more::extra"
                    said = lambda *keys: (set(keys), []) if on else (set(), [*keys])  # noqa: E731
                    self.assertEqual(asked(after, was), (set(), []) if on else ({deep}, []))  # a move out of the lists is never silent
                    self.assertEqual(asked(after | {new: after[new].replace("r.ok", "true")}, was), ({deep, "coral_e::claim"}, []))  # moved and edited: the claim reads another `deep`
                    self.assertEqual(asked(after | {new: after[new].replace("r.ok", "true")}, there), said(deep))
                    self.assertEqual(asked(after | {more: "pub open spec fn extra(r: R) -> bool { r.more }\n",
                                                    new: "use crate::more::extra;\n" + after[new].replace("r.ok", "extra(r)")}, there), said(deep, extra))
                    self.assertEqual(asked(after | {new: after[new].replace("How.", "Why.")}, there), (set(), []))
                    self.assertEqual(asked(after | {more: "pub open spec fn unread() -> bool { true }\n"}, there), (set(), []))
