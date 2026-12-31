"""A folder that moves is read by the same rules at its new place, or the bar names each rule that lost it. Run by tools/test_bar.py.

The small tree stands for a crate that moves from std/ to plan/: rules of config/lint-rules that read `std/**` alone read no
file of it after the move, and nothing else says so."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from bar_harness import HERE  # noqa: F401  (puts coral/tools on the path)

import move_rights

OLD, NEW = "coral/std/engine/plan-data/src/", "coral/plan/ir/src/"
RULES = "coral/config/lint-rules/"
INVENTORY = RULES + "tcb-inventory.toml"
# Each: the rule, what it reads, what it leaves out.
LOSE = {"no-new-open-spec": (["std/**"], []), "no-nested-ghost-seq": (["core/runtime/**", "std/**", "engines/**"], []),
        "table-send-callsite": (["std/engine/**"], ["std/engine/apart/**"]), "refusal-causes-asserted": (["std/**"], [])}
# tools/stop_list.py has folders of its own (SCOPES: what a kind reads, what it leaves out), which no list of config/lint-rules says.
STOP = "coral/tools/stop_list.py"
SCOPES = 'SCOPES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {{\n    "family": (("core/", "plan/", "std/"), ()),\n    "strdispatch": ({}, ("core/tcb/",)),\n}}\n'
KEEP = {"doc-comments": (["**"], []), "both-tiers": (["core/**", "plan/**", "std/**"], [])}
CODE = "".join(f"pub fn load{i}(x: u64) -> u64 {{\n    x + {i}\n}}\n" for i in range(7))


def rule(name: str, include: list[str], exclude: list[str]) -> str:
    say = lambda xs: "[" + ", ".join(f'"{x}"' for x in xs) + "]"  # noqa: E731
    return f"[ast.rules.{name}]\ninclude = {say(include)}\nexclude = {say(exclude)}\n"


class MovedPathsKeepTheirRules(unittest.TestCase):
    def git(self, *a: str) -> str:
        return subprocess.run(["git", "-C", str(self.d), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *a],
                              capture_output=True, text=True, check=True).stdout.strip()

    def commit(self, files: dict[str, str | None]) -> str:
        for rel, text in files.items():
            if text is None:
                (self.d / rel).unlink()
                continue
            (self.d / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.d / rel).write_text(text)
        self.git("add", "-A")
        self.git("commit", "-qm", "c", "--allow-empty")
        return self.git("rev-parse", "HEAD")

    def lost(self, head: dict[str, str | None], base: dict[str, str] | None = None) -> set[str]:
        """The rules that the check names for the move `head`, in a repository of its own."""
        self.d = Path(tempfile.mkdtemp(prefix="moved-paths."))
        self.addCleanup(shutil.rmtree, self.d)
        self.git("init", "-q")
        rules = {f"{RULES}{name}.toml": rule(name, *paths) for name, paths in {**LOSE, **KEEP}.items()}
        base_sha = self.commit({**rules, OLD + "data.rs": CODE, OLD + "ids.rs": CODE + "// ids\n", **(base or {})})
        return set(move_rights.judge(self.d, base_sha, self.commit(head))[0])

    def move(self, **widened: list[str]) -> dict[str, str | None]:
        lists = {f"{RULES}{name.replace('_', '-')}.toml": rule(name.replace("_", "-"), more, LOSE[name.replace("_", "-")][1]) for name, more in widened.items()}
        return {OLD + "data.rs": None, OLD + "ids.rs": None, NEW + "data.rs": CODE, NEW + "ids.rs": CODE + "// ids\n", **lists}

    def test_each_rule_that_lost_the_folder_is_named(self):
        self.assertEqual(self.lost(self.move()), set(LOSE))

    def test_control_the_same_move_with_the_lists_widened_is_green(self):
        everywhere = {name.replace("-", "_"): [*include, "plan/ir/**"] for name, (include, _) in LOSE.items()}
        self.assertEqual(self.lost(self.move(**everywhere)), set())

    def test_one_list_widened_leaves_the_others_named(self):
        self.assertEqual(self.lost(self.move(no_new_open_spec=["std/**", "plan/ir/**"])), set(LOSE) - {"no-new-open-spec"})

    def test_one_file_that_moves_alone_is_seen(self):
        """And a file that is edited on the way, one line of ten at most, is the same file."""
        for text in (CODE, CODE.replace("x + 3", "x + 30")):
            with self.subTest(text):
                self.assertEqual(self.lost({OLD + "data.rs": None, NEW + "data.rs": text}), set(LOSE))

    def test_a_move_in_two_steps_is_named_at_the_first(self):
        """The copy first, the old folder in a later change: git calls the new file a copy only when it is asked to look at every file."""
        copy = {rel: text for rel, text in self.move().items() if text is not None}
        self.assertEqual(self.lost(copy), set(LOSE))

    def test_a_part_of_a_file_counts_for_the_lists_of_trust_alone(self):
        """A file cut in three, or edited by more than one line of ten, or like one that stays: honest work that no line could lift."""
        old, base = "coral/core/tcb/planted/src/real.rs", {INVENTORY: rule("tcb-inventory", ["core/tcb/**"], []), RULES + "tcb-lint.toml": rule("tcb-lint", ["core/tcb/**"], [])}
        base[old] = CODE.replace("load", "fetch") + CODE.replace("load", "store") + CODE.replace("load", "drop")
        cut = {old: None, **{f"coral/core/fy/src/{name}.rs": CODE.replace("load", name) for name in ("fetch", "store", "drop")}}
        self.assertEqual(self.lost(cut, base=base), {"tcb-inventory"})
        self.assertEqual(self.lost({old: None, "coral/core/fy/src/real.rs": base[old].replace("store", "keep")}, base=base), {"tcb-inventory"})
        self.assertEqual(self.lost({"coral/core/fy/src/real.rs": base[old].replace("x + 1", "x + 10")}, base=base), {"tcb-inventory"})
        self.assertEqual(self.lost({old: None, "coral/core/fy/src/real.rs": base[old]}, base=base), {"tcb-inventory", "tcb-lint"})

    def test_a_trusted_file_that_leaves_the_inventory_is_named(self):
        """The axioms go to core/real-axioms, which the list of trusted code does not have."""
        old, new = "coral/core/tcb/planted/src/real.rs", "coral/core/real-axioms/src/lib.rs"
        base = {INVENTORY: rule("tcb-inventory", ["core/tcb/**"], []), old: CODE + "// real\n"}
        self.assertEqual(self.lost({old: None, new: CODE + "// real\n"}, base=base), {"tcb-inventory"})
        listed = {INVENTORY: rule("tcb-inventory", ["core/tcb/**", "core/real-axioms/**"], [])}
        self.assertEqual(self.lost({old: None, new: CODE + "// real\n", **listed}, base=base), set())

    def test_the_folders_of_a_tool_are_read_too(self):
        base = {STOP: SCOPES.format('("core/runtime/", "std/engine/")')}
        self.assertEqual(self.lost(self.move(), base=base), {*LOSE, "tools/stop_list.py:SCOPES[strdispatch]"})

    def test_control_the_tools_folders_widened(self):
        head = {**self.move(), STOP: SCOPES.format('("plan/ir/", "core/runtime/", "std/engine/")')}
        self.assertEqual(self.lost(head, base={STOP: SCOPES.format('("core/runtime/", "std/engine/")')}), set(LOSE))

    def test_control_a_file_left_out_by_its_own_line_which_moves_along(self):
        """The old path is judged by the base's lists and the new one by the head's: by the head's alone, the rule would seem to have read the
        old file, which only its exclude line at the base kept out."""
        old, new = "coral/support/sha256/src/real.rs", "coral/support/real-axioms/src/lib.rs"
        home = lambda path: {RULES + "axioms-at-home.toml": rule("axioms-at-home", ["**"], [path.removeprefix("coral/")])}  # noqa: E731
        self.assertEqual(self.lost({old: None, new: CODE + "// real\n", **home(new)}, base={old: CODE + "// real\n", **home(old)}), set())

    def test_control_a_file_deleted_or_added_is_no_move(self):
        self.assertEqual(self.lost({OLD + "ids.rs": None}), set())
        self.assertEqual(self.lost({"coral/plan/ir/src/other.rs": "pub struct Other;\n"}), set())

    def test_code_that_leaves_the_server_for_its_own_crates_tests(self):
        """A helper that only tests asked goes from src/ to tests/: it loses no guard, unless something that is built names a file there, and
        gains no right."""
        crate, other = "coral/std/fx/", "coral/std/fz/"
        manifest = '[package]\nname = "{}"\n'.format
        helper = CODE.replace("load", "slots")
        base = {crate + "Cargo.toml": manifest("fx"), other + "Cargo.toml": manifest("fz"), crate + "src/launch.rs": helper, crate + "src/lib.rs": "pub mod launch;\n", other + "src/lib.rs": "pub mod z;\n",
                "coral/verus-lint" + ".toml": '[ast]\ntest_files = ["*/**/tests/**"]\n', STOP: SCOPES.format('("std/",)')}
        there = {crate + "src/launch.rs": None, crate + "tests/common/slots.rs": helper, crate + "src/lib.rs": "pub mod kept;\n"}
        self.assertEqual(self.lost(there, base=base), set())
        named = {"a path into the folder": {crate + "src/lib.rs": '#[path = "../tests/common/mod.rs"]\nmod common;\n'},
                 "a path that an attribute gives": {crate + "src/lib.rs": '#[cfg_attr(x, path = "../tests/common/slots.rs")]\nmod slots;\n'},
                 "a raw text": {crate + "src/lib.rs": '#[path = r"../tests/common/slots.rs"]\nmod slots;\n'},
                 "a path in two texts": {crate + "src/lib.rs": 'include!(concat!(env!("CARGO_MANIFEST_DIR"), "/tests", "/common/slots.rs"));\n'},
                 "an include of another crate": {other + "src/lib.rs": 'include!(concat!(env!("CARGO_MANIFEST_DIR"), "/../fx/tests/common/slots.rs"));\n'},
                 "a program": {crate + "Cargo.toml": manifest("fx") + '\n[[bin]]\nname = "b"\npath = "tests/common/slots.rs"\n'}}
        for what, head in named.items():
            with self.subTest(what):
                self.assertIn("no-new-open-spec", self.lost({**there, **head}, base=base))
        for what, head in {"a test target": {crate + "Cargo.toml": manifest("fx") + '\n[[test]]\nname = "t"\npath = "tests/common/slots.rs"\n'},
                           "a path of another test": {crate + "tests/t.rs": '#[path = "common/slots.rs"]\nmod slots;\n'}}.items():
            with self.subTest(what):
                self.assertEqual(self.lost({**there, **head}, base=base), set())
        elsewhere = {**there, crate + "tests/common/slots.rs": None, other + "tests/common/slots.rs": helper}
        self.assertIn("no-new-open-spec", self.lost({k: v for k, v in elsewhere.items() if k != crate + "tests/common/slots.rs"}, base=base))
        right = {RULES + "right.toml": '[ast.rules.right]\nallow = ["**/tests/**"]\n'}
        self.assertEqual(self.lost(there, base={**base, **right}), {"right.allow"})

    def test_two_short_crate_roots_are_no_copies_of_each_other(self):
        """They share the attributes and the guard with which every verified crate begins (tests/simulated-driver beside held-session)."""
        root = ('//! {0}: a part.\n#![forbid(unsafe_code)]\n#![cfg_attr(not(verus_keep_ghost), allow(unused_variables, reason = "ghost-only items"))]\n\n// Planted negative controls only.\n'
                '#[cfg(not(coral_mutant_check))]\n#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]\n::core::compile_error!("mut-* features are planted");\n\npub mod {0};\n{1}').format
        old, new = "coral/std/held/src/lib.rs", "coral/core/driver/src/lib.rs"
        strict = {STOP: SCOPES.format('("std/",)')}  # a copy counts for the lists of trust alone
        self.assertEqual(self.lost({new: root("driver", "")}, base={old: root("held", ""), **strict}), set())
        # What is split out of a root into another file keeps its comments, and is found by them
        told = "".join(f"/// Part {i}: how a plan is cut.\n/// The first of them is what the claim names, {i}.\n/// And nothing of a step that never ran, {i}.\npub fn cut{i}(x: u64) -> u64 {{ x + {i} }}\n" for i in range(4))
        stays = "".join(f"pub fn stay{i}(x: u64) -> u64 {{\n    x + {i}\n}}\n" for i in range(40))
        self.assertEqual(self.lost({old: root("held", stays), "coral/core/driver/src/cut.rs": told}, base={old: root("held", stays + told), **strict}), {"tools/stop_list.py:SCOPES[strdispatch]"})
        code = {old: root("held", CODE.replace("load", "keep")), **strict}  # a root that holds code, copied but for a line
        self.assertEqual(self.lost({new: code[old].replace("x + 3", "x + 30")}, base=code), {"tools/stop_list.py:SCOPES[strdispatch]"})
