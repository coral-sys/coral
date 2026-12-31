"""tools/needs_sign.py on code that moves: a definition that only has a new place asks nothing, and a move with one planted change asks for
it, of a definition and of a trusted file. Run by tools/test_bar.py.

The small crates stand for two real moves: a definition to another module, and a crate of trusted code to another
folder."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

from bar_harness import HERE  # noqa: F401  (puts coral/tools on the path)

import needs_sign

VERIFY, OLD, NEW = "coral/core/spec/", "coral/core/tcb/submit/src/", "coral/runtime/submission/src/"
INVENTORY = "coral/config/lint-rules/tcb-inventory.toml"
ROOTS = ('premises = ["verify::top::root"]\nconclusions = []\ncontracts = []\nends = []\nsign = ["coral/core/spec/"]\n'
         'outside = ["Some", "None", "Seq"]\n')
OK = "pub open spec fn ok(x: int) -> bool { x > 0 && x < 9 }"
CODE = "pub fn seat(row: u64) -> bool {\n    row < 7 && row != 3\n}\n"


def rs(body: str, before: str = "") -> str:
    return f"use vstd::prelude::*;\n{before}\nverus! {{\n{body}\n}}\n"


def listed(*folders: str) -> str:
    """The list of trusted folders, as paths under coral/."""
    return "[ast.rules.tcb-inventory]\ninclude = [" + ", ".join(f'"{x}**"' for x in folders) + "]\nexclude = []\n"


class MovedCode(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp(prefix="moved-code."))
        self.addCleanup(shutil.rmtree, self.d)
        self.addCleanup(setattr, needs_sign, "ROOTS", needs_sign.ROOTS)
        needs_sign.ROOTS = tomllib.loads(ROOTS)
        self.git("init", "-q")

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

    def asks(self, base: dict[str, str | None], head: dict[str, str | None]) -> set[str]:
        return set(needs_sign.measure(self.d, self.commit(base), self.commit(head))[0])

    # -------------------------------------------------------------- A definition moves to another module
    def moved(self, text: str, root: str = "ok(x)") -> set[str]:
        """The root names `ok` of module `a` by an import; `ok` moves to `b` with the text `text`."""
        src = VERIFY + "src/"
        top = lambda at, call: rs(f"pub open spec fn root(x: int) -> bool {{ {call} }}", f"use crate::{at}::ok;")  # noqa: E731
        base = {needs_sign.ROOTS_FILE: ROOTS, VERIFY + "Cargo.toml": '[package]\nname = "verify"\n', src + "lib.rs": "pub mod top;\npub mod a;\npub mod b;\n",
                src + "top.rs": top("a", "ok(x)"), src + "a.rs": rs(OK), src + "b.rs": rs("")}
        return self.asks(base, {src + "top.rs": top("b", root), src + "a.rs": rs(""), src + "b.rs": rs(text)})

    def test_a_definition_that_only_moved_asks_nothing(self):
        self.assertEqual(self.moved(OK), set())

    def test_a_moved_definition_with_a_clause_less_asks(self):
        self.assertIn("verify::b::ok", self.moved(OK.replace(" && x < 9", "")))

    def test_a_moved_definition_with_one_letter_changed_asks(self):
        self.assertIn("verify::b::ok", self.moved(OK.replace("x < 9", "x < 8")))

    # -------------------------------------------------------------- A crate of trusted code moves to another folder
    def carried(self, code: str = CODE, at: str = NEW, head_list: tuple[str, ...] = ("core/tcb/", "runtime/submission/"), stays: bool = False) -> set[str]:
        """`registration.rs` goes from OLD to `at` with the text `code`, and the head's list of trusted folders is `head_list`."""
        src = VERIFY + "src/"
        crate = {"Cargo.toml": '[package]\nname = "submit"\n', "src/lib.rs": "pub mod registration;\n", "src/registration.rs": code}
        old, new = OLD.removesuffix("src/"), at.removesuffix("src/")
        base = {needs_sign.ROOTS_FILE: ROOTS, VERIFY + "Cargo.toml": '[package]\nname = "verify"\n', src + "lib.rs": "pub mod top;\n",
                src + "top.rs": rs("pub open spec fn root(x: int) -> bool { x > 0 }"), INVENTORY: listed("core/tcb/"),
                **{old + name: text for name, text in {**crate, "src/registration.rs": CODE}.items()}}
        head = {INVENTORY: listed(*head_list), **{new + name: text for name, text in crate.items()}}
        return self.asks(base, head if stays else {**{old + name: None for name in crate}, **head})

    def test_a_moved_trusted_file_with_a_clause_less_asks(self):
        self.assertIn(NEW + "registration.rs", self.carried(CODE.replace(" && row != 3", "")))

    def test_a_moved_trusted_file_with_one_letter_changed_asks(self):
        self.assertIn(NEW + "registration.rs", self.carried(CODE.replace("row < 7", "row < 8")))

    def test_a_trusted_file_that_leaves_the_guard_asks(self):
        """The same text, at a place that the head's own list does not trust: from then on nobody is asked for it."""
        for elsewhere in ({"head_list": ("core/tcb/",)}, {"at": "coral/core/elsewhere/src/"}):
            with self.subTest(elsewhere):
                asked = self.carried(**elsewhere)
                self.assertTrue(any(x.endswith("/registration.rs") for x in asked), f"the file itself, not its manifest alone: {sorted(asked)}")

    def test_a_copy_of_a_trusted_file_asks(self):
        """The old file stays, so the new one is a second one and no move."""
        self.assertIn(NEW + "registration.rs", self.carried(stays=True))
