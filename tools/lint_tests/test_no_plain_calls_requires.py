"""Lint controls: class NoPlainCallsRequires (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import re

from lint_harness import Base

RULE = "no-plain-calls-requires"
CONFIG = f"config/lint-rules/{RULE}.toml"
# Crates of the controls' own: a verified one, and a plain one that depends on it.
LIB, USER = "std/policy/planted", "std/policy/planted-user"
VERIFY = "\n[package.metadata.verus]\nverify = true\n"
CHECKED = """pub mod inner;
pub use inner::PlantedTable;
verus! {
pub fn planted_need(x: u64)
    requires x < 10,
{ }
pub fn planted_asks(x: u64) -> (r: Result<(), u64>)
{ if x < 10 { planted_need(x); Ok(()) } else { Err(x) } }
}
"""
INNER = """verus! {
pub struct PlantedTable { n: u64 }
impl PlantedTable {
    pub fn new() -> PlantedTable { PlantedTable { n: 0 } }
    pub(crate) fn row(&self, i: u64)
        requires i < 3,
    { }
    pub fn cell(&self, i: u64)
        requires i < 3,
    { }
}
}
"""


class NoPlainCallsRequires(Base):
    """config/lint-rules/no-plain-calls-requires.toml (kind unchecked_requires): code Verus does not check calls no verified
    function that has a `requires`, except in the crates `pending` lists. A planted crate that Verus compiles is of a class
    the rule refuses, and so is one with no class."""

    def plant(self, lib: str = "", user: str = "") -> None:
        self.t.new_crate(LIB, "coral-planted", files={"src/lib.rs": CHECKED + lib, "src/inner.rs": INNER})
        self.t.append(f"{LIB}/Cargo.toml", VERIFY)
        self.t.new_crate(USER, "coral-planted-user", deps=[LIB], files={"src/lib.rs": user})

    def run_rule(self):
        """The rule over the two planted crates alone: neither calls another crate, and none of the tree calls them."""
        with self.t.alone(LIB, USER) as tree:
            return tree.vla_run(rules=(RULE,))

    def lines(self) -> list[str]:
        """The rule's refusals; the unchanged tree has none (class Clean checks that)."""
        out = self.run_rule()
        found = [ln for ln in out.stdout.splitlines() if ln.startswith(f"error[{RULE}]: ")]
        self.assertEqual(out.returncode, 1 if found else 0, out.stdout)
        return found

    def assert_one(self, *needles: str) -> None:
        found = self.lines()
        self.assertEqual(len(found), 1, "\n".join(found))
        for needle in needles:
            self.assertIn(needle, found[0])

    def test_plain_code_of_the_same_crate_is_refused(self):
        # Also in a submodule, where a restricted function is in reach.
        for call, callee, clause in self.cases((
                ("fn planted() { planted_need(3); }", "planted_need", "x < 10"),
                ("mod shell { fn planted() { super::PlantedTable::new().row(1); } }", "PlantedTable::row", "i < 3"))):
            with self.subTest(callee=callee):
                self.plant(lib=call + "\n")
                self.assert_one(f"{LIB}/src/lib.rs::planted calls `{callee}`: ", clause)

    def test_plain_code_of_another_crate_is_refused(self):
        # By its path, through a method, and through a re-export under another name.
        for body, callee in self.cases((
                ("fn planted() { coral_planted::planted_need(3); }", "planted_need"),
                ("fn planted(t: &coral_planted::PlantedTable) { t.cell(1); }", "PlantedTable::cell"),
                ("pub use coral_planted::planted_need as wanted;\nfn planted() { crate::wanted(3); }", "planted_need"))):
            with self.subTest(body=body):
                self.plant(user=body + "\n")
                self.assert_one(f"{USER}/src/lib.rs::planted calls `{callee}`: ")

    def test_a_function_whose_body_verus_skips_is_refused(self):
        self.plant(lib="verus! {\n#[verifier::external_body]\nfn planted() { planted_need(3); }\n}\n")
        self.assert_one("::planted calls `planted_need`: ")

    def test_a_call_that_cannot_be_settled_is_refused(self):
        self.plant(user="fn planted() { let t = planted_unknown!(); t.cell(1); }\n")
        call, count = sorted(self.lines(), key=lambda ln: "could not be settled" in ln)
        self.assertIn("::planted may call `PlantedTable::cell`: not settled", call)
        self.assertIn(": 1 call of code Verus does not check could not be settled", count)

    def in_class(self, klass: str) -> list[str]:
        """The rule's lines with a call from the planted plain crate, which is put in class `klass`."""
        self.plant(user="fn planted() { coral_planted::planted_need(3); }\n")
        self.t.edit("config/lint-rules/crate-classes.toml", f"\n{klass} = [", f'\n{klass} = ["{USER}",')
        return self.run_rule().stdout.splitlines()

    def levels(self, lines: list[str]) -> list[str]:
        """The level of each line on the planted plain crate's call."""
        return [ln.split("[")[0] for ln in lines if f"{USER}/src/lib.rs::planted calls" in ln]

    def test_a_trusted_crates_call_is_a_note(self):
        for klass, level in self.cases((("proposer", "error"), ("shell", "error"), ("trusted", "note"))):
            with self.subTest(klass=klass):
                self.assertEqual(self.levels(self.in_class(klass)), [level])

    def test_a_pending_crates_call_is_a_note(self):
        self.t.edit(CONFIG, "\npending = [", f'\npending = ["{USER}",')
        self.assertEqual(self.levels(self.in_class("shell")), ["note"])
        self.assertEqual(self.lines(), [])

    def test_a_pending_crate_without_a_call_is_refused(self):
        # So a crate leaves the list with its last call, and refuses from then on.
        self.plant(user="fn planted() {}\n")
        self.t.edit(CONFIG, "\npending = [", f'\npending = ["{USER}",')
        self.assert_one(f"pending entry `{USER}` keeps no call back")

    def test_the_calls_are_counted_by_class(self):
        def shell(lines: list[str]) -> int:
            row = [m for ln in lines if (m := re.match(
                rf"note\[{RULE}\]: calls Verus does not check, by the class of the calling crate: .*\bshell (\d+)", ln))]
            self.assertEqual(len(row), 1, "\n".join(lines))
            return int(row[0][1])
        before = shell(self.t.vla_run(rules=(RULE,)).stdout.splitlines())
        self.in_class("shell")
        self.assertEqual(shell(self.t.vla_run(rules=(RULE,)).stdout.splitlines()), before + 1)  # the whole tree's calls and one

    def test_what_must_pass(self):
        # A caller Verus checks; a callee without a clause; the way out: verified code checks and refuses by name.
        self.plant(lib="verus! {\nfn planted_checked() { planted_need(3); PlantedTable::new().row(1); }\n}\n",
                   user="fn planted() {\n    let _ = coral_planted::PlantedTable::new();\n"
                        "    if let Err(why) = coral_planted::planted_asks(3) { panic!(\"{why}\"); }\n}\n")
        self.assertEqual(self.lines(), [])
