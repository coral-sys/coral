"""Lint controls: class PlainExecFns (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import re
import tomllib

from lint_harness import WS, Base

RULE = "plain-exec-fns"
# Verified crates of the controls' own: one the inventory does not count, and one below the trusted base, which it does.
CRATE = "std/policy/planted"
LIB = f"{CRATE}/src/lib.rs"
COUNTED = "support/sha256/planted-tcb"
VERIFY = "\n[package.metadata.verus]\nverify = true\n"
CHECKED = "verus! {\npub fn planted_checked() {}\n}\n"


def rule_table(name: str) -> dict:
    return tomllib.loads((WS / "config/lint-rules" / f"{name}.toml").read_text())["ast"]["rules"][name]


class PlainExecFns(Base):
    """config/lint-rules/plain-exec-fns.toml (kind plain_exec_fns): the executable functions of verified crates that Verus
    does not check, by crate and one by one. The rule reports; it refuses nothing."""

    def crate(self, lib: str, at: str = CRATE, **files: str) -> None:
        self.t.new_crate(at, "coral-planted", files={"src/lib.rs": lib, **files})
        self.t.append(f"{at}/Cargo.toml", VERIFY)

    def lines(self) -> list[str]:
        out = self.t.vla_run(rules=(RULE,))
        self.assertEqual(out.returncode, 0, out.stdout)  # report only
        return [ln for ln in out.stdout.splitlines() if ln.startswith(f"note[{RULE}]")]

    def named(self, lines: list[str]) -> list[str]:
        """The planted functions the report `lines` name, each as file:line."""
        return [m[1] for ln in lines if (m := re.match(r"note\[[\w-]+\]: (\S+:\d+):\d+: \S+planted", ln))]

    def row(self, lines: list[str], crate: str) -> tuple[int, int, int]:
        """The crate's line of the report `lines`: (plain, in counted files, not)."""
        rows = [m for ln in lines if (m := re.match(
            rf"note\[{RULE}\]: {re.escape(crate)}: (\d+) executable function\(s\) outside `verus!`, (\d+) in files the "
            r"trusted-code inventory counts, (\d+) not", ln))]
        self.assertEqual(len(rows), 1, "\n".join(lines))
        return tuple(int(n) for n in rows[0].groups())

    def test_counted_is_the_inventorys_list(self):
        rule, inv = rule_table(RULE), rule_table("tcb-inventory")
        self.assertEqual(rule["counted"], [*inv["include"], *rule_table("tcb-test-inventory")["include"]])
        self.assertEqual(rule["uncounted"], inv["exclude"])

    def test_a_plain_function_in_a_verified_crate_is_reported(self):
        self.crate(CHECKED + "\npub fn planted_plain() {}\n")
        lines = self.lines()
        self.assertEqual(self.named(lines), [f"{LIB}:5"])
        self.assertEqual(self.row(lines, CRATE), (1, 0, 1))

    def test_a_function_verus_skips_is_reported(self):
        self.crate("verus! {\n#[verifier::external]\npub fn planted_skipped() {}\n}\n")
        self.assertEqual(self.named(self.lines()), [f"{LIB}:3"])

    def test_checked_and_test_functions_are_not(self):
        self.crate(CHECKED + "\n#[cfg(test)]\nmod tests {\n    fn planted_helper() {}\n    #[test]\n"
                             "    fn planted_test() {}\n}\n",
                   **{"tests/planted.rs": "fn planted_in_a_test_file() {}\n"})
        lines = self.lines()
        self.assertEqual(self.named(lines), [])
        # The crate has no line of its own: the last line names it among those that hold none.
        self.assertFalse([ln for ln in lines if ln.startswith(f"note[{RULE}]: {CRATE}: ")])
        total = [ln for ln in lines if " verified crate(s): " in ln]
        self.assertEqual(len(total), 1)
        self.assertIn(CRATE, total[0].split("; none in ", 1)[1])

    def test_a_function_in_a_counted_file_is_shown_as_counted(self):
        self.crate(CHECKED + "\npub fn planted_plain() {}\n", at=COUNTED)
        lines = self.lines()
        self.assertEqual(self.named(lines), [])
        self.assertEqual(self.row(lines, COUNTED), (1, 1, 0))

    def test_a_crate_that_is_not_verified_is_not_judged(self):
        self.t.new_crate(CRATE, "coral-planted-policy", files={"src/lib.rs": "pub fn planted_plain() {}\n"})
        self.assertEqual(self.named(self.lines()), [])

    def test_the_report_says_what_it_leaves_out(self):
        self.crate(CHECKED + "\n#[derive(Clone)]\npub struct PlantedS;\n"
                             "macro_rules! planted_writes {\n    ($n:ident) => {\n        pub fn $n() {}\n    };\n}\n"
                             "planted_writes!(planted_hidden);\n", **{"build.rs": "fn main() {}\n"})
        lines = self.lines()
        self.assertEqual(self.named(lines), [])
        mine = [ln for ln in lines if ln.startswith(f"note[{RULE}]: {CRATE}: ")]
        self.assertEqual(len(mine), 1)
        self.assertIn(f"left out: 1 macro_rules! that write a fn ({LIB}:7), 1 #[derive], the build script "
                      f"{CRATE}/build.rs", mine[0])
