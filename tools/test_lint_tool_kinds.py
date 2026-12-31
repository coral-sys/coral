"""test_lint_tool_kinds.py: which rules another version of verus-lint can judge otherwise, on planted versions; and the controls that a check asks then."""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lint_tool_kinds as k  # noqa: E402
import test_lint  # noqa: E402

RULES = k.RULES
MOD = "pub mod a_rule;\npub mod b_rule;\npub mod c_rule;\n    let all: [BuiltIn; 3] = [\n        (\n            a_rule::ID,\n            a_rule::factory,\n        ),\n        (\n            b_rule::ID,\n            &[],\n        ),\n    ];\n"
TOOL = {"Cargo.lock": '[[package]]\nname = "syn"\nversion = "2.0.1"\n\n[[package]]\nname = "verus-lint-ast"\nversion = "0.8.1"\n', "crates/ast/Cargo.toml": '[package]\nversion = "0.8.1"\n', "crates/ast/src/parse.rs": "fn parse() {}\n",
        f"{RULES}mod.rs": MOD, **{f"{RULES}{x}_rule.rs": f'pub const ID: &str = "{x}_rule";\n' for x in "ab"}, f"{RULES}c_rule/mod.rs": 'use super::b_rule::helper;\npub const ID: &str = "c_rule";\n', "README.md": "x\n"}
NEXT = {"Cargo.lock": TOOL["Cargo.lock"].replace("0.8.1", "0.8.2"), "crates/ast/Cargo.toml": '[package]\nversion = "0.8.2"\n'}


class Kinds(unittest.TestCase):
    def between(self, edit: dict[str, str | None], next_version: bool = True) -> set[str] | str:
        """The kinds between TOOL and the version with `edit` on it (None: the file is gone), asked of a repository as the check asks one."""
        with tempfile.TemporaryDirectory() as d:
            git = lambda *a: subprocess.run(["git", "-C", d, "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
            git("init", "-q")
            git("config", "uploadpack.allowAnySHA1InWant", "true")
            revs = []
            for files in (TOOL, {**(NEXT if next_version else {}), **edit}):
                for f, text in files.items():
                    p = Path(d) / f
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.unlink(missing_ok=True) if text is None else p.write_text(text)
                git("add", "-A")
                git("commit", "-qm", "x", "--allow-empty")
                revs.append(git("rev-parse", "HEAD"))
            return k.changed(f"file://{d}", *revs)

    def test_a_rule_is_judged_anew_with_the_rules_that_use_its_code(self):
        a = TOOL[f"{RULES}a_rule.rs"]
        self.assertEqual(self.between({f"{RULES}a_rule.rs": a + "// more\n", "README.md": "y\n", "crates/ast/tests/t.rs": "x\n"}), {"a_rule"})
        self.assertEqual(self.between({f"{RULES}b_rule.rs": TOOL[f"{RULES}b_rule.rs"] + "pub fn helper() {}\n"}), {"b_rule", "c_rule"})
        self.assertEqual(self.between({}), set())
        far = {f"{RULES}far.rs": "use super::c_rule::walk;\npub const ID: &str = \"far\";\n", f"{RULES}b_rule.rs": TOOL[f"{RULES}b_rule.rs"] + "pub fn helper() -> bool { false }  // broken\n"}
        self.assertEqual(self.between(far), {"b_rule", "c_rule", "far"})  # a rule that the changed helper of another one breaks, by a third
        new = MOD.replace("pub mod c_rule;", "pub mod c_rule;\npub mod d_rule;").replace("BuiltIn; 3", "BuiltIn; 4").replace("    ];", "        (\n            d_rule::ID,\n            d_rule::NAMES,\n        ),\n    ];")
        self.assertEqual(self.between({f"{RULES}mod.rs": new, f"{RULES}d_rule.rs": 'pub const ID: &str = "d_rule";\n'}), {"d_rule"})
        self.assertEqual(self.between({f"{RULES}mod.rs": MOD.replace("pub mod a_rule;\n", ""), f"{RULES}a_rule.rs": None}), {"a_rule"})

    def test_what_is_under_every_rule_says_so(self):  # planted, each beside an edit that is narrow by itself
        a = {f"{RULES}a_rule.rs": TOOL[f"{RULES}a_rule.rs"] + "// more\n"}
        for why, edit, says in (("the parser", {"crates/ast/src/parse.rs": "fn parse() { }\n"}, "parse.rs is under every rule"), ("the parser uses the rule", {"crates/ast/src/parse.rs": "use crate::rules::a_rule::ID;\n"}, "parse.rs"),
                                ("a dependency", {"Cargo.lock": NEXT["Cargo.lock"].replace("2.0.1", "2.0.2")}, "Cargo.lock changes more"), ("another package's version", {"Cargo.lock": TOOL["Cargo.lock"].replace("2.0.1", "2.0.2")}, "of another package"),
                                ("a line of the list that is no row", {f"{RULES}mod.rs": MOD.replace("    ];", "    ];\n    all.truncate(1);")}, "truncate"), ("a kind of another name", {f"{RULES}a_rule.rs": 'pub const ID: &str = "other";\n'}, "holds the kind other"),
                                ("a new folder", {"build.rs": "fn main() {}\n"}, "build.rs")):
            got = self.between({**a, **edit})
            self.assertIsInstance(got, str, why)
            self.assertIn(says, got, why)
        used = self.between({**a, "crates/ast/src/parse.rs": TOOL["crates/ast/src/parse.rs"]})
        self.assertEqual(used, {"a_rule"})  # control

    def test_no_repository_is_no_answer(self):
        self.assertIn("cannot be compared", k.changed("file:///nowhere", "0" * 40, "1" * 40))


class Asked(unittest.TestCase):
    """What plan() asks for another version of verus-lint, on the real controls."""
    PINS = "coral/tools/lint-tools.env"

    def asked(self, kinds: set[str] | str) -> dict[str, list[str]]:
        now = (HERE / "lint-tools.env").read_text()
        old = re.sub(r"(?m)^VERUS_LINT_REV=\w+", f"VERUS_LINT_REV={'0' * 40}", now)
        suites = [f"coral/tools/test_{x}.py" for x in ("lint", "cap_delta", "pr_size", "bar")]
        with mock.patch.object(k, "changed", return_value=kinds), mock.patch.object(test_lint, "_base_and_head", return_value=(None, old, now)), mock.patch.dict(os.environ, {test_lint.PLAN_BASE_ENV: "HEAD"}):
            why, got = test_lint.plan([self.PINS], suites)
        self.assertIsNone(why)
        return got

    def test_the_controls_of_the_rules_that_are_judged_anew(self):
        got = self.asked({"doc_link_targets"})
        lint = got["coral/tools/test_lint.py"]
        self.assertTrue([t for t in lint if t.startswith("DocLink")], lint)
        self.assertIn("Clean.test_clean_tree_passes_both", lint)  # the unchanged tree under every rule
        self.assertTrue([t for t in lint if t.startswith("ToolBuild.")], lint)
        self.assertFalse([t for t in lint if t.startswith("WireDataOnly.")], lint)
        self.assertLess(len(lint), 120)
        self.assertEqual(got["coral/tools/test_cap_delta.py"], [])  # it starts the tool: whole
        self.assertNotIn("coral/tools/test_pr_size.py", got)
        self.assertGreater(len(self.asked({"data_only_crates"})["coral/tools/test_lint.py"]), 0)

    def test_every_control_when_it_can_be_every_rule(self):  # must ask the whole suite
        self.assertEqual(self.asked("crates/ast/src/parse.rs is under every rule")["coral/tools/test_lint.py"], [])

    def test_each_kind_of_the_rules_files_has_its_control(self):
        """A kind that a new version judges by other code and no control names would pass unseen: each rule of the workspace is named by a control, or its kind's other rules are."""
        import tomllib
        rules = [(i, r["kind"]) for f in sorted((test_lint.WS / test_lint.RULES_AT).glob("*.toml")) for i, r in tomllib.loads(f.read_text()).get("ast", {}).get("rules", {}).items()]
        src = test_lint._Source()
        named = {kind for i, kind in rules if any(src.string_lines(x, exact=True) for x in test_lint.lint_harness.with_family({i}))}
        self.assertEqual({kind for _, kind in rules} - named, set())


if __name__ == "__main__":
    unittest.main()
