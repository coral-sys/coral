"""red_tests.py: what the `red-test:` lines of a red-fix's text name."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import red_tests  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


class Lines(unittest.TestCase):
    def read(self, *lines: str) -> list[tuple[str, ...]]:
        return red_tests.read(ROOT, "The cure.\r\n" + "".join(f"{x}\r\n" for x in lines) + "and `red-test: beta/beta::x` within a sentence\r\n")

    def test_a_test_of_a_rust_program(self):
        for line in ("red-test: beta/some_program::a::slow", "- `red-test: beta/some_program::a::slow`", "red-test: `beta/some_program::a::slow`, as main's run says", "> red-test: beta/some_program::a::slow (0.4 s)"):
            with self.subTest(line=line):
                self.assertEqual(self.read(line), [("rust", "beta/some_program::a::slow")])
        self.assertEqual(self.read("red-test: a/b::c, a/b::d", "red-test: a/b::c"), [("rust", "a/b::c"), ("rust", "a/b::d")])

    def test_a_test_of_a_library_named_without_it(self):  # `scaffold/sync::tests::x` ended a check behind 128 s of building: no program `sync`
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for f, text in {"s/src/lib.rs": "mod sync;\nmod empty;\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn x() {}\n}\n// mod gone\n", "s/src/sync.rs": "mod tests {\n    #[test]\n    fn current() {}\n}\n", "s/src/empty.rs": "fn f() {}\n"}.items():
                (root / f).parent.mkdir(parents=True, exist_ok=True)
                (root / f).write_text(text)
            target = lambda kind, name, src="x": {"kind": [kind], "name": name, "src_path": f"{d}/s/{src}"}  # noqa: E731
            there = [{"name": "a-scaffold", "manifest_path": f"{d}/s/Cargo.toml", "targets": [target("lib", "a_scaffold", "src/lib.rs"), target("test", "whole"), target("bin", "a-scaffold"), target("custom-build", "build-script-build")]},
                     {"name": "tool", "manifest_path": f"{d}/t/Cargo.toml", "targets": [target("bin", "tool")]}]
            with mock.patch.object(red_tests, "packages", lambda _: there):
                for name, want in (("a-scaffold/sync::tests::current", "a-scaffold/a_scaffold::sync::tests::current"), ("a-scaffold/tests::x", "a-scaffold/a_scaffold::tests::x"),
                                   *((n, n) for n in ("a-scaffold/a_scaffold::sync::x", "a-scaffold/whole::x", "a-scaffold/a-scaffold::x", "tool/tool::x", "nobody/x::y"))):
                    with self.subTest(name=name):
                        self.assertEqual(red_tests.read(root, f"red-test: {name}\n"), [("rust", want)])
                for name in ("a-scaffold/gone::x", "a-scaffold/empty::x"):  # must fail
                    word = name.split("/")[1].split(":")[0]
                    self.assertEqual(red_tests.read(root, f"red-test: {name}\n"), [("refused", f"{name}: a-scaffold has no program `{word}`, and its library no module of that name with tests; its programs: a-scaffold, a_scaffold, whole")])
            with mock.patch.object(red_tests, "packages", lambda _: []):  # control: no answer of cargo refuses nobody
                self.assertEqual(red_tests.read(root, "red-test: a-scaffold/gone::x\n"), [("rust", "a-scaffold/gone::x")])

    def test_the_real_case(self):
        if not red_tests.packages(ROOT):
            self.skipTest("no cargo here")
        self.assertEqual(self.read("red-test: coral-contract-scaffold/sync::tests::the_generated_files_are_current"), [("rust", "coral-contract-scaffold/coral_contract_scaffold::sync::tests::the_generated_files_are_current")])

    def test_what_an_earlier_check_showed_red(self):
        target = lambda kind, name, **more: {"kind": [kind], "name": name, **more}  # noqa: E731
        there = [{"name": "a-b", "targets": [target("lib", "a_b"), target("bin", "a-b"), target("test", "by-vocab"), target("test", "cards", **{"required-features": ["only-by-run-sh"]}), target("test", "slow", **{"required-features": ["x", "y"]}), target("custom-build", "gone")]}]
        for items, want in (("a-b/by_vocab=t::x", [("ask", "a-b", "by-vocab", "t::x", "a-b/by_vocab=t::x", "a-b/by-vocab=t::x")]),
                            ("a-b/slow=t", [("ask", "a-b", "slow", "t", "a-b/slow=t", "a-b[x,y]/slow=t")]),
                            ("a-b/by_vocab=gated", [("ask", "a-b", "by-vocab", "gated", "a-b/by_vocab=gated", "a-b[f]/by-vocab=gated")]),
                            ("a-b/a_b=::", [("ask", "a-b", "-", "::", "a-b/a_b=::", "a-b=::"), ("ask", "a-b", "a-b", "::", "a-b/a_b=::", "a-b/bin:a-b=::")]),
                            ("a-b/gone=t+no/no=t", [("gone", "a-b/gone=t"), ("gone", "no/no=t")]),
                            ("a-b/cards=t", [("cannot", "a-b/cards=t", "the fake-driver step alone starts this program now")]),
                            ("what", [("cannot", "what", "this check cannot read the name")]), ("", [])):
            with self.subTest(items=items):
                self.assertEqual(red_tests.before(there, "z=q a-b[f]/by-vocab=gated", items), want)

    def test_none_with_or_without_its_reason(self):
        for line in ("red-test: none, a proof", "red-test: none"):
            self.assertEqual(self.read(line), [("none", "said")])

    def test_a_red_that_is_no_test(self):
        words = "coral-plan-dataflow, error[E0425] cannot find function `lemma_plus_minus`"
        self.assertEqual(self.read(f"check-red: {words}"), [("check", words)])
        self.assertEqual(self.read(f"check-red: {words}", "red-test: a/b::c"), [("rust", "a/b::c")])  # a test that is named has to be cured, whatever else is said
        self.assertEqual(self.read(f"check-red: {words}", "red-test: none, a proof"), [("none", "said")])
        self.assertEqual(self.read("check-red:"), [])  # control: it says nothing

    def test_a_python_suite_with_and_without_coral_and_a_test(self):
        for name, ids in (("coral/tools/test_red_tests.py::Lines.test_x", ["Lines.test_x"]), ("tools/test_red_tests.py::Lines", ["Lines"]), ("tools/test_red_tests.py", [])):
            with self.subTest(name=name):
                self.assertEqual(self.read(f"red-test: {name}"), [("tool", "coral/tools/test_red_tests.py", *ids)])

    def test_a_file_of_a_split_suite_runs_through_its_suite(self):
        lint, bar = "coral/tools/test_" + "lint.py", "coral/tools/test_" + "bar.py"
        ((_, suite, *ids),) = self.read("red-test: tools/lint_tests/test_path_facts_opened.py")
        self.assertEqual((suite, {i.split(".")[0] for i in ids}), (lint, {"PathFactsOpened"}))
        self.assertGreater(len(ids), 1)
        self.assertEqual(self.read(f"red-test: coral/tools/lint_tests/test_path_facts_opened.py::{ids[0]}"), [("tool", lint, ids[0])])
        one = "test_one_that_cures_nothing_is_red"
        for cls in ("BarRedFix", "Bar"):  # the class in the file, and the one that main's log prints
            self.assertEqual(self.read(f"red-test: coral/tools/bar_tests/test_bar_red_fix.py::{cls}.{one}"), [("tool", bar, f"Bar.{one}")])
        gone = "coral/tools/bar_tests/test_bar_red_fix.py::Bar.test_gone"
        self.assertEqual(self.read(f"red-test: {gone}"), [("unread", gone)])

    def test_what_names_no_test_is_unread(self):  # must fail: none of these is handed to cargo or to python
        for line, words in (("tools/no_such_file.py", "tools/no_such_file.py"), ("coral/tools/../../x.py::T.t", "coral/tools/../../x.py::T.t"), ("coral-main-tests lint-controls Lines.test_x", "coral-main-tests"),
                            ("beta/some_program", "beta/some_program"), ("coral/tools/lint_tests/test_path_facts_opened.py::PathFactsOpened.test_gone", "coral/tools/lint_tests/test_path_facts_opened.py::PathFactsOpened.test_gone")):
            with self.subTest(line=line):
                self.assertEqual(self.read(f"red-test: {line}"), [("unread", words)])

    def test_an_unread_line_that_ends_in_a_tool_tests_name_says_its_file(self):  # `test_lint/lint_tests::..` is how main's log prints it
        name = "test_an_unread_line_that_ends_in_a_tool_tests_name_says_its_file"
        self.assertEqual(self.read(f"red-test: test_red/tools::Lines.{name}"), [("unread", f"test_red/tools::Lines.{name} (is it coral/tools/test_red_tests.py::Lines.{name}?)")])
        self.assertEqual(self.read("red-test: test_red/tools::Lines.test_nobody_has_this_one"), [("unread", "test_red/tools::Lines.test_nobody_has_this_one")])

    def test_a_text_without_such_a_line_names_nothing(self):  # control
        self.assertEqual(red_tests.read(ROOT, "red-tests: a/b::c\nno red-test: a/b::c\n"), [])


if __name__ == "__main__":
    unittest.main()
