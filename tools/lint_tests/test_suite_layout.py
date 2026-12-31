"""Lint controls: class SuiteLayout (run by tools/test_lint.py; shared harness in lint_harness.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from lint_harness import (
    CORE_LIB, GONE, HERE, Tree, control_files, crate_path, fixed_paths, layout_problems, listed_file, module_of, trust_assumption,
)

CASE = "import unittest\n\n\nclass {name}(unittest.TestCase):\n    def test_one(self):\n        pass\n"


class SuiteLayout(unittest.TestCase):
    """The suite's layout (lint_harness.layout_problems, checked by tools/test_lint.py before it loads a control):
    tests live only in control files, one shared harness, no control file imports another, class names unique."""

    def scratch(self, files: dict[str, str]) -> tuple[Path, Path]:
        """A runner and a control directory holding `files` (names relative to the directory; "RUNNER" is the
        runner), plus an empty harness unless `files` gives one."""
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        d = Path(td.name) / "controls"
        d.mkdir()
        runner = Path(td.name) / "runner.py"
        runner.write_text(files.pop("RUNNER", "def main():\n    pass\n"))
        files.setdefault("lint_harness.py", "def helper():\n    pass\n")
        for name, text in files.items():
            (d / name).write_text(text)
        return runner, d

    def test_real_layout_passes(self):
        self.assertEqual(layout_problems(HERE / "test_lint.py"), [])

    def test_good_scratch_layout_passes(self):  # positive control for the scratch layouts below
        runner, d = self.scratch({"test_a.py": "from lint_harness import helper\n" + CASE.format(name="A"),
                                  "test_b.py": CASE.format(name="B")})
        self.assertEqual(layout_problems(runner, d), [])

    def test_a_test_appended_to_the_runner_is_refused(self):
        runner, d = self.scratch({"RUNNER": CASE.format(name="Appended")})
        errs = layout_problems(runner, d)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("runner.py:5: defines test `Appended.test_one`", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_a_test_in_the_harness_is_refused(self):
        runner, d = self.scratch({"lint_harness.py": CASE.format(name="InHarness")})
        errs = layout_problems(runner, d)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("lint_harness.py:5: defines test `InHarness.test_one`", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_a_second_helper_module_is_refused(self):
        runner, d = self.scratch({"helpers.py": "X = 1\n"})
        errs = layout_problems(runner, d)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("helpers.py: not a control file", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_a_control_file_importing_another_is_refused(self):
        for imp in ("from test_a import A\n", "import test_a\n"):
            with self.subTest(imp=imp):
                runner, d = self.scratch({"test_a.py": CASE.format(name="A"),
                                          "test_b.py": imp + CASE.format(name="B")})
                errs = layout_problems(runner, d)
                self.assertEqual(len(errs), 1, errs)
                self.assertIn("test_b.py:1: imports control file test_a", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected")

    def test_a_class_name_in_two_control_files_is_refused(self):
        runner, d = self.scratch({"test_a.py": CASE.format(name="Same"), "test_b.py": CASE.format(name="Same")})
        errs = layout_problems(runner, d)
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("class Same is also defined in", errs[0])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_no_control_names_a_real_file_by_its_path(self):
        self.assertEqual(fixed_paths(control_files()), [])

    def test_a_control_naming_a_real_file_is_refused(self):
        crate = str(Path(CORE_LIB).parent.parent)
        _, d = self.scratch({"test_a.py": f'class A:\n    def test_a(self):\n        self.t.append("{CORE_LIB}", "x")\n',
                             "test_b.py": f'class B:\n    def test_b(self):\n        self.t.dep_line("{crate}", "x")\n',
                             "test_c.py": f'class C:\n    def test_c(self):\n        self.t.write("{crate}-new/src/lib.rs", "x")\n',
                             "test_d.py": f'FIXTURE = {{"{CORE_LIB}": ""}}  # a tree of its own\n'})
        errs = fixed_paths(sorted(d.glob("test_*.py")))
        self.assertEqual([e.split(" by its path")[0] for e in errs],
                         [f"test_a.py:3: names {CORE_LIB} of the real tree", f"test_b.py:3: names {crate} of the real tree"])
        print(f"  [{self._testMethodName}] rejected as expected: {errs[0]}")

    def test_a_control_naming_a_crate_of_each_folder_is_refused(self):
        for top in ("support", "graph", "plan", "runtime", "server"):
            with self.subTest(top):
                _, d = self.scratch({"test_a.py": f'class A:\n    def test_a(self):\n        self.t.dep_line("{top}/fx", "x")\n'})
                self.assertEqual(fixed_paths([d / "test_a.py"], d), [])  # no such crate
                (d / top / "fx").mkdir(parents=True)
                (d / top / "fx/Cargo.toml").write_text("")
                self.assertEqual([e.split(" by its path")[0] for e in fixed_paths([d / "test_a.py"], d)], [f"test_a.py:3: names {top}/fx of the real tree"])

    def test_a_control_whose_file_is_gone_fails_and_says_so(self):
        """A finder that finds nothing never lets a control pass: every way to plant fails with the reason."""
        gone = "coral-planted-gone"
        no_crate = f"no crate of the workspace is named {gone}"
        for find, args, why in ((crate_path, (gone, "src/lib.rs"), no_crate), (module_of, (gone,), no_crate),
                                (module_of, ("coral-spec", "planted text no file holds"), "beside its root holds 'planted text"),
                                (listed_file, ("bytes", "coral-spec", "planted"), "rule bytes's planted list names no file"),
                                (trust_assumption, ("planted-gone",), "there is no trust assumption file")):
            lost = find(*args)
            self.assertTrue(lost.startswith(GONE), lost)
            with tempfile.TemporaryDirectory() as td:
                t = Tree(Path(td), copy=False)
                for plant in (lambda: t.append(lost, "x"), lambda: t.write(lost, "x"), lambda: t.edit(lost, "x", "y"),
                              lambda: t.dep_line(lost, "x"), lambda: t.add_dep(lost, lost)):
                    with self.assertRaises(AssertionError) as e:
                        plant()
                    self.assertIn(why, str(e.exception))
        with tempfile.TemporaryDirectory() as td, self.assertRaisesRegex(AssertionError, "a.rs, which is not in the tree"):
            Tree(Path(td), copy=False).append("a.rs", "x")
        print(f"  [{self._testMethodName}] rejected as expected: {why}")
