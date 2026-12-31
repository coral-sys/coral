"""kv_schema.py controls: class SuiteLayout (schema/test_kv_schema.py runs every control file; this one
also runs alone). Shared helpers: kv_schema_harness.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kv_schema_harness import HERE, layout_problems

CASE = "import unittest\n\n\nclass {name}(unittest.TestCase):\n    def test_one(self):\n        pass\n"


class SuiteLayout(unittest.TestCase):
    """The suite's layout (kv_schema_harness.layout_problems, checked by the runner before it loads a control): tests
    live only in control files, one shared harness, no control file imports another, class names unique."""

    def scratch(self, files: dict[str, str]) -> tuple[Path, Path]:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        d = Path(td.name) / "controls"
        d.mkdir()
        runner = Path(td.name) / "runner.py"
        runner.write_text(files.pop("RUNNER", "def main():\n    pass\n"))
        files.setdefault("kv_schema_harness.py", "def helper():\n    pass\n")
        for name, text in files.items():
            (d / name).write_text(text)
        return runner, d

    def test_real_layout_passes(self):
        self.assertEqual(layout_problems(HERE / "test_kv_schema.py"), [])

    def test_good_scratch_layout_passes(self):  # positive control for the scratch layouts below
        runner, d = self.scratch({"test_a.py": "from kv_schema_harness import helper\n" + CASE.format(name="A"),
                                  "test_b.py": CASE.format(name="B")})
        self.assertEqual(layout_problems(runner, d), [])

    def test_a_test_in_the_runner_or_the_harness_is_refused(self):
        for where in ("RUNNER", "kv_schema_harness.py"):
            with self.subTest(where=where):
                runner, d = self.scratch({where: CASE.format(name="Appended")})
                errs = layout_problems(runner, d)
                self.assertEqual(len(errs), 1, errs)
                self.assertIn(":5: defines test `Appended.test_one`", errs[0])

    def test_a_second_helper_module_is_refused(self):
        errs = layout_problems(*self.scratch({"helpers.py": "X = 1\n"}))
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("helpers.py: not a control file", errs[0])

    def test_a_control_file_importing_another_is_refused(self):
        errs = layout_problems(*self.scratch({"test_a.py": CASE.format(name="A"),
                                              "test_b.py": "from test_a import A\n" + CASE.format(name="B")}))
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("test_b.py:1: imports control file test_a", errs[0])

    def test_a_class_name_in_two_control_files_is_refused(self):
        errs = layout_problems(*self.scratch({"test_a.py": CASE.format(name="Same"),
                                              "test_b.py": CASE.format(name="Same")}))
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("class Same is also defined in", errs[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
