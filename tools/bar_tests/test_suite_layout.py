import tempfile
import unittest
from pathlib import Path

from bar_harness import HERE, layout_problems

HARNESS = "import unittest\n\n\nclass ThingCase(unittest.TestCase):\n    def helper(self):\n        return 1\n"
PART = 'class Thing{n}:\n    PART_OF = "Thing"\n\n{body}'
CASE = "import unittest\n\n\nclass {name}(unittest.TestCase):\n    def test_one(self):\n        pass\n"


class SuiteLayout(unittest.TestCase):
    """The suite's layout (bar_harness.layout_problems, checked by tools/test_bar.py before it loads a test): tests
    live only in test files, one shared harness, no test file imports another, class names unique, and a part of a
    split class uses only its own members and its base's (so an edit of one file reaches only its own tests)."""

    def scratch(self, files: dict[str, str]) -> tuple[Path, Path]:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        d = Path(td.name) / "suite"
        d.mkdir()
        runner = Path(td.name) / "runner.py"
        runner.write_text(files.pop("RUNNER", "def main():\n    pass\n"))
        files.setdefault("bar_harness.py", HARNESS)
        for name, text in files.items():
            (d / name).write_text(text)
        return runner, d

    def test_real_layout_passes(self):
        self.assertEqual(layout_problems(HERE / "test_bar.py"), [])

    def test_good_scratch_layout_passes(self):  # positive control for the scratch layouts below
        runner, d = self.scratch({
            "test_a.py": PART.format(n="A", body="    def own(self):\n        return 2\n\n"
                                                "    def test_a(self):\n        self.helper(); self.own()\n"),
            "test_b.py": PART.format(n="B", body="    def test_b(self):\n        self.helper()\n"),
            "test_c.py": CASE.format(name="Plain")})
        self.assertEqual(layout_problems(runner, d), [])

    def test_a_test_in_the_runner_or_the_harness_is_refused(self):
        for where in ("RUNNER", "bar_harness.py"):
            with self.subTest(where=where):
                files = {where: CASE.format(name="Appended")}
                if where == "bar_harness.py":
                    files[where] += "\n\n" + HARNESS.split("\n\n\n", 1)[1]
                errs = layout_problems(*self.scratch(files))
                self.assertTrue(any("defines test `Appended.test_one`" in e for e in errs), errs)

    def test_a_part_using_another_parts_member_is_refused(self):
        errs = layout_problems(*self.scratch({
            "test_a.py": PART.format(n="A", body="    def own(self):\n        return 2\n\n    def test_a(self):\n"
                                                "        self.own()\n"),
            "test_b.py": PART.format(n="B", body="    def test_b(self):\n        self.own()\n")}))
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("uses Thing.own, which only suite/test_a.py defines; move it into ThingCase", errs[0])
        print(f"  [{self._testMethodName}] refused as expected: {errs[0]}")

    def test_a_member_in_two_parts_is_refused(self):
        errs = layout_problems(*self.scratch({
            "test_a.py": PART.format(n="A", body="    def test_same(self):\n        pass\n"),
            "test_b.py": PART.format(n="B", body="    def test_same(self):\n        pass\n")}))
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("Thing.test_same is also defined in suite/test_a.py", errs[0])

    def test_a_part_without_its_base_or_with_a_base_is_refused(self):
        errs = layout_problems(*self.scratch({"test_a.py": 'class OtherA:\n    PART_OF = "Other"\n\n'
                                                           "    def test_a(self):\n        pass\n"}))
        self.assertEqual(len(errs), 1, errs)
        self.assertIn("bar_harness.py has no OtherCase", errs[0])
        errs = layout_problems(*self.scratch({"test_a.py": 'import unittest\n\n\nclass ThingA(unittest.TestCase):\n'
                                                           '    PART_OF = "Thing"\n\n    def test_a(self):\n'
                                                           '        pass\n'}))
        self.assertTrue(any("has a base; parts are plain classes" in e for e in errs), errs)

    def test_imports_between_test_files_and_stray_modules_are_refused(self):
        errs = layout_problems(*self.scratch({"test_a.py": CASE.format(name="A"),
                                              "test_b.py": "from test_a import A\n" + CASE.format(name="B"),
                                              "helpers.py": "X = 1\n"}))
        self.assertEqual(len(errs), 2, errs)
        self.assertTrue(any("imports test file test_a" in e for e in errs), errs)
        self.assertTrue(any("helpers.py: not a test file" in e for e in errs), errs)
