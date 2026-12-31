import shutil
import subprocess

from bar_harness import HERE


class BarMainsOwn:  # bar.sh header, "Lint lane": a red test of a tool suite is asked once more on the merge base
    PART_OF = "Bar"

    # Without that question a request loses whole rounds of its check to tests that are red on main without it.

    SUITE = ("import pathlib\nimport unittest\n\n\nclass Tiny(unittest.TestCase):\n    def test_two(self):\n        self.assertEqual((pathlib.Path(__file__).parent / 'two.txt').read_text(), 'two')\n\n"
             "    def test_one(self):\n        self.assertEqual((pathlib.Path(__file__).parent / 'one.txt').read_text(), 'one')\n\n\nif __name__ == '__main__':\n    unittest.main()\n")

    def tiny(self, on_main: dict[str, str], here: dict[str, str], **env: str):
        """The check of a request that sets the files `here` of tools/, on a main that has `on_main`; its tool suites are one small suite that wants `one` in one.txt and `two` in two.txt."""
        tools = self.ws / "tools"
        for f in ("lint_controls_basediff.py", "lint_basediff.py", "main_red.py"):
            shutil.copy(HERE / f, tools / f)
        (tools / "test_tiny.py").write_text(self.SUITE)
        (tools / "lint_controls.sh").write_text(
            'cd "$(git rev-parse --show-toplevel)"; s=coral/tools/test_tiny.py r=0\necho "== lint-controls: python3 $s"\n[ -z "${STUB_DIES:-}" ] || exit 1\npython3 "$s" 2>&1 || r=$?\necho "lint-controls: rc $r after 0 s: python3 $s"\nexit $r\n')
        for f, text in {"one.txt": "one", "two.txt": "two", **on_main}.items():
            (tools / f).write_text(text)
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "main"], check=True)
        for f, text in {"other.txt": "mine", **here}.items():
            (tools / f).write_text(text)
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "the request"], check=True)
        return self.bar(**env)

    NAME = "coral/tools/test_tiny.py::Tiny."

    def test_a_test_that_is_red_on_main_without_the_request_is_mains(self):
        rc, out = self.tiny({"two.txt": "three"}, {})
        self.assertEqual(rc, 0, out)
        self.assertIn(f"\nMAIN'S OWN: {self.NAME}test_two\n", out)
        self.assertIn(f"; MAIN'S OWN: {self.NAME}test_two", self.row(out, "lint"))
        self.assertIn("test_two (__main__.Tiny", out)  # its own lines stand in the log

    def test_one_that_the_request_breaks_is_its_own(self):  # must fail
        rc, out = self.tiny({}, {"two.txt": "three"})
        self.assertEqual(rc, 1, out)
        self.assertIn("FAILED: tool-suites", self.row(out, "lint"))
        self.assertNotIn("MAIN'S OWN: ", out)

    def test_one_that_is_red_on_main_and_that_the_request_breaks_otherwise_stays_red(self):  # must fail
        rc, out = self.tiny({"two.txt": "three"}, {"two.txt": "four"})
        self.assertEqual(rc, 1, out)
        self.assertIn("fails on the merge base too, but for another reason", out)
        self.assertNotIn("MAIN'S OWN: ", out)

    def test_beside_one_of_mains_the_requests_own_stays_red(self):  # must fail
        rc, out = self.tiny({"two.txt": "three"}, {"one.txt": "none"})
        self.assertEqual(rc, 1, out)
        self.assertIn(f"\nMAIN'S OWN: {self.NAME}test_two\n", out)
        self.assertIn("FAILED: tool-suites", self.row(out, "lint"))

    def python(self, on_main: dict[str, str], here: dict[str, str]):
        """The same suite as one of the test lane's, which the request's edit of tool.py asks (ci/py_suites.py)."""
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        (ci / "hooks").mkdir(exist_ok=True)
        for f in ("py_suites.py", "suite_ran.py", "named_" + "paths.py", "hooks/size_" + "freeze.py"):
            shutil.copy(HERE.parent.parent / "ci" / f, ci / f)
        (ci / "test_tiny.py").write_text("# bar-reads: ci/tool.py\n" + self.SUITE)
        (self.ws / "tools" / "lint_controls.sh").write_text("exit 0\n")
        up = lambda files: {f"../../ci/{f}": text for f, text in files.items()}  # noqa: E731
        return self.tiny(up({"one.txt": "one", "two.txt": "two", "tool.py": "", **on_main}), up({"tool.py": "X = 1\n", **here}))

    def test_a_python_suite_of_the_test_lane_that_is_red_on_main_is_mains_too(self):  # planted from a check of ten minutes that was lost to a test of 3 ms
        rc, out = self.python({"two.txt": "three"}, {})
        self.assertEqual(rc, 0, out)
        self.assertIn("\nMAIN'S OWN: ci/test_tiny.py::Tiny.test_two\n", out)
        self.assertIn("; MAIN'S OWN: ci/test_tiny.py::Tiny.test_two; Python suites: 1 run in", self.row(out, "test"))
        self.assertNotIn("FAILED: ci/test_tiny.py", self.row(out, "test"))
        for why, on_main, here, mains in (("its own", {}, {"two.txt": "three"}, False), ("red there for another reason", {"two.txt": "three"}, {"two.txt": "four"}, False), ("its own beside it", {"two.txt": "three"}, {"one.txt": "none"}, True)):  # must fail
            self.setUp()
            rc, out = self.python(on_main, here)
            self.assertEqual((rc, "FAILED: ci/test_tiny.py" in self.row(out, "test"), "\nMAIN'S OWN: ci/test_tiny.py::Tiny.test_two\n" in out), (1, True, mains), why + out)

    def test_no_answer_is_red(self):  # must fail: a suite that died says nothing of its tests, and neither does a base run that is stopped
        rc, out = self.tiny({"two.txt": "three"}, {}, STUB_DIES="1")
        self.assertEqual(rc, 1, out)
        self.setUp()
        bar = self.ws / "tools" / "bar.sh"
        bar.write_text(bar.read_text().replace("\nBASE_S=120\n", "\nBASE_S=0.01\n"))
        rc, out = self.tiny({"two.txt": "three"}, {}, STUB_REAL_TIMEOUT="lint_controls_basediff.py")  # else the stand-in lets it run on
        self.assertEqual(rc, 1, out)
        self.assertNotIn("MAIN'S OWN: ", out)
