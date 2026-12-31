import os
import subprocess
import sys
import tempfile
from pathlib import Path

from bar_harness import HERE


class BarPostmergeCrates:  # bar.sh step_test: ci/bar_postmerge_crates.txt's crates run after merge, not in the bar
    PART_OF = "Bar"

    # The census and integration crates take most of the test step's binary-seconds, several minutes of a bar. The bar
    # leaves their tests to coral-main-tests' push shards even when the diff edits them.

    def plant_list(self, text: str) -> None:
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        (ci / "bar_postmerge_crates.txt").write_text(text)
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "post-merge crate list"], check=True)
        self.commit("alpha/src/lib.rs", "// edit\n")  # the diff under test: alpha alone

    def test_an_edited_post_merge_crate_runs_no_tests_in_the_bar(self):
        self.plant_list("# comment\nalpha   # census crate\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), [], out)
        self.assertIn("the diff edits no test of these crates, theirs are left to coral-main-tests: alpha",
                      self.row(out, "test"))

    def test_control_a_crate_not_listed_still_runs(self):
        self.plant_list("beta\n")  # beta is not edited; alpha is not listed
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), ["alpha/alpha"], out)
        self.assertNotIn("the diff edits no test", self.row(out, "test"))

    # The PR's own tests stay pre-merge evidence (else a new test file of a post-merge crate merges with
    # all of its tests failing): the test modules the diff adds or edits in a
    # post-merge crate run, by module path, under the per-binary cap.

    def own_tests(self, edit: str, text: str = "#[test]\nfn t() {}\n") -> None:
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        (ci / "bar_postmerge_crates.txt").write_text("alpha\n")
        (self.ws / "alpha" / "src" / "lib.rs").write_text(
            (self.ws / "alpha" / "src" / "lib.rs").read_text() + "#[cfg(test)]\nmod switched_record_tests;\n")
        (self.ws / "alpha" / "src" / "switched_record_tests.rs").write_text("#[test]\nfn old() {}\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "post-merge crate list and a test module"], check=True)
        self.commit(edit, text)  # the diff under test

    def test_an_edited_test_module_of_a_post_merge_crate_runs(self):
        self.own_tests("alpha/src/switched_record_tests.rs")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), ["alpha/alpha switched_record_tests::"], out)
        self.assertIn("own tests run: alpha: the tests the diff adds or edits (unit: "
                      "switched_record_tests", self.row(out, "test"))

    STUB = {"STUB_TEST_TARGETS": " ".join(f"alpha:{t}" for t in ("calls", "idle", "behind", *(f"p{i}" for i in range(8)))), "STUB_TEST_FILTERS": "1", "STUB_TEST_BY_NAME": "1"}

    def helper(self, edit: str = "2", **files: str) -> None:
        """alpha, whose tests run behind the merge, has a shared helper in tests/support/, and the diff edits that alone."""
        use = '#[path = "support/x.rs"]\nmod x;\n'
        self.plant_list("alpha\n")
        helper = "pub fn count() -> u32 {\n    1\n}\npub fn far() -> u32 {\n    7\n}\n"
        for f, text in {"support/x.rs": helper, "calls.rs": use + "#[test]\nfn idle() {}\n#[test]\nfn counted() {\n    assert_eq!(x::count(), 1);\n}\n", "idle.rs": use + "#[test]\nfn idle() {}\n",
                        "behind.rs": "#![cfg(some_flag)]\n" + use + "#[test]\nfn counted() {\n    x::count();\n}\n", **files}.items():
            p = self.ws / "alpha/tests" / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        self.all("main")
        p = self.ws / "alpha/tests/support/x.rs"
        p.write_text(helper.replace("    1", f"    {edit}") if edit != "far" else helper.replace("7", "8"))
        self.all("edit")

    def all(self, message: str) -> None:
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", message], check=True)

    def test_an_edited_helper_of_such_a_crate_is_run_by_a_test_that_calls_it(self):  # else a wrong count in a helper passes the check
        self.helper()
        rc, out = self.bar(**self.STUB)
        self.assertEqual((rc, self.ran_binaries()), (0, ["alpha/calls --exact counted"]), out)
        self.assertRegex(self.row(out, "test"), r"^test +0 +\d{1,3}  ")  # its seconds: no name of this step may overwrite the lane's clock
        self.assertIn("; a test that calls an edited helper, in the quickest programs that have one: alpha/calls=counted", self.row(out, "test"))
        self.setUp()
        self.helper()
        rc, out = self.bar(**self.STUB, STUB_TEST_FAIL_NAMES="counted")  # must fail
        self.assertEqual(rc, 1, out)
        self.assertIn("test counted ... FAILED", out)

    def test_a_function_that_no_test_calls_runs_none(self):  # control
        self.helper("far")
        rc, out = self.bar(**self.STUB)
        self.assertEqual((rc, self.ran_binaries()), (0, []), out)

    def test_three_programs_at_most_run_an_edited_helper_the_quickest_on_main_first(self):
        body = '#[path = "support/x.rs"]\nmod x;\n#[test]\nfn %s() {\n    x::count();\n}\n'
        (self.ws.parent / "ci").mkdir(exist_ok=True)
        (self.ws.parent / "ci" / "main_test_costs.tsv").write_text("own\talpha\tt0\t30.0\t3\nown\talpha\tcounted\t20.0\t3\nown\talpha\tt1\t500.0\t3\n")  # helper commits it with the base
        self.helper(**{f"p{i}.rs": body % f"t{i}" for i in range(4)})
        rc, out = self.bar(**self.STUB)
        self.assertEqual((rc, sorted(self.ran_binaries())), (0, ["alpha/calls --exact counted", "alpha/p2 --exact t2", "alpha/p3 --exact t3"]), out)

    def test_each_way_to_the_edit_is_run_by_one_test(self):
        """A shared list of checks gained one; two functions of the file ask the list, the three tests that ran came through the first, and the second counts them: main was red in it."""
        lists = "fn listed() -> Vec<u32> {\n    vec![%s]\n}\npub fn one_by_one() -> usize {\n    listed().len()\n}\npub fn at_once() -> usize {\n    let n = listed().len();\n    assert_eq!(n, 1);\n    n\n}\n"
        body = '#[path = "support/x.rs"]\nmod x;\n#[test]\nfn %s() {\n    x::%s();\n}\n'
        files = {f"p{i}.rs": body % (f"t{i}", "at_once" if i == 3 else "one_by_one") for i in range(4)}
        for cost, ran, unseen in (("50.0", (0, 1, 3), False), ("500.0", (0, 1, 2), True)):  # the one that comes the other way is the slowest; one that takes longer than it would get is said, and left to main
            self.setUp()
            (self.ws.parent / "ci").mkdir(exist_ok=True)
            (self.ws.parent / "ci" / "main_test_costs.tsv").write_text(f"own\talpha\tt3\t{cost}\t3\n")
            self.helper(**files, **{"support/x.rs": lists % "1", "calls.rs": "#[test]\nfn idle() {}\n"})
            (self.ws / "alpha/tests/support/x.rs").write_text(lists % "1, 2")
            subprocess.run([*self.git, "add", "-A"], check=True)
            subprocess.run([*self.git, "commit", "-q", "--amend", "-m", "one more"], check=True)
            rc, out = self.bar(**self.STUB)
            self.assertEqual((rc, sorted(self.ran_binaries())), (0, [f"alpha/p{i} --exact t{i}" for i in ran]), out)
            self.assertEqual("; WAYS TO AN EDITED HELPER that no test runs here: 1 of alpha" in self.row(out, "test"), unseen, out)
        self.setUp()
        self.helper(**{**files, "p3.rs": files["p3.rs"].replace("#[test]", '#[test]\n#[ignore = "minutes"]')}, **{"support/x.rs": lists % "1", "calls.rs": "#[test]\nfn idle() {}\n"})
        (self.ws / "alpha/tests/support/x.rs").write_text(lists % "1, 2")
        subprocess.run([*self.git, "commit", "-qa", "--amend", "-m", "one more"], check=True)
        rc, out = self.bar(**self.STUB)
        self.assertNotIn("alpha/p3 --exact t3", self.ran_binaries(), out)  # it would run nothing and end green

    WAYS = "fn listed() -> usize {\n    %s\n}\n"

    def ways(self, each: int, costs: str, **files: str) -> tuple[list[str], str]:
        """The programs that run when `listed` is edited, which `each` functions of its file call (`way0`, ..), and the row of the tests."""
        self.setUp()
        (self.ws.parent / "ci").mkdir(exist_ok=True)
        (self.ws.parent / "ci" / "main_test_costs.tsv").write_text(costs)
        text = self.WAYS + "".join(f"pub fn way{i}() -> usize {{\n    listed()\n}}\n" for i in range(each))
        self.helper(**{f"{p}.rs": '#[path = "support/x.rs"]\nmod x;\n#[test]\nfn t_%s() {\n%s}\n' % (p, body) for p, body in files.items()}, **{"support/x.rs": text % "1", "calls.rs": "#[test]\nfn idle() {}\n"})
        (self.ws / "alpha/tests/support/x.rs").write_text(text % "2")
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-q", "--amend", "-m", "another list"], check=True)
        rc, out = self.bar(**self.STUB)
        self.assertEqual(rc, 0, out)
        return sorted(r.split()[0].split("/")[1] for r in self.ran_binaries()), self.row(out, "test")

    def test_more_than_six_ways_are_run_while_their_seconds_fit(self):
        """Six tests that took no time had every place, and the seventh, that asks the edited list by the way with the wrong count, was left: main was red in it."""
        files = {f"p{i}": f"    x::way{i}();\n" for i in range(8)}
        for cost, ran in (("50.0", 8), ("70.0", 7)):  # seven count ten seconds each: the eighth has 50 of the 120
            got, row = self.ways(8, f"own\talpha\tt_p7\t{cost}\t3\n", **files)
            self.assertEqual(got, [f"p{i}" for i in range(ran)], row)
            self.assertEqual("; WAYS TO AN EDITED HELPER that no test runs here: 1 of alpha" in row, ran == 7, row)

    def test_a_name_that_a_test_binds_itself_is_no_way_to_the_helper(self):
        """`let ask = |x| ..; ask(x)` counted as a call of the helper `ask`, so the way through it seemed run and nobody ran it."""
        quick = {p: "    x::way0();\n" for p in ("p1", "p2")}
        costs = "own\talpha\tt_p3\t50.0\t3\n"
        for own, slow in (("    let way1 = |n: usize| { n + 1 };\n    way1(1);\n    x::way0();\n", True), ("    let way1 = x::way1();\n    x::way0();\n    drop(way1);\n", False), ("    {\n        let way1 = 1;\n    }\n    x::way1();\n    x::way0();\n", False)):
            with self.subTest(own):  # the last two do call it: before the name is bound, and behind the block in which it is
                got, row = self.ways(2, costs, p0=own, **quick, p3="    x::way1();\n")
                self.assertEqual("p3" in got, slow, row)
                self.assertIn("p0", got)

    def test_when_the_callers_are_not_known_the_crates_tests_run(self):  # fail closed
        self.helper()
        bar = self.ws / "tools" / "bar.sh"
        text = bar.read_text()
        self.assertEqual(text.count("    found = []\n"), 1)
        bar.write_text(text.replace("    found = []\n", "    raise SystemExit('planted')\n"))
        rc, out = self.bar(**self.STUB)
        self.assertIn("which programs call an edited helper is not known", self.row(out, "test"))
        self.assertNotEqual(self.ran_binaries(), [], out)

    def test_an_edited_test_module_runs_beside_a_move_whose_paths_no_one_argument_holds(self):  # pm_test_scope reads them all
        self.plant_long_paths()
        self.own_tests("alpha/src/switched_record_tests.rs")
        self.move_long_paths()
        self.commit("alpha/src/switched_record_tests.rs", "// edit\n")
        rc, out = self.bar(base="HEAD~2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), ["alpha/alpha switched_record_tests::"], out)

    def test_edited_tests_in_a_folder_are_named_and_a_program_with_its_own_main_is_not(self):
        d = Path(tempfile.mkdtemp(dir=self.tmp)); prog = (HERE / "bar.sh").read_text().split("pm_test_scope() {", 1)[1].split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        for f in ("a/src/lib.rs", "a/tests/one.rs", "a/tests/two/main.rs", "a/tests/two/part.rs", "a/tests/walk/main.rs", "a/tests/walk/drive.rs", "a/tests/common/mod.rs", "a/tests/serve.rs"):
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text("#[test]\nfn t() {}\n")
        (d / "changed").write_text("".join(f"coral/a/tests/{f}\n" for f in ("one.rs", "two/part.rs", "walk/drive.rs", "common/mod.rs", "serve.rs")))
        for toml, says in (('[[test]]\nname = "walk"\nharness = false\n[[test]]\nname = "serve"\nharness = false\n', "|one,two|"), ('[[test]]\nname = "walk"\n', "|one,two,walk,serve|")):  # the second: control
            (d / "a" / "Cargo.toml").write_text(toml)
            r = subprocess.run([sys.executable, "-c", prog, str(d), "coral/", "a"], capture_output=True, text=True, env={**os.environ, "BAR_CHANGED_FILE": str(d / "changed")})
            self.assertEqual((r.stdout.strip(), r.stderr), (says, ""))
        # a file of an example with tests inside runs by the target that takes the example in; one without tests, and one that no target takes in, by none
        for f, text in {"examples/cat.rs": "mod cat;\n", "examples/cat/plain.rs": "fn p() {}\n", "examples/lines/main.rs": "", "examples/lines/part.rs": "#[test]\nfn t() {}\n",
                        "examples/cat/x_tests.rs": "#[test]\nfn t() {}\n", "examples/dog/x_tests.rs": "#[test]\nfn t() {}\n",
                        "tests/cat.rs": '#[path = "../examples/cat.rs"]\nmod cat;\n', "tests/lines_of.rs": '#[path = "../examples/lines/main.rs"]\nmod lines;\n'}.items():
            (d / "a" / f).parent.mkdir(parents=True, exist_ok=True)
            (d / "a" / f).write_text(text)
        for files, says in ((("cat/x_tests.rs", "cat/plain.rs"), "|cat|"), (("lines/part.rs",), "|lines_of|"), (("cat/plain.rs", "dog/x_tests.rs"), "||")):
            (d / "changed").write_text("".join(f"coral/a/examples/{f}\n" for f in files))
            r = subprocess.run([sys.executable, "-c", prog, str(d), "coral/", "a"], capture_output=True, text=True, env={**os.environ, "BAR_CHANGED_FILE": str(d / "changed")})
            self.assertEqual((r.stdout.strip(), r.stderr), (says, ""), files)
        # a module with its tests inside runs beside a *_tests.rs that is edited with it; one without tests is none
        (d / "a" / "src" / "lib.rs").write_text("mod race;\nmod plain;\nmod x_tests;\n")
        for n, text in (("race", "pub fn r() {}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn t() {}\n}\n"), ("plain", "pub fn p() {}\n"), ("x_tests", "#[test]\nfn t() {}\n")):
            (d / "a" / "src" / f"{n}.rs").write_text(text)
        (d / "changed").write_text("".join(f"coral/a/src/{f}.rs\n" for f in ("race", "plain", "x_tests")))
        r = subprocess.run([sys.executable, "-c", prog, str(d), "coral/", "a"], capture_output=True, text=True, env={**os.environ, "BAR_CHANGED_FILE": str(d / "changed")})
        self.assertEqual((r.stdout.strip(), r.stderr), ("race,x_tests||", ""))

    def test_a_failing_own_test_fails_the_bar(self):
        self.own_tests("alpha/src/switched_record_tests.rs")
        rc, out = self.bar(STUB_TEST_FAIL_ON="alpha/")
        self.assertEqual(rc, 1, out)
        row = self.row(out, "test")
        self.assertIn("FAILED: alpha/alpha (rc 101)", row)
        self.assertLess(int(row.split()[2]), 600, row)  # the row's seconds are the lane's, not a clock reading

    def test_a_non_test_edit_of_a_post_merge_crate_runs_none(self):  # control: unchanged
        self.own_tests("alpha/src/lib.rs", "// a non-test edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), [], out)
        self.assertIn("theirs are left to coral-main-tests: alpha", self.row(out, "test"))

    def test_an_unreadable_module_path_runs_the_crates_tests(self):  # negative control: fail closed, and say so
        self.own_tests("alpha/src/stray_tests.rs")  # declared by no `mod stray_tests;`
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), ["alpha/alpha"], out)
        self.assertIn("src/stray_tests.rs: its module path cannot be read", self.row(out, "test"))

    # A post-merge crate whose build.rs declares its test modules: no `mod
    # NAME;` line names a src/<name>_tests.rs, so without that list every edit runs the whole lib
    # binary into the 30 s cap.

    def derived_crate(self) -> None:
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        (ci / "bar_postmerge_crates.txt").write_text("alpha\n")
        src = self.ws / "alpha" / "src"
        (src / "lib.rs").write_text((src / "lib.rs").read_text() + "#[cfg(any(test, feature = \"t\"))]\npub mod scenarios;\n"
                                    'include!(concat!(env!("OUT_DIR"), "/test_modules.rs"));\nboot_test_modules!();\n')
        (src / "scenarios.rs").write_text("pub fn s() {}\n")
        (src / "one_tests.rs").write_text("#[test]\nfn one() {}\n")
        (src / "two_tests.rs").write_text("mod sub;\n#[test]\nfn two() {}\n")
        (src / "two_tests").mkdir()
        (src / "two_tests" / "sub.rs").write_text("#[test]\nfn sub() {}\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "build.rs-declared test modules"], check=True)

    def test_an_edited_build_rs_declared_test_module_runs_alone(self):  # negative control: not the whole binary
        self.derived_crate()
        self.commit("alpha/src/one_tests.rs", "#[test]\nfn one_more() {}\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), ["alpha/alpha one_tests::"], out)
        # a submodule of one (src/two_tests/sub.rs, declared by its parent's `mod sub;`) runs by its path
        self.commit("alpha/src/two_tests/sub.rs", "#[test]\nfn sub_more() {}\n")
        (self.stub / "bins.args").unlink()
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), ["alpha/alpha two_tests::sub::"], out)

    def test_an_edit_to_shared_test_code_of_such_a_crate_runs_it_whole(self):  # control
        self.derived_crate()
        self.commit("alpha/src/scenarios.rs", "pub fn s2() {}\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries(), ["alpha/alpha"], out)
        self.assertIn("src/scenarios.rs: shared test code of a crate whose build.rs declares its test modules",
                      self.row(out, "test"))
