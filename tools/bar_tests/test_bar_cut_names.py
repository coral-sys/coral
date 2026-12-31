import shutil
import subprocess

from bar_harness import HERE


class BarCutNames:  # bar.sh header, "Test lane, the 30 s cap": a binary stopped at the cap names the tests it left
    PART_OF = "Bar"

    # A binary stopped at the cap may have passed nearly all of its tests, with one or two slow ones left. The report
    # names what was left, so a reader sees what pre-merge coverage was lost.

    LIST = "a::fast: test\na::slow: test\nb::slow: test\nb::skipped: test\n"

    def cut_bar(self, **env: str):
        return self.bar(BAR_TEST_CAP_S="1", STUB_TEST_SLEEP="20", STUB_TEST_SLEEP_ON="gamma/", STUB_TEST_LIST=self.LIST,
                        STUB_TEST_PRE="running 4 tests\ntest a::fast ... ok\ntest b::skipped ... ignored",
                        RUST_TEST_THREADS="4", **env)  # four threads: every test ran from the start

    def test_a_cut_binary_names_the_tests_that_printed_no_result(self):
        rc, out = self.cut_bar()
        self.assertEqual(rc, 0, out)  # the cap does not fail the bar
        self.assertIn("gamma/gamma (1 passed first; unfinished: a::slow b::slow)", self.row(out, "test"))
        self.assertIn("bar.sh: stopped at the 1 s cap after 1 passed; unfinished, left to coral-main-tests: a::slow b::slow",
                      out)

    def test_a_program_killed_by_the_clock_is_red_only_by_a_test_that_failed(self):  # 137: it did not end at its limit and was killed 5 s later (a test of it may have failed before)
        rc, out = self.bar(STUB_TEST_RC="137")
        self.assertEqual(rc, 0, out)
        self.assertIn("left to coral-main-tests: ", self.row(out, "test"))
        rc, out = self.bar(STUB_TEST_RC="137", STUB_TEST_PRE="test a::slow ... FAILED")
        self.assertEqual(rc, 1, out)
        self.assertIn("(rc 137)", self.row(out, "test"))

    def test_an_ignored_test_is_not_named_as_left(self):
        """No `#[ignore]` test is named as left to coral-main-tests, which never runs one."""
        rc, out = self.cut_bar(STUB_TEST_IGNORED="b::slow: test\n")
        self.assertEqual(rc, 0, out)
        self.assertIn("gamma/gamma (1 passed first; unfinished: a::slow)", self.row(out, "test"))
        self.assertIn("CAP-LEFT: 1 test left by the cap (1 s), run after merge by coral-main-tests: a::slow\n", out)
        # control: a binary that does not say which are ignored keeps both
        rc, out = self.cut_bar(STUB_TEST_IGNORED="b::slow: test\n", STUB_TEST_IGNORED_RC="1")
        self.assertIn("unfinished: a::slow b::slow)", self.row(out, "test"))
        # control: a harness that does not know --ignored lists all its tests again
        rc, out = self.cut_bar(STUB_TEST_IGNORED=self.LIST)
        self.assertIn("unfinished: a::slow b::slow)", self.row(out, "test"))

    def test_without_a_listing_the_binary_alone_is_named(self):  # control: the listing fails, the old report
        rc, out = self.cut_bar(STUB_TEST_LIST_RC="1")
        self.assertEqual(rc, 0, out)
        row = self.row(out, "test")
        self.assertIn("over the 1 s cap, left to coral-main-tests: gamma/gamma", row)
        self.assertNotIn("unfinished", row)

    def test_a_binary_that_finishes_names_nothing(self):  # control: no cap, no unfinished list
        rc, out = self.bar(STUB_TEST_LIST=self.LIST, STUB_TEST_PRE="test a::fast ... ok")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("unfinished", out)

    # The tests a cap left run once more, sharded: a few slow ones can hold the threads for the whole cap and leave
    # hundreds of tests, most of them well under a second.

    CHEAP = "a::fast: test\na::slow: test\nb::cheap: test\nc::cheap: test\nd::cheap: test\n"

    def two_thread_bar(self, **env: str):
        """gamma's first run is cut with a::fast passed; two threads: a::slow ran from the start, b::cheap was
        running, c::cheap and d::cheap had not started. Its later runs print a result per name."""
        return self.bar(**{"BAR_TEST_CAP_S": "3", "STUB_TEST_SLEEP": "20", "STUB_TEST_SLEEP_ON": "gamma/gamma  ",
                           "STUB_TEST_LIST": self.CHEAP, "STUB_TEST_PRE": "test a::fast ... ok",
                           "RUST_TEST_THREADS": "2", "STUB_TEST_BY_NAME": "1", **env})

    def gamma_runs(self) -> list[str]:
        return [r for r in self.ran_binaries() if r.startswith("gamma/gamma")]

    def test_the_cheap_tests_a_cap_left_run_again(self):
        rc, out = self.two_thread_bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.gamma_runs(), ["gamma/gamma", "gamma/gamma --exact b::cheap",
                                             "gamma/gamma --exact c::cheap d::cheap"])
        row = self.row(out, "test")
        self.assertIn("; 1 test left by the cap; ", row)
        self.assertIn("gamma/gamma (4 passed first; unfinished: a::slow)", row)
        self.assertIn("\nCAP-LEFT: 1 test left by the cap (3 s), run after merge by coral-main-tests: a::slow\n", out)

    def test_a_cheap_test_that_fails_in_its_second_run_fails_the_bar(self):  # must fail
        rc, out = self.two_thread_bar(STUB_TEST_FAIL_NAMES="d::cheap")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAILED: gamma/gamma (rc 101)", self.row(out, "test"))
        self.assertIn("test d::cheap ... FAILED", out)

    def test_a_test_cut_twice_is_listed_as_left(self):
        rc, out = self.two_thread_bar(STUB_TEST_SLOW_NAMES="c::cheap")
        self.assertEqual(rc, 0, out)
        self.assertIn("; 3 tests left by the cap; ", self.row(out, "test"))
        self.assertIn("run after merge by coral-main-tests: a::slow c::cheap d::cheap", out)
        self.assertEqual(len(self.gamma_runs()), 3)  # no third run

    def test_every_test_done_in_the_second_run_leaves_none(self):
        rc, out = self.two_thread_bar(STUB_TEST_PRE="test a::fast ... ok\ntest a::slow - should panic ... ok")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.gamma_runs(), ["gamma/gamma", "gamma/gamma --exact b::cheap c::cheap",
                                             "gamma/gamma --exact d::cheap"])
        self.assertNotIn("left by the cap", out)
        self.assertNotIn("over the 3 s cap", out)

    def test_a_heavy_leftover_is_listed_and_not_run_again(self):
        # a named test's own run has no heavy skip; here the split is asked directly
        text = (self.ws / "tools" / "bar.sh").read_text()
        fn = text[text.index("cut_shards() {"):]
        fn = fn[:fn.index("\n}\n") + 3]
        out = subprocess.run(["bash", "-c", fn + "cut_shards 2 $'x::heavy\\ny::heavy'"], input=(
            "1\ta::first\n3\tb::running\n4\tx::heavy\n9\tc::waiting\n"), capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.splitlines(), ["left a::first", "started b::running", "left x::heavy",
                                                   "waiting c::waiting"])

    def test_a_post_merge_crates_binary_runs_many_tests_at_once(self):
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        (ci / "bar_postmerge_crates.txt").write_text("gamma\n")
        self.commit("gamma/src/x_tests.rs", "#![cfg(test)]\n", "main")
        with open(self.ws / "gamma" / "src" / "lib.rs", "a") as f:
            f.write("mod x_tests;\n")
        self.commit("gamma/src/x_tests.rs", "#![cfg(test)]\n// the PR's edit\n")
        rc, out = self.bar(STUB_TEST_ENV="1")
        self.assertEqual(rc, 0, out)
        self.assertIn("gamma/gamma RUST_TEST_THREADS=256 nice=10", out)
        rc, out = self.bar(STUB_TEST_ENV="1", RUST_TEST_THREADS="3")  # a set value is kept
        self.assertIn("gamma/gamma RUST_TEST_THREADS=3 ", out)

    def test_every_test_started_means_no_second_run(self):
        # five tests, four threads: all had started when the cap came, so a second run would repeat the first
        rc, out = self.two_thread_bar(RUST_TEST_THREADS="4")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.gamma_runs(), ["gamma/gamma"])
        self.assertIn("4 tests left by the cap", self.row(out, "test"))

    def test_only_heavy_leftovers_start_no_second_run(self):
        rc, out = self.two_thread_bar(STUB_TEST_LIST="a::slow: test\nb::slow: test\n", STUB_TEST_PRE="running 2 tests")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.gamma_runs(), ["gamma/gamma"])
        self.assertIn("2 tests left by the cap", self.row(out, "test"))

    # A new test that the cap left runs once more alone, up to NEW_TEST_S: else a test of many minutes passes the bar
    # as "1 test left by the cap" and then cuts every coral-main-tests run at its limit.

    def new_test_bar(self, new: str, **env: str):
        """gamma is cut with a::fast passed, a::slow (the base has it) and `new` unfinished: both ran from the start."""
        return self.bar(**{"BAR_TEST_CAP_S": "1", "BAR_NEW_TEST_S": "8", "STUB_TEST_SLEEP": "3",
                           "STUB_TEST_SLEEP_ON": "gamma/gamma  ", "STUB_TEST_BY_NAME": "1", "RUST_TEST_THREADS": "4",
                           "STUB_TEST_LIST": f"a::fast: test\na::slow: test\n{new}: test\n",
                           "STUB_TEST_PRE": "test a::fast ... ok", "STUB_TEST_SLOW_NAMES": new, **env})

    def test_a_new_test_over_its_limit_fails_the_bar_by_name(self):  # must fail
        rc, out = self.new_test_bar("a::just_added", STUB_TEST_SLEEP="20", BAR_NEW_TEST_S="2")
        self.assertEqual(rc, 1, out)
        self.assertIn("NEW TESTS OVER 2 s ALONE: a::just_added ", self.row(out, "test"))
        self.assertIn("CAP-LEFT: 1 test left by the cap (1 s), run after merge by coral-main-tests: a::slow\n", out)

    def test_a_new_test_is_judged_by_its_processor_seconds(self):
        """A loaded host takes over 60 s by the clock for far less processor work, so a test cut by the clock is not a failure."""
        limit, slow = {"STUB_TEST_SLEEP": "20", "BAR_NEW_TEST_S": "4"}, "new tests that did not end in 4 s on this host: a::just_added ("
        rc, out = self.new_test_bar("a::just_added", STUB_TEST_BUSY_S="1.5", **limit)
        self.assertEqual(rc, 1, out)  # the host was slow: no answer, and nothing failed
        self.assertIn(slow, self.row(out, "test"))
        self.assertIn("CUT AT ITS LIMIT, SO RED; nothing else failed: NEW TEST NOT RUN", self.row(out, "test"))
        self.assertIn("\nNOT RUN: gamma=a::just_added\n", out)
        self.assertNotIn("FAILURES:", out)
        for busy in ("0", "9"):  # must fail: it waits and does nothing, so it may hang; it takes its limit of processor seconds, so it is dear for main too
            with self.subTest(busy):
                self.setUp()
                rc, out = self.new_test_bar("a::just_added", STUB_TEST_BUSY_S=busy, **limit)
                self.assertEqual(rc, 1, out)
                self.assertIn("NEW TESTS OVER 4 s ALONE: a::just_added ", self.row(out, "test"))

    def test_a_lone_new_test_with_no_known_part_in_its_name_is_new(self):  # must fail
        # the base has no part of any leftover's name: the search of the base prints nothing
        rc, out = self.new_test_bar("just_added", STUB_TEST_SLEEP="20", BAR_NEW_TEST_S="2",
                                    STUB_TEST_LIST="a::fast: test\njust_added: test\n")
        self.assertEqual(rc, 1, out)
        self.assertIn("NEW TESTS OVER 2 s ALONE: just_added ", self.row(out, "test"))
        self.assertNotIn("CAP-LEFT", out)

    def test_a_new_test_that_ends_in_its_limit_is_timed_and_not_left(self):
        rc, out = self.new_test_bar("a::just_added")
        self.assertEqual(rc, 0, out)
        # never a::slow; the second lone run is the test's cost (test_bar_test_cost.py)
        self.assertEqual(self.gamma_runs(), ["gamma/gamma"] + 2 * ["gamma/gamma --exact a::just_added"])
        self.assertRegex(self.row(out, "test"), r"; new tests over the cap, timed alone: a::just_added (?:[3-9]|[1-9]\d+) s")
        self.assertIn("CAP-LEFT: 1 test left by the cap (1 s), run after merge by coral-main-tests: a::slow\n", out)

    def test_a_new_name_that_a_macro_gives_an_old_test_is_new(self):
        rc, out = self.new_test_bar("added_family::slow", STUB_TEST_SLEEP="20", BAR_NEW_TEST_S="2")  # must fail
        self.assertEqual(rc, 1, out)
        self.assertIn("NEW TESTS OVER 2 s ALONE: added_family::slow ", self.row(out, "test"))

    def test_a_new_test_that_fails_alone_fails_the_bar(self):  # must fail
        rc, out = self.new_test_bar("a::just_added", STUB_TEST_FAIL_NAMES="a::just_added")
        self.assertEqual(rc, 1, out)
        self.assertIn("test a::just_added ... FAILED", out)
        self.assertNotIn("NEW TESTS OVER", out)

    def test_a_slow_test_the_base_has_is_left_as_before(self):  # control: the same time, an old name
        rc, out = self.new_test_bar("b::slow", STUB_TEST_SLEEP="20", BAR_NEW_TEST_S="2")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.gamma_runs(), ["gamma/gamma"])
        self.assertIn("2 tests left by the cap", self.row(out, "test"))

    # An edited test that the cap left (else a change passes with its own test red): those of a program run once more, up to OWN_TEST_S.

    A = "#[cfg(test)]\nfn helper() -> u32 {\n    1\n}\n#[test]\nfn fast() {}\n#[test]\nfn slow() {\n    helper();\n}\n"

    def edited_test_bar(self, new: str, path: str = "gamma/src/a_tests.rs", mods: str = '#[cfg(test)]\n#[path = "a_tests.rs"]\nmod a;\n',
                        last: str = "a::slow", **env: str):
        """The base has gamma's tests in `path`, the diff makes it `new`. gamma is cut with a::fast passed; two hundred others and a::slow are left."""
        self.commit("gamma/src/z.rs", "mod z;\n" + "".join(f"fn t{n}() {{}}\n" for n in range(200)), "main")  # else they are new tests
        self.commit("gamma/src/lib.rs", mods, "main")
        self.commit(path, self.A, "main")
        (self.ws / path).write_text(new)
        self.commit(path, "")
        crowd = "".join(f"z::t{n}: test\n" for n in range(200))
        return self.bar(**{"BAR_TEST_CAP_S": "1", "BAR_OWN_TEST_S": "8", "STUB_TEST_SLEEP": "20", "STUB_TEST_SLEEP_ON": "gamma/gamma  ",
                           "STUB_TEST_BY_NAME": "1", "RUST_TEST_THREADS": "300", "STUB_TEST_LIST": f"{crowd}a::fast: test\n{last}: test\nb::slow: test\n",
                           "STUB_TEST_PRE": "test a::fast ... ok", **env})

    def test_an_edited_test_that_the_cap_left_and_that_fails_fails_the_bar(self):  # must fail
        rc, out = self.edited_test_bar(self.A.replace("    helper();", "    assert_eq!(helper(), 2);"), STUB_TEST_FAIL_NAMES="a::slow")
        self.assertEqual(rc, 1, out)
        self.assertEqual(self.gamma_runs(), ["gamma/gamma", "gamma/gamma --exact a::slow"])
        self.assertIn("test a::slow ... FAILED", out)
        self.assertIn("FAILED: gamma/gamma (rc 101)", self.row(out, "test"))
        self.assertNotIn("OWN TESTS NOT RUN", out)

    def test_an_edited_test_that_the_cap_left_and_that_passes_is_not_left(self):
        rc, out = self.edited_test_bar(self.A.replace("    helper();", "    helper(); // said"))
        self.assertEqual((rc, self.gamma_runs()[1:]), (0, ["gamma/gamma --exact a::slow"]), out)
        self.assertIn("; 1 edited tests that the cap had left ran and passed", self.row(out, "test"))
        self.assertIn("CAP-LEFT: 201 tests left by the cap", out)

    def test_an_edited_test_that_does_not_end_is_named_and_the_bar_is_red(self):  # must fail
        rc, out = self.edited_test_bar(self.A.replace("    helper();", "    helper(); helper();"), BAR_OWN_TEST_S="2", STUB_TEST_SLOW_NAMES="a::slow")
        self.assertEqual(rc, 1, out)
        self.assertIn("CUT AT ITS LIMIT, SO RED; nothing else failed: OWN TESTS NOT RUN", self.row(out, "test"))
        self.assertIn("OWN TESTS NOT RUN: gamma: a::slow: edited here, and stopped at their limit of 2 s together", out)

    def test_in_a_requests_check_an_edited_test_that_does_not_end_is_no_pass_either(self):  # must fail: on a loaded host a request's own tests are cut, and a cut is no pass
        rc, out = self.edited_test_bar(self.A.replace("    helper();", "    helper(); helper();"), BAR_OWN_TEST_S="2", STUB_TEST_SLOW_NAMES="a::slow", BAR_ALL_TESTS="")
        self.assertEqual(rc, 1, out)
        self.assertIn("CUT AT ITS LIMIT, SO RED; nothing else failed: OWN TESTS NOT RUN", self.row(out, "test"))
        self.assertIn("OWN TESTS NOT RUN: gamma: a::slow: edited here", out)
        self.assertRegex(out, r"\nNOT RUN: gamma=a::slow\n(verdict: .*\n)?RESULT: FAIL\n")
        self.assertRegex(out, r"\nCAP-LEFT: 2\d\d tests left by the cap")  # those of files that nobody edited are main's, as ever

    def test_in_a_requests_check_a_cut_test_that_nobody_edited_is_mains(self):  # control: the diff edits another test of the same file
        rc, out = self.edited_test_bar(self.A.replace("fn fast() {}", "fn fast() { helper(); }"), BAR_OWN_TEST_S="2", STUB_TEST_SLOW_NAMES="a::slow", BAR_ALL_TESTS="")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("NOT RUN: ", out)
        self.assertRegex(out, r"\nCAP-LEFT: .* a::slow")

    # The tests of what is edited: those of an edited file or of a module below it that nothing else has run (else main is red by a test of the very module).

    def module_bar(self, costs: str = "", **env: str):
        """The diff edits a function of gamma's module a, no test. The cap leaves a::slow, a::deep::low and, of a module that nobody edits, two hundred and b::slow."""
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        shutil.copy(HERE.parent.parent / "ci/unasked_tests.py", ci / "unasked_tests.py")
        (ci / "main_test_costs.tsv").write_text(costs)
        self.commit("gamma/src/a/deep.rs", "#[test]\nfn low() {}\n", "main")
        self.commit("gamma/src/b.rs", "#[test]\nfn slow() {}\n", "main")
        self.A = "mod deep;\npub fn code() -> u32 {\n    1\n}\n#[test]\nfn fast() {}\n#[test]\nfn slow() {}\n"
        text = self.A.replace("    1\n", "    2\n")
        return self.edited_test_bar(text, "gamma/src/a.rs", mods="mod a;\nmod b;\n", last="a::slow: test\na::deep::low", **{"BAR_ALL_TESTS": "1", **env})

    def test_the_tests_of_an_edited_module_that_the_cap_left_run_and_no_other(self):
        rc, out = self.module_bar()
        self.assertEqual((rc, self.gamma_runs()[1:]), (0, ["gamma/gamma --exact a::slow a::deep::low"]), out[-3000:])
        self.assertRegex(self.row(out, "test"), r"; of the edited files and modules 2 more tests ran and passed in \d+ s")
        self.assertIn("CAP-LEFT: 201 tests left by the cap", out)
        self.assertNotIn("NOT ASKED", out)
        self.assertNotIn("YOURS IF RED", out)

    def test_a_long_one_runs_in_a_process_of_its_own(self):
        rc, out = self.module_bar("own\tgamma\ta::deep::low\t30.0\t4\n")
        self.assertEqual((rc, sorted(self.gamma_runs()[1:])), (0, ["gamma/gamma --exact a::deep::low", "gamma/gamma --exact a::slow"]), out[-3000:])

    def test_one_of_them_that_fails_fails_the_bar(self):  # must fail
        rc, out = self.module_bar(STUB_TEST_FAIL_NAMES="a::deep::low")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAILED: gamma/gamma (rc 101)", self.row(out, "test"))

    def test_one_that_does_not_end_is_mains_by_name(self):  # as what the cap leaves: nobody edited it
        rc, out = self.module_bar(BAR_MODULE_TEST_S="2", STUB_TEST_SLOW_NAMES="a::deep::low")
        self.assertEqual(rc, 0, out)
        self.assertRegex(self.row(out, "test"), r"; of the edited files and modules 1 more tests ran and passed in \d+ s, 1 left to main at 2 s")
        self.assertIn("NOT ASKED, left to coral-main-tests, though their module is edited: gamma: gamma/src/a.rs: a::deep::low\n", out)
        self.assertRegex(out, r"\nCAP-LEFT: 202 .* a::deep::low")
        self.assertIn("\nYOURS IF RED ON MAIN: gamma: a::deep::low. The check left them to main", out)  # the lander sends this line

    def test_past_their_time_they_run_while_the_proofs_do(self):
        rows = "own\tgamma\ta::deep::low\t30.0\t4\nown\tgamma\ta::slow\t20.0\t4\n"  # each in a process of its own, one behind the other
        slow = {"BAR_TEST_PARALLEL": "1", "BAR_MODULE_TEST_S": "3", "STUB_TEST_SLOW_NAMES": "a::deep::low a::slow", "STUB_TEST_SLEEP": "2"}
        verus = self.stub / "bin" / "cargo-verus"
        verus.write_text(verus.read_text().replace("#!/bin/bash\n", "#!/bin/bash\nsleep 20\n", 1))
        rc, out = self.module_bar(rows, **{**slow, "BAR_MODULE_TEST_S": "1"})
        self.assertEqual(rc, 0, out)
        self.assertRegex(self.row(out, "test"), r"more runs of what was left: 20\d tests passed; of the edited files and modules \d more tests ran and passed in \d+ s;")  # none of them is main's
        for said in ("NOT ASKED", "CAP-LEFT", "YOURS IF RED"):
            self.assertNotIn(said, out)

    def test_control_with_no_time_for_them_none_runs(self):
        rc, out = self.module_bar(BAR_MODULE_TEST_S="0")
        self.assertEqual((rc, self.gamma_runs()[1:]), (0, []), out)

    def test_an_edited_test_that_does_not_end_is_red_also_when_its_line_cannot_be_written(self):  # must fail: on a full disk the list stays empty
        bar = self.ws / "tools" / "bar.sh"
        bar.write_text(bar.read_text().replace('>> "$logs/cuts.test"', "> /dev/null"))
        rc, out = self.edited_test_bar(self.A.replace("    helper();", "    helper(); helper();"), BAR_OWN_TEST_S="2", STUB_TEST_SLOW_NAMES="a::slow")
        self.assertEqual(rc, 1, out)
        self.assertIn("CUT AT ITS LIMIT, SO RED; nothing else failed", self.row(out, "test"))

    def edited_gate_bar(self, **env: str):
        """The diff edits gamma's a::slow, a gate test that is stopped when it runs alone at first and is asked once more with the edited tests that the cap left."""
        self.commit("../ci/bar_gate_tests.tsv", "# crate, target, test, why\n" + "gamma\tgamma\ta::slow\twhy\n")
        return self.edited_test_bar(self.A.replace("    helper();", "    helper(); // said"), **{"BAR_NEW_TEST_S": "1", "STUB_TEST_SLOW_NAMES": "a::slow", "STUB_TEST_SLEEP": "3", "STUB_TEST_SLEEP_ON": "--skip a::slow", **env})

    def test_a_gate_test_that_is_stopped_and_then_ends_ok_in_the_run_of_its_edited_file_is_done(self):
        rc, out = self.edited_gate_bar()
        self.assertEqual((rc, self.gamma_runs().count("gamma/gamma --exact a::slow")), (0, 2), out)
        self.assertRegex(self.row(out, "test"), r"; gate tests, each alone: a::slow \(stopped after \d+ s, ok in the run of its edited file\)")
        self.assertNotIn("GATE-CUT", out)

    def test_a_gate_test_that_ended_ok_alone_is_not_asked_again_with_its_edited_file(self):  # else long gate tests take the time of the edited tests, which are then named as not run
        self.commit("../ci/bar_gate_tests.tsv", "# crate, target, test, why\n" + "gamma\tgamma\ta_tests::slow\twhy\n")
        self.A = self.A + "#[test]\nfn other() {\n    helper();\n}\n"
        rc, out = self.edited_test_bar(self.A.replace("    helper();", "    helper(); // said"), mods="#[cfg(test)]\nmod a_tests;\n", BAR_ALL_TESTS="", STUB_TEST_SLEEP_ON="gamma/gamma a_tests:: ", STUB_TEST_PRE="running 3 tests",
                                       STUB_TEST_LIST="a_tests::fast: test\na_tests::slow: test\na_tests::other: test\n")
        runs = self.gamma_runs()
        self.assertIn("gamma/gamma a_tests::", runs, out[-3000:])  # by its module: the gate test is in this run too
        self.assertEqual((rc, [x for x in runs if "--exact" in x and "a_tests::slow" in x]), (0, ["gamma/gamma --exact a_tests::slow"]), (runs, out[-3000:]))
        self.assertTrue(any("a_tests::other" in x for x in runs), runs)  # the other edited one is asked
        self.assertNotIn("NOT RUN: ", out)

    def test_one_that_is_stopped_there_too_or_fails_is_red(self):  # must fail
        rc, out = self.edited_gate_bar(BAR_OWN_TEST_S="2")
        self.assertEqual(rc, 1, out)
        self.assertIn("GATE-CUT: a::slow: stopped at its limit of 1 s", out)
        self.setUp()
        rc, out = self.edited_gate_bar(STUB_TEST_FAIL_NAMES="a::slow")
        self.assertEqual(rc, 1, out)
        self.assertIn("GATE-CUT: a::slow", out)
        self.assertIn("test a::slow ... FAILED", out)

    def test_an_edited_helper_runs_the_tests_of_its_module(self):
        rc, out = self.edited_test_bar(self.A.replace("    1\n", "    3\n"))
        self.assertEqual((rc, self.gamma_runs()[1:]), (0, ["gamma/gamma --exact a::slow"]), out)

    def test_an_edited_helper_runs_the_tests_of_the_folder_below_it(self):  # engine-state's lineage/tests.rs is so
        old = "fn graph() -> u32 {\n    1\n}\nmod find;\n"
        self.commit("gamma/src/line/tests/find.rs", "#[test]\nfn slow() {\n    super::graph();\n}\n", "main")
        self.A = old
        rc, out = self.edited_test_bar(old.replace("1", "2"), "gamma/src/line/tests.rs", mods="mod line {\n    #[cfg(test)]\n    mod tests;\n}\n",
                                       last="line::tests::find::slow")
        self.assertEqual(self.gamma_runs(), ["gamma/gamma", "gamma/gamma --exact line::tests::find::slow"], out)

    def test_what_an_edit_touches_goes_by_the_programs_own_mod_lines(self):
        """own_tests alone, on its known hard cases. What it cannot tie to a test it names with how many tests may call it."""
        text = (self.ws / "tools" / "bar.sh").read_text()
        at = text.index("\nown_tests() {\n")
        fn = f"ws={self.ws} here={self.ws}/tools\n" + text[at:text.index("\n}\n", at) + 3]
        crate = subprocess.run(["git", "-C", str(self.ws), "rev-parse", "--show-prefix"], capture_output=True, text=True, check=True).stdout.strip() + "gamma"
        ask = lambda source, left, base="HEAD~1": subprocess.run(["bash", "-c", f"base={base}\n{fn}\nown_tests {crate} {source}"], input=left.replace(" ", "\n"), capture_output=True, text=True)
        one = "fn help() -> u32 {\n    1\n}\n"
        lib = 'mod x {}\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn slow() {\n        let s = r#"\nold\n"#;\n    }\n}\n'
        for f, body in {"src/lib.rs": lib, "tests/web/main.rs": "mod support;\nmod faults;\n" + one + "#[test]\nfn top() {}\n", "tests/web/faults.rs": "#[test]\nfn slow() {}\n",
                        "tests/web/support/mod.rs": one, "tests/other.rs": "#[test]\nfn top() {}\n", "examples/cat.rs": "#[cfg(test)]\nmod tests {\n" + one + "}\n",
                        "tests/cat.rs": '#[path = "../examples/cat.rs"]\nmod catalog;\n',
                        "tests/calls/support/mod.rs": one + "pub fn no_one() {\n    3\n}\nconst N: u32 = 7;\n",
                        "tests/calls/main.rs": "mod support;\nfn near() {\n    support::help();\n}\n#[test]\nfn idle() {\n    // help\n}\n#[test]\nfn far() {\n    near();\n}\n#[test]\nfn direct() {\n    support::help();\n}\n"}.items():
            p = self.ws / "gamma" / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body)
        self.commit("gamma/README.md", "main\n", "main")
        for f, old, new, source, left, want in (
                ("src/lib.rs", "\nold\n", "\n++ new\n", "src/lib.rs", "tests::slow b::slow", "run tests::slow\n"),  # a line of a string, and one that reads as a diff's head
                ("tests/web/main.rs", "    1", "    2", "tests/web/main.rs", "top faults::slow", "run top\nhelper 1 {}\n"),
                ("tests/web/support/mod.rs", "    1", "    2", "tests/web/main.rs", "top faults::slow", "helper 2 {}\n"),
                ("tests/calls/support/mod.rs", "    1", "    2", "tests/calls/main.rs", "idle far direct", "helper 3 {}\ncall 0 direct {}\n"),  # its own text names it
                ("tests/calls/support/mod.rs", "    1", "    2", "tests/calls/main.rs", "idle far", "helper 2 {}\ncall 0 far {}\n"),  # through another function
                ("tests/calls/support/mod.rs", "    1", "    2", "tests/calls/main.rs", "idle", "helper 1 {}\n"),  # control: a comment calls nothing
                ("tests/calls/support/mod.rs", "    3", "    4", "tests/calls/main.rs", "idle far direct", "helper 3 {}\n"),  # control: no test calls that one
                ("tests/calls/support/mod.rs", "u32 = 7", "u32 = 8", "tests/calls/main.rs", "idle far", "helper 2 {}\ncall 0 far {}\n"),  # outside each function: any of them
                ("tests/web/support/mod.rs", "    1", "    2", "tests/other.rs", "top", ""),  # control: that program does not take it in
                ("examples/cat.rs", "    1", "    2", "tests/cat.rs", "catalog::tests::of_a_macro::norms catalog::x", "run catalog::tests::of_a_macro::norms\n")):
            with self.subTest(f, source=source):
                p = self.ws / "gamma" / f
                was = p.read_text()
                self.assertEqual(was.count(old), 1)
                p.write_text(was.replace(old, new))
                self.commit("gamma/README.md", "edit\n")
                out = ask(source, left)
                self.assertEqual((out.returncode, out.stdout), (0, want.replace("{}", f"{crate}/{f}")), out.stderr)
                p.write_text(was)
                self.commit("gamma/README.md", "back\n")
        # A macro of the helper writes a test into each program that calls it. By the helper's file it has a name that no test has, and the check that asks for it is red.
        macro = "macro_rules! asked {\n    ($t:expr) => {\n        #[test]\n        fn each() {\n            $crate::asks::help();\n        }\n    };\n}\npub " + one
        for f, body in {"tests/two/asks.rs": macro, "tests/two/main.rs": "#[macro_use]\nmod asks;\nasked!(1);\n", "tests/three.rs": '#[path = "two/asks.rs"]\n#[macro_use]\nmod asks;\nasked!(1);\n#[test]\nfn plain() {\n    asks::help();\n}\n'}.items():
            (self.ws / "gamma" / f).parent.mkdir(parents=True, exist_ok=True)
            (self.ws / "gamma" / f).write_text(body)
        self.commit("gamma/README.md", "macros\n")
        (self.ws / "gamma/tests/two/asks.rs").write_text(macro.replace("    1\n", "    2\n"))
        self.commit("gamma/README.md", "edit\n")
        out = ask("'*'", "")
        self.assertEqual((out.returncode, out.stdout), (0, "item 0 plain three 1\n"), out.stderr)
        costs = self.ws.parent / "ci" / "main_test_costs.tsv"  # the seconds on main: the quickest caller is asked, though another's own text names the function
        costs.parent.mkdir(exist_ok=True)
        p = self.ws / "gamma/tests/calls/support/mod.rs"
        p.write_text(p.read_text().replace("    1", "    2"))
        self.commit("gamma/README.md", "edit\n")
        for rows, want in (("own\tgamma\tdirect\t70.4\t3\n", "call 0 far"), ("own\tgamma\tdirect\t70.4\t3\nown\tgamma\tfar\t90.0\t3\n", "call 70 direct"), ("own\talpha\tdirect\t70.4\t3\n", "call 0 direct")):
            costs.write_text("# seconds\n" + rows)
            self.assertIn(want, ask("tests/calls/main.rs", "idle far direct").stdout)
        for source, base in (("src/lib.rs", "0123456"), ("src/gone.rs", "HEAD~1")):  # what cannot be read is no empty answer
            self.assertNotEqual(ask(source, "tests::slow", base).returncode, 0)

    def test_an_edited_helper_that_no_test_is_named_after_stands_in_the_row(self):
        self.A = "pub fn up() -> u32 {\n    1\n}\n"  # and nothing says which test calls it
        rc, out = self.edited_test_bar(self.A.replace("1", "2"), "gamma/src/a_tests/support.rs", mods="#[cfg(test)]\nmod a_tests {\n    mod support;\n}\n")
        self.assertEqual(self.gamma_runs(), ["gamma/gamma"], out)
        self.assertRegex(self.row(out, "test"), r"; EDITED HELPERS that tests left by the cap may call, not run here: \S*gamma/src/a_tests/support\.rs \(202 tests of gamma/gamma\)")

    def helper_bar(self, **env: str):
        """The diff edits a helper that a::slow, which the cap leaves, calls through another function."""
        self.A = "pub fn up() -> u32 {\n    1\n}\npub fn far() {}\n"
        mods = ("#[cfg(test)]\nmod a_tests {\n    pub mod support;\n}\n#[cfg(test)]\nmod a {\n    fn near() -> u32 {\n        crate::a_tests::support::up()\n    }\n    #[test]\n    fn slow() {\n"
                "        assert_eq!(near(), 1);\n    }\n}\n#[cfg(test)]\nmod b {\n    #[test]\n    fn slow() {}\n}\n")
        return self.edited_test_bar(self.A.replace("1", "2"), "gamma/src/a_tests/support.rs", mods=mods, **env)

    def test_an_edited_helper_is_run_by_a_test_that_calls_it(self):  # else a wrong count in a helper passes the check with its callers red
        rc, out = self.helper_bar(STUB_TEST_FAIL_NAMES="a::slow")  # must fail
        self.assertEqual((rc, self.gamma_runs()), (1, ["gamma/gamma", "gamma/gamma --exact a::slow"]), out)
        self.assertIn("FAILED: gamma/gamma (rc 101)", self.row(out, "test"))
        self.setUp()
        rc, out = self.helper_bar()
        self.assertEqual((rc, self.gamma_runs()), (0, ["gamma/gamma", "gamma/gamma --exact a::slow"]), out)
        self.assertRegex(self.row(out, "test"), r"support\.rs \(202 tests of gamma/gamma\); for them ran and passed: gamma/gamma a::slow")
        self.assertIn("CAP-LEFT: 201 tests left by the cap", out)
        self.setUp()
        rc, out = self.helper_bar(BAR_OWN_TEST_S="2", STUB_TEST_SLOW_NAMES="a::slow")  # stopped: main's, as before, and no red
        self.assertEqual(rc, 0, out)
        self.assertIn("; for them not done in 2 s and left to main: gamma/gamma a::slow", self.row(out, "test"))
        self.assertIn("CAP-LEFT: 202 tests left by the cap", out)
        self.setUp()
        (self.ws.parent / "ci").mkdir(exist_ok=True)
        self.commit("../ci/main_test_costs.tsv", "own\tgamma\ta::slow\t9.0\t3\n")
        rc, out = self.helper_bar()  # over its 8 s on main: not begun
        self.assertEqual((rc, self.gamma_runs()), (0, ["gamma/gamma"]), out)
        self.assertIn("; for them not done in 8 s and left to main: gamma/gamma a::slow (9 s on main)", self.row(out, "test"))

    def test_a_bar_that_cannot_tell_the_edited_tests_is_red(self):  # must fail
        bar = self.ws / "tools" / "bar.sh"
        text = bar.read_text()
        self.assertEqual(text.count("mine, helpers, touched = set(), {}, {}\n"), 1)
        bar.write_text(text.replace("mine, helpers, touched = set(), {}, {}\n", "raise SystemExit('planted')\n"))
        rc, out = self.edited_test_bar(self.A.replace("    helper();", "    helper(); helper();"))
        self.assertEqual(rc, 1, out)
        self.assertIn("EDITED TESTS NOT KNOWN: own_tests stopped", self.row(out, "test"))
        self.assertIn("which tests of gamma this diff edits is not known, and the cap left some", out)

    def test_a_comment_in_a_test_file_runs_nothing_more(self):  # control
        rc, out = self.edited_test_bar("// said\n" + self.A)
        self.assertEqual((rc, self.gamma_runs()), (0, ["gamma/gamma"]), out)

    def test_the_time_for_edited_tests_cannot_be_raised(self):  # negative control: BAR_OWN_TEST_S only lowers it
        text = (self.ws / "tools" / "bar.sh").read_text()
        at = text.index("OWN_TEST_S=120\n")
        out = subprocess.run(["bash", "-c", text[at:text.index("\n#", at)] + "\necho $OWN_TEST_S"], env={"PATH": "/usr/bin:/bin", "BAR_OWN_TEST_S": "900"}, capture_output=True, text=True)
        self.assertEqual(out.stdout, "120\n")
