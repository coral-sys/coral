import subprocess


class BarGateTests:  # bar.sh header, "Test lane, the gate tests"
    PART_OF = "Bar"

    # A test that the bar selects, one of many in a process, may start nearly last and be left by the cap in most bars.

    GATE_LIST = "a::fast: test\na::slow: test\nb::cheap: test\n"
    GATE_ROW = "gamma\tgamma\ta::slow\twhy\n"

    def gate_bar(self, rows: str = GATE_ROW, **env: str):
        """The bar with ci/bar_gate_tests.tsv holding `rows`; both binaries list GATE_LIST, run by name each test ends."""
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        (ci / "bar_gate_tests.tsv").write_text("# crate, target, test, why\n" + rows)
        return self.bar(**{"STUB_TEST_LIST": self.GATE_LIST, "STUB_TEST_BY_NAME": "1", **env})

    def gate_runs(self, of: str) -> list[str]:
        return [r for r in self.ran_binaries() if r.startswith(of)]

    def test_a_gate_test_runs_alone_and_first_and_its_file_skips_it(self):
        rc, out = self.gate_bar(BAR_TEST_PARALLEL="1")  # side by side, the log's order is any
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.gate_runs("gamma/"), ["gamma/gamma --exact --skip a::slow", "gamma/gamma --exact a::slow"])
        self.assertEqual(self.args("bins").splitlines()[0], "bin gamma/gamma --exact a::slow")
        self.assertRegex(self.row(out, "test"), r"; gate tests, each alone: a::slow \d+ s")
        self.assertEqual(self.gate_runs("alpha/"), ["alpha/alpha"])  # a file with no gate test is as before

    def test_gate_tests_over_what_one_of_them_builds_run_in_one_process(self):
        """30 December: 30 gate tests of a check built the plans of the same targets each for itself, up to four times one target's."""
        rows = self.GATE_ROW + "gamma\tgamma\tb::cheap\twhy\n"
        together, slow, cheap = "gamma/gamma --exact a::slow b::cheap", "gamma/gamma --exact a::slow", "gamma/gamma --exact b::cheap"
        rest = "gamma/gamma --exact --skip a::slow --skip b::cheap"
        for why, env, rc, runs in (("each ends", {}, 0, [together]),
                                   ("one is red: it is asked alone, and it alone is red", {"STUB_TEST_FAIL_NAMES": "a::slow"}, 1, [slow, together]),
                                   ("one is too slow for its limit: each without an answer is asked alone, and it alone is red", {"STUB_TEST_SLOW_NAMES": "a::slow", "STUB_TEST_SLEEP": "20", "STUB_TEST_SLEEP_ON": "no binary", "BAR_NEW_TEST_S": "1"}, 1, [slow, together, cheap]),
                                   ("one is gone: it is named", {"STUB_TEST_GONE_NAMES": "b::cheap"}, 1, [together, cheap])):
            with self.subTest(why):
                (self.stub / "bins.args").unlink(missing_ok=True)
                got, out = self.gate_bar(rows, BAR_SHARED_GATES="gamma/gamma", **env)
                self.assertEqual(got, rc, out)
                self.assertEqual([r for r in self.gate_runs("gamma/") if r != rest], sorted(runs), out)
                row, alone = self.row(out, "test"), len(runs) - 1
                self.assertEqual("; gate tests over what one of them builds, in one process: " in row, alone < 2, row)
                self.assertEqual("GATE TESTS NOT DONE: " in row, rc == 1, row)
                if rc:
                    self.assertIn(f"; GATE TESTS NOT DONE: {'b::cheap' if 'gone' in why else 'a::slow'};", row + ";")

    def test_the_other_named_tests_of_that_program_go_with_its_gate_tests(self):
        """They build the same again: one of them that has no `ok` there runs behind it, under its own limit, and that is its answer."""
        self.let_named_run()
        d, ci = self.ws / "config/consumers", self.ws.parent / "ci"
        d.mkdir(parents=True)
        ci.mkdir(exist_ok=True)
        (d / "90-t.toml").write_text('[premerge]\n"coral/alpha/src/**" = ["beta=a::slow", "beta=b::cheap", "beta=a::fast", "beta=c::last"]\n')
        (ci / "bar_test_costs.tsv").write_text("")
        (ci / "bar_gate_tests.tsv").write_text("beta\tbeta\ta::slow\twhy\nbeta\tbeta\tb::cheap\twhy\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "named tests of beta"], check=True)
        self.commit("alpha/src/lib.rs", "// edit\n")
        self.name_targets()
        for why, env, rc, behind in (("each ends", {}, 0, []), ("one that is no gate test is red", {"STUB_TEST_FAIL_NAMES": "c::last"}, 1, ["beta/beta --exact c::last"]),
                                     ("the gate test is red", {"STUB_TEST_FAIL_NAMES": "a::slow"}, 1, ["beta/beta --exact a::slow"])):
            with self.subTest(why):
                (self.stub / "bins.args").unlink(missing_ok=True)
                got, out = self.bar(STUB_TEST_LIST=self.GATE_LIST + "c::last: test\n", STUB_TEST_BY_NAME="1", BAR_SHARED_GATES="beta/beta", **env)
                self.assertEqual(got, rc, out)
                self.assertEqual(self.gate_runs("beta/"), sorted(["beta/beta --exact a::slow b::cheap a::fast c::last", *behind]), out)
                self.assertNotIn("without a result", self.row(out, "test"))
                self.assertNotIn("ran nothing", out)

    def test_a_program_that_builds_for_all_keeps_the_memory_that_it_gives_back(self):  # else a third of its time goes into page faults; no other program gains by it
        for name, want in (("MALLOC_TOP_PAD_", "67108864"), ("MALLOC_TRIM_THRESHOLD_", "536870912")):
            for shares, seen in (("gamma/gamma", {want, "unset"}), ("other/other", {"unset"})):
                (self.stub / "env.args").unlink(missing_ok=True)
                rc, out = self.gate_bar(STUB_ENV_VAR=name, BAR_SHARED_GATES=shares)
                self.assertEqual(rc, 0, out)
                self.assertEqual(set((self.stub / "env.args").read_text().split()), seen)

    def test_the_last_row_without_a_line_end_is_a_gate_test_too(self):  # must fail: bash's read drops such a row
        rc, out = self.gate_bar("gamma\tgamma\ta::slow\twhy", STUB_TEST_FAIL_NAMES="a::slow")
        self.assertEqual(rc, 1, out)
        self.assertIn("; GATE TESTS NOT DONE: a::slow", self.row(out, "test"))

    def test_a_row_listed_twice_runs_once(self):
        rc, out = self.gate_bar(2 * self.GATE_ROW)
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.gate_runs("gamma/"), ["gamma/gamma --exact --skip a::slow", "gamma/gamma --exact a::slow"])

    def test_one_name_in_two_crates_is_two_gate_tests(self):
        rc, out = self.gate_bar(self.GATE_ROW + "alpha\talpha\ta::slow\twhy\n")
        self.assertEqual(rc, 0, out)
        for c in ("alpha/alpha", "gamma/gamma"):
            self.assertEqual(self.gate_runs(c), [f"{c} --exact --skip a::slow", f"{c} --exact a::slow"])

    def test_a_cap_on_its_file_does_not_leave_it(self):
        rc, out = self.gate_bar(BAR_TEST_CAP_S="1", STUB_TEST_SLEEP="20", STUB_TEST_SLEEP_ON="--skip a::slow",
                                RUST_TEST_THREADS="4")
        self.assertEqual(rc, 0, out)
        self.assertIn("gate tests, each alone: a::slow", self.row(out, "test"))

    def test_a_gate_test_that_does_not_end_fails_the_bar(self):  # must fail
        rc, out = self.gate_bar(STUB_TEST_SLOW_NAMES="a::slow", STUB_TEST_SLEEP="20", STUB_TEST_SLEEP_ON="no binary",
                                BAR_NEW_TEST_S="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("; GATE TESTS NOT DONE: a::slow", self.row(out, "test"))
        # nothing failed: it stands apart, with its seconds and the host's load, and the row begins with it
        self.assertRegex(out, r"\nCUT AT ITS LIMIT, SO THE BAR IS RED \(.*\):\n  GATE-CUT: a::slow: stopped at its limit of 1 s after \d+ s .*; load [0-9.]+, [0-9.]+ over 5 minutes, on \d+ CPUs\n")
        self.assertRegex(self.row(out, "test"), r"^test +1 +\d+  CUT AT ITS LIMIT, SO RED; nothing else failed: GATE-CUT; ")
        self.assertNotIn("FAILURES:", out)
        self.assertIn("RESULT: FAIL", out)
        self.assertEqual(self.gate_runs("gamma/").count("gamma/gamma --exact a::slow"), 1)  # asked once

    def test_a_cut_whose_line_cannot_be_written_is_red_all_the_same(self):  # must fail: on a full disk the list stays empty
        for cut in ("a gate test", "an edited fake-driver program"):
            with self.subTest(cut=cut):
                self.setUp()
                bar = self.ws / "tools" / "bar.sh"
                text = bar.read_text()
                self.assertEqual(text.count('>> "$logs/cuts.test"'), 7)  # these two, OWN TESTS and NEW TEST NOT RUN (test_bar_cut_names.py), CUT AGAIN (test_bar_not_run.py), RED TEST CUT twice (test_bar_red_fix.py, test_bar_red_before.py)
                bar.write_text(text.replace('>> "$logs/cuts.test"', "> /dev/null"))
                own = cut != "a gate test"
                if own:
                    d = self.ws / "tests" / "fake-driver"
                    d.mkdir(parents=True)
                    (d / "run.sh").write_text('echo "fake-driver: CUT: the build was stopped"\nexit 3\n')
                subprocess.run(self.git + ["add", "-A"], check=True)
                subprocess.run(self.git + ["commit", "-qm", "no list"], check=True)
                self.commit("tests/fake-driver/tests/seats.rs" if own else "gamma/src/lib.rs", "// edit\n")
                rc, out = self.bar() if own else self.gate_bar(STUB_TEST_SLOW_NAMES="a::slow", STUB_TEST_SLEEP="20", STUB_TEST_SLEEP_ON="no binary", BAR_NEW_TEST_S="1")
                self.assertEqual(rc, 1, out)
                self.assertIn("RESULT: FAIL", out)
                self.assertIn("CUT AT ITS LIMIT, SO RED; nothing else failed", self.row(out, "test"))

    def test_a_cut_gate_test_beside_a_failure_is_named_first(self):  # must fail
        rc, out = self.gate_bar(STUB_TEST_SLOW_NAMES="a::slow", STUB_TEST_SLEEP="20", STUB_TEST_SLEEP_ON="no binary", BAR_NEW_TEST_S="1", STUB_TEST_FAIL_ON="alpha/")
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"\nCUT AT ITS LIMIT, SO THE BAR IS RED [^\n]*\n  GATE-CUT: a::slow: [^\n]*\nFAILURES:\n  test: alpha/alpha \(rc 101\)")
        self.assertRegex(self.row(out, "test"), r"^test +1 +\d+  CUT AT ITS LIMIT, SO RED: GATE-CUT; ")

    def test_a_gate_test_that_fails_fails_the_bar(self):  # must fail
        rc, out = self.gate_bar(STUB_TEST_FAIL_NAMES="a::slow")
        self.assertEqual(rc, 1, out)
        self.assertRegex(out, r"\nFAILURES:\n  test: gate test did not end ok .*: a::slow \(")
        self.assertNotIn("GATE-CUT", out)
        self.assertIn("; GATE TESTS NOT DONE: a::slow", self.row(out, "test"))

    def test_a_gate_test_that_is_gone_fails_the_bar(self):  # must fail: the run by name prints no result of it
        rc, out = self.gate_bar("gamma\tgamma\ta::renamed\twhy\n", STUB_TEST_BY_NAME="", STUB_TEST_PRE="running 0 tests")
        self.assertEqual(rc, 1, out)
        self.assertIn("gate test that ran nothing (renamed, deleted or ignored: ci/bar_gate_tests.tsv): a::renamed", out)

    def test_a_bar_that_does_not_run_its_file_runs_no_gate_test(self):  # control
        rc, out = self.gate_bar("delta\tdelta\ta::slow\twhy\n")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("gate test", out)
        self.assertEqual(self.gate_runs("gamma/"), ["gamma/gamma"])

    def named_gate_bar(self, items: str, costs: str = ""):
        """An edit of alpha that names `items` of beta, whose a::slow is a gate test and has the cost rows `costs`: beta's
        runs, and the test row."""
        self.let_named_run()
        d, ci = self.ws / "config/consumers", self.ws.parent / "ci"
        d.mkdir(parents=True, exist_ok=True)
        ci.mkdir(exist_ok=True)
        (d / "90-t.toml").write_text(f'[premerge]\n"coral/alpha/src/**" = [{items}]\n')
        (ci / "bar_test_costs.tsv").write_text(costs)
        (ci / "bar_gate_tests.tsv").write_text("beta\tbeta\ta::slow\twhy\n")
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "named tests of beta"], check=True)
        self.commit("alpha/src/lib.rs", f"// {items} {len(costs)}\n")
        self.name_targets()
        (self.stub / "bins.args").unlink(missing_ok=True)
        rc, out = self.bar(STUB_TEST_LIST=self.GATE_LIST, STUB_TEST_BY_NAME="1")
        self.assertEqual(rc, 0, out)
        return self.gate_runs("beta/"), self.row(out, "test")

    def test_a_named_gate_test_leaves_the_process_of_the_others(self):
        runs, row = self.named_gate_bar('"beta=a::fast", "beta=a::slow", "beta=b::cheap"')
        self.assertEqual(runs, ["beta/beta --exact a::fast b::cheap", "beta/beta --exact a::slow"])
        self.assertIn("gate tests, each alone: a::slow", row)
        self.assertNotIn("ran nothing", row)

    def test_a_named_gate_test_with_no_other_beside_it_runs_once(self):  # else up to 30 s of it, cut and thrown away, in each check that asks it
        runs, row = self.named_gate_bar('"beta=a::slow"')
        self.assertEqual(runs, ["beta/beta --exact a::slow"])
        self.assertRegex(row, r"; gate tests, each alone: a::slow \d+ s")
        self.assertNotIn("ran nothing", row)
        self.assertNotIn("left by the cap", row)

    def test_no_cost_row_takes_a_gate_test_out(self):
        slow = "test\tbeta\ta::slow\t61.0\t93\n"
        for items in ('"beta=a::fast", "beta=a::slow"', '"beta=a::slow"'):  # among others, and alone
            with self.subTest(items=items):
                runs, row = self.named_gate_bar(items, slow)
                self.assertIn("beta/beta --exact a::slow", runs)
                self.assertIn("gate tests, each alone: a::slow", row)
        # control: a test that is no gate test is left by the same row
        runs, row = self.named_gate_bar('"beta=a::fast", "beta=b::cheap"', "test\tbeta\tb::cheap\t61.0\t93\n")
        self.assertEqual(runs, ["beta/beta --exact a::fast"])
        self.assertIn("1 named tests left to coral-main-tests", row)
