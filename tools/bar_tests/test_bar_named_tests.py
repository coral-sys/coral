import subprocess


class BarNamedTests:  # bar.sh header, "Test lane, the named tests": what the bar says of each named test's result
    PART_OF = "Bar"

    def named_bar(self, items: str = '"beta=a::fast", "beta=a::slow"', **env: str):
        """An edit of alpha that names beta's a::fast and a::slow (config/consumers); beta itself is not edited."""
        self.let_named_run()
        d, ci = self.ws / "config/consumers", self.ws.parent / "ci"
        d.mkdir(parents=True)
        ci.mkdir(exist_ok=True)
        (d / "90-t.toml").write_text(f'[premerge]\n"coral/alpha/src/**" = [{items}]\n')
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "named tests of beta"], check=True)
        self.commit("alpha/src/lib.rs", "// edit\n")
        self.name_targets()
        return self.bar(STUB_TEST_LIST="a::fast: test\na::slow: test\n", STUB_TEST_BY_NAME="1", **env)

    def test_a_named_should_panic_test_that_passes_ran(self):
        # libtest prints it as `NAME - should panic`, and a test that passed so did run
        rc, out = self.named_bar(STUB_TEST_PANIC_NAMES="a::slow")
        self.assertEqual(rc, 0, out)
        self.assertIn("test a::slow - should panic ... ok", out)
        self.assertNotIn("ran nothing", out)

    def test_a_named_test_that_ran_nothing_fails_the_bar(self):  # must fail: --exact passes on a name that no test has
        # a note in a passing row would go unread
        rc, out = self.named_bar(STUB_TEST_GONE_NAMES="a::slow")
        self.assertEqual(rc, 1, out)
        self.assertRegex(self.row(out, "test"), r"; NAMED TESTS THAT RAN NOTHING: a::slow;")
        self.assertRegex(out, r"  test: named tests that ran nothing: no test has the name \(.*\): a::slow\n")

    def test_a_named_test_that_a_stopped_run_did_not_reach_is_not_called_unknown(self):
        # one failed test and a run that the cap stopped do not make the good names wrong
        rc, out = self.named_bar(STUB_TEST_FAIL_NAMES="a::fast", STUB_TEST_SLOW_NAMES="a::slow", STUB_TEST_SLEEP="20", BAR_TEST_CAP_S="1")
        self.assertEqual(rc, 1, out)
        self.assertIn("test a::fast ... FAILED", out)
        self.assertIn("; 1 named tests without a result: the cap stopped their run", self.row(out, "test"))
        self.assertNotIn("ran nothing", out.lower())

    def test_a_named_should_panic_test_that_fails_fails_the_bar(self):  # must fail
        rc, out = self.named_bar(STUB_TEST_PANIC_NAMES="a::slow", STUB_TEST_FAIL_NAMES="a::slow")
        self.assertEqual(rc, 1, out)
        self.assertIn("beta/beta (rc 101)", self.row(out, "test"))
        self.assertIn("RESULT: FAIL", out)

    def test_a_named_module_that_ran_nothing_fails_the_bar(self):  # must fail: a filter that matches no test passes too
        rc, out = self.named_bar('"beta=a::"', STUB_TEST_GONE_NAMES="a::")
        self.assertEqual(rc, 1, out)
        self.assertRegex(self.row(out, "test"), r"; NAMED TESTS THAT RAN NOTHING: a::;")

    def test_a_named_module_whose_tests_ran_passes(self):
        rc, out = self.named_bar('"beta=a::"')
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.ran_binaries().count("beta/beta a::"), 1, self.ran_binaries())

    def test_a_test_of_a_crate_that_is_not_edited_is_left_to_main_by_its_name(self):  # else such a test runs in almost every check
        d = self.ws / "config/consumers"
        d.mkdir(parents=True)
        (d / "90-t.toml").write_text('[premerge]\n"coral/alpha/src/**" = ["beta=tests::first"]\n')
        self.commit("alpha/src/lib.rs", "// edit\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual([b for b in self.ran_binaries() if b.startswith("beta/")], [], out)
        self.assertIn("1 named tests left to coral-main-tests", self.row(out, "test"))
