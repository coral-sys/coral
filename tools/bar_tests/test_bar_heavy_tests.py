import shutil
import subprocess
from pathlib import Path

CI = Path(__file__).resolve().parents[3] / "ci"


class BarHeavyTests:  # bar.sh header, "Test lane": an edited crate's tests recorded over 60 s leave the bar
    PART_OF = "Bar"

    # coral-main-tests runs the tests ci/main_test_costs.tsv records at over 60 s only in its hourly `heavy` job
    # (ci/main_tests_plan.py heavy, the rule its push shards use). The pre-merge bar skips them by exact name:
    # with them a test step can take the better part of an hour. The structural check over the committed table is
    # ci/test_main_tests_plan.py BarSkips.

    def plant_table(self, rows: str, edit: str = "alpha/src/lib.rs", bar_rows: str | None = None) -> None:
        ci = self.ws.parent / "ci"
        ci.mkdir(exist_ok=True)
        for f in ("main_tests_plan.py", "main_verus_plan.py", "standing_faults.py", "crate_set.py"):
            shutil.copy(CI / f, ci / f)
        (ci / "main_test_costs.tsv").write_text(rows)
        if bar_rows is not None:
            (ci / "bar_test_costs.tsv").write_text(bar_rows)
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "cost table"], check=True)
        self.commit(edit, "// edit\n")  # the diff under test: that crate alone

    def runs(self, out: str) -> list[str]:
        return self.ran_binaries()

    def test_a_test_recorded_over_60_s_is_skipped_by_exact_name(self):
        self.plant_table("crate\talpha\t400.0\t5\n"
                         "test\talpha\tt::slow\t61.0\t3\n"
                         "test\talpha\tt::sixty\t60.0\t3\n"  # not over 60 s: runs (the hourly rule is `> 60`)
                         "test\tbeta\tt::other\t300.0\t3\n")  # beta is not edited
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.runs(out), ["alpha/alpha --exact --skip t::slow"])
        self.assertIn("1 heavy tests (recorded over 60 s) left to coral-main-tests", self.row(out, "test"))

    def test_a_test_slow_in_the_bars_slots_is_skipped_for_the_push_shards(self):
        # A test may run far longer in the bar's slots than on main's runners, where it is under 60 s and so
        # main_test_costs.tsv does not mark it. ci/bar_test_costs.tsv records what the bar's slots take.
        self.plant_table("crate\talpha\t40.0\t5\ntest\talpha\tt::slow\t61.0\t3\n",
                         bar_rows="test\talpha\tt::threads\t128.1\t30\n"
                                  "test\talpha\tt::slow\t90.0\t3\n"  # hourly too: skipped and counted once, as hourly
                                  "test\talpha\tt::sixty\t60.0\t4\n")  # not over 60 s: runs
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.runs(out), ["alpha/alpha --exact --skip t::slow --skip t::threads"])
        self.assertIn("2 heavy tests (recorded over 60 s) left to coral-main-tests", self.row(out, "test"))

    def test_an_edited_heavy_test_that_the_cap_left_is_not_run_with_the_edited_ones(self):
        body = "#[test]\nfn slow() {\n    let a = 1;\n}\n#[test]\nfn quick() {\n    let b = 1;\n}\n"
        self.commit("alpha/src/lib.rs", "#[cfg(test)]\nmod x_tests;\n", "main")
        self.commit("alpha/src/x_tests.rs", body, "main")
        self.plant_table("test\talpha\tx_tests::slow\t61.0\t3\n")
        (self.ws / "alpha/src/x_tests.rs").write_text(body.replace("1", "2"))
        self.commit("alpha/src/lib.rs", "// edit\n")
        rc, out = self.bar(BAR_TEST_CAP_S="1", STUB_TEST_SLEEP="20", STUB_TEST_SLEEP_ON="--skip", STUB_TEST_BY_NAME="1", RUST_TEST_THREADS="9",
                           STUB_TEST_LIST="x_tests::slow: test\nx_tests::quick: test\n")
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.runs(out)[:2], ["alpha/alpha --exact --skip x_tests::slow", "alpha/alpha --exact x_tests::quick"])
        self.assertFalse([r for r in self.runs(out) if r.endswith("--exact x_tests::slow")])

    def own_job(self) -> None:
        # alpha's `slowbin` test binary runs in a job of its own after merge (OWN_JOBS), as perf_gate does
        plan = self.ws.parent / "ci" / "main_tests_plan.py"
        text = plan.read_text()
        self.assertIn('OWN_JOBS: dict[tuple[str, str], str] = {}', text)
        plan.write_text(text.replace('OWN_JOBS: dict[tuple[str, str], str] = {}',
                                     'OWN_JOBS = {("alpha", "slowbin"): "slowbin"}'))
        subprocess.run(self.git + ["commit", "-qam", "alpha's own job"], check=True)
        self.commit("alpha/src/lib.rs", "// edit\n")

    def test_a_binary_with_its_own_job_after_merge_is_skipped_whole(self):
        # A binary with its own job after merge (coral-main-tests perf-gate) can take much of a bar, even on a
        # one-line edit, and tells nothing that the job does not.
        self.plant_table("crate\talpha\t4.0\t5\n")
        self.own_job()
        rc, out = self.bar(STUB_TEST_TARGETS="alpha:slowbin alpha:fast")
        self.assertEqual(rc, 0, out)
        # the test lane runs binaries side by side (BAR_TEST_PARALLEL), so their order in the log is not fixed
        self.assertEqual(sorted(self.runs(out)), ["alpha/alpha", "alpha/fast"])
        self.assertIn("binaries with their own job after merge, not run: alpha/slowbin", self.row(out, "test"))

    def test_a_tree_without_the_bar_table_skips_only_the_heavy_tests(self):  # negative control: an older tree
        self.plant_table("crate\talpha\t4.0\t5\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.runs(out), ["alpha/alpha"])
        self.assertNotIn("heavy tests", self.row(out, "test"))

    def test_no_heavy_test_runs_one_cargo_test(self):  # control: a crate with no heavy row is tested as before
        self.plant_table("crate\talpha\t4.0\t5\ntest\tbeta\tt::other\t300.0\t3\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.runs(out), ["alpha/alpha"])
        self.assertNotIn("heavy tests", self.row(out, "test"))

    def test_an_unreadable_table_skips_none(self):  # negative control: fail closed, and say so
        self.plant_table("bogus\trow\n")
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.runs(out), ["alpha/alpha"])
        self.assertIn("heavy tests not read", self.row(out, "test"))

