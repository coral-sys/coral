import itertools
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from bar_harness import HERE, clean_env


class BarFourLanes:
    """bar.sh's pre-merge shape (its header, "Lanes" and "Test lane"): select, then exactly the lint, verus, clippy and
    test lanes side by side, each cargo lane in its own target directory, test binaries capped at 30 s, a red lint
    ending the bar, any other failed lane stopping nothing, every failure listed at the end, and the time budget a warning only. ci/test_premerge_minimal.py pins the same shape from the
    source; these run it."""

    PART_OF = "Bar"

    def rows(self, out: str) -> list[str]:
        table = out.split("bar.sh summary (", 1)[1].splitlines()[2:]
        return [ln.split()[0] for ln in table if ln and not ln.startswith(("FAILURES", " ")) and not ln.startswith(("time:", "verdict:", "RESULT:", "logs:",
                                                                           "BUDGET", "DEPENDENTS-LEFT:", "RED-BEFORE:"))]

    def test_an_ordinary_pr_runs_exactly_the_four_lanes(self):
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertEqual(self.rows(out), ["select", "lint", "verus", "clippy", "test"])
        self.assertIn("== lanes: lint verus clippy test side by side", out)
        lint = self.args("lint.sh").splitlines()
        self.assertEqual(len(lint), 1, lint)
        self.assertRegex(lint[0], rf"--base \S+ --only {self.LINT_GATES},sites,complete ")

    def test_each_cargo_lane_builds_in_its_own_target_dir(self):
        stub = self.stub / "bin" / "cargo"
        stub.write_text(stub.read_text().replace('case "$1" in\n  metadata)',
                                                 'echo "$1 $CARGO_TARGET_DIR" >> "$STUB_DIR/targetdirs.args"\n'
                                                 'case "$1" in\n  metadata)', 1))
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        dirs = dict(ln.split(" ", 1) for ln in self.args("targetdirs").splitlines() if ln.split()[0] in
                    ("clippy", "test"))
        target = str(self.tmp / "target")
        self.assertEqual(dirs["clippy"], target + "/clippy")
        self.assertEqual(dirs["test"], target)

    def test_a_test_binary_over_the_cap_is_stopped_and_left_to_main(self):
        # The real `timeout` for gamma alone: alpha has no second to be late for.
        rc, out = self.bar(BAR_TEST_CAP_S="1", STUB_TEST_SLEEP="20", STUB_TEST_SLEEP_ON="gamma/", STUB_REAL_TIMEOUT="/gamma-")
        self.assertEqual(rc, 0, out)
        row = self.row(out, "test")
        self.assertIn("2 binaries: 1 passed", row)
        self.assertIn("over the 1 s cap, left to coral-main-tests: gamma/gamma", row)
        self.assertFalse((self.stub / "slept").exists(), row)  # stopped at the cap, not after its 20 s

    def test_a_binary_failing_before_the_cap_fails(self):  # negative control: a FAILED test is never excused
        rc, out = self.bar(BAR_TEST_CAP_S="1", STUB_TEST_SLEEP="20", STUB_TEST_SLEEP_ON="<never>",
                           STUB_TEST_FAIL_ON="gamma/")
        self.assertEqual(rc, 1, out)
        self.assertIn("FAILED: gamma/gamma (rc 101)", self.row(out, "test"))

    def test_one_clock_holds_all_test_programs_together(self):
        """Each had a cap of its own, and five rows of them stood one behind the other. What has not begun when the time is over is main's, by name; a gate test begins all the same."""
        gates = self.ws.parent / "ci" / "bar_gate_tests.tsv"
        gates.parent.mkdir(exist_ok=True)
        gates.write_text("gamma\tgamma\tkept\twhy\n")
        (self.ws / "alpha/src/lib.rs").write_text("// one, kept: no new test, which would run whatever the clock says\n")
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "a gate test"], check=True)
        for c in ("alpha", "gamma"):
            with open(self.ws / c / "src/lib.rs", "a") as f:
                f.write("// edit\n")
        subprocess.run([*self.git, "commit", "-qam", "edits"], check=True)
        stub = {"STUB_TEST_LIST": "one: test\\nkept: test\\n", "STUB_TEST_BY_NAME": "1", "STUB_TEST_SLEEP": "2", "STUB_TEST_SLOW_NAMES": "kept", "BAR_TEST_PARALLEL": "1"}
        for clock, late in ((None, False), ("1", True), ("999", False)):  # the third: the environment can only lower it
            (self.stub / "bins.args").unlink(missing_ok=True)
            rc, out = self.bar(**stub, **({"BAR_TEST_RUN_S": clock} if clock else {}))
            row, ran = self.row(out, "test"), self.ran_binaries()
            self.assertEqual(rc, 0, out)
            self.assertIn("gamma/gamma --exact kept", ran, out)
            self.assertEqual("; 2 runs not begun when the test programs had run for 1 s, left to coral-main-tests: alpha/alpha, gamma/gamma" in row, late, out)
            self.assertEqual(len(ran), 1 if late else 3, (ran, out))
            self.assertEqual("CAP-LEFT:" in out, late, out)

    def slow_verus(self, secs: str) -> None:
        """The proofs of this check take SECS longer."""
        verus = self.stub / "bin" / "cargo-verus"
        verus.write_text(verus.read_text().replace("#!/bin/bash\n", f"#!/bin/bash\nsleep {secs}\n", 1))

    def proofs_until(self, done: str) -> None:
        """The proofs of each check from here on end when the shell command DONE says so ($run: the folder of its logs), whatever the host's load; after 120 s in any case, and the test then says what is missing."""
        verus = self.stub / "bin" / "cargo-verus"
        self.proofs = getattr(self, "proofs", None) or verus.read_text()
        wait = f'for _ in $(seq 1200); do run=$(ls -dt {self.tmp}/target/bar/*/ | head -n 1); ! {{ {done}; }} || break; sleep 0.1; done\n'
        verus.write_text(self.proofs.replace("#!/bin/bash\n", "#!/bin/bash\n" + wait, 1))

    def test_what_the_clock_left_goes_on_while_the_proofs_run(self):
        """29 December: three landings were red on main by tests that their checks had chosen and their clock had not begun, while the proofs of the same checks ran for minutes more."""
        (self.ws / "alpha/src/lib.rs").write_text("// one, kept: no new test, which would run whatever the clock says\n")
        subprocess.run([*self.git, "commit", "-qam", "names"], check=True)
        for c in ("alpha", "gamma"):
            with open(self.ws / c / "src/lib.rs", "a") as f:
                f.write("// edit\n")
        subprocess.run([*self.git, "commit", "-qam", "edits"], check=True)
        stub = {"STUB_TEST_LIST": "one: test\\nkept: test\\n", "STUB_TEST_BY_NAME": "1", "BAR_TEST_PARALLEL": "1", "BAR_TEST_RUN_S": "0"}
        rc, out = self.bar(**stub)
        self.assertEqual((rc, "2 runs not begun" in self.row(out, "test"), "CAP-LEFT:" in out), (0, True, True), out)  # nobody works for longer: left as before
        self.slow_verus("12")
        rc, out = self.bar(**stub)
        row = self.row(out, "test")
        self.assertEqual((rc, "runs not begun" in row, "CAP-LEFT:" in out), (0, False, False), out)
        self.assertIn("while the proofs or clippy worked, 2 more runs of what was left: 4 tests passed", row)
        rc, out = self.bar(**stub, STUB_TEST_FAIL_NAMES="one")
        self.assertEqual((rc, "FAILED: " in self.row(out, "test")), (1, True), out)  # a red one of them is red here, before the landing

    def rest_by_file(self) -> Path:
        """The run of the rest (the one without the check's own runner) prints this file, sleeps STUB_REST_SLEEP and ends with STUB_REST_RC; with STUB_OOM the kernel has ended one of this container by then."""
        cargo, said = self.stub / "bin" / "cargo", self.stub / "rest.said"
        cargo.write_text(cargo.read_text().replace("#!/bin/bash\n", "#!/bin/bash\n"
            'if [ "$1" = test ] && [[ " $* " == *" --tests"* ]] && [ -z "$(env | grep _RUNNER=)" ]; then echo "$* jobs=$CARGO_BUILD_JOBS make=${CARGO_MAKEFLAGS:-none}" >> "$STUB_DIR/rest.args"; '
            'if [[ " $* " == *" -- --exact "* ]]; then for n in ${*##* --exact }; do echo "test $n ... ok"; done; exit "${STUB_AGAIN_RC:-0}"; fi; '  # what is asked once more
            'cat "$STUB_DIR/rest.said"; [ -z "${STUB_OOM:-}" ] || echo "oom_kill 1" > "$BAR_MEMORY_EVENTS"; sleep "${STUB_REST_SLEEP:-0}"; exit "${STUB_REST_RC:-0}"; fi\n', 1))
        return said

    def test_the_rest_of_the_edited_crates_tests_run_while_the_proofs_do(self):
        """29 December: a landing was red on main by two tests of the crates that it edits, which its check had not chosen."""
        shutil.copy(HERE.parent.parent / "ci" / "rest_tests.py", self.ws.parent / "ci" / "rest_tests.py")
        subprocess.run([*self.git, "add", "-A"], check=True)
        self.commit("alpha/src/lib.rs", "// edit\n")
        self.slow_verus("6")
        said = self.rest_by_file()
        run = "     Running tests/other.rs (target/debug/deps/other-0123456789abcdef)\n\nrunning 2 tests\ntest one ... ok\ntest two ... {}\n"
        for how, env, rc, want in (("ok", {}, 0, "beside the proofs: 2 passed;"), ("FAILED", {"STUB_REST_RC": "101"}, 1, "beside the proofs: 1 passed, FAILED: ?/other (rc 101)"),
                                   ("ok", {"STUB_REST_SLEEP": "90"}, 0, "beside the proofs: 2 passed, then the proofs and clippy had ended"),
                                   ("ok", {"STUB_REST_RC": "101"}, 0, "beside the proofs: 2 passed, and it did not go on: exit 101")):
            said.write_text(run.format(how))
            got, out = self.bar(**env)
            self.assertEqual(got, rc, out)
            self.assertIn("; the rest of the edited crates' own tests, " + want, self.row(out, "test") + ";")
            self.assertEqual("?/other (rc 101): two" in out, rc == 1, out)
        self.assertRegex((self.stub / "rest.args").read_text().splitlines()[0], r"^test --no-fail-fast --manifest-path \S+ -p alpha --tests jobs=2 make=none$")

    def dies(self, *cases: tuple[str, dict[str, str], int, str]) -> None:
        """For each (how cargo says that the program ended, the environment, the check's exit code, words of its row)."""
        shutil.copy(HERE.parent.parent / "ci" / "rest_tests.py", self.ws.parent / "ci" / "rest_tests.py")
        subprocess.run([*self.git, "add", "-A"], check=True)
        self.commit("alpha/src/lib.rs", "// edit\n")
        said = self.rest_by_file()
        exe, events, record = self.tmp / "deps" / "other-0123456789abcdef", self.tmp / "memory.events", self.tmp / "main-red.json"
        exe.parent.mkdir()
        exe.write_text("#!/bin/bash\nprintf 'one: test\\ntwo: test\\nthree: test\\n'\n")
        exe.chmod(0o755)
        on = subprocess.run([*self.git, "rev-parse", "HEAD~1"], capture_output=True, text=True, check=True).stdout.strip()
        begun = "     Running tests/other.rs (target/debug/deps/other-0123456789abcdef)\n\nrunning 3 tests\ntest one ... ok\ntest two has been running for over 60 seconds\n"
        for how, env, rc, want in cases:
            said.write_text(begun + (f"\n  process didn't exit successfully: `{exe}` ({how})\n" if how else ""))
            events.write_text("low 0\noom_kill 0\n")
            record.write_text(json.dumps({"t": time.time(), "runs": [{"id": 52, "sha": on, "whole": True, "programs": {"?/other": {"": "exit -9"}}}]}))
            killed = self.tmp / "target" / "bar" / "killed-for-memory"
            killed.unlink(missing_ok=True)
            self.proofs_until('[ -s "$run/rest-tests.log" ]' if "STUB_REST_SLEEP" in env else '[ -e "$run/rest-tests.rc" ]')
            got, out = self.bar(**{"STUB_REST_RC": "101", "BAR_MEMORY_EVENTS": str(events), **env})
            self.assertEqual(got, rc, out)
            self.assertIn(want, self.row(out, "test"), out)
            self.assertEqual("  test: ?/other (rc " in out, rc == 1, out)
            self.assertEqual("\nLONG-NOW: ?/other: " in out, "outside" in want or "then the proofs" in want, out)
            self.assertEqual(killed.is_file(), "STUB_OOM" in env, out)  # the pool reads it: this end is judged here

    def test_a_program_that_dies_beside_the_proofs_is_red(self):
        """30 December: one was killed at 218 GB, its check said that it did not go on, and passed; main was red. Red by itself, with the tests at work."""
        self.dies(("signal: 9, SIGKILL: kill", {"STUB_OOM": "1", "STUB_AGAIN_RC": "101"}, 1, "1 passed, ?/other KILLED FOR MEMORY, at work: two, three, its 2 tests without an answer asked once more, alone, in "),
                  ("exit status: 3", {}, 1, "1 passed, ?/other ended by itself with exit 3, at work: two, three, FAILED: ?/other (rc 3)"),
                  ("exit status: 3", {"CORAL_MAIN_RECORD": str(self.tmp / "main-red.json")}, 1, "(rc 3)"))  # main's ended otherwise

    def test_a_program_that_a_hand_outside_main_or_our_own_stop_ended_is_no_red(self):
        self.dies(("signal: 9, SIGKILL: kill", {"STUB_OOM": "1"}, 0, "1 passed, ?/other ended for memory beside the proofs, its 2 tests without an answer asked once more, alone, in "),
                  ("signal: 9, SIGKILL: kill", {}, 0, "1 passed, ?/other was killed from outside, at work: two, three"),
                  ("signal: 9, SIGKILL: kill", {"STUB_OOM": "1", "CORAL_MAIN_RECORD": str(self.tmp / "main-red.json")}, 0, "1 passed, red on main too: ?/other, exit -9"),
                  ("", {"STUB_REST_SLEEP": "90"}, 0, "1 passed, then the proofs and clippy had ended"))

    def test_a_chosen_program_that_the_kernel_ends_for_memory_is_red_and_not_cut(self):
        events = self.tmp / "memory.events"
        self.commit("alpha/src/lib.rs", "// edit\n")
        for oom, rc in (("", 0), ("1", 1)):
            events.write_text("oom_kill 0\n")
            got, out = self.bar(STUB_TEST_RC="137", STUB_TEST_OOM=oom, BAR_MEMORY_EVENTS=str(events))
            self.assertEqual((got, "(rc 137, KILLED FOR MEMORY)" in self.row(out, "test")), (rc, rc == 1), out)
            self.assertEqual("asked once more, alone: alpha/alpha: again without a pass" in out, rc == 1, out)
        events.write_text("oom_kill 0\n")
        got, out = self.bar(STUB_DIES_ONCE="alpha/alpha", BAR_MEMORY_EVENTS=str(events))  # alone it has room
        self.assertEqual((got, "asked once more, alone: alpha/alpha: passed in " in out), (0, True), out)

    def test_a_second_cargo_test_leaves_the_programs_alone(self):  # the stand-in wrote them anew while the check ran them: main was red once by `Text file busy`
        target, inodes = self.tmp / "twice", []
        for _ in range(2):
            subprocess.run([str(self.stub / "bin/cargo"), "test", "-p", "alpha", "--tests"], env={**os.environ, "STUB_DIR": str(self.stub), "CARGO_TARGET_DIR": str(target)}, capture_output=True, check=True)
            inodes.append((target / "debug/deps/alpha-0123abcd").stat().st_ino)
        self.assertEqual(*inodes)
        self.assertEqual(sorted(f.name for f in (target / "debug/deps").glob("alpha-*")), ["alpha-0123abcd", "alpha-0123abcd.d"])  # nothing half written stays

    def test_the_rest_of_a_program_that_is_built_for_one_test_runs_beside_it_while_the_others_do(self):
        """29 December: main was red by two tests of a program that the check of the landing had built for a third."""
        shutil.copy(HERE.parent.parent / "ci" / "rest_tests.py", self.ws.parent / "ci" / "rest_tests.py")
        self.proofs_until('[ -e "$run/rest-tests.rc" ] && [ -e "$run/rest-built.rc" ]')  # all that goes beside them has run; 6 s were too few at a load of 100
        beta = lambda: [ln for ln in self.args("bins").splitlines() if ln.startswith("bin beta/beta ") and " --list" not in ln]
        self.let_named_run()
        d = self.ws / "config" / "consumers"
        d.mkdir(parents=True)
        (d / "90-t.toml").write_text('[premerge]\n"coral/alpha/src/**" = ["beta=a::fast"]\n')
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "a named test of beta"], check=True)
        self.commit("alpha/src/lib.rs", "// edit\n")
        self.name_targets()
        stub = {"STUB_TEST_LIST": "a::fast: test\na::slow: test\n", "STUB_TEST_BY_NAME": "1"}
        rc, out = self.bar(**stub)
        self.assertEqual(rc, 0, out)
        self.assertEqual(sorted(beta()), ["bin beta/beta --exact --skip a::fast", "bin beta/beta --exact a::fast"], out)
        self.assertRegex(self.row(out, "test"), r"; the rest of the programs built here, beside the proofs: [12] passed(;|$)")
        rc, out = self.bar(**stub, STUB_TEST_FAIL_ON="beta/beta --exact --skip")
        self.assertEqual(rc, 1, out)
        self.assertIn("beta/beta (rc 101): planted", out)
        # The same red on main at this base, with the same message: main's, and no red here.
        red = ("running 1 test\ntest a::other ... FAILED\n\nfailures:\n\n---- a::other stdout ----\n\nthread 'a::other' (7) panicked at beta/src/rows.rs:3:5:\nleft: 1\n\n\nfailures:\n    a::other\n\n"
               "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out")
        sys.path.insert(0, str(HERE))
        import main_red_tests  # noqa: PLC0415
        record, on = self.tmp / "main-red.json", subprocess.run([*self.git, "rev-parse", "HEAD~1"], capture_output=True, text=True, check=True).stdout.strip()
        for message, rc_ in (("left: 1", 0), ("left: 2", 1)):
            said = main_red_tests.programs("".join(f"##[group]main-tests: {c} {c}: FAILED in 1.0s\n{red}\n##[endgroup]\n" for c in ("alpha", "beta")))
            record.write_text(json.dumps({"t": time.time(), "runs": [{"id": 52, "sha": on, "whole": True, "programs": said}]}))
            rc, out = self.bar(**stub, STUB_TEST_OUT=red.replace("left: 1", message), STUB_TEST_RC="101", CORAL_MAIN_RECORD=str(record))
            self.assertEqual(rc, rc_, out)
            self.assertEqual("red on main too: beta/beta::a::other" in self.row(out, "test"), rc_ == 0, self.row(out, "test"))
        rc, out = self.bar(**stub, STUB_TEST_OUT="running 1 test", STUB_TEST_RC="3")  # it dies without a word
        self.assertEqual((rc, "beta/beta ended by itself with exit 3" in self.row(out, "test")), (1, True), out)
        (self.stub / "bins.args").unlink()
        self.proofs_until('[ "$(grep -c "^bin beta/beta --exact --skip a::fast" "$STUB_DIR/bins.args")" -ge 2 ]')  # its first lap has ended, and it has begun again
        rc, out = self.bar(**stub, STUB_TEST_SLEEP="90", STUB_TEST_SLEEP_ON="beta/beta --exact --skip")  # it is cut, begins again and goes with the proofs
        self.assertEqual(beta().count("bin beta/beta --exact --skip a::fast"), 2, out)
        self.assertEqual(rc, 0, out)
        self.assertIn("the rest of the programs built here, beside the proofs: 0 passed, then the proofs and clippy had ended", self.row(out, "test"))

    def test_a_program_that_the_change_speaks_of_goes_on_past_the_cap_while_the_proofs_run(self):
        """And only inside the time that all programs have together, so that nothing begins later for it."""
        shutil.copy(HERE.parent.parent / "ci" / "order_tests.py", self.ws.parent / "ci" / "order_tests.py")
        (self.ws / "alpha/src/lib.rs").write_text("// one, h100_drafts: no new test\n")
        subprocess.run([*self.git, "add", "-A"], check=True)
        subprocess.run([*self.git, "commit", "-qm", "names"], check=True)
        for c, word in (("alpha", "h100_drafts"), ("gamma", "plain")):
            with open(self.ws / c / "src/lib.rs", "a") as f:
                f.write(f"// edit {word}\n")
        subprocess.run([*self.git, "commit", "-qam", "edits"], check=True)
        self.slow_verus("24")
        stub = {"STUB_TEST_LIST": "one: test\\n", "STUB_TEST_BY_NAME": "1", "STUB_TEST_SLOW_NAMES": "one", "STUB_TEST_SLEEP": "6", "BAR_TEST_CAP_S": "3"}
        rc, out = self.bar(**stub)
        self.assertEqual(rc, 0, out)
        logs = {f.name: f.read_text() for f in (self.tmp / "target" / "bar").glob("*/test-bin.*.log")}
        first = [x for n, x in logs.items() if n in ("test-bin.0.log", "test-bin.1.log")]
        self.assertEqual(sorted("stopped at the 3 s cap" in x for x in first), [False, True], (logs, out))  # alpha's went to its end at once, gamma's was cut
        self.assertNotIn("CAP-LEFT:", out)  # and gamma's test ended beside what follows
        (self.stub / "bins.args").unlink()
        rc, out = self.bar(**{**stub, "BAR_TEST_RUN_S": "1"})
        self.assertIn("more runs of what was left", self.row(out, "test"), out)  # past the time of all: cut too, and gone on with behind

    def test_what_goes_on_beside_the_proofs_ends_with_them(self):
        (self.ws / "alpha/src/lib.rs").write_text("// one, kept: no new test\n")
        subprocess.run([*self.git, "commit", "-qam", "names"], check=True)
        with open(self.ws / "alpha/src/lib.rs", "a") as f:
            f.write("// edit\n")
        subprocess.run([*self.git, "commit", "-qam", "edits"], check=True)
        self.slow_verus("8")
        rc, out = self.bar(STUB_TEST_LIST="one: test\\nkept: test\\n", STUB_TEST_BY_NAME="1", BAR_TEST_RUN_S="0", STUB_TEST_SLEEP="90", STUB_TEST_SLOW_NAMES="kept")
        self.assertEqual(rc, 0, out)
        self.assertIn("1 more runs of what was left: 1 tests passed", self.row(out, "test"))
        self.assertIn("CAP-LEFT: 1 test left by the cap", out)
        self.assertIn("kept", next(ln for ln in out.splitlines() if ln.startswith("CAP-LEFT:")))
        secs = {ln.split()[0]: int(ln.split()[2]) for ln in out.splitlines() if re.match(r"(?:verus|test) +\d+ +\d+ ", ln)}
        self.assertLessEqual(secs["test"], secs["verus"] + 8, out)  # no 90 s

    def test_the_cap_cannot_be_raised(self):  # negative control: BAR_TEST_CAP_S only lowers it
        rc, out = self.bar(BAR_TEST_CAP_S="600")
        self.assertEqual(rc, 0, out)
        self.assertIn("each capped at 30 s", out)

    def test_a_test_build_failure_fails_the_lane(self):
        rc, out = self.bar(STUB_TEST_BUILD_RC="101")
        self.assertEqual(rc, 1, out)
        self.assertIn("the test build failed", self.row(out, "test"))
        self.assertEqual(self.ran_binaries(), [])

    def test_the_test_lane_runs_each_binary_with_cargos_directory_and_environment(self):
        rc, out = self.bar(STUB_TEST_OUT="cwd=$(pwd)")
        self.assertEqual(rc, 0, out)
        log = (self.tmp / "target").joinpath(*self.log("test.log")).read_text()
        # cargo test's Running lines, which ci/main_tests_plan.py record-bar reads
        self.assertRegex(log, r"(?m)^     Running unittests src/lib\.rs \(\S+/alpha-[0-9a-f]+\)$")
        env = (self.tmp / "target").joinpath(*self.log("test-capture")).glob("run.*/env")
        for e in env:
            names = {kv.split("=", 1)[0] for kv in e.read_text().split("\0") if kv}
            self.assertNotIn("BAR_TEST_CAPTURE", names)
            self.assertFalse([n for n in names if n.endswith("_RUNNER")], names)

    def failures(self, out: str) -> list[str]:
        """The summary's FAILURES list, one `LANE: WHAT` an entry; empty when it has none."""
        tail = out.split("bar.sh summary (", 1)[1].splitlines()
        at = next((i for i, ln in enumerate(tail) if ln.startswith("FAILURES:")), len(tail))
        return [ln.strip() for ln in itertools.takewhile(lambda ln: ln.startswith("  "), tail[at + 1:])]

    def test_a_failed_lane_stops_nothing_and_every_failure_is_listed(self):
        # clippy fails at once, both test binaries later: one bar names all three, not one a bar
        rc, out = self.bar(STUB_CLIPPY_FAIL_ON="-p", STUB_TEST_SLEEP="2", STUB_TEST_SLEEP_ON="/", STUB_TEST_RC="3", BAR_TEST_PARALLEL="1")
        self.assertEqual(rc, 1, out)
        self.assertEqual([g.split(":")[0] for g in self.failures(out)], ["clippy", "test", "test"], out)
        self.assertNotIn("stopped", out)

    def test_the_rest_runs_beside_a_red_lint_when_asked(self):
        for ask in ({"BAR_REST": "1"}, {"CORAL_PR_BODY": "## Problem\r\nbar-rest: yes\r\nmore\r\n"}):
            with self.subTest(ask=ask):
                rc, out = self.bar(STUB_LINT_RC="1", STUB_TEST_SLEEP="2", STUB_TEST_SLEEP_ON="/", STUB_TEST_RC="3", BAR_TEST_PARALLEL="1", **ask)
                self.every_failure_beside_a_red_lint(rc, out)
        rc, out = self.bar(STUB_LINT_RC="1", STUB_TEST_RC="3", BAR_LANES="0", BAR_REST="1")
        self.every_failure_beside_a_red_lint(rc, out)

    def every_failure_beside_a_red_lint(self, rc, out):
        self.assertEqual(rc, 1, out)
        got = self.failures(out)
        self.assertEqual([g.split(":")[0] for g in got], ["lint", "test", "test"], got)
        self.assertRegex(got[0], r"^lint: lint-gates: ")
        self.assertRegex(got[1], r"^test: alpha/alpha \(rc 3\): ")
        self.assertRegex(got[2], r"^test: gamma/gamma \(rc 3\): ")
        self.assertIn("RESULT: FAIL", out)
        # the lander's parser reads the rows down to the `time:` line: the list comes after it
        self.assertLess(out.index("\ntime: total"), out.index("\nFAILURES:"))

    def test_two_failed_tool_suites_of_one_lane_are_both_listed(self):
        (self.ws / "tools" / "lint_controls.sh").write_text(
            "for s in test_one test_two; do\n"
            '  echo "FAIL: test_x (__main__.C.$s)"\n'
            '  echo "lint-controls: rc 1 after 0 s: python3 coral/tools/$s.py C.$s"\ndone\n'
            'echo "FAIL: test_y (__main__.C.test_y)"\n'  # a passed suite's text (a known red) is no failure
            'echo "lint-controls: rc 0 after 0 s: python3 coral/tools/test_three.py"\nexit 1\n')
        subprocess.run(self.git + ["add", "-A"], check=True)
        subprocess.run(self.git + ["commit", "-qm", "two red suites"], check=True)
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        self.assertEqual([f for f in self.failures(out) if "tool-suites" in f],
                         ["lint: tool-suites: coral/tools/test_one.py: C.test_one",
                          "lint: tool-suites: coral/tools/test_two.py: C.test_two"])

    def test_a_passing_bar_lists_no_failure(self):  # control
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertNotIn("FAILURES", out)

    def test_a_failed_selection_runs_no_build_lane(self):
        aff = self.ws / "tools" / "affected.py"
        aff.write_text("raise SystemExit(1)\n")
        subprocess.run(self.git + ["commit", "-qam", "break affected.py"], check=True)
        rc, out = self.bar()
        self.assertEqual(rc, 1, out)
        for lane in ("verus", "clippy", "test"):
            self.assertRegex(self.row(out, lane), r"not run")

    def test_the_lanes_share_the_slots_jobs_through_one_jobserver(self):
        stub = self.stub / "bin" / "cargo"
        stub.write_text(stub.read_text().replace('case "$1" in\n  metadata)',
                                                 'echo "$1 ${CARGO_MAKEFLAGS:-none}" >> "$STUB_DIR/makeflags.args"\n'
                                                 'case "$1" in\n  metadata)', 1))
        rc, out = self.bar(CARGO_BUILD_JOBS="6")
        self.assertEqual(rc, 0, out)
        # the lanes' builds (clippy, test, and cargo-verus's build or check), not the selection's metadata or version
        flags = {ln.split(" ", 1)[1] for ln in self.args("makeflags").splitlines()
                 if ln.split()[0] in ("clippy", "test", "build", "check")}
        self.assertEqual(len(flags), 1, flags)
        self.assertRegex(flags.pop(), r"^-j6 --jobserver-auth=fifo:\S+/fifo$")
        self.assertIn("6 jobs (3 jobserver tokens, 3 cargo lanes)", out)
        rc, out = self.bar(BAR_LANES="0")  # control: one after another, no jobserver
        self.assertEqual(rc, 0, out)
        self.assertNotIn("== lanes:", out)

    def test_the_budget_warns_and_never_fails(self):
        rc, out = self.bar(BAR_BUDGET_SECS="0", STUB_LINT_SLEEP="1")
        self.assertEqual(rc, 0, out)
        self.assertIn("BUDGET EXCEEDED", out)
        self.assertIn("a warning, not a failure", out)
        self.assertIn("RESULT: PASS", out)

    def test_signs_are_advisory_in_the_lint_lane(self):
        stub = self.ws / "tools" / "lint.sh"
        stub.write_text('echo "SIGNS=${CORAL_LINT_SIGNS:-} TRUST=${CORAL_LINT_TRUST_SIGN:-}" >> "$STUB_DIR/signs.args"\n'
                        + stub.read_text())
        subprocess.run(self.git + ["commit", "-qam", "lint.sh records the sign mode"], check=True)
        rc, out = self.bar()
        self.assertEqual(rc, 0, out)
        self.assertIn("SIGNS=advisory TRUST=advisory", self.args("signs"))

    def test_a_stopped_bar_leaves_no_lane_running(self):
        e = clean_env(PATH=f"{self.stub / 'bin'}:{os.environ['PATH']}", STUB_DIR=str(self.stub),
                      CARGO_TARGET_DIR=str(self.tmp / "target"), VERUS_RELEASE="stub", STUB_TEST_SLEEP="60",
                      STUB_TEST_SLEEP_ON="/", STUB_REAL_TIMEOUT="-0123abcd")
        p = subprocess.Popen(["bash", str(self.ws / "tools" / "bar.sh"), "--base", "HEAD~1"], cwd=self.ws, env=e,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        deadline = time.time() + 30
        while time.time() < deadline and "bin alpha" not in self.args("bins"):
            time.sleep(0.2)
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=30)
        for _ in range(100):  # 20 s for them to go; one that outlived the bar has the 30 s of its cap
            left = subprocess.run(["pgrep", "-f", str(self.stub / "bin" / "stub-test-binary")], capture_output=True,
                                  text=True).stdout.split()
            if not left:
                break
            time.sleep(0.2)
        self.assertEqual(left, [], "a test binary outlived the stopped bar")
