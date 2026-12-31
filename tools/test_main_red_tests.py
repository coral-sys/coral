#!/usr/bin/env python3
"""Tests for tools/main_red_tests.py: main's failed tests read from a coral-main-tests job log, and the judge that
excuses a red-fix's failed test binary only when every failed test is one of them (tools/bar.sh's test lane)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import main_red_tests as m  # noqa: E402

# Lines of a real coral-main-tests log, job "test (2/9)", timestamps as GitHub writes them.
JOB_LOG = """\
2026-12-21T15:57:25.6035689Z test result: ok. 26 passed; 0 failed; 2 ignored; 0 measured; 266 filtered out; finished in 12.17s
2026-12-21T15:57:26.0805824Z ##[group]main-tests: coral-clean-boot-tests coral_clean_boot_tests: FAILED in 12.7s (part 10/10)
2026-12-21T15:57:26.0901319Z test contract_lowering_tests::the_contract_lowered_llama_tp1_program_meets_only_its_named_gaps ... FAILED
2026-12-21T15:57:26.0916162Z test result: FAILED. 24 passed; 1 failed; 3 ignored; 0 measured; 266 filtered out; finished in 12.65s
2026-12-21T15:57:34.1107006Z ##[group]main-tests: coral-clean-boot-tests coral_clean_boot_tests: FAILED in 20.7s (part 4/10)
2026-12-21T15:57:34.1140484Z test group_split_kv_tests::the_contract_lowered_llama_tp1_lays_each_split_kv_decode_with_its_group_member ... FAILED
2026-12-21T15:57:34.1153149Z main-tests: coral-clean-boot-tests coral_clean_boot_tests (part 4/10): FAILED (exit 101) in 20.7s
2026-12-21T15:59:19.7614133Z main-tests: FAILED: coral-clean-boot-tests coral_clean_boot_tests (part 4/10); coral-clean-boot-tests coral_clean_boot_tests (part 10/10)
"""
A = "coral-clean-boot-tests::contract_lowering_tests::the_contract_lowered_llama_tp1_program_meets_only_its_named_gaps"
B = ("coral-clean-boot-tests::group_split_kv_tests::"
     "the_contract_lowered_llama_tp1_lays_each_split_kv_decode_with_its_group_member")


def binary_log(*names: str, counted: int | None = None) -> str:
    """A libtest run's output with `names` failed (its result line counting `counted`, default len(names))."""
    n = len(names) if counted is None else counted
    return "".join(f"test {x} ... FAILED\n" for x in names) + \
        f"\nfailures:\n\ntest result: FAILED. 20 passed; {n} failed; 0 ignored; 0 measured; 0 filtered out\n"


class MainRedTests(unittest.TestCase):
    def test_a_job_log_names_mains_failed_tests_by_package(self):
        self.assertEqual(m.log_failures(JOB_LOG), {A, B})

    def test_a_bar_failing_on_the_test_that_another_fix_mends_is_excused(self):
        # This change fixes A; its bar runs the whole crate and fails only B, which main fails too
        ok, failed = m.judge({A, B}, "coral-clean-boot-tests", 101, binary_log(B.split("::", 1)[1]))
        self.assertEqual((ok, failed), (True, [B]))

    def test_a_binary_the_cap_stopped_after_mains_failures_is_excused(self):  # rc 124 at the 30 s cap
        name = B.split("::", 1)[1]
        ok, failed = m.judge({A, B}, "coral-clean-boot-tests", 124, f"running 290 tests\ntest {name} ... FAILED\n")
        self.assertEqual((ok, failed), (True, [B]))
        self.assertFalse(m.judge({A}, "coral-clean-boot-tests", 124, f"test {name} ... FAILED\n")[0])

    def test_a_failure_main_lacks_is_not_excused(self):  # negative control
        ok, _ = m.judge({A}, "coral-clean-boot-tests", 101, binary_log(B.split("::", 1)[1]))
        self.assertFalse(ok)
        # one of two failures main lacks
        ok, _ = m.judge({A, B}, "coral-clean-boot-tests", 101, binary_log("new_tests::t", B.split("::", 1)[1]))
        self.assertFalse(ok)
        # the same test name of another package
        ok, _ = m.judge({A, B}, "coral-clean-boot", 101, binary_log(B.split("::", 1)[1]))
        self.assertFalse(ok)

    def test_an_unreadable_run_is_not_excused(self):  # fail closed
        name = B.split("::", 1)[1]
        for why, rc, log in [("a crash", 139, binary_log(name)), ("a timeout after a result line", 124, binary_log(name)),
                             ("a timeout with no FAILED line", 124, "running 290 tests\n"),
                             ("no FAILED line", 101, "thread 'main' panicked\n"),
                             ("a count the lines do not reach (a truncated log)", 101, binary_log(name, counted=2)),
                             ("no result line", 101, f"test {name} ... FAILED\n")]:
            with self.subTest(why):
                self.assertFalse(m.judge({A, B}, "coral-clean-boot-tests", rc, log)[0])


def failed(test: str, message: str = "left: 1", file: str = "tests/plans/tests/budget.rs", line: int = 7, pid: int = 5) -> str:
    """A libtest run in which `test` fails with this message."""
    return (f"running 1 test\ntest {test} ... FAILED\n\nfailures:\n\n---- {test} stdout ----\nit says {pid} on the way\n\nthread '{test}' ({pid}) panicked at {file}:{line}:5:\n{message}\n"
            f"note: run with `RUST_BACKTRACE=1` environment variable to display a backtrace\n\n\nfailures:\n    {test}\n\ntest result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.1s\n")


class MainsOwn(unittest.TestCase):
    """A failed binary of any request whose every failed test is red on main, with the same message, at the request's merge base."""
    T = "rows::it_fits"

    def run_of(self, n: int, log: str | None, whole: bool = True, program: str = "budget") -> dict:
        word = "ok" if log is None else "FAILED"
        text = "".join(f"2026-12-30T04:40:21.1{k}Z {ln}\n" for k, ln in enumerate([f"##[group]main-tests: plans {program}: {word} in 28.2s (part 1/5)", *(log or "test x ... ok").splitlines(), "##[endgroup]"]))
        return {"id": n, "sha": f"{n}" * 40, "whole": whole, "programs": m.programs(text)}

    def judged(self, *runs, log: str | None = None, changed=("coral/a/src/lib.rs",), diff="+fn other() {}\n", rc=101, base=3, age=60, program="budget", text=""):
        return m.mains({"t": 1000, "runs": list(runs)}, 1000 + age, lambda sha: int(sha[0]) <= base, "plans", program, rc, failed(self.T, pid=9) if log is None else log, list(changed), diff, text)

    def test_the_same_red_at_the_base_is_mains(self):
        self.assertEqual(self.judged(self.run_of(2, failed(self.T))), [f"mains: plans/budget::{self.T}, red in main's run 2 of 222222222222"])
        self.assertEqual(len(self.judged(self.run_of(1, failed(self.T)), self.run_of(2, None, program="other"), self.run_of(3, None, whole=False))), 1)  # no later run of its program, and one that was cut takes nothing away
        self.assertEqual(len(self.judged(self.run_of(1, failed(self.T)), self.run_of(4, None))), 1)  # cured above the base: the base has it still

    def test_what_is_the_requests_own(self):  # planted, each alone
        red = self.run_of(2, failed(self.T))
        for why, runs, more in (("another message", (red,), {"log": failed(self.T, "left: 2")}), ("green at the base since", (red, self.run_of(3, None)), {}), ("red above the base alone", (self.run_of(4, failed(self.T)),), {}), ("never red on main", (self.run_of(2, None),), {}),
                                ("its own file", (red,), {"changed": ["coral/tests/plans/tests/budget.rs"]}), ("a helper of its program", (red,), {"changed": ["coral/tests/plans/tests/budget/rows.rs"]}), ("it says the test's name", (red,), {"diff": "-    fn it_fits() {\n"}),
                                ("another program's test of the name", (red,), {"program": "other"}), ("an old record", (red,), {"age": 1801}), ("a crash", (red,), {"rc": 139}), ("the cap", (red,), {"rc": 124}), ("its text says that it cures it", (red,), {"text": f"red-fix: x\nred-test: plans/budget::{self.T}\nmain-run: 5\n"}),
                                ("one more red beside it", (red,), {"log": failed(self.T).replace("test rows", "test rows::own ... FAILED\ntest rows").replace("1 failed", "2 failed")}), ("a truncated log", (red,), {"log": failed(self.T).split("test result")[0]}),
                                ("no panic to compare", (self.run_of(2, "test rows::it_fits ... FAILED"),), {"log": "test rows::it_fits ... FAILED\ntest result: FAILED. 0 passed; 1 failed;\n"})):
            self.assertIsNone(self.judged(*runs, **more), why)
        self.assertIsNotNone(self.judged(red, diff="+fn it_fits_too() {}\n"))  # control: another name

    def test_a_test_that_main_has_red_and_the_request_makes_worse_holds(self):  # planted, each beside the same red unchanged, which is main's
        P = "assertion failed: 3 rows over"
        run = self.run_of(2, failed(self.T, P))
        self.assertIsNotNone(self.judged(run, log=failed(self.T, P)))
        second = failed(self.T, P).replace("note: run with", f"note: run with `RUST_BACKTRACE=1`\n\nthread 'worker' (8) panicked at tests/plans/tests/budget.rs:9:5:\n{P}\nnote: run with", 1)
        other = failed("rows::another", P).split("failures:\n\n", 1)[1].split("\n\nfailures:")[0]
        two = failed(self.T, P).replace("running 1 test\n", "running 2 tests\ntest rows::another ... FAILED\n").replace("failures:\n\n", f"failures:\n\n{other}\n\n", 1).replace("1 failed", "2 failed")
        for why, log in (("another message", failed(self.T, "assertion failed: the list is empty")), ("a second assertion of the same test, with the same words", second), ("a second test of the program", two),
                         ("the same words at another line", failed(self.T, P, line=8)), ("the same words in another file", failed(self.T, P, file="tests/plans/tests/rows.rs")), ("another count", failed(self.T, P.replace("3", "4")))):
            self.assertIsNone(self.judged(run, log=log), why)
        self.assertEqual(sorted(m.panics(two)), ["rows::another", self.T])  # the planted log has both, whole
        self.assertEqual(len(m.panics(second)[self.T]), 2)
        self.assertIsNotNone(self.judged(run, log=failed(self.T, P), text="red-test: plans/budget::rows::it_fits_too\n"))  # control: it names another

    def test_a_program_that_died_is_mains_when_mains_died_in_the_same_way(self):
        """30 December: main's program was killed at 218 GB, with no test red: its record said nothing of it."""
        def run(n: int, how: str) -> dict:
            text = f"##[group]main-tests: plans budget: FAILED in 302.2s\nrunning 9 tests\ntest a ... ok\n##[endgroup]\nmain-tests: plans budget: FAILED (exit {how}) in 302.2s\n"
            return {"id": n, "sha": f"{n}" * 40, "whole": True, "programs": m.programs(text)}
        cut = "running 9 tests\ntest a ... ok\n"
        self.assertEqual(run(2, "-9")["programs"], {"plans/budget": {"": "exit -9"}})
        self.assertEqual(self.judged(run(2, "-9"), log=cut, rc=137), ["mains: plans/budget, exit -9, red in main's run 2 of 222222222222"])
        self.assertEqual(len(self.judged(run(2, "3"), log=cut, rc=3)), 1)
        for why, runs, more in (("another end", (run(2, "3"),), {}), ("main's passes", (self.run_of(2, None),), {}), ("cured below the base", (run(2, "-9"), self.run_of(3, None)), {}), ("above the base", (run(4, "-9"),), {}),
                                ("its own file", (run(2, "-9"),), {"changed": ["coral/tests/plans/tests/budget.rs"]}), ("an old record", (run(2, "-9"),), {"age": 1801}), ("another program", (run(2, "-9"),), {"program": "other"}),
                                ("a red test beside it", (run(2, "-9"),), {"log": cut + "test b ... FAILED\n"}), ("our own stop", (run(2, "124"),), {"rc": 124}), ("libtest's end", (run(2, "101"),), {"rc": 101})):
            self.assertIsNone(self.judged(*runs, **{"log": cut, "rc": 137, **more}), why)

    def test_what_is_no_part_of_a_message(self):
        at = lambda root: {self.T: m.messages(failed(self.T, f"no file {root}/coral/std/a.rs at 0x7f{len(root)}"))[self.T]}  # noqa: E731
        self.assertEqual(at("/pool/wt/slot0"), at("/_work/llm-eq/llm-eq"))
        self.assertNotEqual(m.messages(failed(self.T)), m.messages(failed(self.T, file="tests/plans/tests/other.rs")))
        say = lambda *ws: "\n".join(["---- a stdout ----", *(x for w in ws for x in (f"thread 'a{w}' ({w}) panicked at x.rs:1:2:", f"planted{w}", "")), "failures:"])  # noqa: E731
        self.assertEqual(m.messages(say(1, 2, 3)), m.messages(say(3, 1, 2)))  # threads of one test end in any order
        self.assertEqual(len({m.messages(say(*ws))["a"] for ws in ((1, 2), (1, 2, 2), (1, 2, 3), (1, 1, 2))}), 4)  # how many there are counts, and which
        two = "\n".join(["---- a stdout ----", "thread 'a' (1) panicked at x.rs:1:2:", "one", "", "more", "thread 'w' (2) panicked at y.rs:3:4:", "two", "note: run with `RUST_BACKTRACE=1`", "", "failures:", "    a"])
        self.assertEqual(m.panics(two), {"a": [("x.rs:1:2", "one\n\nmore\n"), ("y.rs:3:4", "two\n")]})


if __name__ == "__main__":
    unittest.main(verbosity=2)
