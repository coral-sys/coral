"""fair_limit.py: a time limit that a full machine does not eat."""

import io
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fair_limit  # noqa: E402

HERE = Path(__file__).resolve().parent
WORK = "import time\nwhile time.process_time() < {s}: pass"  # so many processor seconds


class OwnShare(unittest.TestCase):
    """One second by the clock, by what the threads ran and waited in it."""

    def test_what_a_machine_with_free_processors_would_have_needed(self):
        for what, ran, waited, cores, own in (("alone", 1, 0, 8, 1), ("asleep", 0, 0, 8, 1), ("half of the time without a processor", .5, .5, 8, .5), ("eight threads on free processors", 8, 0, 8, 1),
                                              ("eight threads that got four", 4, 4, 8, .5), ("asleep for half of it, and slowed in the other", .25, .25, 8, .75),
                                              ("256 threads on 8 processors wait for one another", 8, 248, 8, 1), ("a kernel that says nothing", 0, 0, 1, 1)):
            with self.subTest(what=what):
                self.assertAlmostEqual(fair_limit.own_share(1, ran, waited, cores), own)

    def test_it_is_never_more_than_the_clock_and_never_less_than_nothing(self):
        for ran in (0, .01, .5, 3, 40):
            for waited in (0, .01, .5, 3, 400):
                for cores in (1, 2, 64):
                    self.assertTrue(0 <= fair_limit.own_share(.25, ran, waited, cores) <= .25 + 1e-9, (ran, waited, cores))


class Limits(unittest.TestCase):
    def ends(self, limit: float, *command: str, cpus: int = 0, **more) -> tuple[int, str, float]:
        """(exit code, what it says, seconds by the clock) of a run under the limit."""
        says, t = io.StringIO(), time.monotonic()
        rc = fair_limit.run(limit, list(command), cores=8, says=says, **more)
        return rc, says.getvalue(), time.monotonic() - t

    def test_one_that_sleeps_over_its_limit_is_cut(self):  # must fail
        rc, says, secs = self.ends(1, "sleep", "60")
        self.assertEqual(rc, 124, says)
        self.assertLess(secs, 30)
        self.assertIn("stopped after", says)

    def test_one_that_works_over_its_limit_is_cut(self):  # must fail
        rc, says, _ = self.ends(1, sys.executable, "-c", WORK.format(s=600))
        self.assertEqual(rc, 124, says)

    def test_the_processes_that_it_started_go_with_it(self):
        rc, says, _ = self.ends(1, "sh", "-c", "sleep 61.7 & wait")
        self.assertEqual(rc, 124, says)
        self.assertNotIn("61.7", subprocess.run(["ps", "-o", "args", "--ppid", "1", "--user", str(os.getuid())], capture_output=True, text=True).stdout)

    def test_one_slowed_by_a_full_machine_ends(self):
        """Five programs on one processor: this one needs a second of it, gets a fifth, and has a limit of two."""
        free, one = os.sched_getaffinity(0), {min(os.sched_getaffinity(0))}
        os.sched_setaffinity(0, one)
        try:
            rivals = [subprocess.Popen([sys.executable, "-c", WORK.format(s=600)]) for _ in range(4)]
            try:
                time.sleep(1)
                rc, says, secs = self.ends(2, sys.executable, "-c", WORK.format(s=1), most=300)
            finally:
                for p in rivals:
                    p.kill()
                    p.wait()
        finally:
            os.sched_setaffinity(0, free)
        self.assertEqual(rc, 0, says)
        self.assertGreater(secs, 2)  # `timeout` would have cut it
        self.assertIn("without the time in which it had no processor", says)

    def test_the_clock_ends_it_at_three_times_its_limit_and_at_600_s(self):
        got = []
        real, fair_limit.own_share = fair_limit.own_share, lambda *a: 0.0  # a machine that gives it nothing
        try:
            rc, says, secs = self.ends(.5, "sleep", "60")
            got = [rc, 1.4 < secs < 30, "1.5 s by the clock" in says]
        finally:
            fair_limit.own_share = real
        self.assertEqual(got, [124, True, True], says)
        self.assertEqual([fair_limit.by_the_clock(x) for x in (60, 120, 600)], [180, 360, 600])

    def test_the_commands_own_end_is_handed_on(self):
        self.assertEqual([self.ends(60, "sh", "-c", c)[0] for c in ("exit 0", "exit 7", "kill -9 $$")], [0, 7, 137])
        self.assertEqual(self.ends(60, "/no/such/program")[0], 127)

    def test_a_command_that_ends_badly_says_what_its_largest_process_held(self):
        big = "x = bytearray(1200 * 1000 * 1000); x[::4096] = b'1' * len(x[::4096]); import os; os._exit(%d)"
        for code, want in ((3, True), (0, False)):
            p = subprocess.run([sys.executable, str(HERE / "fair_limit.py"), "60", "sh", "-c", f'{sys.executable} -c "{big % code}"'], capture_output=True, text=True)
            rc, says = p.returncode, p.stderr
            self.assertEqual((rc, "fair_limit: its largest process held 1." in says), (code, want), says)

    def test_the_command_gets_the_callers_environment_and_no_word_more(self):
        out = subprocess.run([sys.executable, str(HERE / "fair_limit.py"), "--cores", "2", "60", "env"], env={"PATH": os.environ["PATH"], "A": "b=c"}, capture_output=True, text=True, check=True).stdout
        self.assertEqual(sorted(out.split()), sorted([f"PATH={os.environ['PATH']}", "A=b=c"]))


if __name__ == "__main__":
    unittest.main()
