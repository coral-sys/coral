import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

from bar_harness import HERE


class LintThreads(unittest.TestCase):
    """test_lint.py's per-process rayon share: RAYON_NUM_THREADS is the run's budget, split over the -j workers,
    at least 1 and at most 2 each, so one run never puts more lint threads on a shared host than its budget; with no
    budget, and for the default -j, the visible cores are the affinity count capped by the cgroup CPU quota."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("test_lint_threads", HERE / "test_lint.py")
        cls.tl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.tl)

    def test_budget_split_over_workers(self):
        f = self.tl.lint_threads
        self.assertEqual(f("8", 4), 2)  # coral-next's job budget at -j 4
        self.assertEqual(f("3", 4), 1)
        self.assertEqual(f("64", 1), 2)  # capped
        self.assertIn(f(None, 4), (1, 2))  # no budget: the visible cores
        self.assertIn(f("not-a-number", 4), (1, 2))

    def test_never_above_budget_or_cap(self):  # half the cores of a large host would be far over the budget
        for budget in range(1, 257):
            for jobs in range(1, 9):
                n = self.tl.lint_threads(str(budget), jobs)
                self.assertTrue(1 <= n <= 2, (budget, jobs, n))
                self.assertLessEqual(n * jobs, max(budget, jobs), (budget, jobs, n))

    def cpu_max(self, text: str | None) -> Path:
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        p = Path(td.name) / "cpu.max"
        if text is not None:
            p.write_text(text)
        return p

    def test_default_jobs_follow_the_cgroup_cpu_quota(self):  # else a slot with a CPU quota gets a worker for each host core and their memory
        aff = len(os.sched_getaffinity(0))
        self.assertEqual(self.tl.visible_cpus(self.cpu_max("800000 100000\n")), min(8, aff))  # docker --cpus 8
        self.assertEqual(self.tl.visible_cpus(self.cpu_max("150000 100000\n")), min(2, aff))  # --cpus 1.5 rounds up

    def test_control_no_quota_is_the_affinity_count(self):
        aff = len(os.sched_getaffinity(0))
        self.assertEqual(self.tl.visible_cpus(self.cpu_max("max 100000\n")), aff)
        self.assertEqual(self.tl.visible_cpus(self.cpu_max(None)), aff)  # no cgroup v2 file
        self.assertEqual(self.tl.visible_cpus(self.cpu_max("garbage\n")), aff)
