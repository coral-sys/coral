"""Controls: the CPU checks of the two tuner plugins, RCCL's for the MI210 (std/kernels/mi210/kernels/rccl/tuner/test.sh) and NCCL's
for the H100 (std/kernels/h100/kernels/nccl/tuner/test.sh).

A plugin is trusted C that its library runs inside every collective call. test.sh builds it and its driver and runs every case:
each band and its edges, a miss and an ignored pair returning an error with the cost table untouched, the
cost-table dimensions, each malformed table refused at init (one per kind), two nodes refused, and the counters. The
ThreadSanitizer run of two communicators at once (`test.sh` without `--no-race`) needs a kernel whose address
randomization ThreadSanitizer can map around, which the pool's containers do not all have, so this gate runs the plain
cases only.
"""
# bar-reads: coral/std/kernels/mi210/kernels/rccl/tuner coral/std/kernels/h100/kernels/nccl/tuner
import shutil
import subprocess
import unittest
from pathlib import Path

CORAL = Path(__file__).resolve().parent.parent.parent
TUNERS = ['std/kernels/mi210/kernels/rccl/tuner', 'std/kernels/h100/kernels/nccl/tuner']


class CoralTuner(unittest.TestCase):
    def test_each_plugin_passes_its_cpu_checks(self):
        self.assertIsNotNone(shutil.which('gcc'), 'gcc is needed to build the plugin (the CI image has it)')
        for tuner in TUNERS:
            with self.subTest(tuner):
                r = subprocess.run(['bash', str(CORAL / tuner / 'test.sh'), '--no-race'], capture_output=True, text=True, timeout=120)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn(' 0 failure(s)', r.stdout)


if __name__ == '__main__':
    unittest.main()
