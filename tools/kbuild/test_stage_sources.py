"""Controls for stage_sources.py, the off-tree staging of kernel sources with their include closure.

- A source including a header by a repo-relative path, and that header including a second one beside it, stages all
  three at their repository paths, and the staged tree checks clean.
- Planted control: deleting the nested header from a staged tree makes the check refuse it, naming the including
  file, line and name (a copy that lost a header stops at staging, not at a GPU compile).
- A source whose quoted include names no file at the commit is refused at staging; so is a missing source, and an
  include that leaves the repository root.
- Angle includes are not followed; the committed MI210 live sources stage and check clean from HEAD.
"""
# bar-reads: coral/tests/hardware/bench/sampled-check coral/std/kernels/h100/images
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage_sources as ss  # noqa: E402

REPO = Path(__file__).resolve().parents[3]


def git(top: Path, *args: str) -> str:
    return subprocess.run(['git', '-C', str(top), *args], capture_output=True, text=True, check=True).stdout.strip()


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.top = Path(self.tmp.name) / 'repo'
        files = {
            'k/live/a.hip': '#include <hip/hip_runtime.h>\n#include "../../m/kernels/x.cuh"\nint a;\n',
            'm/kernels/x.cuh': '#pragma once\n#include "y.cuh"  // beside x, not beside a\n',
            'm/kernels/y.cuh': '#pragma once\nint y;\n',
            'k/live/bad.hip': '#include "gone.cuh"\n',
            'k/live/out.hip': '#include "../../../outside.h"\n',
        }
        for p, t in files.items():
            (self.top / p).parent.mkdir(parents=True, exist_ok=True)
            (self.top / p).write_text(t)
        git(self.top.parent, 'init', '-q', str(self.top))
        git(self.top, 'add', '-A')
        git(self.top, '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'fixture')
        self.rev = git(self.top, 'rev-parse', 'HEAD')
        self.out = Path(self.tmp.name) / 'out'

    def tearDown(self):
        self.tmp.cleanup()

    def test_closure_follows_each_include_from_its_own_directory(self):
        staged = ss.stage(self.top, self.rev, self.out, ['k/live/a.hip'])
        self.assertEqual(staged, ['k/live/a.hip', 'm/kernels/x.cuh', 'm/kernels/y.cuh'])
        self.assertEqual(ss.check(self.out), (3, 2))

    def test_planted_missing_header_is_refused_by_the_check(self):
        ss.stage(self.top, self.rev, self.out, ['k/live/a.hip'])
        (self.out / 'm/kernels/y.cuh').unlink()
        with self.assertRaises(ValueError) as e:
            ss.check(self.out)
        self.assertIn('m/kernels/x.cuh:2: #include "y.cuh" does not resolve', str(e.exception))

    def test_unresolved_include_is_refused_at_staging(self):
        with self.assertRaises(ValueError) as e:
            ss.stage(self.top, self.rev, self.out, ['k/live/bad.hip'])
        self.assertIn('k/live/bad.hip:1: #include "gone.cuh" names no file', str(e.exception))

    def test_include_leaving_the_root_and_missing_source_are_refused(self):
        with self.assertRaises(ValueError) as e:
            ss.stage(self.top, self.rev, self.out, ['k/live/out.hip', 'k/live/none.hip'])
        self.assertIn('k/live/out.hip:1: #include "../../../outside.h" names no file', str(e.exception))
        self.assertIn('k/live/none.hip: not a file', str(e.exception))

    def test_cli_exit_codes(self):
        self.assertEqual(ss.main([str(self.out), '--rev', self.rev, '--repo', str(self.top), 'k/live/a.hip']), 0)
        self.assertEqual(ss.main(['--check', str(self.out)]), 0)
        (self.out / 'm/kernels/x.cuh').unlink()
        self.assertEqual(ss.main(['--check', str(self.out)]), 1)
        self.assertEqual(ss.main([str(self.out), '--repo', str(self.top), 'k/live/a.hip']), 2)


class Committed(unittest.TestCase):
    def test_the_sampler_bench_stages_and_checks_clean(self):  # it includes a header of another tree, and that one another
        with tempfile.TemporaryDirectory() as d:
            staged = ss.stage(REPO, 'HEAD', Path(d), ['coral/tests/hardware/bench/sampled-check/rule_pick_bench.cu'])
            self.assertTrue(any(p.endswith('/coral_greedy.cuh') for p in staged), staged)
            self.assertTrue(any(p.endswith('/rule_pick.cuh') for p in staged), staged)
            ss.check(Path(d))


if __name__ == '__main__':
    unittest.main()
