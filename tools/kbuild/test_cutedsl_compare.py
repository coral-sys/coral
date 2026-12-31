"""Compare mode rebuilds every committed CuTe-DSL object of two sets (sm90-fi-norm, sm90-v4-query): each object's code-sha256, its
manifest text and its field table equal the build's, so a tool change that breaks the rebuild of a committed
CuTe-DSL entry (for example two field-table generators that refuse each other's tables) fails here.

It needs the pinned CuTe-DSL wheels, which the build pool keeps in CI_CACHE_DIR/cutedsl-wheels (each run builds
the interpreter from them with cutedsl_venv.py, about 30 s), CPython 3.12 and docker for the pinned cuobjdump image.
In a pool run (CI_CACHE_DIR set) a missing wheel directory fails; outside the pool the test is skipped."""
# bar-reads: coral/std/kernels/h100/kernels/sm90-fi-norm coral/std/kernels/h100/kernels/sm90-v4-query
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1] / 'std' / 'kernels' / 'h100' / 'kernels'
SETS = ('sm90-fi-norm', 'sm90-v4-query')


def cutedsl_entries(kernels: Path) -> list:
    """The entries of `kernels` whose spec builds with CuTe-DSL, with the toolchain version each names."""
    specs = [json.loads(p.read_text()) for p in sorted((kernels / 'specs').glob('*.json'))]
    return [(s['entry'], s['cutedsl']) for s in specs if s.get('compiler') == 'cutedsl']


class CuteDslCompare(unittest.TestCase):
    def test_compare_mode_rebuilds_every_cutedsl_entry(self):
        cache = os.environ.get('CI_CACHE_DIR')
        if not cache:
            self.skipTest('not a pool run: no CI_CACHE_DIR with the pinned CuTe-DSL wheels')
        wheels = Path(cache) / 'cutedsl-wheels'
        self.assertTrue(wheels.is_dir(), f'{wheels}: the pool keeps no CuTe-DSL wheels')
        with tempfile.TemporaryDirectory() as tmp:
            venvs = {}
            for name in SETS:
                k = KERNELS / name
                entries = cutedsl_entries(k)
                self.assertTrue(entries, f'{name} has no CuTe-DSL entry')
                for _, v in entries:
                    if v not in venvs:
                        venv = Path(tmp) / f'cv-{v}'
                        r = subprocess.run([sys.executable, '-I', str(HERE / 'cutedsl_venv.py'), str(k), v, str(venv),
                                            '--wheels', str(wheels)], capture_output=True, text=True)
                        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                        venvs[v] = venv / 'bin' / 'python'
                flags = [x for v, py in venvs.items() for x in ('--cutedsl', f'{v}={py}')]
                r = subprocess.run([sys.executable, '-I', str(HERE / 'cuda_rebuild.py'), str(Path(tmp) / name),
                                    '--kernels', str(k), *flags, *[e for e, _ in entries]],
                                   capture_output=True, text=True)
                out = r.stdout + r.stderr
                self.assertEqual(r.returncode, 0, out)
                self.assertIn(f'{len(entries)} match, 0 refused', out)


if __name__ == '__main__':
    unittest.main()
