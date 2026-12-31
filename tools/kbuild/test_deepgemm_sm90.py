#!/usr/bin/env python3
"""Tests for deepgemm_sm90.py (stdlib only): the committed DeepGEMM specs and translation units are what the tool
writes, --check refuses an edited, a missing and a stale file, and a run leaves the `dg1d2d_*` and `dgswab_*`
declarations alone (their source is the Rust contracts in std/kernels/sm90/src/mn_fp8.rs)."""
# bar-reads: coral/std/kernels
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import deepgemm_sm90 as dg  # noqa: E402

WS = HERE.parent.parent
DIRS = sorted(p.parent for p in (WS / 'std' / 'kernels').glob('*/kernels/*/deepgemm.json'))


def check(d: Path) -> int:
    return dg.main([str(d), '--check'])


def decl_files(d: Path) -> list:
    """Any declaration JSON in `d`'s `decl/`: there is none (every declaration is its catalog contract)."""
    return sorted(p.name for p in (d / 'decl').glob('*.json'))


class DeepGemmSpecs(unittest.TestCase):
    def test_committed_specs_regenerate(self):
        self.assertTrue(DIRS, 'no kernels directory has a deepgemm.json')
        for d in DIRS:
            self.assertEqual(check(d), 0, f'{d}: run deepgemm_sm90.py {d} and commit the result')

    def test_symbol_is_the_one_nvcc_emitted(self):
        # Read from the object nvcc 13.1.80 built from src/inst/sm90_fp8_gemm_1d2d_n12288_k2048.cu: the
        # M >= 1024 config of N 12288, K 2048 (block 256 x 128, 3 stages, a cluster of 2 multicasting A).
        want = ('_ZN9deep_gemm23sm90_fp8_gemm_1d2d_implILN4cute4UMMA5MajorE0ELj0ELj12288ELj2048ELj1ELj256ELj128ELj128'
                'ELj128ELj128ELj128ELj3ELj128ELj256ELj2ELb1ELj132ELNS_8GemmTypeE0EN7cutlass10bfloat16_tEEEvPfPijjj14'
                'CUtensorMap_stS9_S9_S9_')
        self.assertEqual(dg.symbol(12288, 2048, dg.best(8192, 12288, 2048, 132), 132), want)

    def test_swapab_symbol_is_the_one_nvcc_emitted(self):
        # Read from the object nvcc 13.1.80 built from src/inst/fp8_gemm_kernel_swapAB_n1024_k2048.cu.
        want = ('_ZN9deep_gemm22fp8_gemm_kernel_swapABILj1024ELj2048ELj128ELj16ELj128ELj1ELj8ELj128ELj128ELj1ENS_21'
                'NormalSchedulerSwapABILj1024ELj128ELj16ELj1ELj1ELj8ELj16EEENS_26NormalSchedulerInputSwapABEEEvP13'
                '__nv_bfloat16PfT10_14CUtensorMap_stS8_S8_S8_')
        self.assertEqual(dg.swab_symbol(1024, 2048, dg.swab_best(1024, 1, 2048, 132)), want)

    def test_check_refuses_edited_missing_and_stale_files(self):
        for d in DIRS:
            with tempfile.TemporaryDirectory() as tmp:
                t = Path(tmp) / d.name
                shutil.copytree(d, t)
                spec = sorted((t / 'specs').glob(f'{dg.ENTRY_PREFIX}*.json'))[0]
                body = json.loads(spec.read_text())
                body['shared'] += 1024
                spec.write_text(json.dumps(body, indent=1) + '\n')
                self.assertEqual(check(t), 1, 'an edited spec')
                spec.unlink()
                self.assertEqual(check(t), 1, 'a missing spec')
                dg.main([str(t)])
                self.assertEqual(check(t), 0, 'regenerated')
                self.assertEqual(decl_files(t), [], 'a run wrote a declaration file (the Rust contracts own them)')
                (t / 'specs' / f'{dg.ENTRY_PREFIX}n1_k1_b1x1_s1_c1.json').write_text('{}\n')
                self.assertEqual(check(t), 1, 'a stale spec')


if __name__ == '__main__':
    unittest.main()
