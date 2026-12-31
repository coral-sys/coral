"""Bit-exact rebuild of committed sm_90 objects: the builder must reproduce each one's pinned code-sha256 from its spec
and the adopted vLLM source: uattn_bf16_qh8_kvh1_d256_p64 (sm90-qwen, vLLM unified attention), the two
dsv2_bf16_* decode objects of DeepSeek-V2-Lite (sm90, vLLM 0.34 fused_moe_kernel, specs written by
from_triton_spec.py from a recorded launch specialization) and the two q36_fp8_* decode objects of Qwen3.6 FP8 (the
same kernel, block FP8).

Needs the pinned Triton 3.8.0 interpreter (toolchains.json; any fresh CPython 3.12 venv with that wheel), named by
CORAL_TRITON_3_8_0=/path/to/python; skipped without it (CI has no Triton). Run on a build host:

    CORAL_TRITON_3_8_0=$VENV/bin/python python3 -I coral/tools/kbuild/test_rebuild_sm90.py
"""
# bar-reads: coral/std/kernels/h100/kernels
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
H100 = HERE.parents[1] / 'std/kernels/h100/kernels'
CASES = [('sm90-qwen', 'uattn_bf16_qh8_kvh1_d256_p64')] + [
    # The DeepSeek-V2-Lite and Qwen3.6 decode fused-MoE objects that are taken by manifest digest.
    ('sm90', e) for e in ('dsv2_bf16_up_m16_n64_k128_s3_top8', 'dsv2_bf16_dn_m16_n64_k128_s3',
                          'q36_fp8_up_m16_n128_k128_s3_swap', 'q36_fp8_dn_m16_n128_k128_s3_swap')]
PYTHON = os.environ.get('CORAL_TRITON_3_8_0')


def pinned(kernels: Path, entry: str) -> str:
    for line in (kernels / 'manifests' / f'{entry}.manifest').read_text().splitlines():
        if line.startswith('code-sha256 '):
            return line.split()[1]
    raise AssertionError(f'{entry}: no code-sha256 line')


@unittest.skipUnless(PYTHON, 'CORAL_TRITON_3_8_0 (the pinned Triton 3.8.0 interpreter) is not set')
class RebuildSm90(unittest.TestCase):
    def run_build(self, kernels: Path, entry: str, *extra):
        with tempfile.TemporaryDirectory() as out:
            return subprocess.run(
                [sys.executable, '-I', str(HERE / 'cuda_rebuild.py'), out, '--kernels', str(kernels),
                 '--triton', f'3.8.0={PYTHON}', *extra, entry],
                capture_output=True, text=True)

    def test_reproduces_the_pins(self):
        for kset, entry in CASES:
            with self.subTest(entry=entry):
                r = self.run_build(H100 / kset, entry)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn(pinned(H100 / kset, entry), r.stdout)
                self.assertIn('1 match, 0 refused', r.stdout)

    def test_planted_byte_is_refused(self):
        # Negative control: one flipped byte of the built object must be reported as a mismatch.
        kset, entry = CASES[1]
        r = self.run_build(H100 / kset, entry, '--plant', entry)
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertRegex(r.stdout, rf'REFUSED  {entry}  object sha256 \w+ is not the pinned')


if __name__ == '__main__':
    unittest.main()
