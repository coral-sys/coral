"""Tests of from_triton_spec.py on a stand-in kernel source and recorded specialization (stdlib only)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import from_triton_spec  # noqa: E402

SRC = '''
@triton.jit
def k(
    a_ptr,  # input, e.g. `a`, rows
    a_desc,
    N,
    stride_ak,
    BLOCK: tl.constexpr,
    compute_type: tl.constexpr,
    FLAG: tl.constexpr = False,
):
    pass
'''

SPEC = {'name': 'k', 'params': [
    {'name': 'a_ptr', 'type': '*bf16', 'divisible_by_16': True},
    {'name': 'a_desc', 'constexpr': None},
    {'name': 'N', 'type': 'i32', 'divisible_by_16': False},
    {'name': 'stride_ak', 'constexpr': 1},
    {'name': 'BLOCK', 'constexpr': 16},
    {'name': 'compute_type', 'constexpr': 'bf16'},
    {'name': 'FLAG', 'constexpr': False},
]}


class Convert(unittest.TestCase):
    def test_constexpr_parameters_come_from_the_source(self):
        self.assertEqual(from_triton_spec.constexpr_params(SRC, 'k'), {'BLOCK', 'compute_type', 'FLAG'})

    def test_a_recorded_specialization_becomes_builder_params(self):
        p = from_triton_spec.convert(SPEC, {}, SRC, 'k')
        self.assertEqual(p, {'a_ptr': '*bf16:16', 'a_desc': None, 'N': 'i32', 'stride_ak': 'one', 'BLOCK': 16,
                             'compute_type': {'dtype': 'bf16'}, 'FLAG': False})

    def test_a_runtime_parameter_specialized_to_another_constant_is_refused(self):
        bad = {'name': 'k', 'params': [{'name': 'N', 'constexpr': 0}]}
        with self.assertRaises(SystemExit):
            from_triton_spec.convert(bad, {}, SRC, 'k')

    def test_writes_a_spec_with_entry_point_config_and_key(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'src/m').mkdir(parents=True)
            (root / 'specs').mkdir()
            (root / 'src/m/k.py').write_text(SRC)
            (root / 'spec.json').write_text(json.dumps(SPEC))
            (root / 'meta.json').write_text(json.dumps({'num_warps': 4, 'num_stages': 3, 'extern_libs': '/private'}))
            from_triton_spec.main([str(root / 'spec.json'), str(root / 'meta.json'), '--entry', 'e', '--kernels', d,
                                   '--path', 'src', '--module', 'm.k', '--entry-point', 'm.k.launch', '--upstream', 'x v1 abc', '--config',
                                   'top_k=8', '--key', 'e-key', '--reason', 'r'])
            out = json.loads((root / 'specs/e.json').read_text())
            self.assertEqual((out['num_warps'], out['num_stages'], out['config'], out['key']), (4, 3, {'top_k': '8'}, 'e-key'))
            self.assertNotIn('/private', json.dumps(out), 'Triton metadata paths never enter the spec')


if __name__ == '__main__':
    unittest.main()
