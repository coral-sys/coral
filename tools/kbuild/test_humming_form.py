"""humming_form.py: what a manifest says of a Humming object, from the object's own constants, and what is refused. No compiler runs here."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import humming_form as form  # noqa: E402

KERNELS = HERE.parents[1] / 'std' / 'kernels' / 'h100' / 'kernels' / 'sm90-humming'
CALL = {'activation': {'clamp': 10, 'hidden_size': 2048}, 'device': {'sm_count': 132}}


def product(**more) -> dict:
    """An indexed product by small tiles: the words that its object has."""
    said = dict.fromkeys(form.READ, 0) | dict(
        BLOCK_SHAPE_M=8, BLOCK_SHAPE_N=256, BLOCK_SHAPE_K=128, PROBLEM_SHAPE_N=4096, PROBLEM_SHAPE_K=4096, NUM_EXPERTS=64, INPUT_SCALE_GROUP_SIZE=128,
        WEIGHT_SCALE_GROUP_SIZE=32, NUM_STAGES=3, NUM_CTAS_PER_SM=2, NUM_STREAM_K_LOCKS_PER_TILE=2, USE_STREAM_K=1, IS_INDEXED_GEMM=1, HAS_INPUT_SCALE=1,
        HAS_TENSOR_WEIGHT_SCALE=1, USE_FUSED_E8M0_SCALE=1, USE_PACKED_K_LAYOUT=1, MULTI_CAST_SIZE_A=1, MULTI_CAST_SIZE_B=1, SMEM_SIZE=59392, NUM_THREADS=256)
    return {'layer': 'up', 'sms': 0, 'constants': said | more}


def act(**more) -> dict:
    said = dict.fromkeys(form.ACT_READ, 0) | dict(HIDDEN_SIZE=2048, QUANT_GROUP_SIZE=128, TOKENS_PER_BLOCK=1, COLUMNS_PER_TASK=1024, USE_TILE_PARTITION=1,
                                                  OUTPUT_PACKING=1, NUM_THREADS=128)
    return {'layer': 'act', 'sms': 0, 'constants': said | more}


class Lines(unittest.TestCase):
    def test_a_product_names_what_it_is_given(self):
        params, consts, shared = form.lines_of('e', CALL, product())
        self.assertEqual(len(params), 18)
        self.assertEqual([x.split()[1] for x in params if x.split()[2] == 'null'], ['AS2', 'BZP', 'Bias', 'expert_layout_ptr', 'tensor_map_buffer'])
        self.assertEqual([x for x in params if ' tmap ' in x], [])
        self.assertIn('param sorted_ids_ptr ptr 16', params)
        self.assertEqual(shared, 59392)
        self.assertIn('const SMS 132', consts)
        self.assertIn('const LOCKS 580', consts)  # 264 blocks, a tenth more, two words each
        self.assertEqual(consts, sorted(consts))

    def test_maps_locks_and_processors_follow_the_object(self):
        params, consts, _ = form.lines_of('e', CALL, product(USE_TMA_B=1, USE_TMA_BS=1, USE_STREAM_K=0) | {'sms': 100})
        self.assertEqual([x.split()[1] for x in params if ' tmap ' in x], ['B', 'BS'])
        self.assertIn('param locks ptr 4', params)  # a pointer in every build; this one reads none of it
        self.assertIn('const LOCKS 0', consts)
        self.assertIn('const SMS 100', consts)

    def test_the_step_between_the_products(self):
        params, consts, shared = form.lines_of('e', CALL, act())
        self.assertEqual([x.split()[1] for x in params if x.split()[2] == 'ptr'], ['input', 'output', 'output_scales'])
        self.assertEqual((len(params), shared), (15, 0))
        self.assertIn('const BLOCKS_PER_ROW 2', consts)
        self.assertIn('const CLAMP 10', consts)
        self.assertIn('const BLOCKS_PER_ROW 1', form.lines_of('e', CALL, act(USE_TILE_PARTITION=0, TOKENS_PER_BLOCK=4))[1])

    def test_refused_forms(self):  # negctl: each word alone, with its own reason
        for k, why in ((product(USE_PDL=1), 'overlap'), (product(MULTI_CAST_SIZE_A=2), 'cluster'), (product(IS_INDEXED_GEMM=0), 'neither indexed'),
                       (product(USE_FUSED_E8M0_SCALE=0), 'stored form'), (product(USE_PACKED_K_LAYOUT=0), 'stored form'), (act(USE_PDL=1), 'overlap'),
                       (act(LAYOUT=4), 'another form'), (act(TWO_STAGE=1), 'another form')):
            with self.assertRaisesRegex(ValueError, why):
                form.lines_of('e', CALL, k)


class Directory(unittest.TestCase):
    """The committed set, and one fault at a time in a copy of one manifest."""

    def setUp(self):
        self.chains = json.loads((KERNELS / 'toolchains.json').read_text())
        self.specs = [json.loads(p.read_text()) for p in sorted((KERNELS / 'specs').glob('*.json'))]
        self.specs = [s for s in self.specs if s['compiler'] == 'humming']

    def problems(self, spec: dict, text: str) -> list:
        shared = int(next(x for x in text.splitlines() if x.startswith('shared ')).split()[1])
        return form.derivable_problems(spec, KERNELS, self.chains, text, shared)

    def test_each_manifest_says_what_its_spec_and_the_tree_decide(self):
        self.assertTrue(self.specs)
        for s in self.specs:
            self.assertEqual(self.problems(s, (KERNELS / 'manifests' / f'{s["entry"]}.manifest').read_text()), [])

    def test_one_fault_at_a_time(self):  # negctl
        s = next(s for s in self.specs if s['kernel'][0] == 'up')
        text = (KERNELS / 'manifests' / f'{s["entry"]}.manifest').read_text()
        for old, new, why in (('param locks ', 'param lock ', 'parameters'), ('const LOCKS ', 'const LOCK ', 'constants'), ('family shared-need ', 'family shared-need 1', 'shared memory'),
                              ('nvrtc 13.2.86', 'nvrtc 13.2.87', 'provenance'), ('cuda:sm_90a:32', 'cuda:sm_90:32', 'header')):
            self.assertIn(old, text)
            found = self.problems(s, text.replace(old, new, 1))
            self.assertEqual([why in p for p in found], [True], f'{old}: {found}')
        other = self.problems(s | {'kernel': [s['kernel'][0], s['kernel'][1] + 1]}, text)
        self.assertEqual(['provenance' in p for p in other], [True])

    def test_the_family_lines_are_the_specs(self):  # negctl: a map's line, a grid and the end, each left out of a copy of the set
        import shutil
        import cuda_rebuild
        self.assertEqual(cuda_rebuild.check_derivable(KERNELS), [])
        for entry, line in (('v4_fp4_up_ix_m8_n256_k128_s4', 'family tmap BS '), ('v4_silu_fp8_d2048_r8', 'family grid '), ('v4_silu_fp8_d2048_r4', 'family end')):
            with tempfile.TemporaryDirectory() as tmp:
                k = Path(tmp) / 'set'
                shutil.copytree(KERNELS, k)
                m = k / 'manifests' / f'{entry}.manifest'
                text = m.read_text().splitlines(keepends=True)
                m.write_text(''.join(x for x in text if not x.startswith(line)))
                found = cuda_rebuild.check_derivable(k)
                self.assertEqual([entry in p and 'family lines' in p for p in found], [True], found)

    def test_a_call_that_is_not_there(self):  # negctl
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'calls.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'has no'):
                form.call_of({'entry': 'e', 'call': 'v4-experts'}, Path(tmp))


if __name__ == '__main__':
    unittest.main()
