"""Controls for image_params.py, the `param` lines of a model kernel image, and for the committed model manifest.

- Each kernel line of the committed model manifest (std/kernels/h100/images/manifests) is followed by its
  `param` lines (completeness).
- A raw, unpreprocessed source is not one: the entries that a macro builds, and those of a header that it includes, have
  no signature there, so reading it refuses the first of them (the control for reading `nvcc -E` output instead).
- SGLang's GDN row kernel (Qwen3.6's 1-row GDN prefill image) compiles in the query/key L2-norm epsilon `1e-6` as a
  literal in its pinned source, the same value `coral_model_live_args::qwen36::GDN_KERNEL_EPS` boot checks the program
  against: its spec names that source by SHA-256, and all four norm lines add `1e-6` (the manifest records no constant
  for it).
- A macro-built entry in preprocessed form, typedefs, both spellings of `__global__` and `__launch_bounds__`, and the
  refusals: an unknown type, two definitions, no definition, no parameters.
"""
# bar-reads: coral/std/kernels/h100/images coral/std/kernels/h100/kernels/sm90-qwen
import hashlib
import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import image_params as ip  # noqa: E402

KERNELS = Path(__file__).resolve().parents[2] / 'std' / 'kernels' / 'h100' / 'images'
IMAGES = ('qwen36',)
PARAM = re.compile(r'^param [A-Za-z_]\w* (ptr|i32|i64|f32) [0-9]+$')


def kernel_blocks(manifest: str) -> dict:
    """Each kernel line's symbol and the lines that follow it up to the next kernel line."""
    out, cur = {}, None
    for line in manifest.splitlines():
        if line.startswith('kernel '):
            cur = line.split()[1]
            out[cur] = []
        elif cur is not None:
            out[cur].append(line)
    return out


class CommittedManifests(unittest.TestCase):
    def test_every_kernel_line_has_its_param_lines(self):
        for m in IMAGES:
            blocks = kernel_blocks((KERNELS / 'manifests' / f'{m}.manifest').read_text())
            self.assertTrue(blocks, m)
            for sym, lines in blocks.items():
                self.assertTrue(lines, f'{m}: kernel {sym} has no param lines')
                for line in lines:
                    self.assertRegex(line, PARAM, f'{m}: kernel {sym}')


RAW = ('#include "header.cuh"\n#define ENTRY(B) extern "C" __global__ void q_b##B(long long tag, const float* q) { body<B>(q); }\n'
       'ENTRY(1)\nENTRY(2)\nextern "C" __global__ void q_plain(float* y) {}\n')


class RawSource(unittest.TestCase):
    def test_a_raw_source_misses_the_macros_and_the_headers_entries(self):  # negctl: the raw file is not a source
        missing = []
        for s in ('q_b1', 'q_b2', 'q_plain', 'q_of_the_header'):
            try:
                ip.signature(RAW, s)
            except ValueError:
                missing.append(s)
        self.assertEqual(missing, ['q_b1', 'q_b2', 'q_of_the_header'])
        with self.assertRaisesRegex(ValueError, 'q_b1: 0 extern "C" kernel definitions'):
            ip.kernel_params(RAW, ['q_b1'])


EXPANDED = ('typedef unsigned short bf16;\ntypedef long long i64;\n'
            'extern "C" __attribute__((global)) void __attribute__((launch_bounds(256))) q_b1(i64 tag, const float* q, '
            'const bf16* kvb, i64 n) { body<1>(q, kvb, n); } extern "C" __attribute__((global)) void '
            '__attribute__((launch_bounds(256))) q_b2(i64 tag, const float* q, const bf16* kvb, i64 n) { body<2>(q, kvb, '
            'n); }\n')


class Signatures(unittest.TestCase):
    def test_macro_built_entries_in_preprocessed_form(self):
        p = ip.kernel_params(EXPANDED, ['q_b1', 'q_b2'])
        want = ['param tag i64 1', 'param q ptr 4', 'param kvb ptr 2', 'param n i64 1']
        self.assertEqual(p, {'q_b1': want, 'q_b2': want})

    def test_written_spelling_and_lines_in_order(self):
        src = ('typedef __nv_bfloat16 bf16;\nextern "C" __global__ void __launch_bounds__(128) a(const uint4* __restrict__ w,'
               '\n    bf16* y, unsigned long long t, int k, float** pp) {}\nextern "C" __global__ void b(float s) {}\n')
        rows = ['kernel a 128 0', 'kernel b 64 0']
        self.assertEqual(ip.with_params(rows, src), [
            'kernel a 128 0', 'param w ptr 16', 'param y ptr 2', 'param t i64 1', 'param k i32 1', 'param pp ptr 8',
            'kernel b 64 0', 'param s f32 1'])

    def test_maxnreg_in_either_spelling(self):
        src = ('extern "C" __global__ void __maxnreg__(128) a(int* p) {}\n'
               'extern "C" __attribute__((global)) void __attribute__((maxnreg(128))) b(float s) {}\n')
        self.assertEqual(ip.kernel_params(src, ['a', 'b']), {'a': ['param p ptr 4'], 'b': ['param s f32 1']})

    def test_declaration_alone_is_not_a_definition(self):
        src = 'extern "C" __global__ void a(int* p);\nextern "C" __global__ void a(int* p) {}\n'
        self.assertEqual(ip.kernel_params(src, ['a']), {'a': ['param p ptr 4']})

    def test_unknown_type_refused(self):  # negctl: a pointer to a type whose alignment is not known
        with self.assertRaisesRegex(ValueError, 'whose alignment is not known'):
            ip.kernel_params('extern "C" __global__ void a(struct Foo* p) {}', ['a'])
        with self.assertRaisesRegex(ValueError, 'has no manifest kind'):
            ip.kernel_params('extern "C" __global__ void a(double d) {}', ['a'])

    def test_two_definitions_refused(self):  # negctl
        src = 'extern "C" __global__ void a(int* p) {}\nextern "C" __global__ void a(float* p) {}\n'
        with self.assertRaisesRegex(ValueError, '2 extern "C" kernel definitions'):
            ip.kernel_params(src, ['a'])

    def test_no_parameters_refused(self):  # negctl
        with self.assertRaisesRegex(ValueError, 'no parameters'):
            ip.kernel_params('extern "C" __global__ void a() {}', ['a'])

    def test_a_prefix_name_is_not_the_kernel(self):  # negctl: `a` is not found inside `ab`
        with self.assertRaisesRegex(ValueError, '0 extern "C" kernel definitions'):
            ip.kernel_params('extern "C" __global__ void ab(int* p) {}', ['a'])


ROOT = Path(__file__).resolve().parents[2]
SGL = ROOT / 'std' / 'kernels' / 'h100' / 'kernels' / 'sm90-qwen'


class GdnRowsEpsilon(unittest.TestCase):
    def test_the_row_kernels_pinned_source_compiles_in_the_decode_epsilon(self):
        spec = json.loads((SGL / 'specs' / 'sgl_gdn_rows_bf16_h16_hv32_k128.json').read_text())
        src = SGL / spec['path'] / (spec['module'].replace('.', '/') + '.py')
        self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), spec['source_sha256'], 'the spec names this source')
        self.assertIs(spec['params']['USE_QK_L2NORM_IN_KERNEL'], True, 'the row kernel L2-norms q and k')
        norms = [line for line in src.read_text().splitlines() if '_sum_sq +' in line]
        self.assertEqual(len(norms), 4, norms)
        self.assertTrue(all('_sum_sq + 1e-6)' in line for line in norms), norms)


if __name__ == '__main__':
    unittest.main()
