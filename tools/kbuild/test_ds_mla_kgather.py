"""ds_mla_kgather's addressing, run on the CPU: the kernel's own source (std/kernels/h100/kernels/sm90-ds-mla/src/
ds_mla_fa3.cu, its #defines and the ds_mla_kgather function, cut out by text) compiled with g++ under a small shim
(blockIdx/threadIdx as globals, a uint4 struct), then every block and thread of the grid run in turn.

- The pool is the engine's: a page holds every layer's region (2 layers x 16 positions x 576 bf16), `cache`
  points at layer 1's region, `bstride` is the page's elements. Three rows, the middle one with no keys in the chunk,
  the first crossing a page; the grid has two blocks past the chunk's keys. Each key row's 512 latent columns land in
  `lat` and its 64 rotary columns in every head's key columns 128..192; the key's columns 0..128 and the rows past the
  chunk stay untouched.
- Planted control: one-layer-per-page addressing (`page * KV_PAGE * LATENT` for `page * bstride`) reads
  another layer's rows and is refused.
"""
# bar-reads: coral/std/kernels/h100/kernels/sm90-ds-mla
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / 'std/kernels/h100/kernels/sm90-ds-mla/src/ds_mla_fa3.cu'

SHIM = r'''
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct uint4 { unsigned x, y, z, w; };
struct Idx { int64_t x; };
static Idx blockIdx, threadIdx, blockDim;
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(n)
'''

DRIVER = r'''
typedef unsigned short u16;
int main() {
    const int64_t layers = 2, page = 16, latent = 576, pages = 5, heads = 3, maxp = 4, rows = 3;
    const int64_t bstride = layers * page * latent;
    u16* pool = (u16*)malloc(sizeof(u16) * pages * bstride);
    for (int64_t i = 0; i < pages * bstride; i++) pool[i] = (u16)((i * 2654435761u) >> 7);
    int bt[rows * maxp] = {3, 1, 4, 0,  2, 0, 0, 0,  0, 2, 0, 0};
    int cu[rows + 1] = {0, 20, 20, 23};
    int off[rows] = {5, 0, 14};
    const int64_t grid = 25, keys = 23;
    u16* lat = (u16*)malloc(sizeof(u16) * grid * 512);
    u16* k = (u16*)malloc(sizeof(u16) * grid * heads * 192);
    for (int64_t i = 0; i < grid * 512; i++) lat[i] = 0xbeef;
    for (int64_t i = 0; i < grid * heads * 192; i++) k[i] = 0xcafe;
    blockDim.x = 128;
    for (blockIdx.x = 0; blockIdx.x < grid; blockIdx.x++)
        for (threadIdx.x = 0; threadIdx.x < 128; threadIdx.x++)
            ds_mla_kgather((const bf16*)(pool + page * latent), bt, maxp, bstride, cu, off, rows, (bf16*)lat,
                           (bf16*)k, heads);
    int bad = 0;
    for (int64_t t = 0; t < grid; t++) {
        int64_t r = t < 20 ? 0 : 2;
        int64_t pos = off[r] + t - cu[r];
        const u16* src = pool + (int64_t)bt[r * maxp + pos / page] * bstride + 1 * page * latent + (pos % page) * latent;
        for (int64_t c = 0; c < 512; c++) {
            u16 want = t < keys ? src[c] : 0xbeef;
            if (lat[t * 512 + c] != want) bad++;
        }
        for (int64_t h = 0; h < heads; h++)
            for (int64_t c = 0; c < 192; c++) {
                u16 want = (t < keys && c >= 128) ? src[512 + c - 128] : 0xcafe;
                if (k[(t * heads + h) * 192 + c] != want) bad++;
            }
    }
    printf("bad %d\n", bad);
    return bad ? 1 : 0;
}
'''


def kernel_text(src: str) -> str:
    """The source's #define lines and its ds_mla_kgather function (to the brace that closes it)."""
    defines = [x for x in src.splitlines() if x.startswith('#define') or x.startswith('typedef')]
    start = src.index('extern "C" __global__ void __launch_bounds__(128) ds_mla_kgather(')
    depth, i, opened = 0, src.index('{', start), False
    while True:
        ch = src[i]
        depth += ch == '{'
        depth -= ch == '}'
        opened |= ch == '{'
        i += 1
        if opened and depth == 0:
            break
    return '\n'.join(defines) + '\n' + src[start:i] + '\n'


def run(kernel: str) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as d:
        c = Path(d) / 'kgather.cc'
        c.write_text(SHIM + kernel + DRIVER)
        exe = Path(d) / 'kgather'
        subprocess.run(['g++', '-std=c++17', '-O1', '-o', str(exe), str(c)], check=True, capture_output=True)
        return subprocess.run([str(exe)], capture_output=True, text=True)


@unittest.skipUnless(shutil.which('g++'), 'needs g++')
class KGather(unittest.TestCase):
    def test_a_layer_interleaved_page_is_addressed_right(self):
        r = run(kernel_text(SRC.read_text()))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_control_one_layer_per_page_is_refused(self):
        text = kernel_text(SRC.read_text())
        self.assertIn('page * bstride', text)
        r = run(text.replace('page * bstride', 'page * KV_PAGE * LATENT'))
        # The driver counted wrong rows (exit 1): a crash of the kernel text is not this refusal.
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertRegex(r.stdout, r'^bad [1-9]\d*$', 'the old addressing must read the wrong rows')


if __name__ == '__main__':
    sys.exit(unittest.main())
