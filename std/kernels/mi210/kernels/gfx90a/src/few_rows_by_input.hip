// y = x W for a few rows, W stored by input (gfx90a, own): the first of two launches, which leaves the sums over each of `parts` ranges of the inputs; ranges_added.hip adds them.
//
// W: K rows of M numbers, all that one input gives side by side; x: `rows` rows of K; shares: parts x ROWS_HI x M. The library's kernels read so wide a matrix at three quarters of the card's speed at these rows, and
// vLLM's small kernel (wvsplitk) reads each output's numbers in one run, so it needs the weights as a model file has them.
//
// A group holds 128 outputs over one range, and its 16 waves share the range. A lane has two outputs: it reads them side by side in four rows of W and pairs the eight numbers in its own registers, so that each
// output has four inputs in a row, one operand of the 4x4x4 matrix instruction as it stands. The other operand is four inputs of one row of x: a wave brings its inputs of all rows into local memory first, laid as
// the four lanes of a quad read them. A row that x does not have counts as zeros. The waves' sums are added in one fixed order, eight rows at a time, so a run gives the same bits again.
//
// Asks M % 128 == 0, K % 4 == 0, parts >= 1, rows <= ROWS_HI, and a grid of M / 128 * parts groups. ROWS_HI: 4, 8, 12, 16 or 24 rows, and ROWS_LO those of the next smaller build, which takes no part here.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

typedef __bf16 h4 __attribute__((__vector_size__(8)));
typedef unsigned int u2 __attribute__((__vector_size__(8)));
typedef float f4 __attribute__((__vector_size__(16)));

constexpr int WAVES = 16, LOCAL = 65536, QUADS = ROWS_HI / 4;
constexpr int AHEAD = 2;                                                    // blocks of four inputs that a wave has on their way
constexpr int HELD = LOCAL / (WAVES * ROWS_HI * 2) < 256 ? LOCAL / (WAVES * ROWS_HI * 2) / 8 * 8 : 256;   // inputs of a wave in local memory at a time
constexpr int ADDED = ROWS_HI % 8 == 0 ? 2 : 1;                                  // blocks of four rows whose sums are added at a time
static_assert(OUTPUTS == 128 && ROWS_LO < ROWS_HI && ROWS_HI % 4 == 0 && HELD >= 8 && HELD % (4 * AHEAD) == 0 && WAVES * ADDED * OUTPUTS * 16 <= LOCAL && QUADS % ADDED == 0, "sizes");

__device__ __forceinline__ unsigned low(unsigned a, unsigned b) { return __builtin_amdgcn_perm(b, a, 0x05040100u); }
__device__ __forceinline__ unsigned high(unsigned a, unsigned b) { return __builtin_amdgcn_perm(b, a, 0x07060302u); }

extern "C" __global__ void __launch_bounds__(64 * WAVES) coral_few_rows_by_input(const unsigned short* __restrict__ w, const short* __restrict__ x, float* __restrict__ shares, int rows, int K, int M, int parts) {
  __shared__ __attribute__((aligned(16))) char local[LOCAL];
  h4* const held = (h4*)local;
  f4* const sums = (f4*)local;
  const int lane = threadIdx.x, wave = threadIdx.y, blocks = M / OUTPUTS, block = blockIdx.x % blocks, part = blockIdx.x / blocks, first = block * OUTPUTS + lane * 2;
  // The range of this group, and of this wave, in blocks of four inputs.
  const int fours = K / 4, a = (int)((long)fours * part / parts), b = (int)((long)fours * (part + 1) / parts), per = (b - a + WAVES - 1) / WAVES;
  const int from = (a + wave * per < b ? a + wave * per : b) * 4, end = (a + (wave + 1) * per < b ? a + (wave + 1) * per : b) * 4;
  f4 sum[2][QUADS] = {};
  unsigned on_its_way[AHEAD][4];
  auto load = [&](unsigned* to, int k) {
#pragma unroll
    for (int d = 0; d < 4; d++) to[d] = __builtin_nontemporal_load((const unsigned*)(w + (long)(k + d) * M + first));
  };
#pragma unroll
  for (int i = 0; i < AHEAD; i++)
    if (from + i * 4 < end) load(on_its_way[i], from + i * 4);
  for (int t = from; t < end; t += HELD) {
    const int stop = end - t < HELD ? end : t + HELD;
    for (int c = lane; c < ROWS_HI * (HELD / 4); c += 64) {
      const int r = c / (HELD / 4), k = t + c % (HELD / 4) * 4;
      if (k < stop) held[(wave * HELD + k - t) / 4 * ROWS_HI + r] = r < rows ? *(const h4*)(x + (long)r * K + k) : h4{};
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "wavefront");
    for (int k = t; k < stop; k += AHEAD * 4) {
#pragma unroll
      for (int i = 0; i < AHEAD; i++) {
        const int at = k + i * 4;
        if (at >= stop) break;
        const unsigned* const v = on_its_way[i];
        const h4 one = __builtin_bit_cast(h4, u2{low(v[0], v[1]), low(v[2], v[3])}), two = __builtin_bit_cast(h4, u2{high(v[0], v[1]), high(v[2], v[3])});
        const h4* const mine = held + (wave * HELD + at - t) / 4 * ROWS_HI + (lane & 3);
#pragma unroll
        for (int q = 0; q < QUADS; q++) {
          const h4 four = mine[q * 4];
          sum[0][q] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(four, one, sum[0][q], 0, 0, 0);
          sum[1][q] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(four, two, sum[1][q], 0, 0, 0);
        }
        if (at + AHEAD * 4 < end) load(on_its_way[i], at + AHEAD * 4);
      }
    }
  }
  __syncthreads();
  // Four rows of one output are one number of 16 bytes, as the matrix instruction leaves them.
#pragma unroll
  for (int q = 0; q < QUADS; q += ADDED) {
#pragma unroll
    for (int n = 0; n < ADDED; n++)
#pragma unroll
      for (int h = 0; h < 2; h++) sums[(wave * ADDED + n) * OUTPUTS + lane * 2 + h] = sum[h][q + n];
    __syncthreads();
    const int e = wave * 64 + lane;
    if (e < ADDED * OUTPUTS) {
      f4 s = sums[e];
#pragma unroll
      for (int v = 1; v < WAVES; v++) s += sums[v * ADDED * OUTPUTS + e];
#pragma unroll
      for (int c = 0; c < 4; c++) shares[((long)part * ROWS_HI + (q + e / OUTPUTS) * 4 + c) * M + block * OUTPUTS + e % OUTPUTS] = s[c];
    }
    __syncthreads();
  }
}
