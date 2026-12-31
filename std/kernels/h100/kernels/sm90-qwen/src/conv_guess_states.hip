// Convolution states of guessed words (own): the state after each row of a run of one to CORAL_STEP rows, each into a unit of its own, and the
// window on which vLLM's update kernel (_causal_conv1d_update_kernel, causal_conv1d.py) then runs. Bytes are moved, no value is read.
//
// A state is the last CORAL_TAPS inputs of the layer, a tap of CORAL_DIM bf16 channels each, the oldest first. So the state after row j of a run is
// known before the convolution runs: of the sequence `old taps, rows of the run` it is the taps j + 1 .. j + CORAL_TAPS. vLLM keeps these states in one
// unit, where they overlap; a unit for each is what a store of ours holds.
//
// Layouts: the pool is [units][CORAL_TAPS][CORAL_DIM] bf16, unit 0 nobody's. from[r] is the unit of request r's old state, which is read
// alone, and to[r] has CORAL_STEP words: word j the unit for the state after row j. starts[r] .. starts[r + 1] are request r's rows of x, CORAL_ROW channels apart.
// The window is [n + 1][CORAL_TAPS + CORAL_STEP - 1][CORAL_DIM] bf16, request r's part at r + 1, since vLLM's kernel skips number 0: seat[r][0] holds that
// number, in rows of CORAL_STEP words, and front[r] is 1, "the old state begins at the window's first tap". Every r < n gets these two.
// A request without a row, or whose old unit is 0, gets nothing else; a unit 0 is never written, nor one for a row that the run does not have.
//
// Grid = (n, CORAL_STEP + 1, CORAL_TAPS), 256 threads: block (r, j, k) moves tap k of the state after row j, and for j = CORAL_STEP tap k of the old state
// into the window. One 16-byte load and store per thread per round. No synchronization: blocks write disjoint words, if no unit is named twice and none
// that is written is an old one.
#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(CORAL_DIM) || !defined(CORAL_TAPS) || !defined(CORAL_STEP) || !defined(CORAL_ROW)
#error "CORAL_DIM (channels), CORAL_TAPS (inputs of a state), CORAL_STEP (rows of the longest run) and CORAL_ROW (channels from row to row) must be defined"
#endif
#if CORAL_DIM % 8 != 0 || CORAL_ROW % 8 != 0
#error "CORAL_DIM and CORAL_ROW must be multiples of 8: 16 bytes are moved at a time"
#endif

#define CORAL_TAP4 (CORAL_DIM / 8)  // 16-byte words of a tap
#define CORAL_ROW4 (CORAL_ROW / 8)  // 16-byte words from row to row

extern "C" __global__ __launch_bounds__(256) void coral_conv_guess_states(
    float4* __restrict__ pool, const int32_t* __restrict__ from, const int32_t* __restrict__ to,
    const int32_t* __restrict__ starts,
    const float4* __restrict__ x, float4* __restrict__ window, int32_t* __restrict__ seat, int32_t* __restrict__ front,
    int64_t n) {
  const int64_t r = blockIdx.x;
  const int64_t j = blockIdx.y;
  const int64_t k = blockIdx.z;
  if (r >= n || j > CORAL_STEP || k >= CORAL_TAPS) return;
  if (j == CORAL_STEP && k == 0 && threadIdx.x == 0) {
    seat[r * CORAL_STEP] = static_cast<int32_t>(r + 1);
    front[r] = 1;
  }
  const int64_t begin = starts[r];
  const int64_t rows = starts[r + 1] - begin;
  const int64_t old = from[r];
  if (rows <= 0 || old <= 0) return;
  const float4* before = pool + old * (CORAL_TAPS * CORAL_TAP4);
  const float4* source;
  float4* target;
  if (j == CORAL_STEP) {
    source = before + k * CORAL_TAP4;
    target = window + ((r + 1) * (CORAL_TAPS + CORAL_STEP - 1) + k) * CORAL_TAP4;
  } else {
    const int64_t unit = to[r * CORAL_STEP + j];
    if (j >= rows || unit <= 0) return;
    const int64_t at = j + 1 + k;  // the tap's place among the old taps and the run's rows
    source = at < CORAL_TAPS ? before + at * CORAL_TAP4 : x + (begin + at - CORAL_TAPS) * CORAL_ROW4;
    target = pool + (unit * CORAL_TAPS + k) * CORAL_TAP4;
  }
  for (int64_t i = threadIdx.x; i < CORAL_TAP4; i += 256) {
    target[i] = source[i];
  }
}
