// State unit init (own): each row's GDN state unit set up before a step's decode kernels update it in place.
//
// The decode kernels (the conv update, the recurrent update) read and update their row's unit in place, at the unit
// the row writes. That unit must first hold the row's starting state:
// - a row with no context (it starts at position 0) starts from a zero state and a zero conv window (vLLM's
//   has_initial_state = 0): its write unit is zeroed;
// - a row that resumes from a cached prefix reads its starting state from another unit (a frozen snapshot that other
//   requests may share) and writes a unit of its own: the read unit is copied into the write unit, so the in-place
//   kernels never write the shared snapshot;
// - a row whose read unit is its write unit (a running request) needs nothing.
//
// Layouts: the pool is [units][CORAL_UNIT] 4-byte words (unit 0 the null unit a padding row names); a unit is a GDN
// conv window ([conv columns][conv width - 1] bf16, CORAL_UNIT = its bytes / 4) or a recurrent state ([v heads][128]
// [128] f32). For each row i < n: write[i] is the unit the row writes (0 for a padding row), read[i] the unit its
// starting state is in, and has_state[i] is 1 when the row starts past position 0, else 0. When write[i] != 0:
// has_state[i] == 0 sets every word of unit write[i] to 0 (+0.0 in f32, +0.0 in each bf16 half); else, when
// read[i] != 0 and read[i] != write[i], every word of unit read[i] is copied into unit write[i]; otherwise nothing is
// written. Writes only the write units so named; reads only the read units of copied rows. A copied row's read unit is
// no row's write unit in the same launch (the store hands each row a write unit of its own and reads frozen units).
//
// Grid = (n, CORAL_SPLIT): block (i, c) handles the c-th of CORAL_SPLIT equal parts of row i's unit, 256 threads, one
// 16-byte load and store per thread per round. No synchronization: blocks write disjoint words or the same values.
#include <hip/hip_runtime.h>
#include <stdint.h>

#if !defined(CORAL_UNIT) || !defined(CORAL_SPLIT)
#error "CORAL_UNIT (4-byte words per unit) and CORAL_SPLIT (blocks per row) must be defined"
#endif
#if CORAL_UNIT % (CORAL_SPLIT * 4) != 0
#error "CORAL_UNIT must be a multiple of CORAL_SPLIT * 4"
#endif

#define CORAL_PART4 (CORAL_UNIT / CORAL_SPLIT / 4)  // 16-byte words per part

extern "C" __global__ __launch_bounds__(256) void coral_state_unit_init(
    float* __restrict__ pool, const int32_t* __restrict__ write, const int32_t* __restrict__ read,
    const int32_t* __restrict__ has_state, int64_t n) {
  const int64_t i = blockIdx.x;
  const int64_t c = blockIdx.y;
  if (i >= n || c >= CORAL_SPLIT) return;
  const int64_t w = write[i];
  if (w <= 0) return;
  float4* p = reinterpret_cast<float4*>(pool + w * (int64_t)CORAL_UNIT) + c * (int64_t)CORAL_PART4;
  if (has_state[i] == 0) {
    for (int64_t j = threadIdx.x; j < CORAL_PART4; j += 256) {
      p[j] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    return;
  }
  const int64_t r = read[i];
  if (r <= 0 || r == w) return;
  const float4* q = reinterpret_cast<const float4*>(pool + r * (int64_t)CORAL_UNIT) + c * (int64_t)CORAL_PART4;
  for (int64_t j = threadIdx.x; j < CORAL_PART4; j += 256) {
    p[j] = q[j];
  }
}
