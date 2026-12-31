// Our own sum of four cards: each step by an operation that NVIDIA's PTX guide defines
// (chapter 8 and `multimem`). Numbers go out by multimem.st; each storing thread then fences the two addresses of the memory; the row's cluster meets; ONE flag a row and card is stored with
// release by the address by which its reader reads it; the reader takes the flags with acquire and then the numbers. No word is a mark, so nothing is cleared.
// `flags` holds {_, _, bytes of a slot}. A workspace is two slots of numbers, which the launches of a sum take in turns, and behind them the four flags of each row, 64 bytes apart.
// The counts of a row's launches lie behind `flags`, from word 32 on. Flags and counts begin as 0x80000000. A reader takes a later turn for its own too: its release stands behind the one that it waits
// for, and the numbers of a turn stay until two turns on. So the end of a group writes over the flags a turn 2^30 ahead of the row's count (0xC0000000 in a young group), and every launch that waits, or begins later, goes through. A partner that never comes ends the launch by a trap (await.h). A card that is two launches ahead would need a part that the slow one has not sent, so two slots are enough.
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cstdint>
#include "await.h"
struct Params {
  __nv_bfloat16 *out, *prenorm;
  const __nv_bfloat16 *shard, *residual, *gamma;
  char** table;
  char *every, *own;
  int ranks, rank, tokens, width;
  float epsilon, bias;
  void *scale, *quant, *factor;
  int layout;
  uint32_t* flags;
};
static_assert(sizeof(Params) == 128, "sum_four.c fills it");
union Eight { float4 whole; __nv_bfloat16 each[8]; };
constexpr int CARDS = 4, WIDTH = 4096;
extern "C" __global__ void __launch_bounds__(128) coral_sum_four_own(Params p) {
  auto cluster = cooperative_groups::this_cluster();
  const int row = blockIdx.x, i = cluster.thread_rank();
  const size_t slot = p.flags[2], marks = 2 * slot + size_t(row) * (CARDS + 1) * 64;
  uint32_t* const count = p.flags + 32 + row * 8;
  const uint32_t turn = *count + 1;
  const size_t at = (turn & 1) * slot + size_t(row) * CARDS * WIDTH * sizeof(__nv_bfloat16);
  Eight mine;
  mine.whole = reinterpret_cast<const float4*>(p.shard + size_t(row) * WIDTH)[i];
  char* const to = p.every + at + size_t(p.rank) * WIDTH * sizeof(__nv_bfloat16) + size_t(i) * sizeof(float4);
  asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(to), "f"(mine.whole.x), "f"(mine.whole.y), "f"(mine.whole.z), "f"(mine.whole.w) : "memory");
  asm volatile("fence.proxy.alias;" ::: "memory");
  cluster.sync();
  if (i < CARDS) asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p.table[i] + marks + p.rank * 64), "r"(turn) : "memory");
  if (threadIdx.x < CARDS) await(p.own + marks + threadIdx.x * 64, turn);
  __syncthreads();
  float sum[8] = {};
  for (int q = 0; q < CARDS; q++) {
    Eight part = mine;
    if (q != p.rank) part.whole = reinterpret_cast<const float4*>(p.own + at + size_t(q) * WIDTH * sizeof(__nv_bfloat16))[i];
    for (int k = 0; k < 8; k++) sum[k] += __bfloat162float(part.each[k]);
  }
  Eight all;
  for (int k = 0; k < 8; k++) all.each[k] = __float2bfloat16(sum[k]);
  reinterpret_cast<float4*>(p.out + size_t(row) * WIDTH)[i] = all.whole;
  if (i == 0) *count = turn;
}
