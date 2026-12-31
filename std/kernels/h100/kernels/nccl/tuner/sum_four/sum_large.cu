// Our sum of four cards in two stages, for 33 to 4,096 rows of 4,096 bf16 (sum_own.cu has those up to 32).
// Card q owns numbers q * 1024 .. of every row. A block (1) stores its rows' quarters into their owners' memory, one flag a card behind them; (2) waits for the three flags of the others, adds the four parts of its own
// quarter in the ranks' order in 32 bits, rounds once and sends the sum to all four by multimem.st, one flag a card behind it; (3) waits for four flags and takes the sum. So a card takes in 1.5 parts, where the one-stage
// form of sum_own.cu takes in three. Each step by an operation of NVIDIA's PTX guide, as there.
// All sums of a card share one workspace, so they have to stand one behind the other, in the same order on all four cards. It is the parts, the sums, and each block's eight flags, 64 bytes apart. A block's piece is its own
// and holds `most` rows, whatever the launch's size. One slot is enough, where sum_own.cu needs two: who sends a part again has seen the owner's sum, so the owner has read the last one; who sends a sum again has seen a
// part of this launch from each card, so each has ended the last one. Flags and counts begin as 0x80000000. Each wait has a bound (await.h).
#include <cuda_bf16.h>
#include <cstdint>
#include "await.h"
constexpr int CARDS = 4, WIDTH = 4096, QUARTER = 2048;  // bytes of a quarter of a row: 128 threads of 16 bytes
struct Two {
  const __nv_bfloat16* send;
  __nv_bfloat16* recv;
  char* place[CARDS];  // each card's workspace, by the address by which that card reads it
  char* every;         // all four by one address
  uint32_t* count;     // a block's launches so far, 32 bytes apart
  size_t sums, flags;  // where in it the sums and the flags begin
  int rank, rows, most;
  int lone;            // a gather that no scatter stands in front of
};
static_assert(sizeof(Two) == 96, "sum_four.c fills it");
union Eight { float4 whole; __nv_bfloat16 each[8]; };
static __device__ __forceinline__ void tell(char* flag, uint32_t turn) { asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(flag), "r"(turn) : "memory"); }
extern "C" __global__ void __launch_bounds__(128, 4) coral_sum_two_stage(Two p) {
  // Rows that the blocks do not divide are spread over them; no block has more than `most`.
  const int b = blockIdx.x, i = threadIdx.x, me = p.rank, first = b * p.rows / gridDim.x, rows = (b + 1) * p.rows / gridDim.x - first;
  const uint32_t turn = p.count[b * 8] + 1;
  const size_t piece = size_t(b) * p.most * CARDS * QUARTER, flags = p.flags + size_t(b) * 512;
  char* const own = p.place[me];
  const float4* const in = reinterpret_cast<const float4*>(p.send) + size_t(first) * CARDS * 128 + i;
  float4* const out = reinterpret_cast<float4*>(p.recv) + size_t(first) * CARDS * 128 + i;
  // Where row r's part of card q lies with its owner, and where quarter q of row r's sum lies with everybody.
  const auto part = [&](char* card, int r, int q) { return reinterpret_cast<float4*>(card + piece) + (r * CARDS + q) * 128 + i; };
  const auto sum = [&](char* card, int r, int q) { return reinterpret_cast<float4*>(card + p.sums + piece) + (r * CARDS + q) * 128 + i; };
  for (int k = 1; k < CARDS; k++) { const int q = (me + k) % CARDS; for (int r = 0; r < rows; r++) *part(p.place[q], r, me) = in[(r * CARDS + q) * 128]; }
  __syncthreads();
  if (i < CARDS && i != me) { tell(p.place[i] + flags + me * 64, turn); await(own + flags + i * 64, turn); }
  __syncthreads();
  for (int r = 0; r < rows; r++) {
    float add[8] = {};
    for (int q = 0; q < CARDS; q++) {
      Eight x;
      x.whole = q == me ? in[(r * CARDS + me) * 128] : *part(own, r, q);
      for (int k = 0; k < 8; k++) add[k] += __bfloat162float(x.each[k]);
    }
    Eight all;
    for (int k = 0; k < 8; k++) all.each[k] = __float2bfloat16(add[k]);
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(sum(p.every, r, me)), "f"(all.whole.x), "f"(all.whole.y), "f"(all.whole.z), "f"(all.whole.w) : "memory");
  }
  asm volatile("fence.proxy.alias;" ::: "memory");
  __syncthreads();
  if (i < CARDS) { tell(p.place[i] + flags + (4 + me) * 64, turn); await(own + flags + (4 + i) * 64, turn); }
  __syncthreads();
  for (int r = 0; r < rows; r++) for (int q = 0; q < CARDS; q++) out[(r * CARDS + q) * 128] = *sum(own, r, q);
  // The next launch writes the sums again by the other address of this memory. The end of this one stands between, which the guide counts among proxy-preserved causality order (8.9.4), as sum_own.cu has it; a
  // fence.proxy.alias here cost 3 us a sum (MEASURED).
  if (i == 0) p.count[b * 8] = turn;
}

// The two halves of this sum by ROWS, with room for the owner's own work between them. Card q owns rows q * n to (q + 1) * n of 4 n. A block has m rows of each owner, 1 or 2: so many are in its piece of the workspace.
//   scatter  each row to its owner; the owner adds the four parts in the ranks' order in 32 bits, rounds once and keeps the row, as above
//   gather   the owner's rows, as they are now, to all four
// Each counts a turn. Who sends a part again has seen the owner's flag of the call between, so two scatters never follow each other. Who sends rows to all has seen a part of the scatter in front of it from each card, so each
// has ended the call before; a gather without a scatter in front of it (`lone`) asks for that first, by the same flags and without parts.
struct Rows {
  int m, n;  // rows of one owner in a block; rows of one owner
  // In quarters of a row, each 128 threads of 16 bytes.
  __device__ size_t row(int owner, int b, int r, int c) const { return (size_t(owner) * n + size_t(b) * m + r) * CARDS + c; }  // in the numbers of all rows
  __device__ size_t mine(int b, int r, int c) const { return (size_t(b) * m + r) * CARDS + c; }                                // in those of the owner alone
  __device__ size_t part(int r, int c, int from) const { return size_t(r * CARDS + c) * CARDS + from; }                        // in a block's piece: what card `from` sent
  __device__ size_t sum(int r, int c, int owner) const { return size_t(owner * m + r) * CARDS + c; }                           // in a block's piece of the sums: card `owner`'s row
};
static __device__ __forceinline__ void all_came(char* const place[CARDS], size_t flags, int me, int i, uint32_t turn) {
  if (i < CARDS && i != me) { tell(place[i] + flags + me * 64, turn); await(place[me] + flags + i * 64, turn); }
}
extern "C" __global__ void __launch_bounds__(128, 4) coral_rows_scatter(Two p) {
  const int b = blockIdx.x, i = threadIdx.x, me = p.rank, n = p.rows / CARDS;
  const Rows at{n / (int)gridDim.x, n};
  const uint32_t turn = p.count[b * 8] + 1;
  const size_t piece = size_t(b) * p.most * CARDS * QUARTER, flags = p.flags + size_t(b) * 512;
  const float4* const in = reinterpret_cast<const float4*>(p.send) + i;
  float4* const out = reinterpret_cast<float4*>(p.recv) + i;
  const auto part = [&](char* card, size_t k) { return reinterpret_cast<float4*>(card + piece) + k * 128 + i; };
  for (int k = 1; k < CARDS; k++) { const int q = (me + k) % CARDS; for (int r = 0; r < at.m; r++) for (int c = 0; c < CARDS; c++) *part(p.place[q], at.part(r, c, me)) = in[at.row(q, b, r, c) * 128]; }
  __syncthreads();
  all_came(p.place, flags, me, i, turn);
  __syncthreads();
  for (int r = 0; r < at.m; r++) for (int c = 0; c < CARDS; c++) {
    float add[8] = {};
    for (int q = 0; q < CARDS; q++) {
      Eight x;
      x.whole = q == me ? in[at.row(me, b, r, c) * 128] : *part(p.place[me], at.part(r, c, q));
      for (int k = 0; k < 8; k++) add[k] += __bfloat162float(x.each[k]);
    }
    Eight all;
    for (int k = 0; k < 8; k++) all.each[k] = __float2bfloat16(add[k]);
    out[at.mine(b, r, c) * 128] = all.whole;
  }
  if (i == 0) p.count[b * 8] = turn;
}
extern "C" __global__ void __launch_bounds__(128, 4) coral_rows_gather(Two p) {
  const int b = blockIdx.x, i = threadIdx.x, me = p.rank, n = p.rows / CARDS;
  const Rows at{n / (int)gridDim.x, n};
  const uint32_t turn = p.count[b * 8] + 1;
  const size_t piece = size_t(b) * p.most * CARDS * QUARTER, flags = p.flags + size_t(b) * 512;
  char* const own = p.place[me];
  const float4* const in = reinterpret_cast<const float4*>(p.send) + i;
  float4* const out = reinterpret_cast<float4*>(p.recv) + i;
  const auto sum = [&](char* card, size_t k) { return reinterpret_cast<float4*>(card + p.sums + piece) + k * 128 + i; };
  if (p.lone) { all_came(p.place, flags, me, i, turn); __syncthreads(); }
  for (int r = 0; r < at.m; r++) for (int c = 0; c < CARDS; c++) {
    const float4 x = in[at.mine(b, r, c) * 128];
    asm volatile("multimem.st.relaxed.sys.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(sum(p.every, at.sum(r, c, me))), "f"(x.x), "f"(x.y), "f"(x.z), "f"(x.w) : "memory");
  }
  asm volatile("fence.proxy.alias;" ::: "memory");
  __syncthreads();
  if (i < CARDS) { tell(p.place[i] + flags + (4 + me) * 64, turn); await(own + flags + (4 + i) * 64, turn); }
  __syncthreads();
  for (int q = 0; q < CARDS; q++) for (int r = 0; r < at.m; r++) for (int c = 0; c < CARDS; c++) out[at.row(q, b, r, c) * 128] = *sum(own, at.sum(r, c, q));
  if (i == 0) p.count[b * 8] = turn;
}
