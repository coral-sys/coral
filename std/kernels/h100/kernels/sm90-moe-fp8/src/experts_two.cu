// The experts of one layer of Qwen3.6-35B-A3B on FP8 in two launches of our own text: UP (gate and up, SiLU and multiply, the FP8 scale of each 128 values), DOWN (down, the router's weight, each choice's result in 16 bits at a place of its own). The sum over a token's nine stands behind it, vLLM's own: so every run leaves the same bytes.
// The contract is `h100-experts-fp8`'s experts_in_two_fp8.rs.
// A piece is up to 128 rows of ONE expert by 128 middle values (UP, 4 a tile) or by half of the results (DOWN, 2 a tile). A block takes the pieces b, b + blocks, ..: no counter, no block waits for another.
// THE SUM IS TAKEN OUT BEHIND EACH 128 OF THE DEPTH, as vLLM's kernel does and as the trust row h100-fp8-sums says of every FP8 kernel here: the multiplier begins each block of 128 at 0, and its result times the block's
// scale is added in 32 bits. The multiplier keeps 14 digits of a running sum, cut toward 0: over 2,048 numbers that lean one way they are too few. UP does the gate and up one behind the other, so that both sums fit the registers.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda.h>
typedef unsigned long long u64; typedef unsigned int u32; typedef unsigned char u8;
constexpr int H = CORAL_HIDDEN, I = CORAL_INNER, TM = CORAL_TILE, SL = I / 128, MID = SL * TM * 128;
#include "mma.h"
__device__ __forceinline__ u32 sp(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void binit(u64* b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sp(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void arrive(u64* b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sp(b)) : "memory"); }
__device__ __forceinline__ void expect(u64* b, int n) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sp(b)), "r"(n) : "memory"); }
// Waits for a phase of a barrier. No wait stands for ever: after 2,000,000,000 cycles, some 1 s, the launch ends by a trap. Loop, clock and trap are one piece of text:
// with the trap in C the compiler takes the multipliers' larger share of registers away (176 for 224, spills between the products).
__device__ __forceinline__ void bwait(u64* b, u32 parity) {
  u32 from, now;
  asm volatile("{\n.reg .pred P1;\n.reg .pred P2;\nmov.u32 %0, %%clock;\nAGAIN:\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%2], %3;\n@P1 bra DONE;\nmov.u32 %1, %%clock;\nsub.u32 %1, %1, %0;\nsetp.gt.u32 P2, %1, 2000000000;\n@!P2 bra AGAIN;\ntrap;\nDONE:\n}"
    : "=&r"(from), "=&r"(now) : "r"(sp(b)), "r"(parity) : "memory");
}
// waits until every use so far (n of them over S stages) of stage s is given back
__device__ __forceinline__ void drained(u64* e, int s, int n, int S) { int c = n / S + (n % S > s); if (c) bwait(e + s, (c - 1) & 1); }
__device__ __forceinline__ void load(void* dst, const CUtensorMap* m, u64* b, int k, int n) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];" :: "r"(sp(dst)), "l"((u64)m), "r"(sp(b)), "r"(k), "r"(n) : "memory");
}
__device__ __forceinline__ void later16(void* d, const void* s) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sp(d)), "l"((u64)s) : "memory"); }
__device__ __forceinline__ void later4(void* d, const void* s) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sp(d)), "l"((u64)s) : "memory"); }
__device__ __forceinline__ void bar128(int id) { asm volatile("bar.sync %0, 128;" :: "r"(id) : "memory"); }
__device__ __forceinline__ u64 desc(const void* p) { return (u64)((sp(p) & 0x3ffff) >> 4) | (1ull << 16) | ((u64)(1024 >> 4) << 32) | (1ull << 62); }

__device__ __forceinline__ float inv(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ void bulk(void* d, const void* s, u64* b, int n) { asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(sp(d)), "l"((u64)s), "r"(n), "r"(sp(b)) : "memory"); }
__device__ __forceinline__ void bulk_out(void* d, const void* s, int n) { asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" :: "l"((u64)d), "r"(sp(s)), "r"(n) : "memory"); }
__device__ __forceinline__ void multiplied() { asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;" ::: "memory"); }
__device__ __forceinline__ void before() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void sent_off() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
__device__ __forceinline__ void read_out() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
// What threads wrote to shared memory is there for the multiplier and for the bulk copies only behind this fence, by the thread that wrote, before it says so (PTX, 9.7.17.5 and 9.7.10.28.2). The plain cp.async counts as such a write; bulk copies need none.
__device__ __forceinline__ void written() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
#define ALL(i, n) _Pragma("unroll") for (int i = 0; i < n; i++)


constexpr int S1 = 4;
struct SharedUp { u8 stage[S1][49152]; u8 res[2][8192]; float sa[S1][TM], sb[S1][2]; u64 fa[S1], ea[S1]; };
extern "C" __global__ void coral_experts_up(const u8* __restrict__ q, const float* __restrict__ qs, const __grid_constant__ CUtensorMap m1, const float* __restrict__ s1, const u32* __restrict__ places, const int* __restrict__ experts,
    const int* __restrict__ tiles, u8* mid, float* mids, u32 rows, u32 per, u32 n_experts, u32 most) {
  extern __shared__ __align__(1024) u8 raw[];
  SharedUp& S = *(SharedUp*)raw;
  constexpr int KS = H / 128;
  const int t = threadIdx.x, wg = t / 128, l = t % 128;
  if (t == 0) for (int i = 0; i < S1; i++) binit(&S.fa[i], 129), binit(&S.ea[i], 8);
  __syncthreads();
  const u32 pairs = rows * per;
  const int pieces = min((u32)max(*tiles, 0) / TM, most) * SL;       // tiles counts places; `most` is the room of the lists and of the middle
  if (wg == 2) {                                   // ---- loads
    asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
    // A warp reads four whole rows of 128 bytes at once: thread l takes 16 bytes of the rows l / 8 + 16 j, so its lines are read whole and once.
    const int c = l % 8, r8 = l / 8;
    for (int piece = blockIdx.x, na = 0; piece < pieces; piece += gridDim.x) {
      const int tile = piece / SL, slice = piece % SL, e = experts[tile];
      if ((u32)e >= n_experts) continue;            // no expert, no piece: all three groups leave it out alike
      u32 row[8];                                  // rows + 1, or 0 for a place without a row
      ALL(j, 8) { const u32 id = places[tile * TM + r8 + 16 * j]; row[j] = id < pairs ? id / per + 1 : 0; }
      for (int k = 0; k < KS; k++, na++) {
        const int s = na % S1; drained(S.ea, s, na, S1);
        u8* st = S.stage[s];
        if (l == 0) {
          expect(&S.fa[s], 32768);
          load(st + 16384, &m1, &S.fa[s], k * 128, e * 2 * I + slice * 128);
          load(st + 32768, &m1, &S.fa[s], k * 128, e * 2 * I + I + slice * 128);
        }
        if (l < 2) later4(&S.sb[s][l], &s1[(e * (2 * I / 128) + slice + l * SL) * KS + k]);
        ALL(j, 8) {
          const int r = r8 + 16 * j;
          if (row[j]) {
            later16(st + r * 128 + ((c ^ (r & 7)) << 4), q + (u64)(row[j] - 1) * H + k * 128 + c * 16);
            if (c == 0) later4(&S.sa[s][r], &qs[(row[j] - 1) * KS + k]);
          } else if (c == 0) S.sa[s][r] = 1.f;
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        if (k > 1) { asm volatile("cp.async.wait_group 2;" ::: "memory"); written(); arrive(&S.fa[(na - 2) % S1]); }
        if (k == KS - 1) { asm volatile("cp.async.wait_group 0;" ::: "memory"); written(); arrive(&S.fa[(na - 1) % S1]); arrive(&S.fa[s]); }

      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 216;");   // ---- multiplies, 64 rows a group
  const int warp = l / 32, lane = l % 32, r0 = warp * 16 + lane / 4, c0 = 2 * (lane % 4);
  float d[64], sum[128]; bool sent = false;        // sum: 0..63 gate, 64..127 up; row r0 where i & 2 is 0, else r0 + 8
  for (int piece = blockIdx.x, na = 0; piece < pieces; piece += gridDim.x) {
    const int tile = piece / SL, slice = piece % SL;
    if ((u32)experts[tile] >= n_experts) continue;
    const bool work = places[tile * TM + wg * 64] < pairs;     // the places with a row stand first
    ALL(i, 128) sum[i] = 0.f;
    for (int k = 0; k < KS; k++, na++) {
      const int s = na % S1; const u8* st = S.stage[s];
      bwait(&S.fa[s], (na / S1) & 1);
      if (work) {
        const float a0 = S.sa[s][wg * 64 + r0], a1 = S.sa[s][wg * 64 + r0 + 8], bg = S.sb[s][0], bu = S.sb[s][1];
        const u64 A = desc(st + wg * 8192), B = desc(st + 16384), C = desc(st + 32768);
        before(); ALL(j, 4) mma(d, A + j * 2, B + j * 2, j != 0); multiplied();
        { const float n0 = a0 * bg, n1 = a1 * bg; ALL(i, 64) sum[i] += d[i] * ((i & 2) ? n1 : n0); }
        before(); ALL(j, 4) mma(d, A + j * 2, C + j * 2, j != 0); multiplied();
        { const float n0 = a0 * bu, n1 = a1 * bu; ALL(i, 64) sum[i + 64] += d[i] * ((i & 2) ? n1 : n0); }
      } else __syncwarp();                         // a half without rows has no product that brings a warp's threads together: none may be left behind when its first one gives the stage back
      if (lane == 0) arrive(&S.ea[s]);
    }
    if (!work) continue;
    float t0 = 0, t1 = 0;
    ALL(i, 64) {
      const float g = sum[i], u = sum[i + 64];
      d[i] = u * g * inv(1.f + __expf(-g)); if (i & 2) t1 = fmaxf(t1, fabsf(d[i])); else t0 = fmaxf(t0, fabsf(d[i]));
    }
    t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2)); t0 = fmaxf(t0, 1.f / 512.f) * (1.f / 448.f);
    t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2)); t1 = fmaxf(t1, 1.f / 512.f) * (1.f / 448.f);
    // the least magnitude of the middle is vLLM's own, 1 / 512, as in the steps under 512 rows, which launch its kernel: max(largest / 448, 1 / (448 * 512)) there
    float* os = mids + (tile * SL + slice) * TM + wg * 64;
    if (lane % 4 == 0) os[r0] = t0, os[r0 + 8] = t1;
    if (sent) { read_out(); bar128(wg + 1); }
    sent = true;
    const float v0 = inv(t0), v1 = inv(t1);
    _Pragma("unroll") for (int i = 0; i < 64; i += 2) {
      const float v = (i & 2) ? v1 : v0; const int col = 8 * (i >> 2) + c0, r = r0 + ((i & 2) ? 8 : 0);
      __nv_fp8x2_e4m3 x(make_float2(d[i] * v, d[i + 1] * v));
      *(unsigned short*)(S.res[wg] + r * 128 + (((col >> 4) ^ (r & 7)) << 4) + (col & 15)) = x.__x;      // the multiplier's order, so DOWN copies it as it is
    }
    written(); bar128(wg + 1);
    if (l == 0) bulk_out(mid + (u64)(tile * SL + slice) * 16384 + wg * 8192, S.res[wg], 8192);
    sent_off();
  }
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

constexpr int S2 = 6, HALF = H / 2;
struct SharedDown { u8 ring[S2 * 16384]; u8 mid[MID]; u8 res[TM][256]; alignas(16) float sd[2][HALF / 128][SL]; u64 fb[S2], eb[S2], fm, em; };
extern "C" __global__ void coral_experts_down(const u8* __restrict__ mid, const float* __restrict__ mids, const __grid_constant__ CUtensorMap m2, const float* __restrict__ s2, const float* __restrict__ weight, const u32* __restrict__ places,
    const int* __restrict__ experts, const int* __restrict__ tiles, u8* each, u32 rows, u32 per, u32 n_experts, u32 most) {
  extern __shared__ __align__(1024) u8 raw[];
  SharedDown& S = *(SharedDown*)raw;
  constexpr int KS = SL, NS = HALF / 128;
  const int t = threadIdx.x, wg = t / 128, l = t % 128;
  if (t == 0) { for (int i = 0; i < S2; i++) binit(&S.fb[i], 1), binit(&S.eb[i], 8); binit(&S.fm, 1); binit(&S.em, 8); }
  __syncthreads();
  const u32 pairs = rows * per;
  const int pieces = min((u32)max(*tiles, 0) / TM, most) * 2;
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 72;");
    if (l) return;
    for (int piece = blockIdx.x, turn = 0, nb = 0; piece < pieces; piece += gridDim.x) {
      const int tile = piece / 2, e = experts[tile], n0 = piece % 2 * NS;
      if ((u32)e >= n_experts) continue;
      for (int n = 0; n < NS; n++) later16(S.sd[turn & 1][n], &s2[(e * (H / 128) + n0 + n) * KS]);
      asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
      for (int u = 0; u < NS * KS; u++, nb++) {
        if (u == S2 - 2) {                         // the piece before has its last weights: its middle rows are free soon
          if (turn) bwait(&S.em, (turn - 1) & 1);
          expect(&S.fm, MID); bulk(S.mid, mid + (u64)tile * MID, &S.fm, MID);
        }
        const int s = nb % S2; drained(S.eb, s, nb, S2);
        expect(&S.fb[s], 16384);
        load(S.ring + s * 16384, &m2, &S.fb[s], u % KS * 128, e * H + (n0 + u / KS) * 128);
      }
      turn++;
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 216;");
  const int warp = l / 32, lane = l % 32, r0 = warp * 16 + lane / 4, c0 = 2 * (lane % 4);
  float d[64], sum[64]; bool sent = false;
  for (int piece = blockIdx.x, turn = 0, nb = 0; piece < pieces; piece += gridDim.x) {
    const int tile = piece / 2, n0 = piece % 2 * NS;
    if ((u32)experts[tile] >= n_experts) continue;
    const u32* id = places + tile * TM + wg * 64; const bool work = id[0] < pairs;
    float m0[KS], m1[KS];
    ALL(k, KS) { m0[k] = mids[(tile * SL + k) * TM + wg * 64 + r0]; m1[k] = mids[(tile * SL + k) * TM + wg * 64 + r0 + 8]; }
    const u32 i0 = id[r0], i1 = id[r0 + 8], mine = l < 64 ? id[l] : pairs;
    const float w0 = i0 < pairs ? weight[i0] : 0.f, w1 = i1 < pairs ? weight[i1] : 0.f;
    bwait(&S.fm, turn & 1);
    const int by = turn++ & 1;
    for (int n = 0; n < NS; n++) {
      ALL(i, 64) sum[i] = 0.f;
      ALL(k, KS) {
        const int s = nb % S2;
        bwait(&S.fb[s], (nb / S2) & 1);
        if (work) {
          const float b = S.sd[by][n][k], q0 = b * m0[k], q1 = b * m1[k];
          const u64 A = desc(S.mid + k * TM * 128 + wg * 8192), B = desc(S.ring + s * 16384);
          before(); ALL(j, 4) mma(d, A + j * 2, B + j * 2, j != 0); multiplied();
          ALL(i, 64) sum[i] += d[i] * ((i & 2) ? q1 : q0);
        } else __syncwarp();
        if (lane == 0) arrive(&S.eb[s]);
        nb++;
      }
      if (n == NS - 1 && lane == 0) arrive(&S.em);
      if (!work) continue;
      if (sent) { read_out(); bar128(wg + 1); }

      sent = true;
      // to the nearest 16 bits, a tie to the even one; a NaN stays a NaN
      auto half = [](float y) { const u32 x = __float_as_uint(y); return (x & 0x7fffffff) > 0x7f800000 ? 0x7fffu : (x + 0x7fff + ((x >> 16) & 1)) >> 16; };
      u8* res = S.res[wg * 64];
      _Pragma("unroll") for (int i = 0; i < 64; i += 2) {
        const float p = (i & 2) ? w1 : w0;
        *(u32*)(res + (r0 + ((i & 2) ? 8 : 0)) * 256 + 2 * (8 * (i >> 2) + c0)) = half(sum[i] * p) | half(sum[i + 1] * p) << 16;
      }
      written(); bar128(wg + 1);
      if (mine < pairs) bulk_out(each + (u64)mine * H * 2 + (n0 + n) * 256, res + l * 256, 256);
      sent_off();
    }
  }
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

static_assert(sizeof(SharedUp) <= 232448 && sizeof(SharedDown) <= 232448);
