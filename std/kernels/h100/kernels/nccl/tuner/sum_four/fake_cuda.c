// The driver's calls that sum_four.c makes, on host memory: a card is a thread, a launch runs at once on the thread that makes it, and the kernel is a copy of sum_own.cu's protocol:
// numbers to all four, a flag a row and card, wait for the four flags, add in the ranks' order. Built as libcuda.so.1 for sum_four_test.c alone.
#include <cuda.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#define W 4
static _Thread_local CUcontext now;
// A card that is late: it has sent its part and looks for the others' only after a while.
static _Thread_local int late;
void fake_late(int on) { late = on; }
// A card that is slow to send: its next launch sends only after so many microseconds.
static _Thread_local unsigned slow;
void fake_slow(unsigned us) { slow = us; }
_Atomic int fake_launches, fake_hung, fake_bad;
// The kernels' own wait, await.h, by a pretend clock that runs 15 times as quick, so its 75 s are 5; with FAKE_PACE=1 as quick as ours, for the cases in which nobody may be cut off: a host that is full can keep an honest
// card from its processor for seconds. Who looks gives his processor away between two looks, for that card may need it. A launch that ended by the trap leaves its card dead, as the driver has it: nothing that the card is given after it runs.
static _Thread_local int dead;
int64_t fake_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); const char* pace = getenv("FAKE_PACE"); return (t.tv_sec * 1000000000ll + t.tv_nsec) * (pace ? atoi(pace) : 15); }
static uint32_t look(const char* flag) { static _Thread_local unsigned looks; if (looks++ % 16 == 0) sched_yield(); return atomic_load_explicit((const _Atomic uint32_t*)flag, memory_order_acquire); }
static int64_t card_ns(void) { usleep(20); return fake_ns(); }
static int never_came(void) { dead = 1; fake_hung++; return 1; }
// Planted: only the very turn lets a launch through, as sum_own.cu had it at first.
#ifdef PLANT_EXACT
#define look(flag) look_exact(flag, turn)
static uint32_t look_exact(const char* flag, uint32_t turn) { uint32_t seen = (look)(flag); return seen == turn ? turn : turn - 1; }
#endif
#include "await.h"
static char *bound[W], *every;
static int nbound;
void fake_card(int r) { now = (CUcontext)(uintptr_t)(r + 1); }
CUresult cuCtxGetCurrent(CUcontext* c) { *c = now; return 0; }
CUresult cuCtxPushCurrent(CUcontext c) { now = c; return 0; }
CUresult cuCtxPopCurrent(CUcontext* c) { *c = now; return 0; }
// While a card captures a graph the real driver refuses to be asked for a stream's number (900, measured on four H100s), or to wait; the calls that a capture never has here are refused with it.
static _Thread_local int capturing;
#define RECORDED if (capturing) return CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED
CUresult cuCtxSynchronize(void) { RECORDED; return 0; }
CUresult cuCtxGetDevice(CUdevice* d) { *d = (int)(uintptr_t)now - 1; return 0; }
CUresult cuDeviceGetAttribute(int* v, CUdevice_attribute a, CUdevice d) { (void)a; *v = d >= 0 && !getenv("FAKE_NO_MULTICAST"); return 0; }
CUresult cuMulticastGetGranularity(size_t* g, const CUmulticastObjectProp* p, CUmulticastGranularity_flags f) { (void)p; (void)f; *g = 2 << 20; return 0; }
CUresult cuMulticastCreate(CUmemGenericAllocationHandle* h, const CUmulticastObjectProp* p) { *h = 99; return p->numDevices == W ? 0 : 1; }
CUresult cuMulticastAddDevice(CUmemGenericAllocationHandle h, CUdevice d) { return h == 99 && d >= 0 ? 0 : 1; }
static char* made[W + 2]; static int nmade = 1;
CUresult cuMemCreate(CUmemGenericAllocationHandle* h, size_t n, const CUmemAllocationProp* p, unsigned long long f) { (void)f; (void)n; if (p->location.type != CU_MEM_LOCATION_TYPE_DEVICE || nmade > W) return 1; *h = nmade++; return 0; }
CUresult cuMemAddressReserve(CUdeviceptr* p, size_t n, size_t a, CUdeviceptr at, unsigned long long f) { (void)at; (void)f; *p = (CUdeviceptr)(uintptr_t)aligned_alloc(a, n); return *p ? 0 : 2; }
CUresult cuMemMap(CUdeviceptr p, size_t n, size_t o, CUmemGenericAllocationHandle h, unsigned long long f) { (void)n; (void)o; (void)f; if (h == 99) every = (char*)(uintptr_t)p; else made[h] = (char*)(uintptr_t)p; return 0; }
CUresult cuMemSetAccess(CUdeviceptr p, size_t n, const CUmemAccessDesc* d, size_t c) { (void)p; (void)n; (void)d; return c == W ? 0 : 1; }
CUresult cuMulticastBindMem(CUmemGenericAllocationHandle h, size_t o, CUmemGenericAllocationHandle m, size_t mo, size_t n, unsigned long long f) { (void)o; (void)mo; (void)n; (void)f; if (h != 99) return 1; bound[nbound++] = made[m]; return 0; }
CUresult cuMemAlloc(CUdeviceptr* p, size_t n) { RECORDED; *p = (CUdeviceptr)(uintptr_t)aligned_alloc(256, (n + 255) / 256 * 256); return 0; }
CUresult cuMemHostAlloc(void** p, size_t n, unsigned f) { (void)f; *p = aligned_alloc(4096, n); return 0; }
static uint32_t age(void);
// The tables of all places, 1,152 bytes each, the counts from byte 128 on.
CUresult cuMemcpyHtoD(CUdeviceptr d, const void* s, size_t n) { RECORDED; memcpy((void*)(uintptr_t)d, s, n); for (size_t i = 0; i < n / 4; i++) if (i % 288 >= 32) ((uint32_t*)(uintptr_t)d)[i] += age(); return 0; }
CUresult cuMemcpyHtoDAsync(CUdeviceptr d, const void* s, size_t n, CUstream q) { (void)q; if (getenv("FAKE_COPY_FAILS")) return 1; memcpy((void*)(uintptr_t)d, s, n); return 0; }
CUresult cuMemcpyDtoHAsync(void* d, CUdeviceptr s, size_t n, CUstream q) { (void)q; memcpy(d, (const void*)(uintptr_t)s, n); return 0; }
CUresult cuStreamSynchronize(CUstream s) { RECORDED; (void)s; return 0; }
// FAKE_OLD: the counts and flags begin 0x60000000 turns later than sum_four.c sets them, as in a group that has lived for long.
static uint32_t age(void) { return getenv("FAKE_OLD") ? 0x60000000u : 0; }
CUresult cuMemsetD32(CUdeviceptr d, unsigned v, size_t n) { RECORDED; v += age(); for (size_t i = 0; i < n; i++) ((uint32_t*)(uintptr_t)d)[i] = v; return 0; }
CUresult cuModuleLoadData(CUmodule* m, const void* image) { *m = (CUmodule)1; return memcmp(image, "\177ELF", 4) ? CUDA_ERROR_INVALID_IMAGE : 0; }
CUresult cuModuleGetFunction(CUfunction* f, CUmodule m, const char* name) { (void)m; *f = (CUfunction)(!strcmp(name, "coral_sum_four_own") ? 4l : !strcmp(name, "coral_sum_two_stage") ? 5l : !strcmp(name, "coral_rows_scatter") ? 6l : !strcmp(name, "coral_rows_gather") ? 7l : 0l); return *f ? 0 : CUDA_ERROR_NOT_FOUND; }
CUresult cuStreamCreate(CUstream* s, unsigned f) { (void)f; *s = (CUstream)3; return 0; }
typedef struct { uint64_t out, prenorm, shard, residual, gamma, table, every, own; int ranks, rank, tokens, width; float epsilon, bias; uint64_t scale, quant, factor; int layout; uint64_t flags; } Params;
typedef struct { uint64_t send, recv, place[W], every, count, sums, flags; int rank, rows, most, lone; } Large;
CUresult cuStreamGetId(CUstream s, unsigned long long* id) { RECORDED; *id = (uintptr_t)s; return 0; }
// The card has one processor here, for its attributes all read 1.
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int* n, CUfunction f, int threads, size_t shared) { (void)shared; *n = getenv("FAKE_FEW") ? 511 : 512; return (uintptr_t)f >= 5 && (uintptr_t)f <= 7 && threads == 128 ? 0 : 1; }
static float to(uint16_t x) { uint32_t w = (uint32_t)x << 16; float f; memcpy(&f, &w, 4); return f; }
static uint16_t from(float f) { uint32_t w; memcpy(&w, &f, 4); return (uint16_t)(w >> 16); }
// While a card captures, a launch is kept and not run; fake_replay runs what was kept, in its order.
typedef struct { CUlaunchConfig c; CUlaunchAttribute a[2]; CUfunction f; Params p; } Kept;
static _Thread_local Kept kept[1024];
static _Thread_local int nkept;
void fake_capture(int on) { capturing = on; if (on) nkept = 0; }
CUresult cuLaunchKernelEx(const CUlaunchConfig* c, CUfunction f, void** args, void** extra);
int fake_replay(void) { for (int i = 0; i < nkept; i++) { void* a[1] = {&kept[i].p}; kept[i].c.attrs = kept[i].a; if (cuLaunchKernelEx(&kept[i].c, kept[i].f, a, 0)) return 1; } return 0; }
// sum_large.cu's protocol, all blocks of a card by one thread: every block sends, then every block adds, then every block takes.
static CUresult large_sum(const CUlaunchConfig* c, const void* args) {
  Large p; memcpy(&p, args, sizeof p);
  int blocks = (int)c->gridDimX, me = p.rank; size_t quarter = 2048;
  if (me != (int)(uintptr_t)now - 1 || p.rows < 33 || p.rows > 4096 || blocks != (p.rows < 512 ? p.rows : 512) || c->gridDimY != 1 || c->blockDimX != 128 || c->numAttrs != 1 || c->attrs[0].id != CU_LAUNCH_ATTRIBUTE_COOPERATIVE || !c->attrs[0].value.cooperative ||
      p.most != 8 || p.sums != 4096 * 8192ul || p.flags != 2 * p.sums) { fake_bad++; return 1; }
  fake_launches++;
  uint32_t* count = (uint32_t*)(uintptr_t)p.count; const char* in = (const char*)(uintptr_t)p.send; char* out = (char*)(uintptr_t)p.recv; size_t off = p.every - (uint64_t)(uintptr_t)every;
#define PLACE_OF(card, b) ((char*)(uintptr_t)p.place[card] + (size_t)(b) * (size_t)p.most * 4 * quarter)
#define FLAG_OF(card, b, n) ((char*)(uintptr_t)p.place[card] + p.flags + (size_t)(b) * 512 + (n) * 64)
#define TELL(card, b, n, turn) atomic_store_explicit((_Atomic uint32_t*)FLAG_OF(card, b, n), turn, memory_order_release)
  if (slow) { unsigned us = slow; slow = 0; usleep(us); }
  for (int b = 0; b < blocks; b++) {
    int first = b * p.rows / blocks, rows = (b + 1) * p.rows / blocks - first;
    for (int q = 0; q < W; q++) if (q != me) { for (int r = 0; r < rows; r++) memcpy(PLACE_OF(q, b) + (size_t)(r * 4 + me) * quarter, in + ((size_t)(first + r) * 4 + q) * quarter, quarter); TELL(q, b, me, count[b * 8] + 1); }
  }
  for (int b = 0; b < blocks; b++) {
    int first = b * p.rows / blocks, rows = (b + 1) * p.rows / blocks - first; uint32_t turn = count[b * 8] + 1;
    for (int q = 0; q < W; q++) if (q != me && await(FLAG_OF(me, b, q), turn)) return 0;
    for (int r = 0; r < rows; r++) {
      uint16_t sum[1024];
      for (int i = 0; i < 1024; i++) { float all = 0; for (int q = 0; q < W; q++) all += to(((const uint16_t*)(q == me ? in + ((size_t)(first + r) * 4 + me) * quarter : PLACE_OF(me, b) + (size_t)(r * 4 + q) * quarter))[i]); sum[i] = from(all); }
      for (int q = 0; q < W; q++) memcpy(bound[q] + off + p.sums + (size_t)b * (size_t)p.most * 4 * quarter + (size_t)(r * 4 + me) * quarter, sum, quarter);
    }
    for (int q = 0; q < W; q++) TELL(q, b, 4 + me, turn);
  }
  for (int b = 0; b < blocks; b++) {
    int first = b * p.rows / blocks, rows = (b + 1) * p.rows / blocks - first; uint32_t turn = count[b * 8] + 1;
    for (int q = 0; q < W; q++) if (await(FLAG_OF(me, b, 4 + q), turn)) return 0;
    memcpy(out + (size_t)first * 4 * quarter, PLACE_OF(me, b) + p.sums, (size_t)rows * 4 * quarter);
    count[b * 8] = turn;
  }
  return 0;
}
// The two halves by rows, in the same way: a block has `m` rows of each owner. A late card has its flags and reads the rows only after a while.
static CUresult half_sum(const CUlaunchConfig* c, const void* args, int gather) {
  Large p; memcpy(&p, args, sizeof p);
  int g = (int)c->gridDimX, me = p.rank, n = p.rows / W, m = g ? n / g : 0; size_t quarter = 2048;
  if (me != (int)(uintptr_t)now - 1 || p.rows % W || n < 1 || g != (n < 512 ? n : 512) || m * g != n || m > 2 || c->gridDimY != 1 || c->blockDimX != 128 || c->numAttrs != 1 || c->attrs[0].id != CU_LAUNCH_ATTRIBUTE_COOPERATIVE ||
      !c->attrs[0].value.cooperative || p.most != 8 || p.sums != 4096 * 8192ul || p.flags != 2 * p.sums || (p.lone && !gather)) { fake_bad++; return 1; }
  fake_launches++;
  uint32_t* count = (uint32_t*)(uintptr_t)p.count; const char* in = (const char*)(uintptr_t)p.send; char* out = (char*)(uintptr_t)p.recv; size_t off = p.every - (uint64_t)(uintptr_t)every, row = 4 * quarter;
#define PART(card, b, r, k, sent) (PLACE_OF(card, b) + ((size_t)((r) * 4 + (k)) * 4 + (sent)) * quarter)
  if (!gather || p.lone) for (int b = 0; b < g; b++) for (int q = 0; q < W; q++) if (q != me) {
    if (!gather) for (int r = 0; r < m; r++) for (int k = 0; k < 4; k++) memcpy(PART(q, b, r, k, me), in + ((size_t)q * n + (size_t)b * m + r) * row + k * quarter, quarter);
    TELL(q, b, me, count[b * 8] + 1);
  }
  if (!gather || p.lone) for (int b = 0; b < g; b++) for (int q = 0; q < W; q++) if (q != me && await(FLAG_OF(me, b, q), count[b * 8] + 1)) return 0;
  if (!gather) {
    for (int b = 0; b < g; b++) {
      for (int r = 0; r < m; r++) for (int k = 0; k < 4; k++) {
        uint16_t* to_ = (uint16_t*)(out + ((size_t)b * m + r) * row + k * quarter); uint16_t sum[1024];
        for (int i = 0; i < 1024; i++) { float all = 0; for (int q = 0; q < W; q++) all += to(((const uint16_t*)(q == me ? in + ((size_t)me * n + (size_t)b * m + r) * row + k * quarter : PART(me, b, r, k, q)))[i]); sum[i] = from(all); }
        memcpy(to_, sum, quarter);
      }
      count[b * 8]++;
    }
    return 0;
  }
  for (int b = 0; b < g; b++) {
    for (int q = 0; q < W; q++) memcpy(bound[q] + off + p.sums + (size_t)b * (size_t)p.most * row + (size_t)me * m * row, in + (size_t)b * m * row, m * row);
    for (int q = 0; q < W; q++) TELL(q, b, 4 + me, count[b * 8] + 1);
  }
  for (int b = 0; b < g; b++) for (int q = 0; q < W; q++) if (await(FLAG_OF(me, b, 4 + q), count[b * 8] + 1)) return 0;
  if (late) usleep(20000);
  for (int b = 0; b < g; b++) {
    for (int q = 0; q < W; q++) memcpy(out + ((size_t)q * n + (size_t)b * m) * row, PLACE_OF(me, b) + p.sums + (size_t)q * m * row, m * row);
    count[b * 8]++;
  }
  return 0;
}
CUresult cuLaunchKernelEx(const CUlaunchConfig* c, CUfunction f, void** args, void** extra) {
  if (capturing) { int large = (uintptr_t)f >= 5 && (uintptr_t)f <= 7; if (nkept == 1024 || c->numAttrs != (large ? 1u : 2u)) return 1; Kept* k = &kept[nkept++]; k->c = *c; memcpy(k->a, c->attrs, c->numAttrs * sizeof k->a[0]); k->f = f; memcpy(&k->p, args[0], large ? sizeof(Large) : sizeof k->p); return 0; }
  if (dead) return 0;
  if (f == (CUfunction)5) return large_sum(c, args[0]);
  if (f == (CUfunction)6 || f == (CUfunction)7) return half_sum(c, args[0], f == (CUfunction)7);
  Params p; memcpy(&p, args[0], sizeof p); (void)extra;
  unsigned y = p.tokens <= 16 ? 8 : 4;
  if (f != (CUfunction)4 || p.rank != (int)(uintptr_t)now - 1 || p.ranks != W || p.width != 4096 || (int)c->gridDimX != p.tokens || c->gridDimY != y || c->gridDimZ != 1 || c->blockDimX * y != 512 || c->numAttrs != 2 || c->attrs[1].id != CU_LAUNCH_ATTRIBUTE_COOPERATIVE || !c->attrs[1].value.cooperative ||
      c->attrs[0].id != CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION || c->attrs[0].value.clusterDim.y != y || p.prenorm || p.residual || p.gamma || p.scale || p.quant || p.factor) { fake_bad++; return 1; }
  fake_launches++;
  uint32_t* flags = (uint32_t*)(uintptr_t)p.flags; uint64_t* table = (uint64_t*)(uintptr_t)p.table;
  uint32_t slot = flags[2];
  size_t n = (size_t)p.tokens * 4096, part = 4096;
  const uint16_t* in = (const uint16_t*)(uintptr_t)p.shard; uint16_t* out = (uint16_t*)(uintptr_t)p.out;
  char* own = (char*)(uintptr_t)table[p.rank];
  if (n * 2 * W > slot) { fake_bad++; return 1; }
  size_t off = p.every - (uint64_t)(uintptr_t)every;
  if (slow) { unsigned us = slow; slow = 0; usleep(us); }
  // sum_own.cu: numbers to all four, then a flag a row and card with release; the reader takes the flags with acquire. Two slots, and the marks of a row behind them.
  for (int t = 0; t < p.tokens; t++) {
    size_t marks = 2 * (size_t)slot + (size_t)t * 5 * 64; uint32_t next = flags[32 + t * 8] + 1; size_t at = (next & 1) * (size_t)slot + (size_t)t * W * part * 2;
    for (int q = 0; q < W; q++) memcpy(bound[q] + off + at + (size_t)p.rank * part * 2, in + t * part, part * 2);
    for (int q = 0; q < W; q++) atomic_store_explicit((_Atomic uint32_t*)((char*)(uintptr_t)table[q] + marks + p.rank * 64), next, memory_order_release);
  }
  if (late) usleep(20000);
  for (int t = 0; t < p.tokens; t++) {
    size_t marks = 2 * (size_t)slot + (size_t)t * 5 * 64; uint32_t* count = flags + 32 + t * 8; uint32_t next = *count + 1; size_t at = (next & 1) * (size_t)slot + (size_t)t * W * part * 2;
    for (int q = 0; q < W; q++) if (await(own + marks + q * 64, next)) return 0;
    const uint16_t* all = (const uint16_t*)(own + at);
    for (size_t i = 0; i < part; i++) { float sum = 0; for (int q = 0; q < W; q++) sum += to(all[q * part + i]); out[t * part + i] = from(sum); }
    *count = next;
  }
  return 0;
}
