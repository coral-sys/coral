// The HIP runtime's calls that sum_two.c makes, on host memory: a card is a thread, a launch runs at once on the thread that makes it, and the two kernels are copies of copy16.hip and of vLLM's
// cross_device_reduce_1stage<bf16, 2> with its two waits. Built as libamdhip64.so.7 for sum_two_test.c alone.
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#define W 2
static _Thread_local int now;
// A card that is slow to begin its next sum: it tells the other only after so many microseconds.
static _Thread_local unsigned slow;
void fake_slow(unsigned us) { slow = us; }
_Atomic int fake_launches, fake_hung, fake_bad;
void fake_card(int r) { now = r; }
static _Thread_local int capturing;
// None of these is made while a card records a graph.
#define RECORDED if (capturing) { fake_bad++; return 1; }
int hipGetDevice(int* d) { *d = now; return 0; }
int hipSetDevice(int d) { now = d; return 0; }
int hipDeviceCanAccessPeer(int* can, int a, int b) { *can = a != b && !(getenv("FAKE_APART") && a == 1); return 0; }
int hipDeviceEnablePeerAccess(int d, unsigned f) { return d == now || f ? 1 : now ? 704 : 0; }
int hipExtMallocWithFlags(void** p, size_t n, unsigned f) { RECORDED if (now && getenv("FAKE_NO_MEMORY")) return 2; *p = aligned_alloc(4096, (n + 4095) / 4096 * 4096); return !*p || f != 1; }
int hipMalloc(void** p, size_t n) { RECORDED *p = aligned_alloc(4096, (n + 4095) / 4096 * 4096); return !*p; }
int hipHostMalloc(void** p, size_t n, unsigned f) { return hipMalloc(p, n) || f; }
// FAKE_OLD: the flags and counts begin at this number, as in a group that has lived for long.
int hipMemset(void* p, int v, size_t n) {
  RECORDED
  memset(p, v, n);
  const char* old = getenv("FAKE_OLD");
  uint32_t from_here = old ? (uint32_t)strtoul(old, 0, 0) : 0;
  if (old && n % 4864 == 0) for (size_t i = 0; i < n / 4; i++) ((uint32_t*)p)[i] = from_here;
  return 0;
}
int hipDeviceSynchronize(void) { RECORDED return 0; }
int hipMemcpy(void* d, const void* s, size_t n, int k) { RECORDED memcpy(d, s, n); return k != 1; }
int hipMemcpyAsync(void* d, const void* s, size_t n, int k, void* q) { RECORDED if (getenv("FAKE_COPY_FAILS")) return 1; for (size_t i = 0; i < n / 4; i++) atomic_store_explicit((_Atomic uint32_t*)d + i, ((const uint32_t*)s)[i], memory_order_release); return k != 1 || q != (void*)3; }
int hipStreamCreateWithFlags(void** s, unsigned f) { RECORDED *s = (void*)3; return f != 1; }
int hipStreamSynchronize(void* s) { RECORDED return s != (void*)3; }
int hipStreamIsCapturing(void* s, int* on) { (void)s; *on = capturing; return 0; }
int hipModuleLoadData(void** m, const void* image) { RECORDED *m = (void*)1; return memcmp(image, "\177ELF", 4) ? 200 : 0; }
int hipModuleGetFunction(void** f, void* m, const char* name) {
  *f = !strcmp(name, "coral_sum_copy") ? (void*)4 : !strcmp(name, "_ZN4vllm26cross_device_reduce_1stageI14__hip_bfloat16Li2EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii") ? (void*)5 : 0;
  return m != (void*)1 || !*f ? 500 : 0;
}
typedef struct { _Atomic uint32_t start[36][16], end[36][16]; uint32_t count[36]; char rest[4864 - 4608 - 144]; } Signal;
_Static_assert(sizeof(Signal) == 4864, "vLLM's Signal");
typedef struct { void* f; unsigned blocks; void *a, *b; Signal *own, *flags[16]; int rank, n; } Kept;
static float to(uint16_t x) { uint32_t w = (uint32_t)x << 16; float f; memcpy(&f, &w, 4); return f; }
static uint16_t from(float f) { uint32_t w; memcpy(&w, &f, 4); return (uint16_t)(w >> 16); }
// The kernel waits for a number that is not smaller (custom_collective_common_hip.cuh, the ROCm half).
static int come(_Atomic uint32_t* flag, uint32_t turn, time_t stop) {
  while (atomic_load_explicit(flag, memory_order_acquire) < turn) { if (fake_hung || time(0) > stop) { fake_hung++; return 0; } usleep(20); }
  return 1;
}
static int run(const Kept* k) {
  fake_launches++;
  if (k->f == (void*)4) { memcpy(k->b, k->a, (size_t)k->n * 16); return 0; }
  if (slow) { unsigned us = slow; slow = 0; usleep(us); }
  uint16_t *const *part = k->a, *out = k->b; time_t stop = time(0) + 5;
  for (unsigned b = 0; b < k->blocks; b++) {
    uint32_t turn = k->own->count[b] + 1;
    for (int q = 0; q < W; q++) atomic_store_explicit(&k->flags[q]->start[b][k->rank], turn, memory_order_release);
#ifndef PLANT_EARLY  // Planted: a card adds before the other's part is there.
    for (int q = 0; q < W; q++) if (!come(&k->own->start[b][q], turn, stop)) return 0;
#endif
    k->own->count[b] = turn++;
#ifdef PLANT_ONE_WAIT
    if (k->rank) usleep(200);
#endif
    for (int i = (int)b * 512; i < k->n; i += (int)k->blocks * 512) for (int j = i * 8; j < (i + 512) * 8 && j < k->n * 8; j++) out[j] = from(to(part[0][j]) + to(part[1][j]));
    for (int q = 0; q < W; q++) atomic_store_explicit(&k->flags[q]->end[b][k->rank], turn, memory_order_release);
#ifndef PLANT_ONE_WAIT  // Planted: a card goes on, and writes its next part, while the other still reads.
    for (int q = 0; q < W; q++) if (!come(&k->own->end[b][q], turn, stop)) return 0;
#endif
    k->own->count[b] = turn;
  }
  return 0;
}
// While a card records, a launch is kept and not run; fake_replay runs what was kept, in its order.
static _Thread_local Kept* kept;
static _Thread_local int nkept;
#define MOST 20000
void fake_capture(int on) { capturing = on; if (on) { nkept = 0; if (!kept) kept = calloc(MOST, sizeof *kept); } }
void fake_first(int n) { if (nkept > n) nkept = n; }
int fake_replay(void) { for (int i = 0; i < nkept; i++) if (run(&kept[i])) return 1; return 0; }
int hipModuleLaunchKernel(void* f, unsigned x, unsigned y, unsigned z, unsigned bx, unsigned by, unsigned bz, unsigned shared, void* s, void** a, void** extra) {
  Kept k = {.f = f, .blocks = x}; (void)s;
  if (f == (void*)4) {
    k.a = *(void**)a[0]; k.b = *(void**)a[1]; k.n = *(int*)a[2];
    unsigned want = ((unsigned)k.n + 255) / 256; if (want > 416) want = 416;
    if (x != want || bx != 256) { fake_bad++; return 1; }
  } else {
    k.a = *(void**)a[0]; memcpy(k.flags, a[1], 128); k.own = *(Signal**)a[2]; k.b = *(void**)a[3]; k.rank = *(int*)a[4]; k.n = *(int*)a[5];
    unsigned want = ((unsigned)k.n + 511) / 512; if (want > 16) want = 16;
    if (f != (void*)5 || x != want || bx != 512 || k.rank != now || k.own != k.flags[now] || k.flags[2] || ((uintptr_t)k.own & 127)) { fake_bad++; return 1; }
  }
  if (y != 1 || z != 1 || by != 1 || bz != 1 || shared || extra || k.n < 1 || k.n > 86016) { fake_bad++; return 1; }
  // Every launch of ours stands in a graph.
  if (!capturing || nkept == MOST) { fake_bad++; return 1; }
  kept[nkept++] = k;
  return 0;
}
