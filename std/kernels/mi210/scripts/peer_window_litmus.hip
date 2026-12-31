// Litmus of what collectives write, on two gfx90a GPUs of one process (peer access both ways): every collective
// kind of part 1 writes only inside its receive window, and the custom all-reduce writes only its flag
// slots in the other rank's peer region.
//
// Part 1: RCCL all-reduce (sum), all-gather, reduce-scatter (sum) and broadcast (root 0), bf16,
// one communicator per device (ncclCommInitAll), plus one hipMemcpyPeer from rank 0 into rank 1. Each receive window
// is the middle of one allocation, with CANARY bytes of canary words before and after it, on the receiving rank. After
// every call: the window holds the contract's value (oracle: RNE sum, concatenation in rank order, the summed chunk,
// the root's input, the copied bytes) and every canary word of every rank is unchanged.
//
// Part 2: the custom all-reduce (entry car_1stage_bf16_w2), with one
// uncached allocation per rank: [canary | signal block (sizeof Signal) | pointer table (RankData) | gap | stage | canary].
// Before each call the host snapshots both ranks' allocations; after it, on each rank (so on the OTHER rank of every
// launch too): every byte is unchanged except the start and end flag slots [block][rank] of blocks below the grid and
// the rank's own _flag words of those blocks. The canaries, the pointer table, the gap and the stage (the kernel only
// reads it) are therefore covered.
//
// Controls (each must FAIL the check it controls): part 1, a canary word the host changes is seen, and a peer copy one
// element longer than its window is seen; part 2, a store one word past a flag slot into the other rank's signal block
// (rank 1 writing start[0][2] of rank 0's block, outside every rank's slot at world 2) is seen, and an oracle without
// rank 1's stage disagrees. Each prints `witness: control <name> CAUGHT` (or MISSED).
//
// Usage: peer_window_litmus <car_1stage_bf16_w2.hsaco>   (PASS/FAIL lines; exit 0 only if every arm passes and every
// control fails; the last line is `SUMMARY arms_failed=<n> controls_missed=<n>`)
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#define USE_ROCM 1
#include "../kernels/gfx90a/src/vllm_tree/csrc/custom_collective_common_hip.cuh"

static const char* SYMBOL =
    "_ZN4vllm26cross_device_reduce_1stageI14__hip_bfloat16Li2EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii";
static const int WORLD = 2;
static const size_t CANARY = 64 << 10;  // canary bytes on each side of every window and region
static const size_t SIG_BYTES = sizeof(vllm::Signal);
static const size_t TABLE_OFF = 4864, STAGE_OFF = 5120, STAGE_BYTES = 8u << 20;
static const size_t REGION = STAGE_OFF + STAGE_BYTES;

#define CHECK(x)                                                                  \
  do {                                                                            \
    hipError_t e_ = (x);                                                          \
    if (e_ != hipSuccess) {                                                       \
      printf("FAIL hip %s: %s (line %d)\n", #x, hipGetErrorString(e_), __LINE__); \
      exit(2);                                                                    \
    }                                                                             \
  } while (0)
#define NCHECK(x)                                                                   \
  do {                                                                              \
    ncclResult_t r_ = (x);                                                          \
    if (r_ != ncclSuccess) {                                                        \
      printf("FAIL rccl %s: %s (line %d)\n", #x, ncclGetErrorString(r_), __LINE__); \
      exit(2);                                                                      \
    }                                                                               \
  } while (0)

static int failures = 0, controls_missed = 0;
static void arm(bool ok, const char* what) {
  printf("%s %s\n", ok ? "PASS" : "FAIL", what);
  failures += !ok;
}
static void control(bool failed, const char* name, const char* what) {
  printf("%s control: %s\n", failed ? "PASS" : "FAIL", what);
  printf("witness: control %s %s\n", name, failed ? "CAUGHT" : "MISSED");
  controls_missed += !failed;
}
static float bf(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}
static uint16_t rne(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}
static std::vector<uint16_t> random_bf16(size_t n, uint64_t seed) {
  std::vector<uint16_t> v(n);
  uint64_t x = 0x9E3779B97F4A7C15ull ^ seed;
  for (size_t k = 0; k < n; k++) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    v[k] = rne(((float)(x >> 11) / 9007199254740992.0f) * 4.0f - 2.0f);
  }
  return v;
}
static uint32_t canary_word(int rank, size_t i) { return 0xC0DE0000u ^ ((uint32_t)rank << 28) ^ (uint32_t)i; }

// One allocation: [CANARY | window of `bytes` | CANARY], canaries filled, on `rank`'s device.
struct Window {
  int rank;
  char* base;
  size_t bytes;
  char* win() const { return base + CANARY; }
};
static Window window(int rank, size_t bytes) {
  Window w{rank, nullptr, bytes};
  CHECK(hipSetDevice(rank));
  CHECK(hipMalloc(&w.base, 2 * CANARY + bytes));
  std::vector<uint32_t> c(CANARY / 4);
  for (size_t i = 0; i < c.size(); i++) c[i] = canary_word(rank, i);
  CHECK(hipMemcpy(w.base, c.data(), CANARY, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(w.base + CANARY + bytes, c.data(), CANARY, hipMemcpyHostToDevice));
  CHECK(hipMemset(w.win(), 0xFF, bytes));
  return w;
}
// Whether both canaries of `w` are intact (`report`: print each changed word).
static bool canaries_ok(const Window& w, bool report) {
  std::vector<uint32_t> a(CANARY / 4), b(CANARY / 4);
  CHECK(hipSetDevice(w.rank));
  CHECK(hipMemcpy(a.data(), w.base, CANARY, hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(b.data(), w.base + CANARY + w.bytes, CANARY, hipMemcpyDeviceToHost));
  bool ok = true;
  for (size_t i = 0; i < a.size(); i++) {
    if (a[i] != canary_word(w.rank, i) || b[i] != canary_word(w.rank, i)) {
      if (report) printf("INFO rank %d canary word %zu changed\n", w.rank, i);
      ok = false;
    }
  }
  return ok;
}
static std::vector<uint16_t> read16(const Window& w, size_t n) {
  std::vector<uint16_t> v(n);
  CHECK(hipSetDevice(w.rank));
  CHECK(hipMemcpy(v.data(), w.win(), n * 2, hipMemcpyDeviceToHost));
  return v;
}

static void part1(ncclComm_t* comms, hipStream_t* s) {
  const size_t n = 32 * 5120;  // 160K bf16 per rank
  std::vector<uint16_t> in[WORLD] = {random_bf16(2 * n, 1), random_bf16(2 * n, 2)};
  char* send[WORLD];
  for (int r = 0; r < WORLD; r++) {
    CHECK(hipSetDevice(r));
    CHECK(hipMalloc(&send[r], 2 * n * 2));
    CHECK(hipMemcpy(send[r], in[r].data(), 2 * n * 2, hipMemcpyHostToDevice));
  }
  auto sync = [&]() {
    for (int r = 0; r < WORLD; r++) {
      CHECK(hipSetDevice(r));
      CHECK(hipStreamSynchronize(s[r]));
    }
  };
  std::vector<Window> all;
  // all-reduce: n elements.
  {
    Window w[WORLD] = {window(0, n * 2), window(1, n * 2)};
    NCHECK(ncclGroupStart());
    for (int r = 0; r < WORLD; r++) {
      CHECK(hipSetDevice(r));
      NCHECK(ncclAllReduce(send[r], w[r].win(), n, ncclBfloat16, ncclSum, comms[r], s[r]));
    }
    NCHECK(ncclGroupEnd());
    sync();
    std::vector<uint16_t> want(n);
    for (size_t k = 0; k < n; k++) want[k] = rne(bf(in[0][k]) + bf(in[1][k]));
    for (int r = 0; r < WORLD; r++) {
      arm(read16(w[r], n) == want, r == 0 ? "all_reduce rank 0: window holds the sum" : "all_reduce rank 1: window holds the sum");
      all.push_back(w[r]);
    }
  }
  // all-gather: n per rank into 2n.
  {
    Window w[WORLD] = {window(0, 2 * n * 2), window(1, 2 * n * 2)};
    NCHECK(ncclGroupStart());
    for (int r = 0; r < WORLD; r++) {
      CHECK(hipSetDevice(r));
      NCHECK(ncclAllGather(send[r], w[r].win(), n, ncclBfloat16, comms[r], s[r]));
    }
    NCHECK(ncclGroupEnd());
    sync();
    std::vector<uint16_t> want(in[0].begin(), in[0].begin() + n);
    want.insert(want.end(), in[1].begin(), in[1].begin() + n);
    for (int r = 0; r < WORLD; r++) {
      arm(read16(w[r], 2 * n) == want, r == 0 ? "all_gather rank 0: window holds both ranks' rows in rank order" : "all_gather rank 1: window holds both ranks' rows in rank order");
      all.push_back(w[r]);
    }
  }
  // reduce-scatter: 2n per rank in, n out (rank r gets chunk r summed).
  {
    Window w[WORLD] = {window(0, n * 2), window(1, n * 2)};
    NCHECK(ncclGroupStart());
    for (int r = 0; r < WORLD; r++) {
      CHECK(hipSetDevice(r));
      NCHECK(ncclReduceScatter(send[r], w[r].win(), n, ncclBfloat16, ncclSum, comms[r], s[r]));
    }
    NCHECK(ncclGroupEnd());
    sync();
    for (int r = 0; r < WORLD; r++) {
      std::vector<uint16_t> want(n);
      for (size_t k = 0; k < n; k++) want[k] = rne(bf(in[0][r * n + k]) + bf(in[1][r * n + k]));
      arm(read16(w[r], n) == want, r == 0 ? "reduce_scatter rank 0: window holds its summed chunk" : "reduce_scatter rank 1: window holds its summed chunk");
      all.push_back(w[r]);
    }
  }
  // broadcast from rank 0: n elements.
  {
    Window w[WORLD] = {window(0, n * 2), window(1, n * 2)};
    NCHECK(ncclGroupStart());
    for (int r = 0; r < WORLD; r++) {
      CHECK(hipSetDevice(r));
      NCHECK(ncclBroadcast(send[r], w[r].win(), n, ncclBfloat16, 0, comms[r], s[r]));
    }
    NCHECK(ncclGroupEnd());
    sync();
    std::vector<uint16_t> want(in[0].begin(), in[0].begin() + n);
    for (int r = 0; r < WORLD; r++) {
      arm(read16(w[r], n) == want, r == 0 ? "broadcast rank 0: window holds the root's rows" : "broadcast rank 1: window holds the root's rows");
      all.push_back(w[r]);
    }
  }
  // Remote peer copy: rank 0's send rows into rank 1's window.
  Window pc = window(1, n * 2);
  CHECK(hipMemcpyPeer(pc.win(), 1, send[0], 0, n * 2));
  CHECK(hipDeviceSynchronize());
  {
    std::vector<uint16_t> want(in[0].begin(), in[0].begin() + n);
    arm(read16(pc, n) == want, "hipMemcpyPeer rank 0 -> rank 1: window holds the copied rows");
  }
  all.push_back(pc);
  bool canaries = true;
  for (const Window& w : all) canaries = canaries_ok(w, true) && canaries;
  arm(canaries, "every canary word before and after every receive window, both ranks, unchanged");
  // Controls.
  {
    std::vector<uint32_t> one = {0xDEADBEEFu};
    CHECK(hipSetDevice(1));
    CHECK(hipMemcpy(all[1].base + 4 * 7, one.data(), 4, hipMemcpyHostToDevice));
    control(!canaries_ok(all[1], false), "canary-host-write", "a canary word the host changes is seen");
    Window over = window(1, n * 2);
    CHECK(hipMemcpyPeer(over.win(), 1, send[0], 0, n * 2 + 2));
    CHECK(hipDeviceSynchronize());
    control(!canaries_ok(over, false), "peer-copy-overrun", "a peer copy one element longer than its window is seen");
  }
}

// Part 2: the custom all-reduce's peer regions.
struct Region {
  int rank;
  char* base;  // [CANARY | region | CANARY]
  char* reg() const { return base + CANARY; }
  vllm::Signal* sig() const { return (vllm::Signal*)reg(); }
  uint16_t* stage() const { return (uint16_t*)(reg() + STAGE_OFF); }
};
static std::vector<uint8_t> snapshot(const Region& r) {
  std::vector<uint8_t> v(2 * CANARY + REGION);
  CHECK(hipSetDevice(r.rank));
  CHECK(hipMemcpy(v.data(), r.base, v.size(), hipMemcpyDeviceToHost));
  return v;
}
// Whether byte `i` of a region snapshot may change in a call with `grid` blocks: the start/end flag slots [b][q] for
// b < grid, q < WORLD, and the own _flag words of b < grid.
static bool may_change(size_t i, unsigned grid) {
  if (i < CANARY || i >= CANARY + SIG_BYTES) return false;
  size_t off = i - CANARY;
  for (unsigned b = 0; b < grid; b++) {
    for (int q = 0; q < WORLD; q++) {
      size_t st = offsetof(vllm::Signal, start) + (b * vllm::kMaxCustomCollectiveRanks + q) * 4;
      size_t en = offsetof(vllm::Signal, end) + (b * vllm::kMaxCustomCollectiveRanks + q) * 4;
      if ((off >= st && off < st + 4) || (off >= en && off < en + 4)) return true;
    }
    size_t fl = offsetof(vllm::Signal, _flag) + b * 4;
    if (off >= fl && off < fl + 4) return true;
  }
  return false;
}
static size_t outside_changes(const std::vector<uint8_t>& before, const std::vector<uint8_t>& after, unsigned grid,
                              int rank, bool report) {
  size_t bad = 0;
  for (size_t i = 0; i < before.size(); i++) {
    if (before[i] != after[i] && !may_change(i, grid)) {
      if (report && bad < 4) printf("INFO rank %d region byte %zu changed outside the flag slots\n", rank, i);
      bad++;
    }
  }
  return bad;
}
__global__ void planted_store(uint32_t* p) { *p = 0x5EED; }

static void part2(const std::vector<char>& obj) {
  Region r[WORLD];
  hipModule_t mod[WORLD];
  hipFunction_t f[WORLD];
  hipStream_t s[WORLD];
  uint16_t* out[WORLD];
  const long long MAXN = 1023LL * 4096;
  for (int i = 0; i < WORLD; i++) {
    CHECK(hipSetDevice(i));
    CHECK(hipModuleLoadData(&mod[i], obj.data()));
    CHECK(hipModuleGetFunction(&f[i], mod[i], SYMBOL));
    CHECK(hipStreamCreateWithFlags(&s[i], hipStreamNonBlocking));
    r[i].rank = i;
    CHECK(hipExtMallocWithFlags((void**)&r[i].base, 2 * CANARY + REGION, hipDeviceMallocUncached));
    std::vector<uint32_t> c((2 * CANARY + REGION) / 4);
    for (size_t k = 0; k < c.size(); k++) c[k] = canary_word(i, k);
    CHECK(hipMemcpy(r[i].base, c.data(), c.size() * 4, hipMemcpyHostToDevice));  // canaries everywhere first
    CHECK(hipMemset(r[i].sig(), 0, SIG_BYTES));                                    // boot zeroes the signal block
    CHECK(hipMalloc(&out[i], MAXN * 2));
  }
  for (int i = 0; i < WORLD; i++) {  // the pointer table, written once (word q = rank q's stage)
    vllm::RankData d;
    memset(&d, 0, sizeof d);
    for (int q = 0; q < WORLD; q++) d.ptrs[q] = r[q].stage();
    CHECK(hipSetDevice(i));
    CHECK(hipMemcpy(r[i].reg() + TABLE_OFF, &d, sizeof d, hipMemcpyHostToDevice));
  }
  vllm::RankSignals sg;
  memset(&sg, 0, sizeof sg);
  for (int i = 0; i < WORLD; i++) sg.signals[i] = r[i].sig();
  const long long NS[] = {4096, 32768, 524288, MAXN};
  bool first = true;
  for (long long n : NS) {
    int size = (int)(n / 8);
    unsigned grid = (unsigned)std::min<long long>(16, (size + 511) / 512);
    std::vector<uint16_t> a[WORLD] = {random_bf16(n, 10 + n), random_bf16(n, 20 + n)};
    for (int i = 0; i < WORLD; i++) {
      CHECK(hipSetDevice(i));
      CHECK(hipMemcpy(r[i].stage(), a[i].data(), n * 2, hipMemcpyHostToDevice));
    }
    for (int rep = 0; rep < 3; rep++) {
      std::vector<uint8_t> before[WORLD] = {snapshot(r[0]), snapshot(r[1])};
      for (int i = 0; i < WORLD; i++) {
        vllm::RankData* dp = (vllm::RankData*)(r[i].reg() + TABLE_OFF);
        vllm::Signal* self = r[i].sig();
        uint16_t* o = out[i];
        int rank = i;
        void* args[] = {&dp, &sg, &self, &o, &rank, &size};
        CHECK(hipSetDevice(i));
        CHECK(hipModuleLaunchKernel(f[i], grid, 1, 1, 512, 1, 1, 0, s[i], args, nullptr));
      }
      for (int i = 0; i < WORLD; i++) {
        CHECK(hipSetDevice(i));
        CHECK(hipStreamSynchronize(s[i]));
      }
      std::vector<uint16_t> want(n), got(n);
      for (long long k = 0; k < n; k++) want[k] = rne(bf(a[0][k]) + bf(a[1][k]));
      for (int i = 0; i < WORLD; i++) {
        CHECK(hipSetDevice(i));
        CHECK(hipMemcpy(got.data(), out[i], n * 2, hipMemcpyDeviceToHost));
        char what[160];
        snprintf(what, sizeof what, "car n=%lld call %d rank %d: oracle", n, rep, i);
        arm(got == want, what);
        std::vector<uint8_t> after = snapshot(r[i]);
        size_t bad = outside_changes(before[i], after, grid, i, true);
        snprintf(what, sizeof what,
                 "car n=%lld call %d rank %d's region (canaries, table, gap, stage, signal outside the flag slots): %zu bytes changed",
                 n, rep, i, bad);
        arm(bad == 0, what);
        if (first && i == 0) {
          std::vector<uint16_t> drop(a[0].begin(), a[0].end());
          control(drop != got, "oracle-without-rank1", "an oracle without rank 1's stage disagrees");
        }
      }
      first = false;
    }
  }
  // Control: rank 1 stores one word past its flag slot into rank 0's signal block (start[0][2]).
  {
    std::vector<uint8_t> before = snapshot(r[0]);
    uint32_t* p = &r[0].sig()->start[0][2];
    CHECK(hipSetDevice(1));
    hipLaunchKernelGGL(planted_store, dim3(1), dim3(1), 0, s[1], p);
    CHECK(hipStreamSynchronize(s[1]));
    std::vector<uint8_t> after = snapshot(r[0]);
    control(outside_changes(before, after, 1, 0, false) > 0, "store-past-flag-slot",
            "a store one word past a flag slot into the other rank's signal block is seen");
  }
}

int main(int argc, char** argv) {
  if (argc != 2) {
    printf("usage: peer_window_litmus <car_1stage_bf16_w2.hsaco>\n");
    return 2;
  }
  std::ifstream fin(argv[1], std::ios::binary);
  std::vector<char> obj((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());
  int ndev = 0;
  CHECK(hipGetDeviceCount(&ndev));
  if (ndev < 2) {
    printf("FAIL need 2 GPUs, have %d\n", ndev);
    return 2;
  }
  for (int i = 0; i < WORLD; i++) {
    CHECK(hipSetDevice(i));
    CHECK(hipDeviceEnablePeerAccess(1 - i, 0));
  }
  ncclComm_t comms[WORLD];
  int devs[WORLD] = {0, 1};
  NCHECK(ncclCommInitAll(comms, WORLD, devs));
  int rv = 0;
  NCHECK(ncclGetVersion(&rv));
  printf("INFO rccl version %d\n", rv);
  printf("witness: result rccl version %d, 2 GPUs, peer access both ways\n", rv);
  hipStream_t s[WORLD];
  for (int i = 0; i < WORLD; i++) {
    CHECK(hipSetDevice(i));
    CHECK(hipStreamCreateWithFlags(&s[i], hipStreamNonBlocking));
  }
  part1(comms, s);
  part2(obj);
  for (int i = 0; i < WORLD; i++) ncclCommDestroy(comms[i]);
  printf("witness: result arms_failed=%d controls_missed=%d\n", failures, controls_missed);
  printf("SUMMARY arms_failed=%d controls_missed=%d\n", failures, controls_missed);
  return (failures == 0 && controls_missed == 0) ? 0 : 1;
}
