// Captured-graph litmus of the custom all-reduce (entry car_1stage_bf16_w2: vLLM's cross_device_reduce_1stage<bf16,
// 2>) on two gfx90a GPUs of one process:
// each rank captures `kernel -> car -> kernel` in one graph and replays it 50 times.
//
// Layout per rank:
// one uncached allocation holding the peer region at offset CANARY, bracketed by
// CANARY bytes of canary words on both sides. In the region: the signal block at 0 (sizeof(vllm::Signal), 4864
// bytes), the pointer table at 4864 (vllm::RankData, 16 words: word r = rank r's stage, the rest null), the stage at
// 5120 (8 MiB, vLLM's max_size). The 128 bytes between the table's end and the stage are canary words too, and so is
// the stage past the n elements the step writes. The host zeroes the signal block and writes the table once, before the
// graphs, and touches neither again.
//
// The graph, per rank: `fill` writes the stage from the rank's input buffer (as the row-parallel GEMM before the
// all-reduce does), car_1stage_bf16_w2 sums the two stages into out, `copy` reads out into the result buffer (as the
// next kernel does). Before every replay the host writes new inputs (outside the graph), so each replay sums new
// data. After every replay: the result on both ranks equals RCCL's all-reduce of the same inputs (ncclAllReduce sum,
// eager, its own buffers) bitwise and the contract's oracle, both ranks hold the same bytes, and every canary word of
// both ranks is unchanged.
//
// Controls (each must FAIL the check it controls): a canary word the host changes is seen; an oracle without rank 1's
// input disagrees.
//
// Usage: car_graph_litmus <object.hsaco> [replays (50)] [n (32 x 5120)]   (PASS/FAIL lines; exit 0 only if every
// replay passes every check and every control fails). Two GPUs: run it on the MI210 lease's pair, never GPU 3.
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
// The peer region's parts (each at a 256-byte boundary).
static const size_t SIGNAL_OFF = 0, SIGNAL_BYTES = sizeof(vllm::Signal);
static const size_t TABLE_OFF = 4864, TABLE_BYTES = sizeof(vllm::RankData);
static const size_t STAGE_OFF = 5120, STAGE_BYTES = 8u << 20;
static const size_t REGION_BYTES = STAGE_OFF + STAGE_BYTES;
static const size_t CANARY = 64 << 10;  // bytes of canary words on each side of the region
static const uint32_t CANARY_WORD = 0xC0FFEE11u;
static_assert(SIGNAL_BYTES == 4864, "the lowering's CAR_SIGNAL_BYTES");
static_assert(TABLE_BYTES == 128, "16 pointers");
static_assert(SIGNAL_OFF + SIGNAL_BYTES <= TABLE_OFF && TABLE_OFF + TABLE_BYTES <= STAGE_OFF, "parts apart");

#define CHECK(x)                                                                  \
  do {                                                                            \
    hipError_t e_ = (x);                                                          \
    if (e_ != hipSuccess) {                                                       \
      printf("FAIL hip %s: %s (line %d)\n", #x, hipGetErrorString(e_), __LINE__); \
      exit(2);                                                                    \
    }                                                                             \
  } while (0)
#define NCHECK(x)                                                                  \
  do {                                                                             \
    ncclResult_t r_ = (x);                                                         \
    if (r_ != ncclSuccess) {                                                       \
      printf("FAIL rccl %s: %s (line %d)\n", #x, ncclGetErrorString(r_), __LINE__); \
      exit(2);                                                                     \
    }                                                                              \
  } while (0)

static int failures = 0, controls_missed = 0;
static void arm(bool ok, const char* what, int rep) {
  if (!ok) printf("FAIL %s replay=%d\n", what, rep);
  failures += !ok;
}
static void control(bool failed, const char* what) {
  printf("%s control: %s\n", failed ? "PASS" : "FAIL", what);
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

// The kernel before the all-reduce: the stage from the rank's input.
__global__ void fill(const uint16_t* in, uint16_t* stage, long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    stage[i] = in[i];
}
// The kernel after it: the result from out.
__global__ void copy(const uint16_t* out, uint16_t* res, long long n) {
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
    res[i] = out[i];
}

struct Rank {
  hipModule_t mod;
  hipFunction_t f;
  hipStream_t s;
  char* alloc;  // CANARY + region + CANARY, uncached
  char* region;
  uint16_t *in, *out, *res, *rccl_out;
  hipGraphExec_t exec;
};

// Every canary word of rank r's allocation: both brackets, the gap between the table and the stage, and the stage
// past n elements.
static std::vector<std::pair<size_t, size_t>> canary_spans(long long n) {
  return {{0, CANARY},
          {CANARY + TABLE_OFF + TABLE_BYTES, STAGE_OFF - TABLE_OFF - TABLE_BYTES},
          {CANARY + STAGE_OFF + (size_t)n * 2, STAGE_BYTES - (size_t)n * 2},
          {CANARY + REGION_BYTES, CANARY}};
}

static bool canaries_ok(Rank* r, int rank, long long n, bool corrupt) {
  CHECK(hipSetDevice(rank));
  bool ok = true;
  for (auto [off, len] : canary_spans(n)) {
    std::vector<uint32_t> w(len / 4);
    CHECK(hipMemcpy(w.data(), r->alloc + off, len, hipMemcpyDeviceToHost));
    if (corrupt) w[w.size() / 2] ^= 1;
    for (size_t i = 0; i < w.size(); i++)
      if (w[i] != CANARY_WORD) {
        printf("INFO rank %d canary changed at allocation byte %zu\n", rank, off + 4 * i);
        ok = false;
        break;
      }
  }
  return ok;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    printf("usage: car_graph_litmus <object.hsaco> [replays] [n]\n");
    return 2;
  }
  const int REPLAYS = argc > 2 ? atoi(argv[2]) : 50;
  std::ifstream fin(argv[1], std::ios::binary);
  std::vector<char> obj((std::istreambuf_iterator<char>(fin)), std::istreambuf_iterator<char>());
  int ndev = 0;
  CHECK(hipGetDeviceCount(&ndev));
  if (ndev < 2) {
    printf("FAIL need 2 GPUs, have %d\n", ndev);
    return 2;
  }
  // One decode-sized class and one near the crossover (1023 x 4096 bf16 < 8 MiB); Qwen3.6's hidden is 5120.
  const long long n = argc > 3 ? atoll(argv[3]) : 32LL * 5120;
  if (n % 8 != 0 || (size_t)n * 2 > STAGE_BYTES) {
    printf("FAIL n=%lld: a multiple of 8 within the stage\n", n);
    return 2;
  }
  Rank r[WORLD];
  std::vector<uint32_t> canary(std::max(CANARY, STAGE_BYTES) / 4, CANARY_WORD);
  for (int i = 0; i < WORLD; i++) {
    CHECK(hipSetDevice(i));
    int can = 0;
    CHECK(hipDeviceCanAccessPeer(&can, i, 1 - i));
    if (!can) {
      printf("FAIL GPU %d cannot access GPU %d\n", i, 1 - i);
      return 2;
    }
    CHECK(hipDeviceEnablePeerAccess(1 - i, 0));
    CHECK(hipModuleLoadData(&r[i].mod, obj.data()));
    CHECK(hipModuleGetFunction(&r[i].f, r[i].mod, SYMBOL));
    CHECK(hipStreamCreateWithFlags(&r[i].s, hipStreamNonBlocking));
    CHECK(hipExtMallocWithFlags((void**)&r[i].alloc, CANARY + REGION_BYTES + CANARY, hipDeviceMallocUncached));
    r[i].region = r[i].alloc + CANARY;
    for (auto [off, len] : canary_spans(0))
      CHECK(hipMemcpy(r[i].alloc + off, canary.data(), len, hipMemcpyHostToDevice));
    CHECK(hipMemset(r[i].region + SIGNAL_OFF, 0, SIGNAL_BYTES));
    CHECK(hipMalloc(&r[i].in, n * 2));
    CHECK(hipMalloc(&r[i].out, n * 2));
    CHECK(hipMalloc(&r[i].res, n * 2));
    CHECK(hipMalloc(&r[i].rccl_out, n * 2));
  }
  // The pointer table, written once: word r = rank r's stage, the rest null.
  vllm::RankData d;
  memset(&d, 0, sizeof d);
  for (int i = 0; i < WORLD; i++) d.ptrs[i] = r[i].region + STAGE_OFF;
  vllm::RankSignals sg;
  memset(&sg, 0, sizeof sg);
  for (int i = 0; i < WORLD; i++) sg.signals[i] = (vllm::Signal*)(r[i].region + SIGNAL_OFF);
  for (int i = 0; i < WORLD; i++) {
    CHECK(hipSetDevice(i));
    CHECK(hipMemcpy(r[i].region + TABLE_OFF, &d, sizeof d, hipMemcpyHostToDevice));
    CHECK(hipDeviceSynchronize());
  }
  ncclComm_t comms[WORLD];
  int devs[WORLD] = {0, 1};
  NCHECK(ncclCommInitAll(comms, WORLD, devs));

  // Capture kernel -> car -> kernel on each rank's stream.
  const int size = (int)(n / 8);
  const unsigned grid = (unsigned)std::min<long long>(16, (size + 511) / 512);
  for (int i = 0; i < WORLD; i++) {
    CHECK(hipSetDevice(i));
    hipGraph_t g;
    CHECK(hipStreamBeginCapture(r[i].s, hipStreamCaptureModeThreadLocal));
    hipLaunchKernelGGL(fill, dim3(256), dim3(256), 0, r[i].s, r[i].in, (uint16_t*)(r[i].region + STAGE_OFF), n);
    vllm::RankData* dp = (vllm::RankData*)(r[i].region + TABLE_OFF);
    vllm::Signal* self = (vllm::Signal*)(r[i].region + SIGNAL_OFF);
    uint16_t* out = r[i].out;
    int rank = i;
    int sz = size;
    void* args[] = {&dp, &sg, &self, &out, &rank, &sz};
    CHECK(hipModuleLaunchKernel(r[i].f, grid, 1, 1, 512, 1, 1, 0, r[i].s, args, nullptr));
    hipLaunchKernelGGL(copy, dim3(256), dim3(256), 0, r[i].s, r[i].out, r[i].res, n);
    CHECK(hipStreamEndCapture(r[i].s, &g));
    CHECK(hipGraphInstantiate(&r[i].exec, g, nullptr, nullptr, 0));
  }

  uint64_t x = 0x9E3779B97F4A7C15ull;
  std::vector<uint16_t> a[WORLD], want(n), drop1(n), got[WORLD], rc[WORLD];
  for (int rep = 0; rep < REPLAYS; rep++) {
    for (int i = 0; i < WORLD; i++) {
      a[i].resize(n);
      for (long long k = 0; k < n; k++) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        a[i][k] = rne(((float)(x >> 11) / 9007199254740992.0f) * 4.0f - 2.0f);
      }
      CHECK(hipSetDevice(i));
      CHECK(hipMemcpy(r[i].in, a[i].data(), n * 2, hipMemcpyHostToDevice));
      CHECK(hipDeviceSynchronize());
    }
    for (long long k = 0; k < n; k++) {
      want[k] = rne(bf(a[0][k]) + bf(a[1][k]));
      drop1[k] = a[0][k];
    }
    // RCCL's all-reduce of the same inputs, eager, into its own buffers.
    NCHECK(ncclGroupStart());
    for (int i = 0; i < WORLD; i++) {
      CHECK(hipSetDevice(i));
      NCHECK(ncclAllReduce(r[i].in, r[i].rccl_out, n, ncclBfloat16, ncclSum, comms[i], r[i].s));
    }
    NCHECK(ncclGroupEnd());
    for (int i = 0; i < WORLD; i++) {
      CHECK(hipSetDevice(i));
      CHECK(hipStreamSynchronize(r[i].s));
      rc[i].resize(n);
      CHECK(hipMemcpy(rc[i].data(), r[i].rccl_out, n * 2, hipMemcpyDeviceToHost));
    }
    // One replay on both ranks.
    for (int i = 0; i < WORLD; i++) {
      CHECK(hipSetDevice(i));
      CHECK(hipGraphLaunch(r[i].exec, r[i].s));
    }
    for (int i = 0; i < WORLD; i++) {
      CHECK(hipSetDevice(i));
      CHECK(hipStreamSynchronize(r[i].s));
      got[i].resize(n);
      CHECK(hipMemcpy(got[i].data(), r[i].res, n * 2, hipMemcpyDeviceToHost));
    }
    for (int i = 0; i < WORLD; i++) {
      arm(got[i] == want, i == 0 ? "rank 0: oracle" : "rank 1: oracle", rep);
      arm(got[i] == rc[i], i == 0 ? "rank 0: bitwise equal to RCCL" : "rank 1: bitwise equal to RCCL", rep);
      arm(canaries_ok(&r[i], i, n, false), i == 0 ? "rank 0: canaries" : "rank 1: canaries", rep);
    }
    arm(got[0] == got[1], "both ranks the same bytes", rep);
    if (rep == 0) {
      control(!canaries_ok(&r[0], 0, n, true), "a canary word the host changes is seen");
      control(drop1 != got[0], "an oracle without rank 1's input disagrees");
    }
  }
  printf("%s %d replays of kernel -> car_1stage_bf16_w2 -> kernel, n=%lld (%lld bytes), canaries and RCCL\n",
         failures == 0 ? "PASS" : "FAIL", REPLAYS, n, n * 2);
  for (int i = 0; i < WORLD; i++) ncclCommDestroy(comms[i]);
  printf("SUMMARY checks_failed=%d controls_missed=%d\n", failures, controls_missed);
  return (failures == 0 && controls_missed == 0) ? 0 : 1;
}
