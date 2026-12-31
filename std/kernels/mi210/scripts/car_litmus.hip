// Litmus of the custom all-reduce code object (entry car_1stage_bf16_w2: vLLM's cross_device_reduce_1stage<bf16, 2>)
// on two gfx90a GPUs of one process with peer access both ways, loaded from the pinned object the way serving loads it
// (hipModuleLoadData of the file's bytes, once per device), against RCCL.
//
// Contract: on each rank, out[i] = bf16(stage_0[i] + stage_1[i]) for i < n, the same
// bytes on both ranks; the stages are read only; nothing past out is written. Oracle: a host loop of that sentence
// (the f32 sum of the two bf16 values, rounded to nearest even), written from the contract, not the kernel.
//
// Setup per rank, as vLLM's CustomAllreduce allocates it: a Signal block (uncached device memory, zeroed once), the
// stage (the input), the pointer table (RankData: word r = rank r's stage as this rank maps it, other words 0), out.
// sg = {signal 0, signal 1, null x 14} on both ranks. Grid min(16, ceil(n / 8 / 512)), block 512 (vLLM's ROCm default).
//
// Arms, for each element count (8 KB, 64 KB, 1 MB, an odd multiple of 8, and the crossover 1023 x 4096): oracle on
// both ranks, bitwise equal to RCCL's all-reduce of the same stages (ncclAllReduce sum, one process, both devices),
// both ranks the same bytes, out poisoned twice with different patterns before the call, stages unchanged, guard bytes
// past out unchanged; then 64 calls back to back (the barrier counters advance) and the last result checked again.
// Controls (each must FAIL the arm it controls): a pointer table naming rank 0's stage twice (the oracle sees 2 a, not
// a + b); an oracle without rank 1's stage disagrees; a guard byte the host changes is seen.
//
// Usage: car_litmus <object.hsaco>   (prints PASS/FAIL lines; exit 0 only if every arm passes and every control fails)
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <rccl/rccl.h>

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

// The struct table (structs/car_1stage_bf16_w2.fields) states sg's layout; it is the source's.
static_assert(sizeof(vllm::RankSignals) == 128, "RankSignals is 128 bytes");
static_assert(alignof(vllm::RankSignals) == 16, "RankSignals is 16-aligned");
static_assert(offsetof(vllm::RankSignals, signals) == 0, "signals[0] at 0");
static_assert(sizeof(vllm::RankData) == 128, "RankData is 16 pointers");

static const char* SYMBOL =
    "_ZN4vllm26cross_device_reduce_1stageI14__hip_bfloat16Li2EEEvPNS_8RankDataENS_11RankSignalsEPNS_6SignalEPT_ii";
static const int WORLD = 2;
static const size_t GUARD = 4096;  // bytes past out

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
static void arm(bool ok, const char* what, long long n) {
  printf("%s %s n=%lld\n", ok ? "PASS" : "FAIL", what, n);
  failures += !ok;
}
static void control(bool failed, const char* what, long long n) {
  printf("%s control: %s n=%lld\n", failed ? "PASS" : "FAIL", what, n);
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

struct Rank {
  hipModule_t mod;
  hipFunction_t f;
  hipStream_t s;
  vllm::Signal* sig;
  uint16_t *stage, *out;
  vllm::RankData* dp;
};

static void launch(Rank* r, int rank, vllm::RankSignals sg, long long n) {
  int size = (int)(n / 8);
  unsigned grid = (unsigned)std::min<long long>(16, (size + 511) / 512);
  vllm::RankData* dp = r->dp;
  vllm::Signal* self = r->sig;
  uint16_t* out = r->out;
  void* args[] = {&dp, &sg, &self, &out, &rank, &size};
  CHECK(hipSetDevice(rank));
  CHECK(hipModuleLaunchKernel(r->f, grid, 1, 1, 512, 1, 1, 0, r->s, args, nullptr));
}

int main(int argc, char** argv) {
  if (argc != 2) {
    printf("usage: car_litmus <object.hsaco>\n");
    return 2;
  }
  std::ifstream in(argv[1], std::ios::binary);
  std::vector<char> obj((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  int ndev = 0;
  CHECK(hipGetDeviceCount(&ndev));
  if (ndev < 2) {
    printf("FAIL need 2 GPUs, have %d\n", ndev);
    return 2;
  }
  const long long MAXN = 1023LL * 4096;  // the crossover: 1023 x 4096 x 2 bytes < 8 MiB
  Rank r[WORLD];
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
    CHECK(hipExtMallocWithFlags((void**)&r[i].sig, sizeof(vllm::Signal), hipDeviceMallocUncached));
    CHECK(hipMemset(r[i].sig, 0, sizeof(vllm::Signal)));
    CHECK(hipMalloc(&r[i].stage, MAXN * 2 + GUARD));
    CHECK(hipMalloc(&r[i].out, MAXN * 2 + GUARD));
    CHECK(hipMalloc(&r[i].dp, sizeof(vllm::RankData)));
  }
  vllm::RankSignals sg;
  memset(&sg, 0, sizeof sg);
  for (int i = 0; i < WORLD; i++) sg.signals[i] = r[i].sig;
  auto table = [&](int rank, uint16_t* w0, uint16_t* w1) {
    vllm::RankData d;
    memset(&d, 0, sizeof d);
    d.ptrs[0] = w0;
    d.ptrs[1] = w1;
    CHECK(hipSetDevice(rank));
    CHECK(hipMemcpy(r[rank].dp, &d, sizeof d, hipMemcpyHostToDevice));
  };
  for (int i = 0; i < WORLD; i++) table(i, r[0].stage, r[1].stage);
  ncclComm_t comms[WORLD];
  int devs[WORLD] = {0, 1};
  NCHECK(ncclCommInitAll(comms, WORLD, devs));
  int rv = 0;
  NCHECK(ncclGetVersion(&rv));
  printf("INFO rccl version %d\n", rv);
  uint16_t* rccl_out[WORLD];
  for (int i = 0; i < WORLD; i++) {
    CHECK(hipSetDevice(i));
    CHECK(hipMalloc(&rccl_out[i], MAXN * 2));
  }

  const long long NS[] = {4096, 32768, 524288, 8 * 12345, MAXN};
  for (long long n : NS) {
    std::vector<uint16_t> a[WORLD];
    uint64_t x = 0x9E3779B97F4A7C15ull ^ (uint64_t)n;
    for (int i = 0; i < WORLD; i++) {
      a[i].resize(n);
      for (long long k = 0; k < n; k++) {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        a[i][k] = rne(((float)(x >> 11) / 9007199254740992.0f) * 4.0f - 2.0f);
      }
      a[i][0] = 0x8000;
      a[i][1] = i == 0 ? 0x3F80 : 0x3580;  // 1 + 2^-20: neither neighbor exact
      a[i][2] = i == 0 ? 0x3FC0 : 0xBFC0;  // 1.5 - 1.5: exact zero
    }
    std::vector<uint16_t> want(n), drop1(n);
    for (long long k = 0; k < n; k++) {
      want[k] = rne(bf(a[0][k]) + bf(a[1][k]));
      drop1[k] = a[0][k];
    }
    std::vector<uint8_t> guard(GUARD, 0x5A);
    for (int i = 0; i < WORLD; i++) {
      CHECK(hipSetDevice(i));
      CHECK(hipMemcpy(r[i].stage, a[i].data(), n * 2, hipMemcpyHostToDevice));
      CHECK(hipMemcpy((char*)r[i].out + n * 2, guard.data(), GUARD, hipMemcpyHostToDevice));
    }
    // RCCL reference on the same stages.
    NCHECK(ncclGroupStart());
    for (int i = 0; i < WORLD; i++) {
      CHECK(hipSetDevice(i));
      NCHECK(ncclAllReduce(r[i].stage, rccl_out[i], n, ncclBfloat16, ncclSum, comms[i], r[i].s));
    }
    NCHECK(ncclGroupEnd());
    std::vector<uint16_t> rc[WORLD];
    for (int i = 0; i < WORLD; i++) {
      CHECK(hipSetDevice(i));
      CHECK(hipStreamSynchronize(r[i].s));
      rc[i].resize(n);
      CHECK(hipMemcpy(rc[i].data(), rccl_out[i], n * 2, hipMemcpyDeviceToHost));
    }
    std::vector<uint16_t> got[2][WORLD];
    const uint8_t poisons[2] = {0xFF, 0x7F};
    for (int p = 0; p < 2; p++) {
      for (int i = 0; i < WORLD; i++) {
        CHECK(hipSetDevice(i));
        CHECK(hipMemset(r[i].out, poisons[p], n * 2));
        CHECK(hipDeviceSynchronize());
      }
      for (int i = 0; i < WORLD; i++) launch(&r[i], i, sg, n);
      for (int i = 0; i < WORLD; i++) {
        CHECK(hipSetDevice(i));
        CHECK(hipStreamSynchronize(r[i].s));
        got[p][i].resize(n);
        CHECK(hipMemcpy(got[p][i].data(), r[i].out, n * 2, hipMemcpyDeviceToHost));
      }
      for (int i = 0; i < WORLD; i++) {
        char what[96];
        snprintf(what, sizeof what, "rank %d poison 0x%02x: oracle", i, poisons[p]);
        arm(got[p][i] == want, what, n);
        snprintf(what, sizeof what, "rank %d poison 0x%02x: bitwise equal to RCCL", i, poisons[p]);
        arm(got[p][i] == rc[i], what, n);
      }
      arm(got[p][0] == got[p][1], "both ranks the same bytes", n);
    }
    arm(got[0][0] == got[1][0], "the results from both poisons are equal", n);
    control(drop1 != got[0][0], "an oracle without rank 1's stage disagrees", n);
    for (int i = 0; i < WORLD; i++) {
      std::vector<uint16_t> st(n);
      std::vector<uint8_t> g(GUARD);
      CHECK(hipSetDevice(i));
      CHECK(hipMemcpy(st.data(), r[i].stage, n * 2, hipMemcpyDeviceToHost));
      CHECK(hipMemcpy(g.data(), (char*)r[i].out + n * 2, GUARD, hipMemcpyDeviceToHost));
      arm(st == a[i], i == 0 ? "rank 0 stage unchanged" : "rank 1 stage unchanged", n);
      arm(g == guard, i == 0 ? "rank 0 guard bytes past out unchanged" : "rank 1 guard bytes past out unchanged", n);
      if (i == 0 && n == NS[0]) {
        g[GUARD / 2] ^= 0xFF;
        control(g != guard, "a guard byte the host changes is seen", n);
      }
    }
    // 64 calls back to back (the barrier flags advance every call), then the result again.
    for (int it = 0; it < 64; it++)
      for (int i = 0; i < WORLD; i++) launch(&r[i], i, sg, n);
    hipEvent_t e0, e1;
    CHECK(hipSetDevice(0));
    CHECK(hipEventCreate(&e0));
    CHECK(hipEventCreate(&e1));
    CHECK(hipEventRecord(e0, r[0].s));
    for (int it = 0; it < 200; it++)
      for (int i = 0; i < WORLD; i++) launch(&r[i], i, sg, n);
    CHECK(hipSetDevice(0));
    CHECK(hipEventRecord(e1, r[0].s));
    for (int i = 0; i < WORLD; i++) {
      CHECK(hipSetDevice(i));
      CHECK(hipStreamSynchronize(r[i].s));
      std::vector<uint16_t> again(n);
      CHECK(hipMemcpy(again.data(), r[i].out, n * 2, hipMemcpyDeviceToHost));
      arm(again == want, i == 0 ? "rank 0 after 264 calls: oracle" : "rank 1 after 264 calls: oracle", n);
    }
    float ms = 0;
    CHECK(hipEventElapsedTime(&ms, e0, e1));
    printf("INFO n=%lld bytes=%lld eager back-to-back %.2f us per call (rank 0 stream)\n", n, n * 2, ms * 1000 / 200);
  }
  // Control: a pointer table naming rank 0's stage twice on both ranks gives 2 a, which the oracle refuses.
  {
    long long n = NS[0];
    for (int i = 0; i < WORLD; i++) table(i, r[0].stage, r[0].stage);
    for (int i = 0; i < WORLD; i++) launch(&r[i], i, sg, n);
    std::vector<uint16_t> a0(n), g(n), want(n);
    CHECK(hipSetDevice(0));
    CHECK(hipStreamSynchronize(r[0].s));
    CHECK(hipSetDevice(1));
    CHECK(hipStreamSynchronize(r[1].s));
    CHECK(hipSetDevice(0));
    CHECK(hipMemcpy(g.data(), r[0].out, n * 2, hipMemcpyDeviceToHost));
    std::vector<uint16_t> s1(n);
    CHECK(hipMemcpy(a0.data(), r[0].stage, n * 2, hipMemcpyDeviceToHost));
    CHECK(hipSetDevice(1));
    CHECK(hipMemcpy(s1.data(), r[1].stage, n * 2, hipMemcpyDeviceToHost));
    for (long long k = 0; k < n; k++) want[k] = rne(bf(a0[k]) + bf(s1[k]));
    control(g != want, "a pointer table naming rank 0's stage twice fails the oracle", n);
    for (int i = 0; i < WORLD; i++) table(i, r[0].stage, r[1].stage);
  }
  for (int i = 0; i < WORLD; i++) ncclCommDestroy(comms[i]);
  printf("SUMMARY arms_failed=%d controls_missed=%d\n", failures, controls_missed);
  return (failures == 0 && controls_missed == 0) ? 0 : 1;
}
