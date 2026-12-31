// Litmus of where NCCL and a peer copy write, on two sm_90 GPUs of one process (peer access both ways), the twin of
// part 1 of std/kernels/mi210/scripts/peer_window_litmus.hip: every collective kind writes only inside its receive
// window, and a remote peer copy writes only inside its window.
//
// NCCL all-reduce (sum), all-gather, reduce-scatter (sum) and broadcast (root 0), bf16, one communicator per device
// (ncclCommInitAll), plus one cudaMemcpyPeer from rank 0 into rank 1. Each receive window is the middle of one
// allocation, with CANARY bytes of canary words before and after it, on the receiving rank. After every call: the
// window holds the contract's value (oracle: RNE sum, concatenation in rank order, the summed chunk, the root's input,
// the copied bytes) and every canary word of every rank is unchanged.
//
// The library is the pinned libnccl.so.2, opened by path with dlopen (no NCCL header: the few entry points and enum
// values used are NCCL's stable C ABI, declared below), so the run uses exactly the bytes the H100 kernel table pins
// (peer_window.sh checks the digest before the run).
//
// Controls (each must FAIL the check it controls): a canary word the host changes is seen, and a peer copy one element
// longer than its window is seen. Each prints `witness: control <name> CAUGHT` (or MISSED).
//
// Usage: peer_window_litmus <libnccl.so.2>   (PASS/FAIL lines; exit 0 only if every arm passes and every control
// fails; the last line is `SUMMARY arms_failed=<n> controls_missed=<n>`)
#include <cuda_runtime.h>
#include <dlfcn.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const int WORLD = 2;
static const size_t CANARY = 64 << 10;  // canary bytes on each side of every window

// NCCL's C ABI (nccl.h): opaque communicator, result codes (0 = ncclSuccess), ncclBfloat16 = 9, ncclSum = 0.
typedef struct ncclComm* ncclComm_t;
typedef int ncclResult_t;
static const int NCCL_BF16 = 9, NCCL_SUM = 0;
static ncclResult_t (*ncclCommInitAll)(ncclComm_t*, int, const int*);
static ncclResult_t (*ncclCommDestroy)(ncclComm_t);
static ncclResult_t (*ncclGetVersion)(int*);
static const char* (*ncclGetErrorString)(ncclResult_t);
static ncclResult_t (*ncclGroupStart)();
static ncclResult_t (*ncclGroupEnd)();
static ncclResult_t (*ncclAllReduce)(const void*, void*, size_t, int, int, ncclComm_t, cudaStream_t);
static ncclResult_t (*ncclAllGather)(const void*, void*, size_t, int, ncclComm_t, cudaStream_t);
static ncclResult_t (*ncclReduceScatter)(const void*, void*, size_t, int, int, ncclComm_t, cudaStream_t);
static ncclResult_t (*ncclBroadcast)(const void*, void*, size_t, int, int, ncclComm_t, cudaStream_t);

template <typename F>
static void sym(void* lib, F& f, const char* name) {
  f = reinterpret_cast<F>(dlsym(lib, name));
  if (!f) {
    printf("FAIL dlsym %s: %s\n", name, dlerror());
    exit(2);
  }
}

#define CHECK(x)                                                                    \
  do {                                                                              \
    cudaError_t e_ = (x);                                                           \
    if (e_ != cudaSuccess) {                                                        \
      printf("FAIL cuda %s: %s (line %d)\n", #x, cudaGetErrorString(e_), __LINE__); \
      exit(2);                                                                      \
    }                                                                               \
  } while (0)
#define NCHECK(x)                                                                   \
  do {                                                                              \
    ncclResult_t r_ = (x);                                                          \
    if (r_ != 0) {                                                                  \
      printf("FAIL nccl %s: %s (line %d)\n", #x, ncclGetErrorString(r_), __LINE__); \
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
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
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
  CHECK(cudaSetDevice(rank));
  CHECK(cudaMalloc(&w.base, 2 * CANARY + bytes));
  std::vector<uint32_t> c(CANARY / 4);
  for (size_t i = 0; i < c.size(); i++) c[i] = canary_word(rank, i);
  CHECK(cudaMemcpy(w.base, c.data(), CANARY, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(w.base + CANARY + bytes, c.data(), CANARY, cudaMemcpyHostToDevice));
  CHECK(cudaMemset(w.win(), 0xFF, bytes));
  return w;
}
// Whether both canaries of `w` are intact (`report`: print each changed word).
static bool canaries_ok(const Window& w, bool report) {
  std::vector<uint32_t> a(CANARY / 4), b(CANARY / 4);
  CHECK(cudaSetDevice(w.rank));
  CHECK(cudaMemcpy(a.data(), w.base, CANARY, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(b.data(), w.base + CANARY + w.bytes, CANARY, cudaMemcpyDeviceToHost));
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
  CHECK(cudaSetDevice(w.rank));
  CHECK(cudaMemcpy(v.data(), w.win(), n * 2, cudaMemcpyDeviceToHost));
  return v;
}

static void litmus(ncclComm_t* comms, cudaStream_t* s) {
  const size_t n = 32 * 5120;  // 160K bf16 per rank
  std::vector<uint16_t> in[WORLD] = {random_bf16(2 * n, 1), random_bf16(2 * n, 2)};
  char* send[WORLD];
  for (int r = 0; r < WORLD; r++) {
    CHECK(cudaSetDevice(r));
    CHECK(cudaMalloc(&send[r], 2 * n * 2));
    CHECK(cudaMemcpy(send[r], in[r].data(), 2 * n * 2, cudaMemcpyHostToDevice));
  }
  auto sync = [&]() {
    for (int r = 0; r < WORLD; r++) {
      CHECK(cudaSetDevice(r));
      CHECK(cudaStreamSynchronize(s[r]));
    }
  };
  const char* rank_name[WORLD] = {"rank 0", "rank 1"};
  char what[160];
  std::vector<Window> all;
  // all-reduce: n elements.
  {
    Window w[WORLD] = {window(0, n * 2), window(1, n * 2)};
    NCHECK(ncclGroupStart());
    for (int r = 0; r < WORLD; r++) {
      CHECK(cudaSetDevice(r));
      NCHECK(ncclAllReduce(send[r], w[r].win(), n, NCCL_BF16, NCCL_SUM, comms[r], s[r]));
    }
    NCHECK(ncclGroupEnd());
    sync();
    std::vector<uint16_t> want(n);
    for (size_t k = 0; k < n; k++) want[k] = rne(bf(in[0][k]) + bf(in[1][k]));
    for (int r = 0; r < WORLD; r++) {
      snprintf(what, sizeof what, "all_reduce %s: window holds the sum", rank_name[r]);
      arm(read16(w[r], n) == want, what);
      all.push_back(w[r]);
    }
  }
  // all-gather: n per rank into 2n.
  {
    Window w[WORLD] = {window(0, 2 * n * 2), window(1, 2 * n * 2)};
    NCHECK(ncclGroupStart());
    for (int r = 0; r < WORLD; r++) {
      CHECK(cudaSetDevice(r));
      NCHECK(ncclAllGather(send[r], w[r].win(), n, NCCL_BF16, comms[r], s[r]));
    }
    NCHECK(ncclGroupEnd());
    sync();
    std::vector<uint16_t> want(in[0].begin(), in[0].begin() + n);
    want.insert(want.end(), in[1].begin(), in[1].begin() + n);
    for (int r = 0; r < WORLD; r++) {
      snprintf(what, sizeof what, "all_gather %s: window holds both ranks' rows in rank order", rank_name[r]);
      arm(read16(w[r], 2 * n) == want, what);
      all.push_back(w[r]);
    }
  }
  // reduce-scatter: 2n per rank in, n out (rank r gets chunk r summed).
  {
    Window w[WORLD] = {window(0, n * 2), window(1, n * 2)};
    NCHECK(ncclGroupStart());
    for (int r = 0; r < WORLD; r++) {
      CHECK(cudaSetDevice(r));
      NCHECK(ncclReduceScatter(send[r], w[r].win(), n, NCCL_BF16, NCCL_SUM, comms[r], s[r]));
    }
    NCHECK(ncclGroupEnd());
    sync();
    for (int r = 0; r < WORLD; r++) {
      std::vector<uint16_t> want(n);
      for (size_t k = 0; k < n; k++) want[k] = rne(bf(in[0][r * n + k]) + bf(in[1][r * n + k]));
      snprintf(what, sizeof what, "reduce_scatter %s: window holds its summed chunk", rank_name[r]);
      arm(read16(w[r], n) == want, what);
      all.push_back(w[r]);
    }
  }
  // broadcast from rank 0: n elements.
  {
    Window w[WORLD] = {window(0, n * 2), window(1, n * 2)};
    NCHECK(ncclGroupStart());
    for (int r = 0; r < WORLD; r++) {
      CHECK(cudaSetDevice(r));
      NCHECK(ncclBroadcast(send[r], w[r].win(), n, NCCL_BF16, 0, comms[r], s[r]));
    }
    NCHECK(ncclGroupEnd());
    sync();
    std::vector<uint16_t> want(in[0].begin(), in[0].begin() + n);
    for (int r = 0; r < WORLD; r++) {
      snprintf(what, sizeof what, "broadcast %s: window holds the root's rows", rank_name[r]);
      arm(read16(w[r], n) == want, what);
      all.push_back(w[r]);
    }
  }
  // Remote peer copy: rank 0's send rows into rank 1's window.
  Window pc = window(1, n * 2);
  CHECK(cudaMemcpyPeer(pc.win(), 1, send[0], 0, n * 2));
  CHECK(cudaDeviceSynchronize());
  {
    std::vector<uint16_t> want(in[0].begin(), in[0].begin() + n);
    arm(read16(pc, n) == want, "cudaMemcpyPeer rank 0 -> rank 1: window holds the copied rows");
  }
  all.push_back(pc);
  bool canaries = true;
  for (const Window& w : all) canaries = canaries_ok(w, true) && canaries;
  arm(canaries, "every canary word before and after every receive window, both ranks, unchanged");
  // Controls.
  {
    std::vector<uint32_t> one = {0xDEADBEEFu};
    CHECK(cudaSetDevice(1));
    CHECK(cudaMemcpy(all[1].base + 4 * 7, one.data(), 4, cudaMemcpyHostToDevice));
    control(!canaries_ok(all[1], false), "canary-host-write", "a canary word the host changes is seen");
    Window over = window(1, n * 2);
    CHECK(cudaMemcpyPeer(over.win(), 1, send[0], 0, n * 2 + 2));
    CHECK(cudaDeviceSynchronize());
    control(!canaries_ok(over, false), "peer-copy-overrun", "a peer copy one element longer than its window is seen");
  }
}

int main(int argc, char** argv) {
  if (argc != 2) {
    printf("usage: peer_window_litmus <libnccl.so.2>\n");
    return 2;
  }
  void* lib = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!lib) {
    printf("FAIL dlopen %s: %s\n", argv[1], dlerror());
    return 2;
  }
  sym(lib, ncclCommInitAll, "ncclCommInitAll");
  sym(lib, ncclCommDestroy, "ncclCommDestroy");
  sym(lib, ncclGetVersion, "ncclGetVersion");
  sym(lib, ncclGetErrorString, "ncclGetErrorString");
  sym(lib, ncclGroupStart, "ncclGroupStart");
  sym(lib, ncclGroupEnd, "ncclGroupEnd");
  sym(lib, ncclAllReduce, "ncclAllReduce");
  sym(lib, ncclAllGather, "ncclAllGather");
  sym(lib, ncclReduceScatter, "ncclReduceScatter");
  sym(lib, ncclBroadcast, "ncclBroadcast");
  int ndev = 0;
  CHECK(cudaGetDeviceCount(&ndev));
  if (ndev < 2) {
    printf("FAIL need 2 GPUs, have %d\n", ndev);
    return 2;
  }
  for (int i = 0; i < WORLD; i++) {
    CHECK(cudaSetDevice(i));
    CHECK(cudaDeviceEnablePeerAccess(1 - i, 0));
  }
  ncclComm_t comms[WORLD];
  int devs[WORLD] = {0, 1};
  NCHECK(ncclCommInitAll(comms, WORLD, devs));
  int rv = 0;
  NCHECK(ncclGetVersion(&rv));
  printf("INFO nccl version %d\n", rv);
  printf("witness: result nccl version %d, 2 GPUs, peer access both ways\n", rv);
  cudaStream_t s[WORLD];
  for (int i = 0; i < WORLD; i++) {
    CHECK(cudaSetDevice(i));
    CHECK(cudaStreamCreateWithFlags(&s[i], cudaStreamNonBlocking));
  }
  litmus(comms, s);
  for (int i = 0; i < WORLD; i++) ncclCommDestroy(comms[i]);
  printf("witness: result arms_failed=%d controls_missed=%d\n", failures, controls_missed);
  printf("SUMMARY arms_failed=%d controls_missed=%d\n", failures, controls_missed);
  return (failures == 0 && controls_missed == 0) ? 0 : 1;
}
