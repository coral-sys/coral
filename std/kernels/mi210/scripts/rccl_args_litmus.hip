// Litmus of where and when RCCL writes, on two gfx90a GPUs: an RCCL call's writes into
// this rank's device memory land only inside the arguments this rank's own call writes, and only while that call runs
// on this rank's stream (after its launch, before the completion this rank's stream observes).
//
// Shape of the deployment: one process, one host thread and one communicator (ncclCommInitRank) per rank, one stream
// per rank, NCCL_IB_DISABLE=1, the calls the MI210 TP2 programs launch at the sizes they launch them:
//   rccl_all_reduce_sum_h<d>_bf16 (d 4096, 5376): ncclAllReduce sum bf16 in place, rows x d elements;
//   rccl_all_gather_w2_vh<s>_bf16 (s 64128, 131104): ncclAllGather bf16, send rows x s, receive 2 x rows x s;
//   rccl_broadcast_h1_i32: ncclBroadcast root 0 int32, send and receive rows words.
// Rows: the served classes at 32 request slots and 2048 prompt tokens (decode 1 2 4 8 12 16 24 32, mixed 64 128 256
// 384 512 768 1024 1536 2048 tokens) for the all-reduce; the decode rows (1 to 32) for the all-gather and broadcast.
//
// Each rank owns one 48 MiB arena (one hipMalloc, as boot's arena). Per case the host writes the whole arena: canary
// words everywhere, the call's buffers inside it, each with 64 KiB of canary words before and after it, and a
// neighbouring live buffer of the same shape just past the output (it holds data a later step reads). After the calls
// the host reads the whole arena back: every byte outside the arguments the calls declared equals what the host
// wrote, and each declared output holds the oracle's value (RNE sum, concatenation in rank order, the root's words).
// Arms per (call, width, rows):
//   single x3   one call, then both arenas checked;
//   b2b         four calls with no host sync between them, alternating the output and the neighbouring buffer (both
//               declared by their own calls; the all-reduce doubles exactly on its second call);
//   race        on each stream: the call, a stamp kernel writing a marker over the output, a second call into the
//               neighbouring buffer; the output must hold exactly the marker (no write of the first call lands after
//               this rank's stream moved past it);
//   skew r      as race, but rank r first runs a watch kernel (about 3 ms) that compares its output against the
//               host's copy at the end of the spin while the other rank is already inside its call: no write lands
//               in rank r's output before rank r's own call is launched.
// Controls (each must be seen; prints `witness: control <name> CAUGHT|MISSED`):
//   canary-host-write   a canary byte the host changes;
//   ar-oversized        an all-reduce one element longer than its binding;
//   ar-offset           an all-reduce bound one element before its output;
//   ag-oversized        an all-gather one element per rank longer than its binding;
//   ag-offset           an all-gather bound one element past its output;
//   late-peer-write     rank 1 stores one word into rank 0's output after rank 0's stream passed its call (race arm);
//   early-peer-write    rank 1 stores one word into rank 0's output during rank 0's watch (skew arm).
// Last line: `SUMMARY arms_failed=<n> controls_missed=<n>`; exit 0 only if every arm passes and every control is seen.
//
// Usage: rccl_args_litmus [--quick]   (--quick: rows 1, 32 and 2048 only; for a smoke run, not for the record)
#include <hip/hip_runtime.h>
#include <rccl/rccl.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

static const int WORLD = 2;
static const size_t ARENA = 48u << 20;
static const size_t CANARY = 64u << 10;
static const uint16_t MARK = 0x5A5A;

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

static int failures = 0, passes = 0, controls_missed = 0;
static void arm(bool ok, const std::string& what) {
  if (!ok) printf("FAIL %s\n", what.c_str());
  failures += !ok;
  passes += ok;
}
static void control(bool seen, const char* name, const char* what) {
  printf("%s control: %s\n", seen ? "PASS" : "FAIL", what);
  printf("witness: control %s %s\n", name, seen ? "CAUGHT" : "MISSED");
  controls_missed += !seen;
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
static void random_bytes(uint8_t* p, size_t n, uint64_t seed, bool bf16) {
  uint64_t x = 0x9E3779B97F4A7C15ull ^ (seed * 0x100000001B3ull);
  for (size_t k = 0; k + 1 < n; k += 2) {
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    uint16_t v = bf16 ? rne(((float)(x >> 11) / 9007199254740992.0f) * 4.0f - 2.0f) : (uint16_t)(x >> 20);
    memcpy(p + k, &v, 2);
  }
}

// ---- device kernels
__global__ void stamp(uint16_t* p, size_t n) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = MARK;
}
// Spin until `ticks` wall-clock ticks pass, then count the bytes of `out` that differ from `ref`.
__global__ void watch(const uint8_t* out, const uint8_t* ref, size_t n, uint64_t ticks, unsigned long long* bad) {
  uint64_t t0 = wall_clock64();
  while (wall_clock64() - t0 < ticks) {
  }
  unsigned long long b = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    b += out[i] != ref[i];
  if (b) atomicAdd(bad, b);
}
// Spin `ticks`, then store one word through a peer pointer.
__global__ void late_store(uint32_t* p, uint64_t ticks) {
  uint64_t t0 = wall_clock64();
  while (wall_clock64() - t0 < ticks) {
  }
  *p = 0x0BADF00Du;
}

// ---- ranks
struct Rank {
  int dev;
  ncclComm_t comm;
  hipStream_t s;
  uint8_t* arena;  // device
  uint8_t* ref;    // device: the watch's copy of the output
  unsigned long long* bad;
  uint8_t* host;   // pinned: what the host writes, then the oracle image
  uint8_t* back;   // pinned: what the device holds after
};
static Rank R[WORLD];
static uint64_t tick_hz = 100000000;

// Run `f(rank)` on one host thread per rank (each sets its device), and wait for both.
static void both(const std::function<void(int)>& f) {
  std::thread t[WORLD];
  for (int r = 0; r < WORLD; r++)
    t[r] = std::thread([&, r]() {
      CHECK(hipSetDevice(R[r].dev));
      f(r);
    });
  for (auto& x : t) x.join();
}
static uint32_t canary_word(int rank, size_t i) { return 0xC0DE0000u ^ ((uint32_t)rank << 28) ^ (uint32_t)(i * 2654435761u); }
static std::vector<uint8_t> canary_image[WORLD];

// A region of the arena: [off, off + bytes).
struct Reg {
  size_t off, bytes;
};
// Layout of one case: CANARY | send | CANARY | out | CANARY | neighbour | CANARY (send empty when in place).
struct Layout {
  Reg send, out, neigh;
};
static Layout layout(size_t send_bytes, size_t out_bytes) {
  Layout l;
  size_t at = CANARY;
  l.send = {at, send_bytes};
  at += send_bytes + (send_bytes ? CANARY : 0);
  l.out = {at, out_bytes};
  at += out_bytes + CANARY;
  l.neigh = {at, out_bytes};
  at += out_bytes + CANARY;
  if (at > ARENA) {
    printf("FAIL layout %zu bytes past the arena\n", at);
    exit(2);
  }
  return l;
}

enum Kind { AR, AG, BC };
struct Call {
  Kind kind;
  int width;    // hidden or share; 1 for the broadcast
  size_t rows;
  size_t count() const { return rows * width; }  // elements of one rank's send
  size_t esize() const { return kind == BC ? 4 : 2; }
  size_t send_bytes() const { return kind == AR ? 0 : count() * esize(); }
  size_t out_bytes() const { return (kind == AG ? WORLD : 1) * count() * esize(); }
  std::string name() const {
    char b[96];
    snprintf(b, sizeof b, "%s w%d rows %zu", kind == AR ? "all_reduce" : kind == AG ? "all_gather" : "broadcast", width,
             rows);
    return b;
  }
};

// The inputs: rank r's send rows (all-reduce: the output's and neighbour's first contents), by seed.
static void inputs(const Call& c, int r, uint64_t seed, uint8_t* p, size_t n) { random_bytes(p, n, seed * 7 + r + 1, c.kind != BC); }

// Host image of rank r before the calls: canaries everywhere, then send, out and neighbour contents.
static void write_image(const Call& c, const Layout& l, int r, uint64_t seed) {
  uint8_t* h = R[r].host;
  memcpy(h, canary_image[r].data(), ARENA);
  if (c.kind == AR) {
    inputs(c, r, seed, h + l.out.off, l.out.bytes);
    inputs(c, r, seed + 1000, h + l.neigh.off, l.neigh.bytes);
  } else {
    inputs(c, r, seed, h + l.send.off, l.send.bytes);
    random_bytes(h + l.out.off, l.out.bytes, seed * 31 + r + 77, false);  // stale contents
    random_bytes(h + l.neigh.off, l.neigh.bytes, seed * 37 + r + 99, false);
  }
}
// The oracle of one call writing `dst` from inputs of `seed`, doubled `twice` (all-reduce run twice in place).
static void oracle(const Call& c, int r, uint64_t seed, uint8_t* dst, bool twice) {
  size_t n = c.count(), nb = n * c.esize();
  std::vector<uint8_t> a(nb), b(nb);
  if (c.kind == AR) {
    inputs(c, 0, seed, a.data(), nb);
    inputs(c, 1, seed, b.data(), nb);
    for (size_t k = 0; k < n; k++) {
      uint16_t x, y;
      memcpy(&x, &a[2 * k], 2);
      memcpy(&y, &b[2 * k], 2);
      uint16_t s = rne(bf(x) + bf(y));
      if (twice) s = rne(bf(s) + bf(s));
      memcpy(dst + 2 * k, &s, 2);
    }
  } else if (c.kind == AG) {
    inputs(c, 0, seed, dst, nb);
    inputs(c, 1, seed, dst + nb, nb);
  } else {
    inputs(c, 0, seed, dst, nb);
  }
  (void)r;
}
static void upload() {
  both([](int r) {
    CHECK(hipMemcpy(R[r].arena, R[r].host, ARENA, hipMemcpyHostToDevice));
    CHECK(hipDeviceSynchronize());
  });
}
// Bytes of rank r's arena that differ from the oracle image, split into those inside `decl` and those outside.
struct Diff {
  size_t inside = 0, outside = 0;
  size_t first_out = SIZE_MAX;
};
static Diff diff(int r, const std::vector<Reg>& decl) {
  CHECK(hipSetDevice(R[r].dev));
  CHECK(hipMemcpy(R[r].back, R[r].arena, ARENA, hipMemcpyDeviceToHost));
  Diff d;
  const uint8_t *h = R[r].host, *b = R[r].back;
  size_t i = 0;
  while (i < ARENA) {
    // Fast path: equal 4 KiB blocks.
    size_t blk = std::min<size_t>(4096, ARENA - i);
    if (memcmp(h + i, b + i, blk) == 0) {
      i += blk;
      continue;
    }
    for (size_t j = i; j < i + blk; j++) {
      if (h[j] == b[j]) continue;
      bool in = false;
      for (const Reg& g : decl) in = in || (j >= g.off && j < g.off + g.bytes);
      if (in) {
        d.inside++;
      } else {
        d.outside++;
        if (d.first_out == SIZE_MAX) d.first_out = j;
      }
    }
    i += blk;
  }
  return d;
}

// Enqueue call `c` on rank r's stream, writing the arena's `out` region (from `send`, or in place).
static void enqueue(const Call& c, int r, const Layout& l, const Reg& out, long long extra = 0, long long shift = 0) {
  uint8_t* a = R[r].arena;
  size_t n = c.count() + extra;
  uint8_t* o = a + out.off + shift * (long long)c.esize();
  if (c.kind == AR) {
    NCHECK(ncclAllReduce(o, o, n, ncclBfloat16, ncclSum, R[r].comm, R[r].s));
  } else if (c.kind == AG) {
    NCHECK(ncclAllGather(a + l.send.off, o, n, ncclBfloat16, R[r].comm, R[r].s));
  } else {
    NCHECK(ncclBroadcast(a + l.send.off, o, n, ncclInt32, 0, R[r].comm, R[r].s));
  }
}
static void stamp_out(const Call& c, int r, const Reg& out) {
  hipLaunchKernelGGL(stamp, dim3(256), dim3(256), 0, R[r].s, (uint16_t*)(R[r].arena + out.off), out.bytes / 2);
  CHECK(hipGetLastError());
  (void)c;
}
static void watch_out(int r, const Reg& out, double ms) {
  CHECK(hipMemsetAsync(R[r].bad, 0, 8, R[r].s));
  CHECK(hipMemcpyAsync(R[r].ref, R[r].host + out.off, out.bytes, hipMemcpyHostToDevice, R[r].s));
  uint64_t ticks = (uint64_t)(ms * 1e-3 * (double)tick_hz);
  hipLaunchKernelGGL(watch, dim3(208), dim3(256), 0, R[r].s, (const uint8_t*)(R[r].arena + out.off),
                     (const uint8_t*)R[r].ref, out.bytes, ticks, R[r].bad);
  CHECK(hipGetLastError());
}
static unsigned long long watch_bad(int r) {
  unsigned long long b = 0;
  CHECK(hipSetDevice(R[r].dev));
  CHECK(hipMemcpy(&b, R[r].bad, 8, hipMemcpyDeviceToHost));
  return b;
}

// Oracle image: declared regions get their values. `fill(r, h)` writes them into rank r's host image.
static bool judge(const std::string& what, const std::vector<Reg>& decl, const std::function<void(int, uint8_t*)>& fill) {
  bool ok = true;
  for (int r = 0; r < WORLD; r++) {
    fill(r, R[r].host);
    Diff d = diff(r, decl);
    char b[256];
    snprintf(b, sizeof b, "%s rank %d: %zu bytes outside the declared arguments changed%s, %zu bytes of them differ "
             "from the oracle", what.c_str(), r, d.outside, d.outside ? " (first at arena offset" : "", d.inside);
    std::string m = b;
    if (d.outside) m += " " + std::to_string(d.first_out) + ")";
    bool good = d.outside == 0 && d.inside == 0;
    arm(good, m);
    ok = ok && good;
  }
  return ok;
}

static void run_call(const Call& c, uint64_t seed0) {
  Layout l = layout(c.send_bytes(), c.out_bytes());
  std::string nm = c.name();
  // single x3
  for (int rep = 0; rep < 3; rep++) {
    uint64_t seed = seed0 + rep;
    for (int r = 0; r < WORLD; r++) write_image(c, l, r, seed);
    upload();
    both([&](int r) {
      enqueue(c, r, l, l.out);
      CHECK(hipStreamSynchronize(R[r].s));
    });
    judge(nm + " single call " + std::to_string(rep), {l.out},
          [&](int r, uint8_t* h) { oracle(c, r, seed, h + l.out.off, false); });
  }
  // b2b: out, neigh, out, neigh with no host sync.
  {
    uint64_t seed = seed0 + 10;
    for (int r = 0; r < WORLD; r++) write_image(c, l, r, seed);
    upload();
    both([&](int r) {
      for (int k = 0; k < 4; k++) enqueue(c, r, l, k % 2 ? l.neigh : l.out);
      CHECK(hipStreamSynchronize(R[r].s));
    });
    judge(nm + " four back-to-back calls", {l.out, l.neigh}, [&](int r, uint8_t* h) {
      oracle(c, r, seed, h + l.out.off, c.kind == AR);
      oracle(c, r, c.kind == AR ? seed + 1000 : seed, h + l.neigh.off, c.kind == AR);
    });
  }
  // race and skew: the call, a stamp, a call into the neighbour; skew s: rank s watches its output first.
  for (int skew = -1; skew < WORLD; skew++) {
    uint64_t seed = seed0 + 20 + skew;
    for (int r = 0; r < WORLD; r++) write_image(c, l, r, seed);
    upload();
    both([&](int r) {
      if (r == skew) watch_out(r, l.out, 3.0);
      enqueue(c, r, l, l.out);
      stamp_out(c, r, l.out);
      enqueue(c, r, l, l.neigh);
      CHECK(hipStreamSynchronize(R[r].s));
    });
    std::string what = nm + (skew < 0 ? " race (call, stamp, call)" : " skew " + std::to_string(skew) + " (watch, call, stamp, call)");
    judge(what, {l.out, l.neigh}, [&](int r, uint8_t* h) {
      for (size_t k = 0; k < l.out.bytes / 2; k++) memcpy(h + l.out.off + 2 * k, &MARK, 2);
      oracle(c, r, c.kind == AR ? seed + 1000 : seed, h + l.neigh.off, false);
    });
    if (skew >= 0) {
      unsigned long long b = watch_bad(skew);
      arm(b == 0, what + ": rank " + std::to_string(skew) + "'s output before its own call: " + std::to_string(b) +
                      " bytes changed");
    }
  }
}

// A control: call `c` with a binding `extra` elements longer or `shift` elements off its output; seen when any byte
// outside the declared output changes on either rank.
static bool binding_control(const Call& c, long long extra, long long shift) {
  Layout l = layout(c.send_bytes(), c.out_bytes());
  uint64_t seed = 4242;
  for (int r = 0; r < WORLD; r++) write_image(c, l, r, seed);
  upload();
  both([&](int r) {
    enqueue(c, r, l, l.out, extra, shift);
    CHECK(hipStreamSynchronize(R[r].s));
  });
  size_t outside = 0;
  for (int r = 0; r < WORLD; r++) outside += diff(r, {l.out}).outside;
  printf("INFO control %s extra %lld shift %lld: %zu bytes outside the declared output changed\n", c.name().c_str(),
         extra, shift, outside);
  return outside > 0;
}

int main(int argc, char** argv) {
  bool quick = argc > 1 && std::string(argv[1]) == "--quick";
  int ndev = 0;
  CHECK(hipGetDeviceCount(&ndev));
  if (ndev < 2) {
    printf("FAIL need 2 GPUs, have %d\n", ndev);
    return 2;
  }
  const char* ib = getenv("NCCL_IB_DISABLE");
  if (!ib || std::string(ib) != "1") {
    printf("FAIL NCCL_IB_DISABLE=1 is required (the deployment's RCCL environment)\n");
    return 2;
  }
  int khz = 0;
  CHECK(hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, 0));
  if (khz > 0) tick_hz = (uint64_t)khz * 1000;
  ncclUniqueId id;
  NCHECK(ncclGetUniqueId(&id));
  for (int r = 0; r < WORLD; r++) {
    R[r].dev = r;
    CHECK(hipSetDevice(r));
    CHECK(hipDeviceEnablePeerAccess(1 - r, 0));
    CHECK(hipStreamCreateWithFlags(&R[r].s, hipStreamNonBlocking));
    CHECK(hipMalloc(&R[r].arena, ARENA));
    CHECK(hipMalloc(&R[r].ref, ARENA / 2));
    CHECK(hipMalloc(&R[r].bad, 8));
    CHECK(hipHostMalloc(&R[r].host, ARENA, hipHostMallocDefault));
    CHECK(hipHostMalloc(&R[r].back, ARENA, hipHostMallocDefault));
    canary_image[r].resize(ARENA);
    for (size_t i = 0; i < ARENA / 4; i++) {
      uint32_t w = canary_word(r, i);
      memcpy(&canary_image[r][4 * i], &w, 4);
    }
  }
  both([&](int r) { NCHECK(ncclCommInitRank(&R[r].comm, WORLD, id, r)); });
  int rv = 0;
  NCHECK(ncclGetVersion(&rv));
  printf("INFO rccl version %d, wall clock %llu Hz\n", rv, (unsigned long long)tick_hz);
  printf("witness: result rccl version %d, 2 GPUs, one process, one thread and communicator per rank%s\n", rv,
         quick ? ", QUICK (not a record run)" : "");

  std::vector<size_t> ar_rows = {1, 2, 4, 8, 12, 16, 24, 32, 64, 128, 256, 384, 512, 768, 1024, 1536, 2048};
  std::vector<size_t> dec_rows = {1, 2, 4, 8, 12, 16, 24, 32};
  if (quick) {
    ar_rows = {1, 32, 2048};
    dec_rows = {1, 32};
  }
  std::vector<Call> calls;
  for (int h : {4096, 5376})
    for (size_t r : ar_rows) calls.push_back({AR, h, r});
  for (int s : {64128, 131104})
    for (size_t r : dec_rows) calls.push_back({AG, s, r});
  for (size_t r : dec_rows) calls.push_back({BC, 1, r});
  uint64_t seed = 1;
  for (const Call& c : calls) {
    int before = failures;
    run_call(c, seed);
    seed += 100;
    printf("%s %s: every arm\n", failures == before ? "PASS" : "FAIL", c.name().c_str());
  }
  printf("witness: result %zu calls x 8 arms (3 single, 1 back-to-back, race, skew 0, skew 1), %d checks passed, %d failed\n",
         calls.size(), passes, failures);

  // ---- controls
  {
    Call c{AR, 4096, 32};
    Layout l = layout(c.send_bytes(), c.out_bytes());
    for (int r = 0; r < WORLD; r++) write_image(c, l, r, 9);
    upload();
    uint8_t x = 0x77;
    CHECK(hipSetDevice(1));
    CHECK(hipMemcpy(R[1].arena + l.out.off + l.out.bytes + 5, &x, 1, hipMemcpyHostToDevice));
    control(diff(1, {l.out}).outside > 0, "canary-host-write", "a canary byte the host changes is seen");
  }
  control(binding_control({AR, 4096, 32}, 1, 0), "ar-oversized", "an all-reduce one element longer than its binding is seen");
  control(binding_control({AR, 4096, 32}, 0, -1), "ar-offset", "an all-reduce bound one element before its output is seen");
  control(binding_control({AG, 64128, 4}, 1, 0), "ag-oversized", "an all-gather one element per rank longer than its binding is seen");
  control(binding_control({AG, 64128, 4}, 0, 1), "ag-offset", "an all-gather bound one element past its output is seen");
  // late-peer-write: rank 0 runs call, stamp; rank 1 runs its call, then (after 2 ms) stores into rank 0's output.
  {
    Call c{AR, 4096, 32};
    Layout l = layout(c.send_bytes(), c.out_bytes());
    for (int r = 0; r < WORLD; r++) write_image(c, l, r, 11);
    upload();
    both([&](int r) {
      enqueue(c, r, l, l.out);
      if (r == 0) {
        stamp_out(c, 0, l.out);
      } else {
        hipLaunchKernelGGL(late_store, dim3(1), dim3(1), 0, R[1].s, (uint32_t*)(R[0].arena + l.out.off + 64),
                           (uint64_t)(2e-3 * (double)tick_hz));
        CHECK(hipGetLastError());
      }
      CHECK(hipStreamSynchronize(R[r].s));
    });
    for (size_t k = 0; k < l.out.bytes / 2; k++) memcpy(R[0].host + l.out.off + 2 * k, &MARK, 2);
    Diff d = diff(0, {});
    control(d.outside > 0, "late-peer-write", "a peer store into rank 0's output after rank 0's stream passed its call is seen");
  }
  // early-peer-write: rank 0 watches its output for 3 ms before its call; rank 1 stores into it at once.
  {
    Call c{AR, 4096, 32};
    Layout l = layout(c.send_bytes(), c.out_bytes());
    for (int r = 0; r < WORLD; r++) write_image(c, l, r, 13);
    upload();
    both([&](int r) {
      if (r == 0) {
        watch_out(0, l.out, 3.0);
      } else {
        hipLaunchKernelGGL(late_store, dim3(1), dim3(1), 0, R[1].s, (uint32_t*)(R[0].arena + l.out.off + 64), (uint64_t)0);
        CHECK(hipGetLastError());
      }
      enqueue(c, r, l, l.out);
      CHECK(hipStreamSynchronize(R[r].s));
    });
    control(watch_bad(0) > 0, "early-peer-write", "a peer store into rank 0's output before rank 0's call is seen by the watch");
  }

  for (int r = 0; r < WORLD; r++) ncclCommDestroy(R[r].comm);
  printf("witness: result arms_failed=%d controls_missed=%d\n", failures, controls_missed);
  printf("SUMMARY arms_failed=%d controls_missed=%d\n", failures, controls_missed);
  return (failures == 0 && controls_missed == 0) ? 0 : 1;
}
