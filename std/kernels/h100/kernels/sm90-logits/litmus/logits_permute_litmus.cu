// Litmus of one logits permute code object (`coral_logits_permute`, entries logits_permute_bf16_w2_vh<VH>) on one
// sm_90 GPU, loaded from the pinned cubin the way serving loads it (cuModuleLoadData of the file's bytes).
//
// Contract (logits.family): out[r][q * VH + j] = in[q][r][j] for
// r < rows, q < 2, j < VH; in is read only; nothing outside out is written. Oracle: a host loop over (r, q, j) of that
// sentence, written from the contract, not the kernel.
//
// Arms, for each row count: oracle agreement after poisoning out with two different patterns; in unchanged; guard
// values past the end of in and of out unchanged; a captured graph replay equal to the eager launch.
// Controls (each must FAIL the arm it controls): an oracle that reads rank q's share of row r at the wrong shard
// stride ((r * 2 + q) * VH, the gather read as if row-major) disagrees with the device at more than one row; an
// oracle with the two ranks swapped disagrees; a launch of rank 0's blocks only (grid rows x 1) leaves poison in out;
// a launch whose share word is VH - 8 leaves the oracle unmatched; a guard value the host changes is seen by the guard
// arm.
//
// Usage: logits_permute_litmus <object.cubin> <VH>   (prints PASS/FAIL lines; exit 0 only if every arm passes and
// every control fails). Host build: nvcc -O2 -o logits_permute_litmus logits_permute_litmus.cu -lcuda (any nvcc; the
// object under test is the pinned build).
#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

static int64_t VH = 0;
static const int64_t WORLD = 2;
static const size_t GUARD = 4096;  // u16 values past each extent

#define CHECK(x)                                                                \
  do {                                                                          \
    CUresult e_ = (x);                                                          \
    if (e_ != CUDA_SUCCESS) {                                                   \
      const char* s_ = nullptr;                                                 \
      cuGetErrorString(e_, &s_);                                                \
      printf("FAIL cuda %s: %s (line %d)\n", #x, s_ ? s_ : "?", __LINE__);      \
      exit(2);                                                                  \
    }                                                                           \
  } while (0)

static int failures = 0;
static int controls_missed = 0;

static void arm(bool ok, const char* name, int64_t rows) {
  printf("%s %s vh=%lld rows=%lld\n", ok ? "PASS" : "FAIL", name, (long long)VH, (long long)rows);
  if (!ok) failures++;
}

static void control(bool caught, const char* name, int64_t rows) {
  printf("%s control %s vh=%lld rows=%lld\n", caught ? "PASS" : "FAIL", name, (long long)VH, (long long)rows);
  if (!caught) controls_missed++;
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint16_t next16() {
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return (uint16_t)(rng >> 21);
}

enum Mutation { NONE, SWAP_RANKS, WRONG_SHARD_STRIDE };

// The contract's term: out[r][q * VH + j] = in[q][r][j], i.e. in[(q * rows + r) * VH + j]. The mutations are the
// controls' oracles.
static std::vector<uint16_t> oracle(const std::vector<uint16_t>& in, int64_t rows, Mutation m) {
  std::vector<uint16_t> out((size_t)(rows * WORLD * VH));
  for (int64_t r = 0; r < rows; r++)
    for (int64_t q = 0; q < WORLD; q++) {
      int64_t src_q = m == SWAP_RANKS ? (WORLD - 1 - q) : q;
      int64_t base = m == WRONG_SHARD_STRIDE ? (r * WORLD + src_q) * VH : (src_q * rows + r) * VH;
      for (int64_t j = 0; j < VH; j++) out[(size_t)(r * WORLD * VH + q * VH + j)] = in[(size_t)(base + j)];
    }
  return out;
}

struct Bufs {
  CUdeviceptr in, out;
  size_t n_in, n_out;
};

static void launch(CUfunction f, Bufs& b, int64_t rows, int64_t grid_y, int64_t vh_word, CUstream s) {
  int64_t vh = vh_word, world = WORLD;
  void* args[] = {&b.in, &b.out, &rows, &vh, &world};
  CHECK(cuLaunchKernel(f, (unsigned)rows, (unsigned)grid_y, 1, 256, 1, 1, 0, s, args, nullptr));
}

static bool all_eq(const uint16_t* a, const uint16_t* b, size_t n) { return memcmp(a, b, n * 2) == 0; }

static bool guard_ok(const std::vector<uint16_t>& h, size_t from, uint16_t pat) {
  for (size_t i = from; i < from + GUARD; i++)
    if (h[i] != pat) return false;
  return true;
}

static void fill_out(Bufs& b, uint16_t poison) {
  std::vector<uint16_t> fill(b.n_out + GUARD, poison);
  for (size_t i = b.n_out; i < fill.size(); i++) fill[i] = 0xBEEF;
  CHECK(cuMemcpyHtoD(b.out, fill.data(), fill.size() * 2));
}

static std::vector<uint16_t> read_out(Bufs& b) {
  std::vector<uint16_t> got(b.n_out + GUARD);
  CHECK(cuMemcpyDtoH(got.data(), b.out, got.size() * 2));
  return got;
}

static void run_case(CUfunction f, int64_t rows) {
  Bufs b;
  b.n_in = (size_t)(WORLD * rows * VH);
  b.n_out = (size_t)(rows * WORLD * VH);
  CHECK(cuMemAlloc(&b.in, (b.n_in + GUARD) * 2));
  CHECK(cuMemAlloc(&b.out, (b.n_out + GUARD) * 2));
  std::vector<uint16_t> hin(b.n_in + GUARD);
  for (size_t i = 0; i < b.n_in; i++) hin[i] = next16();
  for (size_t i = b.n_in; i < hin.size(); i++) hin[i] = 0xC0DE;
  CHECK(cuMemcpyHtoD(b.in, hin.data(), hin.size() * 2));
  std::vector<uint16_t> want = oracle(hin, rows, NONE);
  std::vector<uint16_t> got;

  bool poison_ok = true, guard_out_ok = true;
  const uint16_t poisons[2] = {0xA5A5, 0x5A5A};
  for (uint16_t p : poisons) {
    fill_out(b, p);
    launch(f, b, rows, WORLD, VH, 0);
    CHECK(cuCtxSynchronize());
    got = read_out(b);
    poison_ok = poison_ok && all_eq(got.data(), want.data(), b.n_out);
    guard_out_ok = guard_out_ok && guard_ok(got, b.n_out, 0xBEEF);
  }
  arm(poison_ok, "oracle (two poisons)", rows);
  arm(guard_out_ok, "guard past out", rows);
  std::vector<uint16_t> back(hin.size());
  CHECK(cuMemcpyDtoH(back.data(), b.in, back.size() * 2));
  arm(all_eq(back.data(), hin.data(), b.n_in), "in unchanged", rows);
  arm(guard_ok(back, b.n_in, 0xC0DE), "guard past in", rows);

  // Control: the wrong-shard-stride oracle disagrees with the device result (at one row the layouts coincide).
  if (rows > 1) {
    std::vector<uint16_t> strided = oracle(hin, rows, WRONG_SHARD_STRIDE);
    control(!all_eq(got.data(), strided.data(), b.n_out), "wrong-shard-stride oracle disagrees", rows);
  }
  // Control: the swapped-rank oracle disagrees with the device result.
  std::vector<uint16_t> swapped = oracle(hin, rows, SWAP_RANKS);
  control(!all_eq(got.data(), swapped.data(), b.n_out), "swapped-rank oracle disagrees", rows);
  // Control: the guard arm sees a changed guard value.
  std::vector<uint16_t> bent = got;
  bent[b.n_out + GUARD - 1] ^= 1;
  control(!guard_ok(bent, b.n_out, 0xBEEF), "changed guard value seen", rows);
  // Control: rank 0's blocks only leave rank 1's share as poison, which the poison arm sees.
  fill_out(b, 0xA5A5);
  launch(f, b, rows, 1, VH, 0);
  CHECK(cuCtxSynchronize());
  control(!all_eq(read_out(b).data(), want.data(), b.n_out), "rank-0-only launch leaves poison", rows);
  // Control: a share word 8 short (a wrong stride inside the kernel) does not give the contract's output.
  fill_out(b, 0xA5A5);
  launch(f, b, rows, WORLD, VH - 8, 0);
  CHECK(cuCtxSynchronize());
  control(!all_eq(read_out(b).data(), want.data(), b.n_out), "share word VH - 8 misses the oracle", rows);

  // Replay: a captured graph of the launch writes what the eager launch wrote.
  {
    fill_out(b, 0x5A5A);
    CUstream s;
    CHECK(cuStreamCreate(&s, CU_STREAM_NON_BLOCKING));
    CUgraph g;
    CUgraphExec ge;
    CHECK(cuStreamBeginCapture(s, CU_STREAM_CAPTURE_MODE_GLOBAL));
    launch(f, b, rows, WORLD, VH, s);
    CHECK(cuStreamEndCapture(s, &g));
    CHECK(cuGraphInstantiate(&ge, g, 0));
    CHECK(cuGraphLaunch(ge, s));
    CHECK(cuStreamSynchronize(s));
    std::vector<uint16_t> rep = read_out(b);
    arm(all_eq(rep.data(), got.data(), got.size()), "replay equals eager", rows);
    CHECK(cuGraphExecDestroy(ge));
    CHECK(cuGraphDestroy(g));
    CHECK(cuStreamDestroy(s));
  }
  CHECK(cuMemFree(b.in));
  CHECK(cuMemFree(b.out));
}

int main(int argc, char** argv) {
  if (argc != 3) {
    printf("usage: %s <object.cubin> <VH>\n", argv[0]);
    return 2;
  }
  VH = atoll(argv[2]);
  if (VH < 16 || VH % 8 != 0) {
    printf("FAIL VH %lld: the entries' shares are multiples of 8\n", (long long)VH);
    return 2;
  }
  std::ifstream fs(argv[1], std::ios::binary);
  std::vector<char> obj((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
  if (obj.empty()) {
    printf("FAIL cannot read %s\n", argv[1]);
    return 2;
  }
  CHECK(cuInit(0));
  CUdevice dev;
  CHECK(cuDeviceGet(&dev, 0));
  char name[128];
  int maj = 0, min = 0, bus = 0;
  CHECK(cuDeviceGetName(name, sizeof name, dev));
  CHECK(cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
  CHECK(cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
  CHECK(cuDeviceGetAttribute(&bus, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, dev));
  printf("INFO device 0 %s sm_%d%d bus %02x\n", name, maj, min, bus);
  if (maj != 9 || min != 0) {
    printf("FAIL device 0 is not sm_90\n");
    return 2;
  }
  CUcontext ctx;
  CHECK(cuDevicePrimaryCtxRetain(&ctx, dev));
  CHECK(cuCtxSetCurrent(ctx));
  CUmodule m;
  CUfunction f;
  CHECK(cuModuleLoadData(&m, obj.data()));
  CHECK(cuModuleGetFunction(&f, m, "coral_logits_permute"));
  for (int64_t rows : {1, 2, 3, 33, 64, 1024}) run_case(f, rows);
  CHECK(cuModuleUnload(m));
  CHECK(cuDevicePrimaryCtxRelease(dev));
  printf("SUMMARY arms_failed=%d controls_missed=%d\n", failures, controls_missed);
  return (failures == 0 && controls_missed == 0) ? 0 : 1;
}
