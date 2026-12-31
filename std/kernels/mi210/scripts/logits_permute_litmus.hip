// Litmus of one logits permute code object (`coral_logits_permute`, entry logits_permute_bf16_w2_vh64128) on one
// gfx90a GPU, loaded from the pinned object the way serving loads it (hipModuleLoadData of the file's bytes).
//
// Contract (logits.family): out[r][q * VH + j] = in[q][r][j] for r < rows, q < 2, j < VH; in is read only; nothing
// outside out is written. Oracle: a host loop over (r, q, j) of that sentence, written from the contract, not the
// kernel.
//
// Arms, for each row count: oracle agreement after poisoning out with two different patterns; in unchanged; guard
// bytes past the end of in and of out unchanged; a captured graph replay equal to the eager launch.
// Controls (each must FAIL the arm it controls): an oracle with the two ranks swapped disagrees with the device; a
// launch of rank 0's blocks only (grid rows x 1) leaves poison in out (the poison arm sees it); a guard byte the host
// changes is seen by the guard arm.
//
// Usage: logits_permute_litmus <object.hsaco>   (prints PASS/FAIL lines; exit 0 only if every arm passes and every
// control fails)
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

static const int64_t VH = 64128;
static const int64_t WORLD = 2;
static const size_t GUARD = 4096;  // u16 values past each extent

#define CHECK(x)                                                                         \
  do {                                                                                   \
    hipError_t e_ = (x);                                                                 \
    if (e_ != hipSuccess) {                                                              \
      printf("FAIL hip %s: %s (line %d)\n", #x, hipGetErrorString(e_), __LINE__);        \
      exit(2);                                                                           \
    }                                                                                    \
  } while (0)

static int failures = 0;
static int controls_missed = 0;

static void arm(bool ok, const char* name, int64_t rows) {
  printf("%s %s rows=%lld\n", ok ? "PASS" : "FAIL", name, (long long)rows);
  if (!ok) failures++;
}

static void control(bool caught, const char* name, int64_t rows) {
  printf("%s control %s rows=%lld\n", caught ? "PASS" : "FAIL", name, (long long)rows);
  if (!caught) controls_missed++;
}

static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint16_t next16() {
  rng ^= rng << 13;
  rng ^= rng >> 7;
  rng ^= rng << 17;
  return (uint16_t)(rng >> 21);
}

// The contract's term: out[r][q * VH + j] = in[q][r][j]. `swap` is the mutated oracle (ranks swapped).
static std::vector<uint16_t> oracle(const std::vector<uint16_t>& in, int64_t rows, bool swap) {
  std::vector<uint16_t> out((size_t)(rows * WORLD * VH));
  for (int64_t r = 0; r < rows; r++)
    for (int64_t q = 0; q < WORLD; q++) {
      int64_t src_q = swap ? (WORLD - 1 - q) : q;
      for (int64_t j = 0; j < VH; j++) out[(size_t)(r * WORLD * VH + q * VH + j)] = in[(size_t)((src_q * rows + r) * VH + j)];
    }
  return out;
}

struct Bufs {
  uint16_t* in;
  uint16_t* out;
  size_t n_in, n_out;
};

static void launch(hipFunction_t f, Bufs& b, int64_t rows, int64_t grid_y, hipStream_t s) {
  int64_t vh = VH, world = WORLD;
  void* args[] = {&b.in, &b.out, &rows, &vh, &world};
  CHECK(hipModuleLaunchKernel(f, (unsigned)rows, (unsigned)grid_y, 1, 256, 1, 1, 0, s, args, nullptr));
}

static bool all_eq(const uint16_t* a, const uint16_t* b, size_t n) { return memcmp(a, b, n * 2) == 0; }

static bool guard_ok(const std::vector<uint16_t>& h, size_t from, uint16_t pat) {
  for (size_t i = from; i < from + GUARD; i++)
    if (h[i] != pat) return false;
  return true;
}

static void run_case(hipFunction_t f, int64_t rows) {
  Bufs b;
  b.n_in = (size_t)(WORLD * rows * VH);
  b.n_out = (size_t)(rows * WORLD * VH);
  CHECK(hipMalloc(&b.in, (b.n_in + GUARD) * 2));
  CHECK(hipMalloc(&b.out, (b.n_out + GUARD) * 2));
  std::vector<uint16_t> hin(b.n_in + GUARD);
  for (size_t i = 0; i < b.n_in; i++) hin[i] = next16();
  for (size_t i = b.n_in; i < hin.size(); i++) hin[i] = 0xC0DE;
  CHECK(hipMemcpy(b.in, hin.data(), hin.size() * 2, hipMemcpyHostToDevice));
  std::vector<uint16_t> want = oracle(hin, rows, false);
  std::vector<uint16_t> got(b.n_out + GUARD);

  bool poison_ok = true, guard_out_ok = true;
  const uint16_t poisons[2] = {0xA5A5, 0x5A5A};
  for (uint16_t p : poisons) {
    std::vector<uint16_t> fill(b.n_out + GUARD, p);
    for (size_t i = b.n_out; i < fill.size(); i++) fill[i] = 0xBEEF;
    CHECK(hipMemcpy(b.out, fill.data(), fill.size() * 2, hipMemcpyHostToDevice));
    launch(f, b, rows, WORLD, 0);
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(got.data(), b.out, got.size() * 2, hipMemcpyDeviceToHost));
    poison_ok = poison_ok && all_eq(got.data(), want.data(), b.n_out);
    guard_out_ok = guard_out_ok && guard_ok(got, b.n_out, 0xBEEF);
  }
  arm(poison_ok, "oracle (two poisons)", rows);
  arm(guard_out_ok, "guard past out", rows);
  std::vector<uint16_t> back(hin.size());
  CHECK(hipMemcpy(back.data(), b.in, back.size() * 2, hipMemcpyDeviceToHost));
  arm(all_eq(back.data(), hin.data(), b.n_in), "in unchanged", rows);
  arm(guard_ok(back, b.n_in, 0xC0DE), "guard past in", rows);

  // Control: the swapped-rank oracle disagrees with the device result.
  std::vector<uint16_t> swapped = oracle(hin, rows, true);
  control(!all_eq(got.data(), swapped.data(), b.n_out), "swapped-rank oracle disagrees", rows);
  // Control: the guard arm sees a changed guard byte.
  std::vector<uint16_t> bent = got;
  bent[b.n_out + GUARD - 1] ^= 1;
  control(!guard_ok(bent, b.n_out, 0xBEEF), "changed guard byte seen", rows);
  // Control: rank 0's blocks only leave rank 1's half as poison, which the poison arm sees.
  {
    std::vector<uint16_t> fill(b.n_out + GUARD, 0xA5A5);
    CHECK(hipMemcpy(b.out, fill.data(), fill.size() * 2, hipMemcpyHostToDevice));
    launch(f, b, rows, 1, 0);
    CHECK(hipDeviceSynchronize());
    std::vector<uint16_t> half(got.size());
    CHECK(hipMemcpy(half.data(), b.out, half.size() * 2, hipMemcpyDeviceToHost));
    control(!all_eq(half.data(), want.data(), b.n_out), "rank-0-only launch leaves poison", rows);
  }

  // Replay: a captured graph of the launch writes what the eager launch wrote.
  {
    std::vector<uint16_t> fill(b.n_out + GUARD, 0x5A5A);
    for (size_t i = b.n_out; i < fill.size(); i++) fill[i] = 0xBEEF;
    CHECK(hipMemcpy(b.out, fill.data(), fill.size() * 2, hipMemcpyHostToDevice));
    hipStream_t s;
    CHECK(hipStreamCreate(&s));
    hipGraph_t g;
    hipGraphExec_t ge;
    CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    launch(f, b, rows, WORLD, s);
    CHECK(hipStreamEndCapture(s, &g));
    CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CHECK(hipGraphLaunch(ge, s));
    CHECK(hipStreamSynchronize(s));
    std::vector<uint16_t> rep(got.size());
    CHECK(hipMemcpy(rep.data(), b.out, rep.size() * 2, hipMemcpyDeviceToHost));
    arm(all_eq(rep.data(), got.data(), got.size()), "replay equals eager", rows);
    CHECK(hipGraphExecDestroy(ge));
    CHECK(hipGraphDestroy(g));
    CHECK(hipStreamDestroy(s));
  }
  CHECK(hipFree(b.in));
  CHECK(hipFree(b.out));
}

int main(int argc, char** argv) {
  if (argc != 2) {
    printf("usage: %s <object.hsaco>\n", argv[0]);
    return 2;
  }
  std::ifstream fs(argv[1], std::ios::binary);
  std::vector<char> obj((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
  if (obj.empty()) {
    printf("FAIL cannot read %s\n", argv[1]);
    return 2;
  }
  int n = 0;
  CHECK(hipGetDeviceCount(&n));
  hipDeviceProp_t p;
  CHECK(hipGetDeviceProperties(&p, 0));
  printf("INFO devices %d; device 0 %s %s bus %02x:%02x\n", n, p.name, p.gcnArchName, p.pciBusID, p.pciDeviceID);
  if (strncmp(p.gcnArchName, "gfx90a", 6) != 0) {
    printf("FAIL device 0 is not gfx90a\n");
    return 2;
  }
  hipModule_t m;
  hipFunction_t f;
  CHECK(hipModuleLoadData(&m, obj.data()));
  CHECK(hipModuleGetFunction(&f, m, "coral_logits_permute"));
  for (int64_t rows : {1, 2, 3, 33, 64, 1024}) run_case(f, rows);
  CHECK(hipModuleUnload(m));
  printf("SUMMARY arms_failed=%d controls_missed=%d\n", failures, controls_missed);
  return (failures == 0 && controls_missed == 0) ? 0 : 1;
}
