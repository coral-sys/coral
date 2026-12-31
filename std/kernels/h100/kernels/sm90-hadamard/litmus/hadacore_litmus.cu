// Litmus for the hadacore entries (this project's own test program, plain CUDA driver API; nothing in the serving
// path links it). It loads the pinned cubin, launches one entry at its manifest's block, shared memory and grid, and
// checks it against an independent host oracle of the orthonormal Walsh-Hadamard transform: row t of the output is
// scale * sum_r wh(k, t, r) * x[r] with scale = 2^(-k/2), wh the Sylvester entry (-1)^popcount(t & r), computed in
// double from the bf16 inputs. Arms:
// - oracle agreement under the norm-wise bound of ../README.md: per row,
//   ||err||_2 <= (s u + u_c + 2^-16) ||x||_2, with s = ceil(k / 4) bf16 rounding stages (one per 16x16 tensor-core
//   tile pass, the output's included), u = 2^-8 (rounding to 8 significant bits moves a value by at most 1/257), u_c the relative error of the bf16
//   constant 1/sqrt(2) the kernel's tiles use (odd k; 0 for even k) and 2^-16 for the f32 sums and the products of these terms (no value here is below 2^-126); the per-entry check rms(x)/64 + |y|/128 is empirical and reported with its
//   headroom;
// - the input unchanged (read only), guard bytes past the output's extent unchanged, and the output poisoned twice
//   with different patterns before two launches (each agrees with the oracle and the two agree bitwise);
// - controls: a coarse mutated oracle (half of every odd row of H negated) and a fine one (the single entry
//   (1, argmax_r |x_r|) negated, an error of 2 |x_r| / sqrt(n) in one output) must each break the norm-wise bound. The
//   fine control can only do so when some |x_r| is large against the row's norm, so it is required with `outliers` 1
//   and reported as information without them (a single flipped entry over uniform inputs stays below the bound).
// Inputs are uniform in [-4, 4); with `outliers` 1, every 977th entry is also scaled by 64.
//
// Build: nvcc -O2 -o hadacore_litmus hadacore_litmus.cu -lcuda
// Run:   hadacore_litmus <cubin> <symbol> <log_n> <block> <shared> <chunks_per_block> <rows> <outliers>
#include <cuda.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                    \
  do {                                                                           \
    CUresult r = (x);                                                            \
    if (r != CUDA_SUCCESS) {                                                     \
      const char* s = nullptr;                                                   \
      cuGetErrorString(r, &s);                                                   \
      std::printf("LITMUS ERROR %s: %s\n", #x, s ? s : "?");                     \
      std::exit(2);                                                              \
    }                                                                            \
  } while (0)

static float bf16_to_f32(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

static uint16_t f32_to_bf16(float f) {  // round to nearest even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t lsb = (u >> 16) & 1;
  return uint16_t((u + 0x7fff + lsb) >> 16);
}

static int popcount(uint32_t v) { return __builtin_popcount(v); }

// The oracle for one row. Control 1 (coarse): every odd output row negates the first half of H's row. Control 2
// (fine): entry (1, `big`) of H is negated.
static void oracle(const std::vector<uint16_t>& x, size_t row, int log_n, int control, size_t big,
                   std::vector<double>& y) {
  size_t n = size_t(1) << log_n;
  double scale = std::pow(2.0, -0.5 * log_n);
  for (size_t t = 0; t < n; ++t) {
    double s = 0;
    for (size_t r = 0; r < n; ++r) {
      double h = (popcount(uint32_t(t & r)) & 1) ? -1.0 : 1.0;
      if (control == 1 && (t & 1) && r < n / 2) h = -h;
      if (control == 2 && t == 1 && r == big) h = -h;
      s += h * bf16_to_f32(x[row * n + r]);
    }
    y[t] = s * scale;
  }
}

int main(int argc, char** argv) {
  if (argc != 9) {
    std::printf("usage: %s <cubin> <symbol> <log_n> <block> <shared> <chunks_per_block> <rows> <outliers>\n", argv[0]);
    return 2;
  }
  bool outliers = std::atoi(argv[8]) != 0;
  const char* cubin = argv[1];
  const char* sym = argv[2];
  int log_n = std::atoi(argv[3]), block = std::atoi(argv[4]), shared = std::atoi(argv[5]);
  int chunks_per_block = std::atoi(argv[6]), rows = std::atoi(argv[7]);
  size_t n = size_t(1) << log_n, numel = n * rows;
  int chunks = int(numel / 256);
  if (numel % 256 || chunks % chunks_per_block) {
    std::printf("LITMUS ERROR rows %d do not fill whole blocks\n", rows);
    return 2;
  }
  int grid = chunks / chunks_per_block;
  const size_t guard = 4096;  // guard elements past the output's extent

  CK(cuInit(0));
  CUdevice dev;
  CK(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  CK(cuDevicePrimaryCtxRetain(&ctx, dev));
  CK(cuCtxSetCurrent(ctx));
  CUmodule mod;
  CK(cuModuleLoad(&mod, cubin));
  CUfunction fn;
  CK(cuModuleGetFunction(&fn, mod, sym));

  std::vector<uint16_t> x(numel);
  uint64_t s = 0x9e3779b97f4a7c15ull;
  for (size_t i = 0; i < numel; ++i) {  // values in [-4, 4), plus a few large outliers
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    float v = float(int64_t(s >> 40) % 8192) / 1024.0f - 4.0f;
    if (outliers && i % 977 == 0) v *= 64.0f;
    x[i] = f32_to_bf16(v);
  }
  CUdeviceptr dx, dout;
  CK(cuMemAlloc(&dx, (numel + guard) * 2));
  CK(cuMemAlloc(&dout, (numel + guard) * 2));
  CK(cuMemcpyHtoD(dx, x.data(), numel * 2));

  std::vector<std::vector<uint16_t>> outs;
  bool ok = true;
  for (uint16_t poison : {uint16_t(0xAAAA), uint16_t(0x5555)}) {
    std::vector<uint16_t> fill(numel + guard, poison);
    CK(cuMemcpyHtoD(dout, fill.data(), fill.size() * 2));
    void* args[] = {&dx, &dout, &chunks};
    CK(cuLaunchKernel(fn, grid, 1, 1, block, 1, 1, shared, nullptr, args, nullptr));
    CK(cuCtxSynchronize());
    std::vector<uint16_t> out(numel + guard), xin(numel);
    CK(cuMemcpyDtoH(out.data(), dout, out.size() * 2));
    CK(cuMemcpyDtoH(xin.data(), dx, numel * 2));
    bool guard_ok = true, in_ok = std::memcmp(xin.data(), x.data(), numel * 2) == 0;
    for (size_t i = numel; i < numel + guard; ++i) guard_ok &= out[i] == poison;
    std::printf("LITMUS %s poison=%04x read_only_input %s\n", sym, poison, in_ok ? "PASS" : "FAIL");
    std::printf("LITMUS %s poison=%04x guard_past_extent %s\n", sym, poison, guard_ok ? "PASS" : "FAIL");
    ok &= in_ok && guard_ok;
    out.resize(numel);
    outs.push_back(out);
  }
  bool same = outs[0] == outs[1];
  std::printf("LITMUS %s two_poisons_bitwise_equal %s\n", sym, same ? "PASS" : "FAIL");
  ok &= same;

  // Oracle agreement, every row, under the norm-wise bound; the per-entry check is empirical. Each control must break
  // the norm-wise bound on some row.
  const double u = std::ldexp(1.0, -8);  // rounding to 8 significant bits moves a value by at most 1/257 of it
  const int stages = (log_n + 3) / 4;
  const double u_c = (log_n % 2) ? std::fabs(double(bf16_to_f32(0x3F35)) * std::sqrt(2.0) - 1.0) : 0.0;
  std::vector<double> y(n), yc(n), yf(n);
  double worst_norm = 0, worst_entry = 0, worst_coarse = 0, worst_fine = 0;
  for (int row = 0; row < rows; ++row) {
    size_t big = 0;
    double ms = 0, xn = 0;
    for (size_t r = 0; r < n; ++r) {
      double v = bf16_to_f32(x[row * n + r]);
      ms += v * v;
      if (std::fabs(v) > std::fabs(double(bf16_to_f32(x[row * n + big])))) big = r;
    }
    xn = std::sqrt(ms);
    double rms = std::sqrt(ms / n);
    oracle(x, row, log_n, 0, 0, y);
    oracle(x, row, log_n, 1, 0, yc);
    oracle(x, row, log_n, 2, big, yf);
    double e = 0, ec = 0, ef = 0;
    for (size_t t = 0; t < n; ++t) {
      double got = bf16_to_f32(outs[0][row * n + t]);
      e += (got - y[t]) * (got - y[t]);
      ec += (got - yc[t]) * (got - yc[t]);
      ef += (got - yf[t]) * (got - yf[t]);
      worst_entry = std::fmax(worst_entry, std::fabs(got - y[t]) / (rms / 64.0 + std::fabs(y[t]) / 128.0));
    }
    double bound = (stages * u + u_c + std::ldexp(1.0, -16)) * xn;
    worst_norm = std::fmax(worst_norm, std::sqrt(e) / bound);
    worst_coarse = std::fmax(worst_coarse, std::sqrt(ec) / bound);
    worst_fine = std::fmax(worst_fine, std::sqrt(ef) / bound);
  }
  bool agree = worst_norm <= 1.0, coarse = worst_coarse > 1.0, fine = worst_fine > 1.0;
  std::printf("LITMUS %s oracle_norm_bound %s (worst ||err|| / bound %.4f over %d rows; s=%d u_c=%.3g)\n", sym,
              agree ? "PASS" : "FAIL", worst_norm, rows, stages, u_c);
  std::printf("LITMUS %s empirical_per_entry worst %.4f of rms/64+|y|/128 (headroom %.2fx, not a contract)\n", sym,
              worst_entry, worst_entry > 0 ? 1.0 / worst_entry : 0.0);
  std::printf("LITMUS %s control_coarse_mutated_oracle_disagrees %s (worst %.2f)\n", sym, coarse ? "PASS" : "FAIL",
              worst_coarse);
  if (outliers) {
    std::printf("LITMUS %s control_fine_single_entry_disagrees %s (worst %.2f)\n", sym, fine ? "PASS" : "FAIL",
                worst_fine);
  } else {
    std::printf("LITMUS %s control_fine_single_entry INFO (worst %.2f; below the bound without outliers)\n", sym,
                worst_fine);
    fine = true;
  }
  ok &= agree && coarse && fine;
  std::printf("LITMUS %s %s\n", sym, ok ? "ALL PASS" : "FAILED");
  return ok ? 0 : 1;
}
