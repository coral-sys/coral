// Litmus for the sm90-fp8-linear entries (this project's own test program, plain CUDA driver API; nothing in the
// serving path links it). It loads a pinned cubin, launches one entry the way vLLM v0.34.0 does on H100, and checks it
// against an independent host oracle written from the contract sentences in ../README.md, never from the kernel
// source.
//
// quant: vLLM's per-token-group activation quantizer (act8_mn_*). Per token t and group g of 128 consecutive bf16
//   values: s = max(1e-10, max |x|) / 448 (f32; with ue8m0 1, rounded up to a power of two), q = e4m3_rne(clamp(x *
//   (1 / s), -448, 448)); s at scales[g * tma_m + t], tma_m = round_up(M, 4). Every step is an exact f32 operation or
//   an exactly specified rounding, so the arm is bitwise: codes and scales equal the oracle's.
// gemm: DeepGEMM's sm90_fp8_gemm_1d2d_impl (dg1d2d_*). D[t][n] = bf16(sum over K blocks kb of SFA[kb][t] *
//   SFB[n / 128][kb] * sum_{k in kb} A[t][k] * B[n][k]), A and B E4M3, SFA MN-major [K / 128][tma_m], SFB
//   [N / 128][K / 128]. The oracle sums in double from the exactly decoded E4M3 values. Bound, per entry:
//   |D - ref| <= 2^-8 |ref| + 2^-6 S + 2^-133, S = sum over kb of |SFA SFB| * sum |A B| (bf16 store rounding; inside
//   each 128-wide block, 127 tensor-core additions each losing at most 2^-13 of a partial bounded by S's block term,
//   the 13 bits a worst case under DeepSeek-V3's measured ~14-bit FP8 WGMMA accumulation; the f32 promotion per block
//   adds under 2^-23 S; 2^-133 covers a bf16 subnormal). An empirical per-entry check, 2^-8 |ref| + 2^-12 S, is
//   reported with its headroom and is not a contract.
//
// swab: TensorRT-LLM's DeepGEMM fork fp8_gemm_kernel_swapAB (dgswab_*, FlashInfer's M < 32 path): the same term and
//   bound as gemm, with the weight scales a plain pointer [N / 128][K / 128] and the activation scales through TMA.
//
// Arms (all modes): oracle agreement; inputs unchanged (read only); guard bytes past every extent unchanged; the
// output poisoned twice with different patterns before two launches, each agreeing with the oracle and the two equal
// bitwise (every element written; replay equals the first launch). quant also: the scale padding rows [M, tma_m)
// unchanged (the kernel never writes them). gemm also: NaN in SFA's padding rows never reaches D (rows past M are
// never stored).
// Controls, each must be refused (disagree with the device beyond the arm's check):
//   quant: the oracle with groups of 64; the oracle placing scales row-major (scales[t * K / 128 + g]).
//   quant_rm: the oracle with groups of 64; the oracle placing scales MN-major.
//   gemm, swab: the oracle reading SFB with 64-row blocks (SFB[(n / 64) mod (N / 128)][kb]); the oracle reading SFA
//          row-major (SFA[t * K / 128 + kb]).
//
// Build: nvcc -O2 -std=c++17 -o fp8_linear_litmus fp8_linear_litmus.cu -lcuda
// Run:   fp8_linear_litmus quant <cubin> <symbol> <ue8m0> <K> <M>...      (act8_mn_*)
//        fp8_linear_litmus quant_rm <cubin> <symbol> <ue8m0> <K> <M>...   (act8_rm_*: scales[t * K / 128 + g])
//        fp8_linear_litmus gemm <cubin> <symbol> <N> <K> <block_m> <block_n> <threads> <shared> <cluster> <swizzle_d>
//                          <M>...
//        fp8_linear_litmus swab <cubin> <symbol> <N> <K> <block_n> <threads> <shared> <cluster> <M>...
// With LITMUS_DUMP=<dir>, gemm and swab also write each run's inputs and output there (vllm_parity.py compares the
// output bitwise with the reference engine's own launch on the same inputs).
// Exit 0 when every arm passes and every control is refused, 1 otherwise, 2 on a driver error.
#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                \
  do {                                                       \
    CUresult r_ = (x);                                       \
    if (r_ != CUDA_SUCCESS) {                                \
      const char* s_ = nullptr;                              \
      cuGetErrorString(r_, &s_);                             \
      std::printf("LITMUS ERROR %s: %s\n", #x, s_ ? s_ : "?"); \
      std::exit(2);                                          \
    }                                                        \
  } while (0)

static int failures = 0;
static void verdict(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}

static const size_t GUARD = 4096;
static const uint8_t GUARD_BYTE = 0xA5;

// ---- host number formats -------------------------------------------------------------------------------------------
static float bits_f32(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static uint32_t f32_bits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float bf16_f32(uint16_t b) { return bits_f32(uint32_t(b) << 16); }
static uint16_t f32_bf16(float f) {  // round to nearest even (no NaN inputs here)
  uint32_t u = f32_bits(f);
  return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
// OCP E4M3 (bias 7, no infinities, 0x7f / 0xff NaN): decode exactly.
static double e4m3_f64(uint8_t c) {
  int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
  double v = e == 0 ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, e - 7);
  return s ? -v : v;
}
// Round a finite f32 with |v| <= 448 to the nearest E4M3, ties to the even code (binary search over the 127
// non-negative finite values, which increase with the code).
static uint8_t e4m3_rne(float v) {
  static double pos[127];
  static bool init = false;
  if (!init) {
    for (int c = 0; c < 127; ++c) pos[c] = e4m3_f64(uint8_t(c));
    init = true;
  }
  double a = std::fabs(double(v));
  int hi = int(std::lower_bound(pos, pos + 127, a) - pos);  // first value >= a
  int c;
  if (hi == 0) c = 0;
  else if (hi == 127) c = 126;
  else {
    double dl = a - pos[hi - 1], dh = pos[hi] - a;
    c = dl < dh ? hi - 1 : dh < dl ? hi : ((hi - 1) % 2 == 0 ? hi - 1 : hi);
  }
  return uint8_t(c | (std::signbit(v) ? 0x80 : 0));
}

// ---- device helpers ------------------------------------------------------------------------------------------------
struct Buf {
  CUdeviceptr p = 0;
  size_t bytes = 0;  // the extent, without the guard
};
static Buf alloc_guarded(size_t bytes) {
  Buf b;
  b.bytes = bytes;
  CK(cuMemAlloc(&b.p, bytes + GUARD));
  CK(cuMemsetD8(b.p + bytes, GUARD_BYTE, GUARD));
  return b;
}
static bool guard_ok(const Buf& b) {
  std::vector<uint8_t> g(GUARD);
  CK(cuMemcpyDtoH(g.data(), b.p + b.bytes, GUARD));
  return std::all_of(g.begin(), g.end(), [](uint8_t x) { return x == GUARD_BYTE; });
}
template <class T>
static void put(const Buf& b, const std::vector<T>& v) { CK(cuMemcpyHtoD(b.p, v.data(), v.size() * sizeof(T))); }
template <class T>
static std::vector<T> get(const Buf& b, size_t n) {
  std::vector<T> v(n);
  CK(cuMemcpyDtoH(v.data(), b.p, n * sizeof(T)));
  return v;
}

static CUfunction load(const char* cubin, const char* symbol, CUmodule* mod) {
  FILE* f = std::fopen(cubin, "rb");
  if (!f) { std::printf("LITMUS ERROR cannot open %s\n", cubin); std::exit(2); }
  std::vector<char> img;
  char tmp[1 << 16];
  size_t n;
  while ((n = std::fread(tmp, 1, sizeof tmp, f)) > 0) img.insert(img.end(), tmp, tmp + n);
  std::fclose(f);
  CK(cuModuleLoadData(mod, img.data()));
  CUfunction fn;
  CK(cuModuleGetFunction(&fn, *mod, symbol));
  return fn;
}

static size_t round_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

// ---- quant ---------------------------------------------------------------------------------------------------------
// The oracle: codes and scales for groups of `group` (128 for the contract, 64 for the control), the scales placed
// MN-major at [g * tma_m + t] or (control) row-major at [t * K / 128 + g]; `nscale` slots, untouched slots keep `fill`.
static void quant_oracle(const std::vector<uint16_t>& x, size_t M, size_t K, int group, bool ue8m0, bool row_major,
                         size_t tma_m, std::vector<uint8_t>& q, std::vector<float>& s, float fill) {
  q.assign(M * K, 0);
  s.assign((K / 128) * tma_m, fill);
  for (size_t t = 0; t < M; ++t)
    for (size_t g = 0; g < K / group; ++g) {
      float amax = 1e-10f;
      for (int i = 0; i < group; ++i) amax = std::max(amax, std::fabs(bf16_f32(x[t * K + g * group + i])));
      float sc = amax / 448.0f;
      if (ue8m0) {
        uint32_t b = f32_bits(std::max(std::fabs(sc), 1e-10f));
        sc = bits_f32((((b >> 23) & 0xff) + ((b & 0x7fffff) ? 1u : 0u)) << 23);
      }
      float inv = 1.0f / sc;
      for (int i = 0; i < group; ++i) {
        float v = bf16_f32(x[t * K + g * group + i]) * inv;
        q[t * K + g * group + i] = e4m3_rne(std::min(std::max(v, -448.0f), 448.0f));
      }
      size_t gg = g * group / 128;  // the 128-group slot this group's scale lands in
      if (gg < K / 128 && (g * group) % 128 == 0) s[row_major ? t * (K / 128) + gg : gg * tma_m + t] = sc;
    }
}

static void run_quant(int argc, char** argv, bool rm) {
  CUmodule mod;
  CUfunction fn = load(argv[2], argv[3], &mod);
  bool ue8m0 = std::atoi(argv[4]) != 0;
  size_t K = std::strtoull(argv[5], nullptr, 10);
  std::mt19937_64 rng(1234);
  for (int a = 6; a < argc; ++a) {
    size_t M = std::strtoull(argv[a], nullptr, 10), tma_m = round_up(M, 4), groups = M * K / 128;
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::vector<uint16_t> x(M * K);
    for (size_t i = 0; i < x.size(); ++i) x[i] = f32_bf16(u(rng) * (i % 977 == 0 ? 64.0f : 1.0f));
    for (size_t t = 0; t < M && K >= 256; t += 7)  // an all-zero group: the 1e-10 floor
      for (int i = 0; i < 128; ++i) x[t * K + 128 + i] = 0;
    const float FILL = bits_f32(0x7fc00bad);  // NaN pattern in the scale padding
    Buf in = alloc_guarded(x.size() * 2), q = alloc_guarded(M * K), s = alloc_guarded((K / 128) * tma_m * 4);
    put(in, x);
    std::vector<uint8_t> out_q[2];
    std::vector<float> out_s[2];
    for (int run = 0; run < 2; ++run) {
      CK(cuMemsetD8(q.p, run ? 0x5a : 0xc3, q.bytes));
      std::vector<float> pre((K / 128) * tma_m, FILL);
      put(s, pre);
      CUdeviceptr pi = in.p, pq = q.p, ps = s.p;
      int64_t ng = int64_t(groups);
      float eps = 1e-10f, lo = -448.0f, hi = 448.0f;
      int rows = int(K / 128), stride = rm ? 1 : int(tma_m);  // vLLM: output_s.stride(1)
      void* args[] = {&pi, &pq, &ps, &ng, &eps, &lo, &hi, &rows, &stride};
      CK(cuLaunchKernel(fn, unsigned((groups + 31) / 32), 1, 1, 256, 1, 1, 0, 0, args, nullptr));
      CK(cuCtxSynchronize());
      out_q[run] = get<uint8_t>(q, M * K);
      out_s[run] = get<float>(s, (K / 128) * tma_m);
    }
    std::vector<uint8_t> rq;
    std::vector<float> rs;
    quant_oracle(x, M, K, 128, ue8m0, rm, tma_m, rq, rs, FILL);
    auto same_s = [](const std::vector<float>& a, const std::vector<float>& b) {
      return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
    };
    std::string at = " M=" + std::to_string(M) + " K=" + std::to_string(K);
    verdict(out_q[0] == rq && same_s(out_s[0], rs), "quant oracle bitwise (codes, scales, padding untouched)" + at);
    verdict(out_q[0] == out_q[1] && same_s(out_s[0], out_s[1]), "quant poison twice equal" + at);
    verdict(get<uint16_t>(in, x.size()) == x, "quant input unchanged" + at);
    verdict(guard_ok(in) && guard_ok(q) && guard_ok(s), "quant guards unchanged" + at);
    std::vector<uint8_t> cq;
    std::vector<float> cs;
    quant_oracle(x, M, K, 64, ue8m0, rm, tma_m, cq, cs, FILL);
    verdict(!(out_q[0] == cq && same_s(out_s[0], cs)), "quant control refused: groups of 64" + at);
    if (M > 1 && K > 128) {
      quant_oracle(x, M, K, 128, ue8m0, !rm, tma_m, cq, cs, FILL);
      verdict(!same_s(out_s[0], cs), std::string(rm ? "quant control refused: MN-major scales"
                                                     : "quant control refused: row-major scales") + at);
    }
    CK(cuMemFree(in.p)); CK(cuMemFree(q.p)); CK(cuMemFree(s.p));
  }
  CK(cuModuleUnload(mod));
}

// ---- gemm ----------------------------------------------------------------------------------------------------------
static CUtensorMap tma_2d(CUdeviceptr p, CUtensorMapDataType ty, int elem, uint64_t inner, uint64_t outer,
                          uint64_t outer_stride_elems, uint32_t box_inner, uint32_t box_outer, int swizzle) {
  // DeepGEMM's make_tma_2d_desc: a non-zero swizzle sets the box's inner extent to swizzle / elem; L2 256B promotion,
  // no OOB fill (zeros).
  if (swizzle != 0) box_inner = uint32_t(swizzle / elem);
  CUtensorMap m;
  cuuint64_t dims[2] = {inner, outer};
  cuuint64_t strides[1] = {outer_stride_elems * uint64_t(elem)};
  cuuint32_t box[2] = {box_inner, box_outer};
  cuuint32_t es[2] = {1, 1};
  CUtensorMapSwizzle sw = swizzle == 128 ? CU_TENSOR_MAP_SWIZZLE_128B
                          : swizzle == 64 ? CU_TENSOR_MAP_SWIZZLE_64B
                          : swizzle == 32 ? CU_TENSOR_MAP_SWIZZLE_32B
                                          : CU_TENSOR_MAP_SWIZZLE_NONE;
  CK(cuTensorMapEncodeTiled(&m, ty, 2, reinterpret_cast<void*>(p), dims, strides, box, es,
                            CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
  return m;
}

enum Read { CONTRACT, SFB_BLOCK64, SFA_ROW_MAJOR };
// The oracle's (ref, S) for output (t, n).
static void gemm_ref(const std::vector<uint8_t>& A, const std::vector<float>& SFA, const std::vector<uint8_t>& B,
                     const std::vector<float>& SFB, size_t M, size_t N, size_t K, size_t tma_m, size_t t, size_t n,
                     Read read, double* ref, double* S) {
  static double dec[256];
  static bool init = false;
  if (!init) {
    for (int c = 0; c < 256; ++c) dec[c] = e4m3_f64(uint8_t(c));
    init = true;
  }
  size_t kb_n = K / 128;
  double y = 0, s = 0;
  for (size_t kb = 0; kb < kb_n; ++kb) {
    double dot = 0, mag = 0;
    for (size_t k = kb * 128; k < kb * 128 + 128; ++k) {
      double p = dec[A[t * K + k]] * dec[B[n * K + k]];
      dot += p, mag += std::fabs(p);
    }
    double sa = read == SFA_ROW_MAJOR ? SFA[t * kb_n + kb] : SFA[kb * tma_m + t];
    double sb = read == SFB_BLOCK64 ? SFB[((n / 64) % (N / 128)) * kb_n + kb] : SFB[(n / 128) * kb_n + kb];
    y += sa * sb * dot, s += std::fabs(sa * sb) * mag;
  }
  *ref = y, *S = s;
}

static void run_gemm(int argc, char** argv, bool swab) {
  CUmodule mod;
  CUfunction fn = load(argv[2], argv[3], &mod);
  size_t N = std::strtoull(argv[4], nullptr, 10), K = std::strtoull(argv[5], nullptr, 10);
  // gemm: <block_m> <block_n> <threads> <shared> <cluster> <swizzle_d>; swab: <block_n> <threads> <shared> <cluster>
  int bm = swab ? 128 : std::atoi(argv[6]), bn = std::atoi(argv[swab ? 6 : 7]);
  int threads = std::atoi(argv[swab ? 7 : 8]), shared = std::atoi(argv[swab ? 8 : 9]);
  int cluster = std::atoi(argv[swab ? 9 : 10]), swz_d = swab ? 0 : std::atoi(argv[11]);
  int first_m = swab ? 10 : 12;
  CK(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared));
  CUdevice dev;
  CK(cuCtxGetDevice(&dev));
  int sms = 0;
  CK(cuDeviceGetAttribute(&sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
  verdict(sms == 132, "device has the 132 SMs the entries compile in (" + std::to_string(sms) + ")");
  std::mt19937_64 rng(4321);
  auto code = [&]() {
    uint8_t c;
    do c = uint8_t(rng()); while ((c & 0x7f) == 0x7f);
    return c;
  };
  std::uniform_real_distribution<double> ex(-6.0, 6.0);
  size_t kb_n = K / 128;
  std::vector<uint8_t> B(N * K);
  for (auto& c : B) c = code();
  std::vector<float> SFB((N / 128) * kb_n);
  for (auto& v : SFB) v = float(std::exp2(ex(rng)));
  Buf b = alloc_guarded(B.size()), sfb = alloc_guarded(SFB.size() * 4);
  put(b, B);
  put(sfb, SFB);
  for (int a = first_m; a < argc; ++a) {
    size_t M = std::strtoull(argv[a], nullptr, 10), tma_m = round_up(M, 4);
    std::vector<uint8_t> A(M * K);
    for (auto& c : A) c = code();
    std::vector<float> SFA(kb_n * tma_m, bits_f32(0x7fc00bad));  // NaN in the padding rows
    for (size_t kb = 0; kb < kb_n; ++kb)
      for (size_t t = 0; t < M; ++t) SFA[kb * tma_m + t] = float(std::exp2(ex(rng)));
    Buf ad = alloc_guarded(A.size()), sfa = alloc_guarded(SFA.size() * 4), d = alloc_guarded(M * N * 2);
    put(ad, A);
    put(sfa, SFA);
    // gemm: DeepGEMM's fp8_gemm_nt descriptors. swab: TensorRT-LLM's runGemmSwapAB ones (the weight is its A, block
    // 128 x 128; the activations its B, box 128 x block_n; the activation scales [K / 128][tma_m], box block_n x 1; D
    // [M, N], box min(128, N) x min(block_n, M), no swizzle).
    CUtensorMap ta = swab ? tma_2d(b.p, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K, N, K, 128, 128, 128)
                          : tma_2d(ad.p, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K, M, K, 128, uint32_t(bm), 128);
    CUtensorMap tb = swab ? tma_2d(ad.p, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K, M, K, 128, uint32_t(bn), 128)
                          : tma_2d(b.p, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K, N, K, 128, uint32_t(bn), 128);
    CUtensorMap td = swab ? tma_2d(d.p, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, N, M, N, uint32_t(std::min<size_t>(128, N)),
                                   uint32_t(std::min<size_t>(bn, M)), 0)
                          : tma_2d(d.p, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, N, M, N, uint32_t(bn), uint32_t(bm), swz_d);
    CUtensorMap tsa = tma_2d(sfa.p, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, tma_m, kb_n, tma_m,
                             uint32_t(swab ? bn : bm), 1, 0);
    std::vector<uint16_t> out[2];
    for (int run = 0; run < 2; ++run) {
      CK(cuMemsetD16(d.p, run ? 0x7fa0 : 0xffc1, M * N));  // two NaN poison patterns
      CUdeviceptr psfb = sfb.p, pgl = 0;
      uint32_t sm = uint32_t(M), sn = uint32_t(N), sk = uint32_t(K);
      void* args[] = {&psfb, &pgl, &sm, &sn, &sk, &ta, &tb, &td, &tsa};
      CUdeviceptr pd = d.p;
      struct { uint32_t shape_n; int* grouped_layout; } input{uint32_t(M), nullptr};  // NormalSchedulerInputSwapAB
      void* swab_args[] = {&pd, &psfb, &input, &ta, &tb, &tsa, &td};
      CUlaunchAttribute attr[1];
      CUlaunchConfig cfg{};
      cfg.gridDimX = 132, cfg.gridDimY = 1, cfg.gridDimZ = 1;
      cfg.blockDimX = unsigned(threads), cfg.blockDimY = 1, cfg.blockDimZ = 1;
      cfg.sharedMemBytes = unsigned(shared);
      if (cluster > 1 || swab) {  // runGemmSwapAB always sets the cluster attribute
        attr[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attr[0].value.clusterDim.x = unsigned(cluster), attr[0].value.clusterDim.y = 1;
        attr[0].value.clusterDim.z = 1;
        cfg.attrs = attr, cfg.numAttrs = 1;
      }
      CK(cuLaunchKernelEx(&cfg, fn, swab ? swab_args : args, nullptr));
      CK(cuCtxSynchronize());
      out[run] = get<uint16_t>(d, M * N);
    }
    std::string at = " M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K);
    if (const char* dir = std::getenv("LITMUS_DUMP")) {
      // The run's inputs and the device's output, for the bitwise comparison against the reference engine's own launch
      // (vllm_parity.py): A [M][K] E4M3, SFA [K / 128][tma_m] f32, B [N][K] E4M3, SFB [N / 128][K / 128] f32, D
      // [M][N] bf16, raw little-endian bytes, one file each, named <symbol-free stem>_<N>_<K>_<M>.<part>.
      std::string stem = std::string(dir) + "/" + (swab ? "swab" : "gemm") + "_" + std::to_string(N) + "_" +
                         std::to_string(K) + "_" + std::to_string(M);
      auto dump = [&](const char* part, const void* p, size_t bytes) {
        FILE* f = std::fopen((stem + "." + part).c_str(), "wb");
        if (!f || std::fwrite(p, 1, bytes, f) != bytes) {
          std::printf("LITMUS ERROR dump %s\n", (stem + "." + part).c_str());
          std::exit(2);
        }
        std::fclose(f);
      };
      dump("a", A.data(), A.size());
      dump("sfa", SFA.data(), SFA.size() * 4);
      dump("b", B.data(), B.size());
      dump("sfb", SFB.data(), SFB.size() * 4);
      dump("d", out[0].data(), out[0].size() * 2);
    }
    // Outputs the oracle checks: all of them up to 2^18, else every output of 16 rows and of 16 columns, which include
    // the first and last row and column and the tile edges.
    std::vector<std::pair<size_t, size_t>> pts;
    if (M * N <= (size_t(1) << 18)) {
      for (size_t t = 0; t < M; ++t)
        for (size_t n = 0; n < N; ++n) pts.push_back({t, n});
    } else {
      std::vector<size_t> rows = {0, M - 1, std::min(M - 1, size_t(bm) - 1), std::min(M - 1, size_t(bm))};
      std::vector<size_t> cols = {0, N - 1, size_t(bn) - 1, size_t(bn) % N, 127, 128};
      while (rows.size() < 16) rows.push_back(rng() % M);
      while (cols.size() < 16) cols.push_back(rng() % N);
      for (size_t t : rows)
        for (size_t n = 0; n < N; ++n) pts.push_back({t, n});
      for (size_t n : cols)
        for (size_t t = 0; t < M; ++t) pts.push_back({t, n});
    }
    double worst = 0, worst_emp = 0, ctl64 = 0, ctlrow = 0;
    bool finite = true, row_major_finite = false;
    for (auto [t, n] : pts) {
      double ref, S, y = bf16_f32(out[0][t * N + n]);
      gemm_ref(A, SFA, B, SFB, M, N, K, tma_m, t, n, CONTRACT, &ref, &S);
      finite = finite && std::isfinite(y);
      double err = std::fabs(y - ref);
      worst = std::max(worst, err / (std::ldexp(std::fabs(ref), -8) + std::ldexp(S, -6) + std::ldexp(1.0, -133)));
      worst_emp = std::max(worst_emp, err / (std::ldexp(std::fabs(ref), -8) + std::ldexp(S, -12) + 1e-40));
      double r2, S2;
      gemm_ref(A, SFA, B, SFB, M, N, K, tma_m, t, n, SFB_BLOCK64, &r2, &S2);
      ctl64 = std::max(ctl64, std::fabs(y - r2) / (std::ldexp(std::fabs(r2), -8) + std::ldexp(S2, -6) + std::ldexp(1.0, -133)));
      if (M > 1) {
        gemm_ref(A, SFA, B, SFB, M, N, K, tma_m, t, n, SFA_ROW_MAJOR, &r2, &S2);
        if (std::isfinite(r2)) {
          row_major_finite = true;
          ctlrow = std::max(ctlrow, std::fabs(y - r2) / (std::ldexp(std::fabs(r2), -8) + std::ldexp(S2, -6) + std::ldexp(1.0, -133)));
        }
      }
    }
    char line[256];
    std::snprintf(line, sizeof line, " (%zu outputs; worst %.3g of the bound; empirical check %.3g, headroom %.3gx)",
                  pts.size(), worst, worst_emp, worst_emp > 0 ? 1.0 / worst_emp : 0.0);
    verdict(finite && worst <= 1.0, "gemm oracle within the bound, no NaN from SFA padding" + at + line);
    verdict(out[0] == out[1], "gemm poison twice equal (every output written, replay equal)" + at);
    verdict(get<uint8_t>(ad, A.size()) == A && get<uint8_t>(b, B.size()) == B &&
                get<float>(sfb, SFB.size()) == SFB,
            "gemm inputs unchanged" + at);
    std::vector<float> sfa_back = get<float>(sfa, SFA.size());
    verdict(std::memcmp(sfa_back.data(), SFA.data(), SFA.size() * 4) == 0, "gemm SFA unchanged" + at);
    verdict(guard_ok(ad) && guard_ok(b) && guard_ok(sfa) && guard_ok(sfb) && guard_ok(d), "gemm guards unchanged" + at);
    std::snprintf(line, sizeof line, " (worst %.3g of the bound)", ctl64);
    verdict(N > 128 ? ctl64 > 1.0 : true, "gemm control refused: SFB read with 64-row blocks" + at + line);
    if (M > 1) {
      // With few rows every row-major read lands on a NaN of SFA's padding: that reading then says NaN everywhere, and an
      // output that is finite everywhere refuses it.
      if (row_major_finite) std::snprintf(line, sizeof line, " (worst %.3g of the bound)", ctlrow);
      else std::snprintf(line, sizeof line, " (NaN at every output judged)");
      verdict(row_major_finite ? ctlrow > 1.0 : finite, "gemm control refused: SFA read row-major" + at + line);
    }
    CK(cuMemFree(ad.p)); CK(cuMemFree(sfa.p)); CK(cuMemFree(d.p));
  }
  CK(cuMemFree(b.p)); CK(cuMemFree(sfb.p));
  CK(cuModuleUnload(mod));
}

int main(int argc, char** argv) {
  bool gemm = !std::strcmp(argv[1], "gemm"), swab = !std::strcmp(argv[1], "swab");
  bool quant = !std::strcmp(argv[1], "quant"), quant_rm = !std::strcmp(argv[1], "quant_rm");
  if (argc < 7 || (!quant && !quant_rm && !gemm && !swab) || (gemm && argc < 13) || (swab && argc < 11)) {
    std::printf("usage: see the header of fp8_linear_litmus.cu\n");
    return 2;
  }
  CK(cuInit(0));
  CUdevice dev;
  CK(cuDeviceGet(&dev, 0));
  CUcontext ctx;
  CK(cuDevicePrimaryCtxRetain(&ctx, dev));
  CK(cuCtxSetCurrent(ctx));
  if (quant || quant_rm) run_quant(argc, argv, quant_rm);
  else run_gemm(argc, argv, swab);
  std::printf("%s %d failure(s)\n", failures ? "LITMUS FAIL" : "LITMUS PASS", failures);
  return failures ? 1 : 0;
}
