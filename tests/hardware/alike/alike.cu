// alike OBJECTS: whether the kernels of V4's mixing leave the same bits on four H100s that are given the same numbers. The contracts of one value on every card say so (`alike = WORLD`), and nobody proves it.
//   chains   each card runs the same launches on buffers of its own, which hold the same numbers: the embedding, its copies, the first mixing by its two builds, the mixings between two halves of a layer by every build of 1 to 512 rows, and the last. 12 rounds of
//            new numbers a size. The cards begin at other moments, their buffers lie at other places, and a second stream of each keeps the card busy with work of another length. All that a chain leaves is read back and held, byte for byte, against card 0's.
//   control  a sum whose order is free: 65,536 numbers of many sizes added to one float by atomic additions, whichever block comes first. Four cards must NOT agree on it in every round, or this program could not see a kernel that breaks the rule.
// PLANT=1: card 3 is given one other number: has to be seen. Exit 0 alike, 1 not alike, 2 the driver, 3 the control was not seen, 7 no end within 60 s.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
typedef __nv_bfloat16 b16;
constexpr int W = 4, ROUNDS = 12, VOCAB = 8192;
constexpr size_t ROW = 4096, FREE = 65536;
static std::atomic<double> since{0};
static std::atomic<const char*> stage{"open"};
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void at(const char* s) { stage = s; since = now(); }
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("FAIL cuda %s: %s (line %d, %s)\n", #x, cudaGetErrorString(e_), __LINE__, stage.load()); fflush(stdout); _exit(2); } } while (0)
#define DR(x) do { int r_ = (int)(x); if (r_) { printf("FAIL driver %s: %d (line %d, %s)\n", #x, r_, __LINE__, stage.load()); fflush(stdout); _exit(2); } } while (0)
#define EACH(n) for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (size_t)gridDim.x * blockDim.x)
__host__ __device__ static unsigned mixed(size_t i, unsigned salt) { unsigned h = (unsigned)i * 2654435761u ^ salt * 40503u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13; h *= 3266489917u; return h ^ h >> 16; }
__global__ void k_half(b16* p, size_t n, unsigned salt) { EACH(n) { const unsigned h = mixed(i, salt); p[i] = b16(((int)(h & 1023) - 512) / 512.0f * (1 << (h >> 10 & 3))); } }
__global__ void k_full(float* p, size_t n, unsigned salt, float scale) { EACH(n) { const unsigned h = mixed(i, salt); p[i] = ((int)(h & 0xfffff) - 0x80000) / 524288.0f * scale; } }
__global__ void k_words(int* p, size_t n, unsigned salt) { EACH(n) p[i] = (int)(mixed(i, salt) % VOCAB); }
// The control: every thread adds its numbers to one float as it comes.
__global__ void k_free(const float* x, size_t n, float* sum) { EACH(n) atomicAdd(sum, x[i]); }
__global__ void k_busy(unsigned us) { unsigned long long a, b; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(a)); do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(b)); while (b - a < us * 1000ull); }
struct Bar { std::atomic<int> c{0}, g{0}; void wait() { int k = g.load(); if (++c == W) { c = 0; ++g; } else while (g.load() == k) std::this_thread::yield(); } };
static Bar bar;
template <class F> static void ranks(F f) { std::vector<std::thread> t; for (int r = 0; r < W; r++) t.emplace_back([=] { CK(cudaSetDevice(r)); f(r); }); for (auto& x : t) x.join(); }

static std::string objects;
static CUfunction loaded(const char* file, const char* name, int shared) {
  CUmodule m; CUfunction f; const int r = (int)cuModuleLoad(&m, (objects + "/" + file + ".cubin").c_str()); if (r) { printf("FAIL %s: %d\n", file, r); fflush(stdout); _exit(2); }
  DR(cuModuleGetFunction(&f, m, name)); if (shared > 49152) DR(cuFuncSetAttribute(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared)); return f;
}
template <class... A> static void launch(CUfunction f, int x, int y, int z, int block, int shared, cudaStream_t s, A... a) { void* args[] = {(void*)&a...}; DR(cuLaunchKernel(f, x, y, z, block, 1, 1, shared, (CUstream)s, args, nullptr)); }
struct Kernels { CUfunction embed, copies, first, norm1, fused[2], norm8, post, project[2], norm[2], last; };
static Kernels kernels() {
  Kernels k; const char* tf = "_ZN9deep_gemm30sm90_tf32_hc_prenorm_gemm_implILj24ELj16384ELj64ELj32ELj64ELj%dELj128ELj12ELj128ELj128EEEvj14CUtensorMap_stS1_S1_Pf"; char four[200], sixteen[200]; snprintf(four, 200, tf, 4); snprintf(sixteen, 200, tf, 16);
  const char* norm = "mhc_pre_big_fuse_with_norm_tilelang_kernel";
  k.embed = loaded("embed_gather_bf16", "coral_embed_gather", 0); k.copies = loaded("v4_copies_bf16", "coral_v4_copies", 0);
  k.first = loaded("hc_prenorm_bf16_h4096_t4", "hc_prenorm_gemm_tilelang_kernel", 640); k.norm1 = loaded("mhc_pre_norm_bf16_h4096_s1", norm, 29040);
  k.fused[0] = loaded("mhc_fused_bf16_h4096_t2", "mhc_fused_tilelang_kernel", 80); k.fused[1] = loaded("mhc_fused_bf16_h4096_t6", "mhc_fused_tilelang_kernel", 112); k.norm8 = loaded("mhc_pre_norm_bf16_h4096_s8", norm, 29040);
  k.post = loaded("mhc_post_bf16_h4096", "mhc_post_tilelang_kernel", 10240);
  k.project[0] = loaded("hc_tf32_bf16_h4096_s4", four, 204992); k.project[1] = loaded("hc_tf32_bf16_h4096_s16", sixteen, 204992);
  k.norm[0] = loaded("mhc_pre_norm_bf16_h4096_s4", norm, 29040); k.norm[1] = loaded("mhc_pre_norm_bf16_h4096_s16", norm, 29040); k.last = loaded("hc_head_bf16_h4096", "hc_head_fuse_tilelang_kernel", 16400);
  return k;
}
static CUtensorMap map(CUtensorMapDataType type, int rank, void* p, const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box) {
  alignas(64) CUtensorMap m; const cuuint32_t each[3] = {1, 1, 1};
  DR(cuTensorMapEncodeTiled(&m, type, rank, p, dims, strides, box, each, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)); return m;
}
// What one mixing leaves: the weights of the next one and the normed row.
struct Made { float *comb, *post; b16* row; };
static Made made(size_t n) { Made m; CK(cudaMalloc(&m.comb, n * 64)); CK(cudaMalloc(&m.post, n * 16)); CK(cudaMalloc(&m.row, n * ROW * 2)); return m; }
struct Fixed { float *matrix, *base, *scale; b16 *norm, *table; };
struct Room { float *sums, *squares; };
// The weights and the normed row from the copies, by `parts` parts of the width.
static void finish(CUfunction f, const Fixed& w, const Room& t, const Made& to, b16* copies, int n, cudaStream_t s) { launch(f, n, 1, 1, 96, 29040, s, to.comb, t.sums, t.squares, w.base, w.scale, to.row, w.norm, to.post, copies, n); }
static void in_few(const Kernels& k, const Fixed& w, const Room& t, const Made& to, b16* copies, int n, cudaStream_t s) { launch(k.first, n, 6, 1, 1024, 640, s, w.matrix, t.sums, t.squares, copies, n); finish(k.norm1, w, t, to, copies, n, s); }
static void in_many(const Kernels& k, const Fixed& w, const Room& t, const Made& to, b16* copies, int n, bool big, cudaStream_t s) {
  const cuuint64_t parts = big ? 16 : 4, rows = n; alignas(64) CUtensorMap A, B, D;
  { const cuuint64_t d[] = {16384, rows}, t_[] = {32768}; const cuuint32_t b[] = {64, 64}; A = map(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, copies, d, t_, b); }
  { const cuuint64_t d[] = {16384, 24}, t_[] = {65536}; const cuuint32_t b[] = {32, 32}; B = map(CU_TENSOR_MAP_DATA_TYPE_TFLOAT32, 2, w.matrix, d, t_, b); }
  { const cuuint64_t d[] = {24, rows, parts}, t_[] = {96, 96 * rows}; const cuuint32_t b[] = {32, 64, 1}; D = map(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 3, t.sums, d, t_, b); }
  unsigned m = n; void* q = t.squares; void* args[] = {&m, &A, &B, &D, &q}; DR(cuLaunchKernel(k.project[big], (n + 63) / 64 * (int)parts, 1, 1, 256, 1, 1, 204992, (CUstream)s, args, nullptr));
  finish(k.norm[big], w, t, to, copies, n, s);
}
// One value that a chain leaves: its name, its bytes on the card and on the host.
struct Left { const char* name; void* at; size_t bytes; std::vector<char> host; };

int main(int argc, char** argv) {
  setvbuf(stdout, 0, _IOLBF, 0); if (argc != 2) { printf("alike OBJECTS\n"); return 2; } objects = argv[1]; const bool plant = getenv("PLANT") != 0;
  at("open"); std::thread([] { for (;;) { usleep(200000); if (now() - since > 60) { printf("FAIL no end within 60 s: %s\n", stage.load()); fflush(stdout); _exit(7); } } }).detach();
  int cards = 0; CK(cudaGetDeviceCount(&cards)); if (cards != W) { printf("FAIL %d cards for 4\n", cards); return 2; }
  static Kernels K[W]; static cudaStream_t S[W], other[W]; ranks([](int r) { void* x; CK(cudaMalloc(&x, 64)); K[r] = kernels(); CK(cudaStreamCreate(&S[r])); CK(cudaStreamCreate(&other[r])); });
  static std::vector<Left> left[W]; static std::atomic<long> unlike{0}; static float free_sum[W]; static unsigned bits[W]; int parted = 0; long values = 0, still = 0; std::vector<std::vector<char>> before;
  for (int n : {1, 8, 32, 48, 192, 512}) { before.clear();
    ranks([&, n](int r) { auto s = S[r]; const Kernels& k = K[r]; const size_t N = n;
      // Each card's buffers lie elsewhere.
      void* away; CK(cudaMalloc(&away, (size_t)(r * 37 + 1) << 20)); Fixed w; CK(cudaMalloc(&w.matrix, 1572864)); CK(cudaMalloc(&w.base, 96)); CK(cudaMalloc(&w.scale, 12)); CK(cudaMalloc(&w.norm, ROW * 2)); CK(cudaMalloc(&w.table, VOCAB * ROW * 2));
      Room t; CK(cudaMalloc(&t.sums, N * 96 * 16)); CK(cudaMalloc(&t.squares, N * 4 * 16)); int* word; b16 *row, *copies, *half, *kept, *after[4], *last; float *old_comb, *old_post, *loose, *loose_sum; unsigned* err;
      CK(cudaMalloc(&word, N * 4)); CK(cudaMalloc(&err, 4)); CK(cudaMalloc(&row, N * ROW * 2)); CK(cudaMalloc(&copies, N * ROW * 8)); CK(cudaMalloc(&half, N * ROW * 2)); CK(cudaMalloc(&kept, N * ROW * 8)); for (auto& a : after) CK(cudaMalloc(&a, N * ROW * 8)); CK(cudaMalloc(&last, N * ROW * 2));
      CK(cudaMalloc(&old_comb, N * 64)); CK(cudaMalloc(&old_post, N * 16)); CK(cudaMalloc(&loose, FREE * 4)); CK(cudaMalloc(&loose_sum, 4));
      Made m[7]; for (auto& x : m) x = made(N); auto& out = left[r]; out.clear(); auto leaves = [&](const char* name, void* p, size_t b) { out.push_back({name, p, b, std::vector<char>(b)}); }; auto mix = [&](const char* name, const Made& x) { leaves(name, x.comb, N * 64); leaves(name, x.post, N * 16); leaves(name, x.row, N * ROW * 2); };
      leaves("embedding", row, N * ROW * 2); leaves("copies", copies, N * ROW * 8); mix("in, few", m[0]); mix("in, 4 parts", m[1]); mix("in, 16 parts", m[2]);
      if (n <= 32) { leaves("fused by 2", after[0], N * ROW * 8); mix("fused by 2", m[3]); leaves("fused by 6", after[1], N * ROW * 8); mix("fused by 6", m[4]); }
      leaves("out", after[2], N * ROW * 8); mix("out and in, 4 parts", m[5]); leaves("out again", after[3], N * ROW * 8); mix("out and in, 16 parts", m[6]); leaves("last", last, N * ROW * 2);
      for (int q = 0; q < ROUNDS; q++) { const unsigned salt = 100 * n + q; if (r == 0) at("chains");
        k_full<<<64, 256, 0, s>>>(w.matrix, 393216, salt + 1, 0.02f); k_full<<<1, 24, 0, s>>>(w.base, 24, salt + 2, 1.0f); k_full<<<1, 3, 0, s>>>(w.scale, 3, salt + 3, 0.5f); k_half<<<16, 256, 0, s>>>(w.norm, ROW, salt + 4); k_half<<<256, 256, 0, s>>>(w.table, VOCAB * ROW, salt + 5);
        k_words<<<4, 256, 0, s>>>(word, N, salt + 6); k_half<<<256, 256, 0, s>>>(half, N * ROW, salt + 7); k_half<<<256, 256, 0, s>>>(kept, N * ROW * 4, salt + 8); k_full<<<16, 256, 0, s>>>(old_comb, N * 16, salt + 9, 0.5f); k_full<<<16, 256, 0, s>>>(old_post, N * 4, salt + 10, 0.5f);
        k_full<<<64, 256, 0, s>>>(loose, FREE, salt + 11, 1000.0f); CK(cudaMemsetAsync(loose_sum, 0, 4, s)); CK(cudaMemsetAsync(err, 0, 4, s)); for (auto& x : out) CK(cudaMemsetAsync(x.at, 0xff, x.bytes, s));
        if (plant && r == 3) { static const b16 odd = b16(3.0f); CK(cudaMemcpyAsync(half + N * ROW - 5, &odd, 2, cudaMemcpyHostToDevice, s)); }
        CK(cudaStreamSynchronize(s)); bar.wait();
        // Beside the chain each card has other work, and begins later than the one before.
        for (int b = 0; b < 40; b++) k_busy<<<8 + 24 * ((r + q) % W), 64, 0, other[r]>>>(20 + 13 * ((r * 3 + b + q) % 7)); k_busy<<<1, 1, 0, s>>>(((r * 5 + q) % W) * 60);
        { long long rows = n, width = ROW, vocab = VOCAB; launch(k.embed, n, 1, 1, 256, 0, s, word, w.table, row, err, rows, width, vocab); } { int width = ROW, count = 4; launch(k.copies, n, 1, 1, 128, 0, s, row, copies, width, count); }
        in_few(k, w, t, m[0], copies, n, s); in_many(k, w, t, m[1], copies, n, false, s); in_many(k, w, t, m[2], copies, n, true, s);
        if (n <= 32) for (int b = 0; b < 2; b++) { int eight = 8; launch(k.fused[b], n, b ? 4 : 12, 8, 128, b ? 112 : 80, s, old_comb, old_post, kept, after[b], t.squares, w.matrix, half, t.sums, n, eight); finish(k.norm8, w, t, m[3 + b], after[b], n, s); }
        for (int b = 0; b < 2; b++) { launch(k.post, n, 1, 1, 128, 10240, s, old_comb, kept, old_post, half, after[2 + b], n); in_many(k, w, t, m[5 + b], after[2 + b], n, b == 1, s); }
        launch(k.last, n, 1, 1, 128, 16400, s, w.matrix, w.base, w.scale, last, kept, n);
        k_free<<<256, 256, 0, s>>>(loose, FREE, loose_sum);
        for (auto& x : out) CK(cudaMemcpyAsync(x.host.data(), x.at, x.bytes, cudaMemcpyDeviceToHost, s)); CK(cudaMemcpyAsync(&free_sum[r], loose_sum, 4, cudaMemcpyDeviceToHost, s)); unsigned outside = 0; CK(cudaMemcpyAsync(&outside, err, 4, cudaMemcpyDeviceToHost, s)); CK(cudaStreamSynchronize(s)); CK(cudaStreamSynchronize(other[r]));
        if (outside) { printf("FAIL the embedding saw a word outside of its table\n"); fflush(stdout); _exit(2); } bar.wait();
        if (r == 0) {
          for (size_t v = 0; v < out.size(); v++) { values++;
            for (int c = 1; c < W; c++) if (memcmp(left[0][v].host.data(), left[c][v].host.data(), out[v].bytes)) { size_t i = 0; while (left[0][v].host[i] == left[c][v].host[i]) i++; if (unlike++ < 12) printf("UNLIKE %s, %d rows, round %d: card %d from byte %zu of %zu on\n", out[v].name, n, q, c, i, out[v].bytes); }
            // What nobody wrote is all ones, on every card alike; and a round's numbers are not those of the round before.
            const auto& h = left[0][v].host; size_t ones = 0; for (char b : h) ones += b == (char)0xff; if (ones == h.size() || (q && before[v] == h)) { still++; printf("UNWRITTEN %s, %d rows, round %d\n", out[v].name, n, q); }
            if (q) before[v] = h; else before.push_back(h); }
          for (int c = 0; c < W; c++) memcpy(&bits[c], &free_sum[c], 4); parted += !(bits[0] == bits[1] && bits[1] == bits[2] && bits[2] == bits[3]); }
        bar.wait(); }
      for (auto& x : m) { CK(cudaFree(x.comb)); CK(cudaFree(x.post)); CK(cudaFree(x.row)); } for (void* x : {away, (void*)w.matrix, (void*)w.base, (void*)w.scale, (void*)w.norm, (void*)w.table, (void*)t.sums, (void*)t.squares, (void*)word, (void*)err, (void*)row, (void*)copies, (void*)half, (void*)kept, (void*)after[0], (void*)after[1], (void*)after[2], (void*)after[3], (void*)last, (void*)old_comb, (void*)old_post, (void*)loose, (void*)loose_sum}) CK(cudaFree(x)); });
    printf("SIZE %d rows: %ld values held against card 0's so far, %ld unlike; free sums that parted: %d\n", n, values, unlike.load(), parted); if (plant && unlike) break; }
  if (unlike) { printf("ALIKE: NO: %ld of %ld values on some card are other bits\n", unlike.load(), values); fflush(stdout); _exit(1); }
  if (still) { printf("ALIKE: NOT ASKED: %ld values were not written\n", still); fflush(stdout); _exit(2); }
  if (!parted) { printf("ALIKE: NOT ASKED: the sum in a free order never parted, so nothing here could be seen\n"); fflush(stdout); _exit(3); }
  printf("ALIKE: YES: %ld values the same bits on four cards, %d rounds at 6 sizes; the sum in a free order parted in %d of %d rounds\n", values, ROUNDS, parted, 6 * ROUNDS); fflush(stdout); _exit(0);
}
