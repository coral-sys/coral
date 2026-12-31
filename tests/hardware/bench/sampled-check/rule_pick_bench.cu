// Timing of the rule pick (std/kernels/h100/images/rule_pick.cuh: rule_pick_top, rule_pick_mass, rule_pick_select)
// at 1, 16 and 32 rows of 262,208 logits, beside the temperature-only sampler of sample.cuh on the same rows. It is no
// check of the rule pick: only its greedy and temperature-only picks are compared with sample.cuh's.
//
//   nvcc -O3 -arch=sm_90a -o rule_pick_bench rule_pick_bench.cu && ./rule_pick_bench [zipf|uniform|dump FILE]
//
// Rows: "zipf" (default; logit = 25 - 4 ln(1 + rank) over a random permutation, plus noise: a peaked row), "uniform"
// (uniform over 40 units: the dense worst case) or "dump FILE" (the first 32 records of a dump as sample_dump.cu reads it:
// 10 i64 header words, then 262,208 fp32 logits). Settings per mode: greedy (temperature 0), temperature-only
// (0.7), top-p (0.7, 0.9), top-k (0.7, 50) and min-p (0.7, 0.1). Each line: the median of 30 timed launch sequences.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
typedef long long i64;
typedef unsigned long long u64;
#define TAG u64 tag_id, u64 tag_decl, u64 tag_launch, u64 tag_parts
#include "sample.cuh"
#include "../../../../std/kernels/h100/images/rule_pick.cuh"

static u64 h_mix64(u64 z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

// The parts of a row, the grid's x of a launch: more for fewer rows, from 32 to 256.
static i64 parts_of(i64 rows) { return std::max<i64>(32, std::min<i64>(256, 2048 / rows)); }
// The scratch bytes of a launch, as rule_pick.cuh lays them out.
static i64 scratch_of(i64 rows, i64 vocab) { return rows * (128 + parts_of(rows) * 64 + 3072 + 4 * vocab); }

int main(int argc, char** argv) {
    const i64 V = 262208;
    const int maxB = 32;
    const std::string kind = argc > 1 ? argv[1] : "zipf";
    std::vector<float> lg((size_t)maxB * V);
    if (kind == "dump") {
        if (argc < 3) { printf("dump needs a file\n"); return 2; }
        FILE* f = fopen(argv[2], "rb");
        if (!f) { printf("cannot open %s\n", argv[2]); return 2; }
        for (int r = 0; r < maxB; r++) {
            long long h[10];
            if (fread(h, 8, 10, f) != 10 || h[9] != V) { printf("bad dump record %d\n", r); return 2; }
            if (fread(&lg[(size_t)r * V], 4, V, f) != (size_t)V) { printf("short dump record %d\n", r); return 2; }
        }
        fclose(f);
    } else {
        for (int r = 0; r < maxB; r++) {
            std::vector<u64> perm(V);
            for (i64 i = 0; i < V; i++) perm[i] = (h_mix64(1000003ull * r + i) << 20) | (u64)i;
            if (kind == "zipf") std::sort(perm.begin(), perm.end());
            for (i64 k = 0; k < V; k++) {
                const i64 i = kind == "zipf" ? (i64)(perm[k] & ((1ull << 20) - 1)) : k;
                const float u = (float)(h_mix64(0x5eed + 977ull * r + i) >> 40) / 16777216.0f;
                lg[(size_t)r * V + i] = kind == "zipf" ? 25.0f - 4.0f * logf(1.0f + (float)k) + (u - 0.5f) * 0.1f
                                                       : (u - 0.5f) * 40.0f;
            }
        }
    }
    struct Mode { const char* name; i64 temp, topk, topp, minp; };
    const Mode modes[] = {{"greedy", 0, 0, 1000, 0}, {"temp-only", 700, 0, 1000, 0}, {"top-p", 700, 0, 900, 0},
                          {"top-k", 700, 50, 1000, 0}, {"min-p", 700, 0, 1000, 100}};
    float* dl;
    u64 *dsw, *ddig;
    unsigned* dmask;
    unsigned char* dscr;
    i64 *dst, *dparams;
    longlong2* dpart;
    cudaMalloc(&dl, lg.size() * 4);
    cudaMalloc(&dsw, maxB * 6 * 8);
    cudaMalloc(&ddig, maxB * 8);
    cudaMalloc(&dmask, 4);
    cudaMalloc(&dscr, scratch_of(1, V) * maxB);  // at least scratch_of(B, V) for every B <= maxB
    cudaMalloc(&dst, maxB * 16);
    cudaMalloc(&dparams, maxB * 16);
    cudaMalloc(&dpart, maxB * 64 * 16);
    cudaMemcpy(dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
    for (const Mode& m : modes) {
        std::vector<u64> sw(maxB * 6);
        std::vector<i64> params(maxB * 2);
        for (int r = 0; r < maxB; r++) {
            const u64 key = h_mix64(7919 + r);
            const u64 w[6] = {key, (u64)m.temp, (u64)m.topk, (u64)m.topp, (u64)m.minp, 0};
            memcpy(&sw[r * 6], w, sizeof w);
            params[2 * r] = (i64)key;
            params[2 * r + 1] = m.temp;
        }
        cudaMemcpy(dsw, sw.data(), sw.size() * 8, cudaMemcpyHostToDevice);
        cudaMemcpy(dparams, params.data(), params.size() * 8, cudaMemcpyHostToDevice);
        for (int B : {1, 16, 32}) {
            cudaStream_t st_;
            cudaStreamCreateWithFlags(&st_, cudaStreamNonBlocking);
            const dim3 g((unsigned)parts_of(B), B), g2(64, B), g1(1, B);
            // fp32 logits, no fed rows: the bf16 logits, prompt tokens, lengths and output null, max_ctx 0.
            auto rule = [&]() {
                rule_pick_top<<<g, 256, 0, st_>>>(0, 0, 0, 0, dl, V, dsw, 6, dmask, 1, dscr, dst, ddig, nullptr, nullptr,
                                          nullptr, nullptr, 0);
                rule_pick_mass<<<g, 256, 0, st_>>>(0, 0, 0, 0, dl, V, dsw, 6, dmask, 1, dscr, dst, ddig, nullptr, nullptr,
                                           nullptr, nullptr, 0);
                rule_pick_select<<<g, 256, 0, st_>>>(0, 0, 0, 0, dl, V, dsw, 6, dmask, 1, dscr, dst, ddig, nullptr, nullptr,
                                             nullptr, nullptr, 0);
            };
            auto old = [&]() {
                sample_part<<<g2, 256, 0, st_>>>(0, 0, 0, 0, dl, V, dparams, dpart);
                sample_pick<<<g1, 32, 0, st_>>>(0, 0, 0, 0, dpart, 64, dst);
            };
            auto time = [&](auto f) {
                cudaEvent_t a, b;
                cudaEventCreate(&a);
                cudaEventCreate(&b);
                std::vector<float> ts;
                for (int k = 0; k < 33; k++) {
                    cudaEventRecord(a, st_);
                    f();
                    cudaEventRecord(b, st_);
                    cudaEventSynchronize(b);
                    float ms;
                    cudaEventElapsedTime(&ms, a, b);
                    if (k >= 3) ts.push_back(ms * 1000.0f);
                }
                std::sort(ts.begin(), ts.end());
                return ts[ts.size() / 2];
            };
            // The same launches captured once and replayed as a graph (how the served step runs them).
            auto graphed = [&](auto f) {
                cudaGraph_t gr;
                cudaGraphExec_t ex;
                cudaStreamBeginCapture(st_, cudaStreamCaptureModeGlobal);
                f();
                cudaStreamEndCapture(st_, &gr);
                cudaGraphInstantiate(&ex, gr, 0);
                const float t = time([&]() { cudaGraphLaunch(ex, st_); });
                cudaGraphExecDestroy(ex);
                cudaGraphDestroy(gr);
                return t;
            };
            const float tr = time(rule), trg = graphed(rule);
            std::vector<i64> st(2 * B), st2(2 * B);
            cudaMemcpy(st.data(), dst, 16 * B, cudaMemcpyDeviceToHost);
            cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { printf("cuda: %s\n", cudaGetErrorString(e)); return 2; }
            const bool cmp = m.topk <= 0 && m.topp >= 1000 && m.minp <= 0;
            if (cmp) {
                const float to = time(old), tog = graphed(old);
                cudaMemcpy(st2.data(), dst, 16 * B, cudaMemcpyDeviceToHost);
                int mism = 0;
                for (int r = 0; r < B; r++) mism += st[2 * r] != st2[2 * r];
                printf("%s %-9s B=%2d rule_pick_us=%.1f sample_cuh_us=%.1f graph: rule_pick_us=%.1f sample_cuh_us=%.1f "
                       "picks_differ=%d/%d\n", kind.c_str(), m.name, B, tr, to, trg, tog, mism, B);
            } else {
                printf("%s %-9s B=%2d rule_pick_us=%.1f graph: rule_pick_us=%.1f\n", kind.c_str(), m.name, B, tr, trg);
            }
        }
    }
    return 0;
}
