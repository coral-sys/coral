// The device sampler kernel (sample.cuh, beside this file) on rows a live engine read back, against a CPU
// sampler's token for each row. Input: a dump, which no program in this tree writes, one record per row:
// ten little-endian i64 (step, sampled, batch, slot, pos, key, temperature in thousandths, the step's token, the CPU
// sampler's token, vocab), then vocab fp32 logits. Rows of one step run as the lanes of one kernel launch pair. Prints
// one line per (kind, batch) with rows, kernel-vs-CPU mismatches, kernel-vs-step mismatches and the median microseconds
// of a launch pair at that lane count (over the steps, each the mean of 20 replays), then PASS or FAIL.
//
//   nvcc -O3 -arch=sm_90 -o sample_dump sample_dump.cu && ./sample_dump DUMP
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>
typedef long long i64;
typedef unsigned long long u64;
#define TAG u64 tag_id, u64 tag_decl, u64 tag_launch, u64 tag_parts
#include "sample.cuh"  // beside this file

struct Rec {
    i64 h[10];
    std::vector<float> x;
};

struct Tally {
    i64 rows = 0, vs_cpu = 0, vs_step = 0;
    std::vector<float> us;
};

#define CK(e)                                                                         \
    do {                                                                              \
        cudaError_t r_ = (e);                                                         \
        if (r_ != cudaSuccess) {                                                      \
            fprintf(stderr, "cuda %s: %s\n", #e, cudaGetErrorString(r_));             \
            return 2;                                                                 \
        }                                                                             \
    } while (0)

static int run_step(const std::vector<Rec>& g, std::map<std::pair<i64, i64>, Tally>& out) {
    const i64 lanes = (i64)g.size(), vocab = g[0].h[9], parts = 256;
    std::vector<float> lg(lanes * vocab);
    std::vector<i64> params(2 * lanes);
    for (i64 l = 0; l < lanes; l++) {
        std::copy(g[l].x.begin(), g[l].x.end(), lg.begin() + l * vocab);
        params[2 * l] = g[l].h[5];
        params[2 * l + 1] = g[l].h[6];
    }
    float* dl; i64* dp; longlong2* dpart; i64* dst;
    CK(cudaMalloc(&dl, lg.size() * 4)); CK(cudaMalloc(&dp, params.size() * 8));
    CK(cudaMalloc(&dpart, lanes * parts * 16)); CK(cudaMalloc(&dst, 2 * lanes * 8));
    CK(cudaMemcpy(dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dp, params.data(), params.size() * 8, cudaMemcpyHostToDevice));
    sample_part<<<dim3(parts, lanes), 256>>>(0, 0, 0, 0, dl, vocab, dp, dpart);
    sample_pick<<<dim3(1, lanes), 32>>>(0, 0, 0, 0, dpart, parts, dst);
    std::vector<i64> st(2 * lanes);
    CK(cudaMemcpy(st.data(), dst, st.size() * 8, cudaMemcpyDeviceToHost));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int r = 0; r < 20; r++) {
        sample_part<<<dim3(parts, lanes), 256>>>(0, 0, 0, 0, dl, vocab, dp, dpart);
        sample_pick<<<dim3(1, lanes), 32>>>(0, 0, 0, 0, dpart, parts, dst);
    }
    CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
    float ms; CK(cudaEventElapsedTime(&ms, a, b));
    Tally& t = out[{g[0].h[1], g[0].h[2]}];
    t.us.push_back(ms * 1000.0f / 20.0f);
    for (i64 l = 0; l < lanes; l++) {
        t.rows++;
        const i64 k = st[2 * l];
        if (k != g[l].h[8]) {
            t.vs_cpu++;
            fprintf(stderr, "MISMATCH step %lld slot %lld pos %lld temp %lld: kernel %lld cpu %lld step %lld\n",
                    g[l].h[0], g[l].h[3], g[l].h[4], g[l].h[6], k, g[l].h[8], g[l].h[7]);
        }
        if (k != g[l].h[7]) t.vs_step++;
    }
    cudaFree(dl); cudaFree(dp); cudaFree(dpart); cudaFree(dst);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: sample_dump DUMP\n"); return 2; }
    FILE* f = fopen(argv[1], "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[1]); return 2; }
    std::map<std::pair<i64, i64>, Tally> out;
    std::vector<Rec> g;
    for (;;) {
        Rec r;
        if (fread(r.h, 8, 10, f) != 10) break;
        if (r.h[9] <= 0 || r.h[9] > (1 << 24)) { fprintf(stderr, "bad record (vocab %lld)\n", r.h[9]); return 2; }
        r.x.resize(r.h[9]);
        if (fread(r.x.data(), 4, r.h[9], f) != (size_t)r.h[9]) { fprintf(stderr, "short record\n"); return 2; }
        if (!g.empty() && g[0].h[0] != r.h[0]) {
            if (int e = run_step(g, out)) return e;
            g.clear();
        }
        g.push_back(std::move(r));
    }
    if (!g.empty()) if (int e = run_step(g, out)) return e;
    fclose(f);
    bool ok = !out.empty();
    for (auto& [k, t] : out) {
        std::sort(t.us.begin(), t.us.end());
        printf("KERNEL mode=%s c=%lld rows=%lld mismatches_vs_cpu=%lld mismatches_vs_step=%lld pair_us_p50=%.1f\n",
               k.first ? "sampled" : "greedy", k.second, t.rows, t.vs_cpu, t.vs_step, t.us[t.us.size() / 2]);
        ok = ok && t.vs_cpu == 0;
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
