// A row's nine expert picks on each of two GPUs (own; sm_90 library entry moe_pick9_clamp_e256_k8). This kernel is this
// project's and not vLLM's. The router runs on one GPU of two, and its picks reach both as copied bytes. vLLM's expert
// kernels form an address from every pick, so a launch on each GPU has to write picks that name an expert whatever came
// over. That is what this one is for. Per row r:
//   picks[r][j] = min(max(ids[r][j], 0), 255)    for the router's j = 0..7: a number of 0 to 255 comes out as it is
//   picks[r][8] = 256                            the shared expert
// Every row of the grid is written whole, live or not. Nothing is asked of ids: 0 <= picks <= 256 for any 32 bits read.
// The picks' weights are no business of this kernel.
// A number out of range means a faulty copy or a faulty GPU: the clamp keeps the address inside the weights, and does
// not make the answer right.
// Grid: (rows), block 32: each of the first nine lanes writes one pick.

typedef long long i64;

#ifndef CORAL_TOP_K
#define CORAL_TOP_K 8
#endif
#ifndef CORAL_EXPERTS
#define CORAL_EXPERTS 256
#endif

extern "C" __global__ void __launch_bounds__(32)
    coral_moe_pick_clamp(const int* __restrict__ ids, int* __restrict__ picks, i64 rows) {
    const i64 r = blockIdx.x;
    const int t = threadIdx.x;
    if (r >= rows) return;
    const i64 row = r * (CORAL_TOP_K + 1);
    if (t < CORAL_TOP_K) {
        const int id = ids[r * CORAL_TOP_K + t];
        picks[row + t] = id < 0 ? 0 : id < CORAL_EXPERTS ? id : CORAL_EXPERTS - 1;
    } else if (t == CORAL_TOP_K) {
        picks[row + t] = CORAL_EXPERTS;
    }
}
