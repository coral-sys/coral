// The rest of the unpacked keys, and nothing behind them (own; sm_90 library entry latent_keys_d192). It is ds_mla_knope of ds_mla_fa3.cu,
// which vLLM does with PyTorch (`_concat_k_nope_k_pe`), for a step's own tables.
//
// Place t of the unpacked keys (blockIdx.x) is key t - ends[r] of request r, the last with ends[r] <= t. For a key every head's first 128 values
// of key[t] come from halves[t], where each head has 128 for its key and then `value` for its value. For a place of the request's last tile
// behind its keys, all of key[t] and of halves[t] is set to 0: the attention loads whole tiles and gives such a place the weight 0, and 0 times
// what an earlier step left there need not be 0. A block past ends[requests] writes nothing.
// Grid: (room), block 256.

typedef unsigned short bf16;
typedef long long i64;

#define NOPE 128
#define HEAD 192

extern "C" __global__ void __launch_bounds__(256)
    coral_latent_keys(bf16* halves, bf16* key, const int* __restrict__ ends, const int* __restrict__ keys, i64 requests, i64 heads, i64 value) {
    const i64 t = blockIdx.x;
    if (requests <= 0 || t >= (i64)ends[requests]) return;
    i64 lo = 0, hi = requests - 1;
    while (lo < hi) {
        const i64 mid = (lo + hi + 1) / 2;
        if ((i64)ends[mid] <= t) lo = mid; else hi = mid - 1;
    }
    uint4* k = reinterpret_cast<uint4*>(key + t * heads * HEAD);
    uint4* h = reinterpret_cast<uint4*>(halves + t * heads * (NOPE + value));
    if (t - (i64)ends[lo] < (i64)keys[lo]) {
        for (i64 i = threadIdx.x; i < heads * (NOPE / 8); i += blockDim.x) {
            const i64 head = i / (NOPE / 8), j = i % (NOPE / 8);
            k[head * (HEAD / 8) + j] = h[head * ((NOPE + value) / 8) + j];
        }
        return;
    }
    const uint4 none = make_uint4(0, 0, 0, 0);
    for (i64 i = threadIdx.x; i < heads * (HEAD / 8); i += blockDim.x) k[i] = none;
    for (i64 i = threadIdx.x; i < heads * ((NOPE + value) / 8); i += blockDim.x) h[i] = none;
}
