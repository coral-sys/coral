// The cached latents of the requests that are unpacked, side by side (own; sm_90 library entry latent_gather_p16). It is ds_mla_kgather of
// ds_mla_fa3.cu for a step's own tables: it is given where each request's rows and keys end, and reads no key past them.
//
// Place t of the unpacked keys (blockIdx.x) is key t - ends[r] of request r, the last with ends[r] <= t: slot (t - ends[r]) % 16 of page
// table[r * table_row + (t - ends[r]) / 16], pages `stride` values apart, of `cache`, this layer's part of each. Its 512 latent values go to
// latent[t], its 64 turned ones to every head's values 128 to 191 of key[t]. A place behind a request's last key gets nothing, nor one past
// ends[requests] or of a request without rows in the step.
// Grid: (room), block 128.

#include <stdint.h>

typedef unsigned short bf16;
typedef long long i64;

#define CELL 576
#define LATENT 512
#define NOPE 128
#define ROPE 64
#define PAGE 16

extern "C" __global__ void __launch_bounds__(128)
    coral_latent_gather(const bf16* cache, const int* __restrict__ table, const int* __restrict__ starts, const int* __restrict__ lens,
                        const int* __restrict__ ends, bf16* latent, bf16* key, i64 requests, i64 table_row, i64 stride, i64 heads) {
    const i64 t = blockIdx.x;
    if (requests <= 0 || t >= (i64)ends[requests]) return;
    // The last request whose keys begin at or before t; a packed one has none, so it begins where the next does and is passed over.
    i64 lo = 0, hi = requests - 1;
    while (lo < hi) {
        const i64 mid = (lo + hi + 1) / 2;
        if ((i64)ends[mid] <= t) lo = mid; else hi = mid - 1;
    }
    const i64 at = t - (i64)ends[lo];
    if (starts[lo + 1] <= starts[lo] || at >= (i64)lens[lo]) return;
    const i64 page = (i64)table[lo * table_row + at / PAGE];
    const uint4* from = reinterpret_cast<const uint4*>(cache + page * stride + (at % PAGE) * CELL);
    uint4* to = reinterpret_cast<uint4*>(latent + t * LATENT);
    for (int i = threadIdx.x; i < LATENT / 8; i += blockDim.x) to[i] = from[i];
    for (i64 i = threadIdx.x; i < heads * (ROPE / 8); i += blockDim.x) {
        const i64 h = i / (ROPE / 8), j = i % (ROPE / 8);
        reinterpret_cast<uint4*>(key + (t * heads + h) * (NOPE + ROPE) + NOPE)[j] = from[LATENT / 8 + j];
    }
}
