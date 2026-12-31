// Which form of the latent attention each request of a step goes by (own; sm_90 library entry latent_sides_t128). vLLM sends a
// request with more than 512 new tokens to its compute friendly form (`reorder_batch_threshold` in
// vllm/v1/attention/backends/mla/flashattn_mla.py), which multiplies the cached latents out to keys and values first, and all others to
// the form that attends to the latents themselves. vLLM decides it on the host; here the numbers are on the card already.
//
// Request r has starts[r + 1] - starts[r] rows and lens[r] keys. In their order, a request with more than `over` rows is unpacked as long as its keys,
// in whole tiles of TILE, fit behind those before it into `room`; one that does not fit stays packed, and a later one may still fit. Written:
//   packed[r], unpacked[r]   its rows in the one attention and in the other: one of the two is 0
//   ends[r]                  where its keys begin in the unpacked ones, a multiple of TILE; ends[requests] where the last tile ends
//   keys[r]                  its keys there, 0 of a packed request. No tile has keys of two requests
//   filled[0]                ends[requests]: what vLLM's experts' product takes as its padded entries
//   order[i]                 i for a key, `room` for a place without one, which that product leaves out; for all i < room
//   expert[b]                0 for each tile of `room`: its one matrix
//   weight[i]                1 for all i < room: the build of that product with one choice a row multiplies by it
// Grid: (1 + room / 256), block 256: block 0 writes the lists of the requests, each other one 256 places. `room` is a multiple of 256.

typedef long long i64;

#ifndef CORAL_TILE
#define CORAL_TILE 128
#endif

extern "C" __global__ void __launch_bounds__(256)
    coral_latent_sides(const int* __restrict__ starts, const int* __restrict__ lens, int* __restrict__ packed, int* __restrict__ unpacked,
                       int* __restrict__ ends, int* __restrict__ keys, int* __restrict__ filled, int* __restrict__ order,
                       int* __restrict__ expert, float* __restrict__ weight, i64 requests, i64 over, i64 room) {
    const int t = threadIdx.x;
    const bool lists = blockIdx.x == 0;
    const i64 place = (i64)(blockIdx.x - 1) * 256 + t;
    // Each thread goes through the requests for itself: 32 at the most in a served step. Thread r of block 0 writes what is request r's.
    i64 used = 0;
    bool key = false;
    for (i64 r = 0; r < requests; r++) {
        const int rows = starts[r + 1] - starts[r];
        const i64 whole = ((i64)lens[r] + CORAL_TILE - 1) / CORAL_TILE * CORAL_TILE;
        const bool goes = rows > over && used + whole <= room;
        if (lists && r % 256 == t) {
            packed[r] = goes ? 0 : rows;
            unpacked[r] = goes ? rows : 0;
            ends[r] = (int)used;
            keys[r] = goes ? lens[r] : 0;
        }
        if (goes) {
            if (!lists && place >= used && place < used + lens[r]) key = true;
            used += whole;
        }
    }
    if (lists) {
        if (t == 0) {
            ends[requests] = (int)used;
            filled[0] = (int)used;
        }
        return;
    }
    if (place >= room) return;
    order[place] = key ? (int)place : (int)room;
    weight[place] = 1.f;
    if (place % CORAL_TILE == 0) expert[place / CORAL_TILE] = 0;
}
