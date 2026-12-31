// A row of the block's logits and what the word before adds to it: one step of the chain in which the drafter of DeepSeek-V4-Flash guesses (own; sm_90 library entry v4_picked_sum_bf16). The logits have
// five rows a request and a step takes one of them, so the first term is found by a table; vLLM takes a view of its tensor and torch's sum, which rounds to 16 bits as this does.
//
//   y[t * width + e] = round(x[pick[t] * width + e] + b[t * width + e])
// A row whose pick is not one of `x_rows` rows is `b` alone: no address is made of the pick. `width` is a multiple of 2 and each buffer of numbers starts at a multiple of 4 bytes.
// Grid (rows, pieces), block 128: a row is cut into as many pieces as the grid says, one a block, so that a row of 129,280 numbers does not lie on one processor. Each number is a sum of its own, so
// every grid gives the same bytes.

static __device__ __forceinline__ unsigned int bf16_of(float x) {
    const unsigned int u = __float_as_uint(x);
    return x != x ? 0x7FC0u : (u + (0x7FFFu + (u >> 16 & 1u))) >> 16;
}

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_picked_sum(const unsigned int* __restrict__ x, const int* __restrict__ pick, const unsigned int* __restrict__ b, unsigned int* __restrict__ y, int x_rows, int width) {
    const long long t = blockIdx.x, pairs = width / 2, piece = (pairs + gridDim.y - 1) / gridDim.y;
    const long long from = blockIdx.y * piece, end = from + piece < pairs ? from + piece : pairs;
    const int p = pick[t];
    const unsigned int* row = 0 <= p && p < x_rows ? x + p * pairs : nullptr;
    for (long long i = from + threadIdx.x; i < end; i += 128) {
        const unsigned int own = row ? row[i] : 0u, more = b[t * pairs + i];
        const float low = __uint_as_float(own << 16) + __uint_as_float(more << 16);
        const float high = __uint_as_float(own & 0xFFFF0000u) + __uint_as_float(more & 0xFFFF0000u);
        y[t * pairs + i] = bf16_of(low) | bf16_of(high) << 16;
    }
}
