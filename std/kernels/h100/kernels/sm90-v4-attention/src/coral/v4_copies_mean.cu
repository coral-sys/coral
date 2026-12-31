// The mean of a row's copies behind three layers, one behind the other in one row: what the drafter of DeepSeek-V4-Flash starts from (own; sm_90 library entry v4_copies_mean_bf16). vLLM takes
// torch's mean of each layer's result and joins the three, six launches; the numbers are the same: the sum of the copies in 32 bits, over their number, rounded once to 16.
//
//   means[(t * 3 + l) * width + e] = round((x_l[(t * count + 0) * width + e] + .. + x_l[(t * count + count - 1) * width + e]) / count)
// `width` is a multiple of 2 and each buffer starts at a multiple of 4 bytes: two numbers go at once.
// Grid (rows, 3), block 128.

static __device__ __forceinline__ unsigned int bf16_of(float x) {
    const unsigned int u = __float_as_uint(x);
    return x != x ? 0x7FC0u : (u + (0x7FFFu + (u >> 16 & 1u))) >> 16;
}

extern "C" __global__ void __launch_bounds__(128)
    coral_v4_copies_mean(const unsigned int* __restrict__ x0, const unsigned int* __restrict__ x1, const unsigned int* __restrict__ x2, unsigned int* __restrict__ means, int width, int count) {
    const int layer = blockIdx.y, pairs = width / 2;
    const long long t = blockIdx.x;
    const unsigned int* from = (layer == 0 ? x0 : layer == 1 ? x1 : x2) + t * count * pairs;
    unsigned int* to = means + (t * 3 + layer) * pairs;
    for (int i = threadIdx.x; i < pairs; i += 128) {
        float low = 0.0f, high = 0.0f;
        for (int c = 0; c < count; c++) {
            const unsigned int two = from[(long long)c * pairs + i];
            low += __uint_as_float(two << 16);
            high += __uint_as_float(two & 0xFFFF0000u);
        }
        to[i] = bf16_of(low / count) | bf16_of(high / count) << 16;
    }
}
