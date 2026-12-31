// The sum of a row and another, or of each row and one that is the same for all, as a bias is (own; sm_90 library entry add_rows_bf16).
// PyTorch adds a bias inside its product (cuBLASLt with beta 1), which is a pick of its own for each shape; here the product stays the one that is recorded.
//
//   y[t * width + e] = round(a[t * width + e] + b[t * b_stride + e])      `b_stride` 0: one row for all
// Two bf16 numbers are added in f32 and rounded once, to nearest, ties to even. A sum that is no number is stored as one.
// `width` is a multiple of 2. Grid (rows), block 256.

typedef unsigned int u32;

__device__ __forceinline__ float wide(u32 h) { return __uint_as_float(h << 16); }

__device__ __forceinline__ u32 bf16(float x) {
    const u32 u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

extern "C" __global__ void __launch_bounds__(256)
    coral_add_rows(const unsigned short* __restrict__ a, const unsigned short* __restrict__ b, unsigned short* __restrict__ y,
                   int width, int b_stride) {
    const long long t = blockIdx.x, pairs = width / 2;
    const u32* of_a = reinterpret_cast<const u32*>(a + t * width);
    const u32* of_b = reinterpret_cast<const u32*>(b + t * b_stride);
    u32* to = reinterpret_cast<u32*>(y + t * width);
    for (long long i = threadIdx.x; i < pairs; i += 256) {
        const u32 p = of_a[i], q = of_b[i];
        to[i] = bf16(wide(p & 0xffffu) + wide(q & 0xffffu)) | bf16(wide(p >> 16) + wide(q >> 16)) << 16;
    }
}
