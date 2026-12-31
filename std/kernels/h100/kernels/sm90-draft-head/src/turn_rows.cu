// The rotary turn of rows of heads that stand alone, a key or a query (own; sm_90 library entry turn_rows_bf16). The kernels that we have take q, k and v as one row.
//
//   y[i]            = round(x[i] * cos[i] - x[i + half] * sin[i])                       for i < half
//   y[i + half]     = round(x[i + half] * cos[i + half] + x[i] * sin[i + half])         in each head of `head` = 2 * half numbers
// The angles are those of the row's position, one row of `head` cosines and one of sines for all heads. Products and sum in f32, each rounded there, by intrinsics: from a * b - c * d nvcc makes a joined
// multiply-subtract, whose first product is not rounded, so the two halves of a pair would not be turned alike. The result once more to bf16, to nearest, ties to even. Any `heads`, an even `head`. Grid (rows), block 256.

typedef unsigned int u32;

__device__ __forceinline__ float wide(unsigned short h) { return __uint_as_float(static_cast<u32>(h) << 16); }

__device__ __forceinline__ unsigned short bf16(float x) {
    const u32 u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return static_cast<unsigned short>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

extern "C" __global__ void __launch_bounds__(256)
    coral_turn_rows(const unsigned short* __restrict__ x, const unsigned short* __restrict__ cos,
                    const unsigned short* __restrict__ sin, unsigned short* __restrict__ y, int heads, int head) {
    const long long t = blockIdx.x;
    const int half = head / 2, pairs = heads * half;
    const unsigned short* c = cos + t * head;
    const unsigned short* s = sin + t * head;
    for (int p = threadIdx.x; p < pairs; p += 256) {
        const int i = p % half;
        const long long at = t * heads * head + static_cast<long long>(p / half) * head + i;
        const float a = wide(x[at]), b = wide(x[at + half]);
        y[at] = bf16(__fsub_rn(__fmul_rn(a, wide(c[i])), __fmul_rn(b, wide(s[i]))));
        y[at + half] = bf16(__fadd_rn(__fmul_rn(b, wide(c[i + half])), __fmul_rn(a, wide(s[i + half]))));
    }
}
