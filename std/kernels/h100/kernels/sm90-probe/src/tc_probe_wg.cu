// The warpgroup form (wgmma, sm_90a; FA3's HGMMA and Triton's tl.dot at 64-row tiles): one warpgroup (128 threads)
// accumulates `steps` k-steps of wgmma m64n8kK with A from registers (each warp's 16 rows in the mma.sync A fragment
// order: warp w holds rows 16w..16w+15) and B from shared memory. B is all ones, so every column of D is the row sum
// of A and the result does not depend on the shared-memory layout the descriptor names; the host's exact sums and
// bounds do not depend on the order of k either. a: steps x 128 threads x 4 words; b: unused; c: 128 threads x 4 floats.

__device__ __forceinline__ unsigned long long wg_desc(const void* smem) {
    const unsigned long long addr = static_cast<unsigned long long>(__cvta_generic_to_shared(smem));
    // start address >> 4 (bits 0-13), leading byte offset 128 >> 4 (bits 16-29), stride byte offset 256 >> 4
    // (bits 32-45), no swizzle (bits 62-63 zero)
    return ((addr & 0x3FFFF) >> 4) | (static_cast<unsigned long long>(128 >> 4) << 16) |
           (static_cast<unsigned long long>(256 >> 4) << 32);
}

#define WG_ASM_BF16                                                                                                    \
    "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0;\n"
#define WG_ASM_TF32 "wgmma.mma_async.sync.aligned.m64n8k8.f32.tf32.tf32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n"
#define WG_ASM_E4M3 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n"

#define WG_PROBE(name, ASM, ONE)                                                                                       \
    extern "C" __global__ void __launch_bounds__(128) name(const unsigned* a, const unsigned* b, float* c, int steps) { \
        __shared__ __align__(1024) unsigned bs[512];                                                                   \
        const int tid = threadIdx.x;                                                                                   \
        for (int i = tid; i < 512; i += 128) bs[i] = ONE;                                                              \
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");                                                 \
        __syncthreads();                                                                                               \
        const unsigned long long desc = wg_desc(bs);                                                                   \
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;                                                                  \
        for (int s = 0; s < steps; s++) {                                                                              \
            const unsigned* pa = a + ((long)s * 128 + tid) * 4;                                                        \
            const unsigned a0 = pa[0], a1 = pa[1], a2 = pa[2], a3 = pa[3];                                             \
            asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\nwgmma.fence.sync.aligned;\n" ASM                      \
                         "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n}\n"                      \
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)                                                      \
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc), "r"(1)                                             \
                         : "memory");                                                                                  \
        }                                                                                                              \
        c[tid * 4 + 0] = d0;                                                                                           \
        c[tid * 4 + 1] = d1;                                                                                           \
        c[tid * 4 + 2] = d2;                                                                                           \
        c[tid * 4 + 3] = d3;                                                                                           \
        (void)b;                                                                                                       \
    }

WG_PROBE(tc_probe_wg_bf16, WG_ASM_BF16, 0x3F803F80u)
WG_PROBE(tc_probe_wg_tf32, WG_ASM_TF32, 0x3F800000u)
WG_PROBE(tc_probe_wg_e4m3, WG_ASM_E4M3, 0x38383838u)
