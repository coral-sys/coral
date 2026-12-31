// The text that DeepGEMM 82ca617e compiles at run time for this kernel (csrc/jit_kernels/impls/sm90_fp8_mqa_logits.hpp, sm90_fp8_paged_mqa_logits), its template arguments as vLLM v0.34.0 calls it on an
// H100 for DeepSeek-V4-Flash, but for a page of 32 entries, where vLLM has 64. Not a file of theirs.
#include <deep_gemm/impls/sm90_fp8_paged_mqa_logits.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sm90_fp8_paged_mqa_logits<
        1, 64,
        128, 32,
        true, false,
        3, 3,
        256,
        128, 512,
        1,
        float
    >);
};
