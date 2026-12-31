// The text that DeepGEMM 82ca617e compiles at run time for this kernel (csrc/jit_kernels/impls/sm90_fp8_mqa_logits.hpp, sm90_paged_mqa_logits_metadata), its template arguments as vLLM v0.34.0 calls it on an
// H100 for DeepSeek-V4-Flash, for up to 2,048 rows. Not a file of theirs.
#include <deep_gemm/scheduler/sm90_paged_mqa_logits.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr = reinterpret_cast<void*>(&sched::sm90_paged_mqa_logits_metadata<
        2048, 256, 132, false
    >);
};
