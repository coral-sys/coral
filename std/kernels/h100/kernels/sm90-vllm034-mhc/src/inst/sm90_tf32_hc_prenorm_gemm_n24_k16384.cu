// The kernels that vllm-project/DeepGEMM 82ca617e5879d0efb0aba5b91b1c81852588af6f (vLLM v0.34.0's cmake/external_projects/deepgemm.cmake) JIT-compiles for vLLM's
// tf32_hc_prenorm_gemm at N = 24, K = 16384 (4 copies of 4096), one for each number of splits that vLLM's compute_mhc_pre_num_splits gives on 132 SMs, in the text of
// DeepGEMM's JIT template (csrc/jit_kernels/impls/sm90_tf32_hc_prenorm_gemm.hpp).
#include <deep_gemm/impls/sm90_tf32_hc_prenorm_gemm.cuh>

using namespace deep_gemm;

static void __instantiate_kernel() {
    auto ptr16 = reinterpret_cast<void*>(&sm90_tf32_hc_prenorm_gemm_impl<24, 16384, 64, 32, 64, 16, 128, 12, 128, 128>);
    auto ptr4 = reinterpret_cast<void*>(&sm90_tf32_hc_prenorm_gemm_impl<24, 16384, 64, 32, 64, 4, 128, 12, 128, 128>);
    auto ptr1 = reinterpret_cast<void*>(&sm90_tf32_hc_prenorm_gemm_impl<24, 16384, 64, 32, 64, 1, 128, 12, 128, 128>);
};
