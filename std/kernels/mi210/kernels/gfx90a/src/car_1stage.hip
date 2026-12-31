// Coral's: one explicit instantiation of vLLM's one-shot custom all-reduce, cross_device_reduce_1stage<__hip_bfloat16,
// 2> (vllm_tree/csrc/custom_all_reduce_hip.cuh: vLLM a2bcb5657's ROCm-build hipify of csrc/custom_all_reduce.cuh,
// never edited), the kernel vLLM launches for every all-reduce below 8 MiB at world size 2 on gfx90a. USE_ROCM is
// defined as vLLM's ROCm build defines it (nv_bfloat16 is __hip_bfloat16, the default block limit 16). No other code.
#define USE_ROCM 1
#include "vllm_tree/csrc/custom_all_reduce_hip.cuh"

template __global__ void vllm::cross_device_reduce_1stage<__hip_bfloat16, 2>(vllm::RankData* _dp, vllm::RankSignals sg,
                                                                             vllm::Signal* self_sg,
                                                                             __hip_bfloat16* __restrict__ result,
                                                                             int rank, int size);
