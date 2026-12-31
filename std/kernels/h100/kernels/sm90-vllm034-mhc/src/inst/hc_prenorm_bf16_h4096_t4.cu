#if defined(_MSC_VER) && !defined(__clang__) && _MSC_VER < 1940
#define _tl_orig_alignas alignas
#define alignas(N) _tl_orig_alignas((N) <= 64 ? (N) : 64)
#include <cuda.h>
#undef alignas
#define alignas _tl_orig_alignas
#endif
#include <tl_templates/cuda/reduce.h>
#include <tl_templates/cuda/scan.h>
#include <tl_templates/cuda/ldsm.h>
#include <tl_templates/cuda/threadblock_swizzle.h>
#include <tl_templates/cuda/debug.h>
#ifdef ENABLE_BF16
#include <tl_templates/cuda/cuda_bf16_fallbacks.cuh>
#endif

extern "C" __global__ void hc_prenorm_gemm_tilelang_kernel(const float* fn, float* out, float* sqrsum, const bfloat16_t* x, int num_tokens);
extern "C" __global__ void __launch_bounds__(1024, 1) hc_prenorm_gemm_tilelang_kernel(const float* fn, float* out, float* sqrsum, const bfloat16_t* x, int num_tokens) {
  extern __shared__ __align__(1024) uchar buf_dyn_shmem[];
  void* warp_acc = ((void*)((char*)buf_dyn_shmem + 0));
  void* warp_sqr = ((void*)((char*)buf_dyn_shmem + 512));
  float acc[4];
  float sqr[1];
  float reduced_acc = 0x0p+0f/*0.000000e+00*/;
  float reduced_sqr = 0x0p+0f/*0.000000e+00*/;
  float broadcast_var = 0x0p+0f/*0.000000e+00*/;
  *(float4*)(acc + 0) = make_float4(broadcast_var, broadcast_var, broadcast_var, broadcast_var);
  sqr[0] = 0x0p+0f/*0.000000e+00*/;
  cudaGridDependencySynchronize();
  for (int it = 0; it < 16; ++it) {
    float x_val = ((float)x[(((((int64_t)((int)blockIdx.x)) * (int64_t)16384) + (((int64_t)it) * (int64_t)1024)) + ((int64_t)((int)threadIdx.x)))]);
    #pragma unroll
    for (int i_o = 0; i_o < 4; ++i_o) {
      acc[i_o] = (acc[i_o] + (x_val * fn[((((((int)blockIdx.y) * 65536) + (i_o * 16384)) + (it * 1024)) + ((int)threadIdx.x))]));
    }
    if (((int)blockIdx.y) == 0) {
      sqr[0] = (sqr[0] + (x_val * x_val));
    }
  }
  #pragma unroll
  for (int i_o_1 = 0; i_o_1 < 4; ++i_o_1) {
    acc[i_o_1] = tl::warp_reduce_sum(acc[i_o_1]);
  }
  if (((int)blockIdx.y) == 0) {
    sqr[0] = tl::warp_reduce_sum(sqr[0]);
  }
  if ((((int)threadIdx.x) % 32) == 0) {
    #pragma unroll
    for (int i_o_2 = 0; i_o_2 < 4; ++i_o_2) {
      ((float*)warp_acc)[(((((int)threadIdx.x) >> 5) * 4) + i_o_2)] = acc[i_o_2];
    }
    if (((int)blockIdx.y) == 0) {
      ((float*)warp_sqr)[(((int)threadIdx.x) >> 5)] = sqr[0];
    }
  }
  __syncthreads();
  if ((((int)threadIdx.x) >> 5) == 0) {
    if ((((int)threadIdx.x) & 31) < 4) {
      reduced_acc = 0x0p+0f/*0.000000e+00*/;
      #pragma unroll
      for (int i_w = 0; i_w < 32; ++i_w) {
        reduced_acc = (reduced_acc + ((float*)warp_acc)[((i_w * 4) + (((int)threadIdx.x) & 31))]);
      }
      out[(((((int64_t)((int)blockIdx.x)) * (int64_t)24) + (((int64_t)((int)blockIdx.y)) * (int64_t)4)) + (((int64_t)((int)threadIdx.x)) & (int64_t)31))] = reduced_acc;
    }
    if (((((int)threadIdx.x) % 32) == 0) && (((int)blockIdx.y) == 0)) {
      reduced_sqr = 0x0p+0f/*0.000000e+00*/;
      #pragma unroll
      for (int i_w_1 = 0; i_w_1 < 32; ++i_w_1) {
        reduced_sqr = (reduced_sqr + ((float*)warp_sqr)[i_w_1]);
      }
      sqrsum[((int64_t)((int)blockIdx.x))] = reduced_sqr;
    }
  }
  cudaTriggerProgrammaticLaunchCompletion();
}

