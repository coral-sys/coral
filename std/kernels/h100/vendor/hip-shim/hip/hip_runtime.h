// Include shim for building this project's HIP C++ kernels with nvcc: the HIP runtime header they include
// becomes the CUDA runtime header. Every HIP name they use (__global__, __launch_bounds__, __shared__,
// __syncthreads, atomicOr, __float_as_uint) is the same in CUDA, except the 64-lane wave shuffle below.
#pragma once
#include <cuda_runtime.h>

// HIP's __shfl_xor(v, off, width) on a 64-lane gfx90a wave, for 1D blocks whose size is a multiple of 64, called by
// every thread of the block (the kernels call it in a block-uniform loop). Lane l reads lane l ^ off of its 64-lane
// group, the group being threads 64k .. 64k + 63, as on gfx90a. An offset below 32 stays inside one 32-lane CUDA
// warp (a warp shuffle); offset 32 crosses to the other warp of the group, so it goes through shared memory. Each
// lane gets HIP's value, so a butterfly reduction adds in the same order as on gfx90a.
template <typename T>
__device__ __forceinline__ T __shfl_xor(T v, int off, int width) {
  if (width < 64 || off < 32) return __shfl_xor_sync(0xffffffffu, v, off, width < 32 ? width : 32);
  __shared__ T coral_wave64_xchg[1024];
  coral_wave64_xchg[threadIdx.x] = v;
  __syncthreads();
  const T r = coral_wave64_xchg[threadIdx.x ^ off];
  __syncthreads();
  return r;
}
