// Build shim: the header PyTorch's build generates from torch/headeronly/macros/cmake_macros.h.in, with the values of
// the Linux CUDA wheel (torch 2.14.0) that vLLM v0.34.0 builds against: shared libraries, no glog, gflags, NUMA or
// MSVC static runtime.
#pragma once
#define C10_BUILD_SHARED_LIBS
/* #undef C10_USE_GLOG */
/* #undef C10_USE_GFLAGS */
/* #undef C10_USE_NUMA */
/* #undef C10_USE_MSVC_STATIC_RUNTIME */
/* #undef C10_USE_ROCM_KERNEL_ASSERT */
