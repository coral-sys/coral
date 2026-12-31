// Build shim: the names vLLM's csrc/torch_utils.h gives per_token_group_quant.cu's host wrappers, declared only. The
// wrappers never run (only the device kernels reach the cubin); nvcc's front end only needs them to parse.
#pragma once
#include <cuda_runtime.h>
#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/tensor.h>
cudaStream_t get_current_cuda_stream();
