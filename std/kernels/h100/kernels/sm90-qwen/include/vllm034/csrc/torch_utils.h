// Build shim for vLLM 0.34.0's csrc/gdn/fused_gdn_decode_kernel.cu (src/vllm034/csrc/gdn/, unedited), which includes
// "../torch_utils.h": declares the torch stable-ABI names its host launcher uses so nvcc can parse the file. Only the
// device kernel gdn_decode_post_conv_mtp_kernel is kept in the cubin; nothing declared here is ever defined or called.
// The file reaches this header through the include directory include/vllm034/csrc/gdn (its "../" lands here).
#pragma once
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
namespace torch {
namespace headeronly {
enum class ScalarType : int8_t { Int = 3, Half = 5, Float = 6, BFloat16 = 15 };
}  // namespace headeronly
namespace stable {
struct Tensor {
  headeronly::ScalarType scalar_type() const;
  bool is_cuda() const;
  bool is_contiguous() const;
  int64_t dim() const;
  int64_t size(int64_t) const;
  int64_t stride(int64_t) const;
  int64_t numel() const;
  void* data_ptr() const;
  int32_t get_device_index() const;
};
namespace accelerator {
struct DeviceGuard {
  explicit DeviceGuard(int32_t);
};
}  // namespace accelerator
}  // namespace stable
}  // namespace torch
cudaStream_t get_current_cuda_stream(int32_t);
#define STD_TORCH_CHECK(...)
