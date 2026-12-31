// Build shim for vLLM's hadacore source (src/hadacore/hadamard_transform_cuda.cu, unedited): declares the torch
// stable-ABI names the file's host wrapper uses so nvcc's device pass can parse it. Only the device kernel
// (hadacore::hadamard_transform_kernel) is kept in the cubin; nothing declared here is ever defined or called.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>
namespace torch {
namespace headeronly {
enum class ScalarType : int8_t { Half = 5, BFloat16 = 15 };
template <typename T> struct CppTypeToScalarType;
}  // namespace headeronly
namespace stable {
struct Tensor {
  headeronly::ScalarType scalar_type() const;
  bool is_cuda() const;
  int64_t size(int64_t) const;
  const int64_t* sizes() const;
  int64_t numel() const;
  int64_t stride(int64_t) const;
  void* data_ptr() const;
  int32_t get_device_index() const;
};
Tensor reshape(const Tensor&, std::initializer_list<int64_t>);
Tensor reshape(const Tensor&, const int64_t*);
Tensor pad(const Tensor&, std::initializer_list<int64_t>);
Tensor contiguous(const Tensor&);
Tensor empty_like(const Tensor&);
Tensor narrow(const Tensor&, int64_t, int64_t, int64_t);
void copy_(Tensor&, const Tensor&);
Tensor view(const Tensor&, const int64_t*);
namespace accelerator {
struct DeviceGuard { explicit DeviceGuard(int32_t); };
}  // namespace accelerator
}  // namespace stable
}  // namespace torch
cudaStream_t get_current_cuda_stream();
#define STD_TORCH_CHECK(...)
#define STD_CUDA_CHECK(x) (x)
#define STD_CUDA_KERNEL_LAUNCH_CHECK()
