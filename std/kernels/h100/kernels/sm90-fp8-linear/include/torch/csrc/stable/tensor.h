// Build shim: the torch::stable::Tensor members per_token_group_quant.cu's host wrappers call, declared only (see
// ../../../torch_utils.h).
#pragma once
#include <cstdint>
#include <torch/headeronly/core/ScalarType.h>
namespace torch::stable {
class Tensor {
 public:
  bool is_contiguous() const;
  int64_t numel() const;
  int64_t dim() const;
  int64_t size(int64_t d) const;
  int64_t stride(int64_t d) const;
  torch::headeronly::ScalarType scalar_type() const;
  void* data_ptr() const;
  void* mutable_data_ptr() const;
  int32_t get_device_index() const;
};
}  // namespace torch::stable
