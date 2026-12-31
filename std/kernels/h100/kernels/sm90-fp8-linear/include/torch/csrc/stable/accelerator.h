// Build shim: torch::stable::accelerator::DeviceGuard, declared only (see ../../../torch_utils.h).
#pragma once
#include <cstdint>
namespace torch::stable::accelerator {
class DeviceGuard {
 public:
  explicit DeviceGuard(int32_t device_index);
  ~DeviceGuard();
};
}  // namespace torch::stable::accelerator
