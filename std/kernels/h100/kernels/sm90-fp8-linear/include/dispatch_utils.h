// Build shim: vLLM's stable dispatch macros (csrc/dispatch_utils.h) reduced to the one case each entry of this set
// builds, so nvcc instantiates exactly the kernels vLLM's dispatch reaches for a bf16 activation quantized to OCP
// E4M3 (THO_DISPATCH_CASE binds scalar_t to c10::BFloat16, VLLM_STABLE_DISPATCH_FP8_CASE binds fp8_t to
// c10::Float8_e4m3fn). The int8 branch (dst_type Char) still expands, as in vLLM. The half-type dispatch of the packed
// UE8M0 path (Blackwell's int32 scale layout) expands to nothing: no entry here uses it.
#pragma once
#define VLLM_STABLE_DISPATCH_FLOATING_TYPES(TYPE, NAME, ...) \
  [&] {                                                      \
    using scalar_t = c10::BFloat16;                          \
    return __VA_ARGS__();                                    \
  }()
#define VLLM_STABLE_DISPATCH_FP8_TYPES(TYPE, NAME, ...) \
  [&] {                                                 \
    using fp8_t = c10::Float8_e4m3fn;                   \
    return __VA_ARGS__();                               \
  }()
#define VLLM_STABLE_DISPATCH_HALF_TYPES(TYPE, NAME, ...)
