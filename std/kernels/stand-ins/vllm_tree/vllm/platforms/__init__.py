# Import shim (AOT build only, not vLLM source): the `current_platform` queries the verbatim
# modules make at import time or in host launchers, answered for ROCm (gfx90a). The AOT build
# passes every constexpr explicitly, so no answer here changes a compiled kernel.
class _Rocm:
    def is_cuda_alike(self):
        return True

    def is_rocm(self):
        return True

    def is_cuda(self):
        return False

    def is_cpu(self):
        return False

    def is_arch_support_pdl(self):
        return False

    def is_device_capability(self, *a, **k):
        return False

    def is_device_capability_family(self, *a, **k):
        return False

    def has_device_capability(self, capability, *a, **k):
        """vLLM's ROCm answer on gfx90a: its capability is (9, 0), so every check up to 90 holds. Read at import by
        prefix_prefill.py (its BASE_BLOCK, used only by the ALiBi kernel the AOT build does not compile)."""
        return 90 >= (capability if isinstance(capability, int) else capability[0] * 10 + capability[1])

    def get_device_capability(self, *a, **k):
        """vLLM's ROCm device capability on gfx90a, (9, 0). Read at import by prefix_prefill.py (its IS_TURING, which
        picks IN_PRECISION only for f32 queries; the spec passes IN_PRECISION)."""
        return (9, 0)

    def fp8_dtype(self):
        """vLLM's FP8 type on gfx90a (no FNUZ hardware): float8_e4m3fn, read by triton_unified_attention.py's import-time
        torch.finfo (its FP8_MIN / FP8_MAX constexpr defaults; the spec passes both)."""
        return "float8_e4m3fn"


current_platform = _Rocm()
