# Import shim (AOT build only, not vLLM source): the KV cache quantization modes the verbatim
# triton_unified_attention.py names in its host launcher, with vLLM a2bcb5657's values (the kernel takes the mode
# as the integer constexpr KV_QUANT_MODE, which the spec passes).
from enum import IntEnum


class KVQuantMode(IntEnum):
    NONE = 0
    FP8_PER_TENSOR = 1
    INT8_PER_TOKEN_HEAD = 2
    FP8_PER_TOKEN_HEAD = 3
    INT4_PER_TOKEN_HEAD = 4
    NVFP4 = 5
    TURBOQUANT_K8V4 = 6


def is_quantized_kv_cache(kv_cache_dtype) -> bool:
    """Shim of vLLM's host check (the verbatim triton_reshape_and_cache_flash.py calls it only in host launchers): any
    cache dtype other than vLLM's native ones is quantized. The spec passes FP8_KV_CACHE explicitly."""
    return kv_cache_dtype not in ("auto", "float16", "bfloat16", "float32", "half", "float")
