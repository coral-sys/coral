# Import shim (AOT build only, not vLLM source): the two names the verbatim triton_reshape_and_cache_flash.py imports
# and evaluates at import time (FP8_DTYPE, and FP8_MIN / FP8_MAX from get_fp8_min_max), with vLLM a2bcb5657's values on
# gfx90a (float8_e4m3fn, +-448). They feed only the module's host launchers and its FP8 branches, which the spec turns
# off (FP8_KV_CACHE false), so no value here reaches a compiled kernel.
FP8_DTYPE = "float8_e4m3fn"


def get_fp8_min_max():
    return -448.0, 448.0
