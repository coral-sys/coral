# Import shim (AOT build only, not vLLM or PyTorch source): referenced only by host code of triton_prefill_attention.py
# (its launcher), which the AOT build never runs; every kernel constexpr is passed by the spec. Calling it fails.
def get_max_shared_memory_bytes(gpu=0):
    raise RuntimeError("host code is not available in the AOT build")
