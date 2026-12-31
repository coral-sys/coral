# Import shim (AOT build only, not vLLM or PyTorch source): referenced only by host code of the verbatim
# vLLM modules (launchers, autograd and module wrappers, JIT warmup), which the AOT build never runs;
# every kernel constexpr is passed by the spec. Calling any of it fails.
def on_gfx1x():
    """RDNA query of chunk_scaled_dot_kkt's import-time dot-cast switch: False, the answer on gfx90a (CDNA2)."""
    return False


def on_gfx1100():
    """RDNA3 query of triton_unified_attention.py's import-time launch tuning: False on gfx90a (CDNA2)."""
    return False


def on_gfx1201():
    """RDNA4 query of triton_unified_attention.py's import-time launch tuning: False on gfx90a (CDNA2)."""
    return False
