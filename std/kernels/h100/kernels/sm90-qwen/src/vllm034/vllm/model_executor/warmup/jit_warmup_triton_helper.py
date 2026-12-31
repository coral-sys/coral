# Import shim (AOT build only, not vLLM source): the names scatter_states.py imports for its host dispatcher, which the
# AOT build never runs. The decorator returns the host function unchanged, so the module imports and its @triton.jit
# kernel is the one the spec names; calling host code fails.
class DispatchSpec:
    pass


class TritonWarmupTensor:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("host code is not available in the AOT build")


def triton_kernel_dispatcher_with_warmup(**kwargs):
    return lambda fn: fn
