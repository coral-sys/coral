# Import shim (AOT build only, not vLLM source): the name scatter_states.py imports for its JIT warmup inputs, which
# the AOT build never builds; every kernel constexpr is passed by the spec.
class WarmupIntRange:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("host code is not available in the AOT build")
