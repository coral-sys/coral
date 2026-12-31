# Import shim (AOT build only, not vLLM or PyTorch source): referenced only by host code of the verbatim
# vLLM modules (launchers, autograd and module wrappers, JIT warmup), which the AOT build never runs;
# every kernel constexpr is passed by the spec. Calling any of it fails.
class _Meta(type):
    def __getattr__(cls, name):
        return _Meta(name, (), {})


def __getattr__(name):
    return _Meta(name, (), {})
