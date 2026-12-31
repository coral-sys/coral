# Import shim (AOT build only, not vLLM or PyTorch source): referenced only by host code of the verbatim
# vLLM modules (launchers, autograd and module wrappers, JIT warmup), which the AOT build never runs;
# every kernel constexpr is passed by the spec. Calling any of it fails.
def __getattr__(name):
    def _host_only(*args, **kwargs):
        raise RuntimeError("host code is not available in the AOT build")
    return _host_only
