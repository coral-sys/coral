# Import shim (AOT build only, not vLLM or PyTorch source): referenced only by host code of the verbatim
# vLLM modules (launchers, autograd and module wrappers, JIT warmup), which the AOT build never runs;
# every kernel constexpr is passed by the spec. Calling any of it fails.
def cdiv(a, b):
    raise RuntimeError("host code is not available in the AOT build")


def next_power_of_2(n):
    raise RuntimeError("host code is not available in the AOT build")


RCP_LN2 = 1.4426950216  # read at import by triton_prefill_attention.py, whose host launcher alone uses it
