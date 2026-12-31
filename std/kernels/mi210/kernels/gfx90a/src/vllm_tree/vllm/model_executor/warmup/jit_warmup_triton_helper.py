# Import shim (AOT build only, not vLLM or PyTorch source): referenced only by host code of the verbatim
# vLLM modules (launchers, autograd and module wrappers, JIT warmup), which the AOT build never runs;
# every kernel constexpr is passed by the spec. Calling any of it fails.
class TritonPointerInputVariant:
    @staticmethod
    def from_alignment(**kwargs):
        raise RuntimeError("host code is not available in the AOT build")


class TritonWarmupTensor:
    pass


def triton_scalar_specialization_rep(value):
    raise RuntimeError("host code is not available in the AOT build")
