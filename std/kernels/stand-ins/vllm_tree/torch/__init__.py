# Import shim (AOT build only, not PyTorch): the verbatim vLLM modules use torch only in host
# code (annotations, launchers, autograd wrappers), which the AOT build never runs. Every
# attribute is a placeholder class, so annotations (`torch.Tensor | None`) and base classes
# (`torch.autograd.Function`) evaluate; calling host code fails.
class _Meta(type):
    def __getattr__(cls, name):
        return _Meta(name, (), {})


def __getattr__(name):
    return _Meta(name, (), {})


class finfo:
    """torch.finfo of the FP8 type triton_unified_attention.py reads at import (float8_e4m3fn: +-448), for its FP8_MIN /
    FP8_MAX constexpr defaults, which the spec passes explicitly."""

    def __init__(self, dtype):
        if dtype != "float8_e4m3fn":
            raise TypeError(f"torch shim: finfo of {dtype!r}")
        self.min, self.max = -448.0, 448.0


def inference_mode(*a, **k):
    """torch.inference_mode() as a decorator that returns the host function unchanged (prefix_prefill.py decorates its
    launcher, context_attention_fwd, at import; the AOT build never calls it)."""
    return lambda f: f
