# Import shim (AOT build only, not NumPy): the verbatim vLLM modules use numpy only in host
# code (annotations, launchers, autograd wrappers), which the AOT build never runs. Every
# attribute is a placeholder class, so annotations (`torch.Tensor | None`) and base classes
# (`torch.autograd.Function`) evaluate; calling host code fails.
class _Meta(type):
    def __getattr__(cls, name):
        return _Meta(name, (), {})


def __getattr__(name):
    return _Meta(name, (), {})
