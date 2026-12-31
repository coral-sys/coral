"""Import shim for the vendored vLLM module (build time only, supplies no kernel code).

The verbatim ``moe_fused_mul_sum.py`` imports torch and vLLM's host-side helpers at module level; the Triton AOT interpreter
has neither. Every shim module re-exports this module's ``__getattr__``, so any name it is asked for is a ``Stub``:
callable, subscriptable, attribute-able, usable as a base class and in ``X | None`` annotations. Only the module's
``@triton.jit`` kernels are compiled, with every constant passed by the spec; no stub value reaches a kernel.
"""


class Stub:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return Stub()

    def __getattr__(self, name):
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(name)
        return Stub()

    def __getitem__(self, key):
        return Stub()

    def __or__(self, other):
        return Stub()

    __ror__ = __or__


def __getattr__(name):
    if name.startswith('__') and name.endswith('__'):
        raise AttributeError(name)
    return Stub()
