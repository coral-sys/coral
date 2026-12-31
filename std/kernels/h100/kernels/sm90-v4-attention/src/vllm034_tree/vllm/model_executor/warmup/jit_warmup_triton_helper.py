# Import shim (build time only): every name is a stub (_coral_shim.py), but the class that a kernel's own class is made from. vLLM writes the kernel as that class's static
# method `kernel`; here it is also the module's name `kernel`, by which the build asks for it. It is the function that vLLM compiles, unchanged.
import sys

from _coral_shim import __getattr__  # noqa: F401

# Of a module with two such classes, the one whose kernel is meant, or none.
MEANT = {'vllm.models.deepseek_v4.common.ops.fused_indexer_q': 'FusedIndexerQRopeQuantTritonKernel',
         'vllm.v1.attention.ops.common': None}


class VllmTritonJitKernel:
    def __class_getitem__(cls, key):
        return cls

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if MEANT.get(cls.__module__, cls.__name__) != cls.__name__:
            return
        module = sys.modules[cls.__module__]
        assert not hasattr(module, 'kernel'), 'a module with two kernels: the build could not tell them apart'
        module.kernel = cls.__dict__['kernel'].__func__
