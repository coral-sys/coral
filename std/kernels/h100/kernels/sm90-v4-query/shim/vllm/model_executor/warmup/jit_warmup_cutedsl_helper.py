"""Build shim (this project's, not vLLM's): the two names that vLLM's kernel takes from its warm-up, for its types alone."""
from typing import Generic, TypeVar

Key = TypeVar("Key")


class CuTeDSLLaunchSpec(Generic[Key]):
    pass


class VllmCuTeDSLJitKernel(Generic[Key]):
    pass
