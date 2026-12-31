# Import shim (build time only): every name is a stub (_coral_shim.py), except `current_platform`, whose platform
# tests answer for an NVIDIA GPU: the vendored Mamba modules branch on them at import (an XPU or CPU import path).
from _coral_shim import Stub, __getattr__  # noqa: F401


class _Cuda(Stub):
    def is_xpu(self):
        return False

    def is_cpu(self):
        return False

    def is_rocm(self):
        return False

    def is_cuda(self):
        return True


current_platform = _Cuda()
