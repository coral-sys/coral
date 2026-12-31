# Import shim (AOT build only, not vLLM source): vLLM's `triton_utils` re-exports, from the
# installed Triton (the library's pinned AOT toolchain).
import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice

__all__ = ["triton", "tl", "tldevice"]
