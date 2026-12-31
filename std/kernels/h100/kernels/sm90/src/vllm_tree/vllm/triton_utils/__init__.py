# Import shim (build time only): the real Triton, as vLLM re-exports it.
import triton  # noqa: F401
import triton.language as tl  # noqa: F401
HAS_TRITON = True
