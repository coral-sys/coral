"""Build shim (this project's, not quack's): quack's own init loads its kernels. What it does before that is kept: `quack.dsl` sets how a CuTe tensor is indexed, which vLLM's kernel is written by."""
import quack.dsl  # noqa: F401
