"""Build shim (this project's): an empty `flashinfer.cute_dsl`. FlashInfer's own imports its GEMM and FP4 kernels; the
norm kernels need only the vendored `cute_dsl.utils` and `cute_dsl.availability`."""
