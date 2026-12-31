"""Build shim (this project's, not FlashInfer's): an empty `flashinfer` package, so the vendored CuTe-DSL norm modules
import without FlashInfer's own package __init__ (which loads its JIT and every other kernel family)."""
