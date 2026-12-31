"""Build shim (this project's): an empty `flashinfer.norm`. FlashInfer's own `norm/__init__.py` holds the dispatch
(`gemma_fused_add_rmsnorm` -> `fused_add_rmsnorm_cute(..., weight_bias=1.0, enable_pdl)` on sm90 with the DSL) and
imports every norm kernel; the specs call the CuTe wrapper that dispatch reaches, with the arguments it passes."""
