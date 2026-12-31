# Import shim (AOT build only, not vLLM source): the two constants causal_conv1d.py imports,
# with the values of vLLM a2bcb5657 (vllm/v1/attention/backends/utils.py).
PAD_SLOT_ID = -1
NULL_BLOCK_ID = 0
