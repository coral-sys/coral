# Import shim (AOT build only, not vLLM source): the environment flags the verbatim vLLM modules read at import time,
# answered as vLLM's served config sets them. The AOT build passes every constexpr explicitly, so no answer here
# changes a compiled kernel.
VLLM_BATCH_INVARIANT = False
