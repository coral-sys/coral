# Import shim (AOT build only, not vLLM source): names the verbatim fused_moe.py imports and uses
# only in host code (config lookup, launchers, the custom-op wrapper), which the AOT build never
# runs; every kernel constexpr is passed by the spec. Calling any of it fails.
# init_logger runs at import time and returns a logger whose methods are never called by kernels.
import logging


def init_logger(name):
    return logging.getLogger(name)
