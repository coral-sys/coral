# Import shim (build time only): the vendored causal_conv1d.py imports numpy for host-side launch metadata; no kernel
# reads it, so every name is a stub (_coral_shim.py).
from _coral_shim import __getattr__  # noqa: F401
