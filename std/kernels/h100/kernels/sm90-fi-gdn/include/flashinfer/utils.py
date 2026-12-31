"""Build shim for `flashinfer.utils`: the one name that the vendored delta_rule_dsl modules import from it. Only the
host wrapper calls it (FlashInfer's scratch cache), and the object build puts its own answer in its place, so it
refuses if called."""


def _get_cache_buf(*args, **kwargs):
    raise RuntimeError("flashinfer.utils._get_cache_buf is host-only; the object build must not call it")
