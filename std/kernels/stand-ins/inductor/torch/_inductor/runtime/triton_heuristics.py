"""Import stub: Inductor's launch-time autotuning decorators as identity functions. The AOT build compiles
the @triton.jit function with the block sizes and warps vLLM's run chose (the spec), so no autotuning runs."""


def _identity(*_a, **_k):
    return lambda fn: fn


pointwise = reduction = persistent_reduction = template = foreach = _identity
