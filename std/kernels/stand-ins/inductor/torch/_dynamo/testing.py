"""Import stub: a name Inductor's benchmark harness imports; never called by the build."""


def rand_strided(*_a, **_k):
    raise RuntimeError('benchmark harness is not part of the AOT build')
