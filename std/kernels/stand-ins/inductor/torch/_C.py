"""Import stub: a name Inductor's benchmark harness imports; never called by the build."""


def _cuda_getCurrentRawStream(*_a):
    raise RuntimeError('benchmark harness is not part of the AOT build')
