"""Memory of this process that nobody uses any more."""
import ctypes
import gc


def give_back() -> None:
    """Gives it to the host, where the C library can do that: a compile and a walk through a kernel leave gigabytes that are free and still counted."""
    gc.collect()
    trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
    if trim:
        trim(0)
