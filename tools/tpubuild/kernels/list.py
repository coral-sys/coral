"""Every kernel that is pinned, by folder: each folder's `pins.py` has `kernels()`, its sizes and chips."""
import importlib
import pathlib

from tpubuild.lower import Kernel


def kernels() -> list[Kernel]:
    here = pathlib.Path(__file__).parent
    found = []
    for pins in sorted(here.glob("*/pins.py")):
        found += importlib.import_module(f"kernels.{pins.parent.name}.pins").kernels()
    return found
