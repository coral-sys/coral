"""Which operations of a text take the chips' time, by libtpu's own estimate, without a chip.

    costs.py TARGET FILE..      e.g. v6e-8 encoder-2.mlir: the sum, and the operations that take most, those alike as one line"""
import re
import sys
from collections import defaultdict
from pathlib import Path

from tpubuild import compiler, targets


def alike(line):
    """What an operation is, without its number: its shape and kind, and the shapes of what a fusion computes last."""
    line = re.sub(r"\.\d+", "", line.strip().removeprefix("ROOT "))
    name, _, rest = line.partition(" = ")
    return f"{name.lstrip('%')} = {rest.split(', calls=')[0].split(', metadata=')[0].split(', backend_config=')[0]}"[:230]


def main():
    target = targets.TARGETS[sys.argv[1]]
    for path in map(Path, sys.argv[2:]):
        made = compiler.compile_text(path.read_text(), target, may_copy=True)
        inside, sums, times = False, defaultdict(int), defaultdict(int)
        for line in made.hlo.splitlines():
            if line.endswith("{") and ") -> " in line and not line.startswith(" "):
                inside = line.startswith("ENTRY ")
            found = re.search(r'"estimated_cycles":"(\d+)"', line)
            if inside and found:
                sums[alike(line)] += int(found[1])
                times[alike(line)] += 1
        print(f"TEXT {path.name}: {sum(sums.values())} cycles, code {made.code}, besides {made.temporary}")
        for what in sorted(sums, key=sums.get, reverse=True)[:16]:
            print(f"  {sums[what]:>10} in {times[what]:>3}: {what}")


if __name__ == "__main__":
    main()
