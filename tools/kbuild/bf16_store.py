"""bf16 stores keep NaN: every round-to-nearest-even bf16 store in the shipped GPU sources is guarded by a NaN test.

The hand rounding `(u + 0x7fff + ((u >> 16) & 1)) >> 16` carries the GPU's canonical NaN 0x7fffffff into the sign
bit and stores -0.0, a finite value, so a NaN in a kernel's output disappears with no flag. A store is accepted only
when the NaN test `> 0x7f800000` (on the magnitude bits) sits on the same line or one of the 3 lines above it, as in
bf16_rne.h's `bf16_rne`. Host-side litmus references and scripts are not shipped kernels and are not read.

    python3 -I bf16_store.py [ROOT]   # ROOT: the coral tree (default: two levels up); exit 1 on any unguarded store
"""
import re
import sys
from pathlib import Path

ROUND = re.compile(r'0x7fff[uU]?\s*\+\s*\(\(\s*\w+\s*>>\s*16\s*\)\s*&\s*1')
NAN_TEST = re.compile(r'>\s*0x7f800000')
SUFFIXES = ('.cu', '.cuh', '.hip')
EXEMPT = ('litmus', 'scripts')
WINDOW = 3


def unguarded(text: str) -> list:
    """The 1-based line numbers of rounding adds with no NaN test on their line or the `WINDOW` lines above."""
    lines = text.splitlines()
    out = []
    for i, line in enumerate(lines):
        if ROUND.search(line) and not any(NAN_TEST.search(x) for x in lines[max(0, i - WINDOW):i + 1]):
            out.append(i + 1)
    return out


def sources(root: Path) -> list:
    """Every shipped GPU source under `root/std`, litmus and scripts directories left out."""
    return sorted(p for p in (root / 'std').rglob('*')
                  if p.suffix in SUFFIXES and p.is_file() and not set(EXEMPT) & set(p.relative_to(root).parts))


def main(argv: list) -> int:
    root = Path(argv[0]) if argv else Path(__file__).resolve().parents[2]
    bad = [(p, n) for p in sources(root) for n in unguarded(p.read_text(errors='replace'))]
    for p, n in bad:
        print(f'{p.relative_to(root)}:{n}: bf16 rounding without a NaN test (a NaN would be stored as -0.0); '
              'round through a NaN-keeping helper (f2bf)')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
