#!/usr/bin/env python3
"""Check that each object takes a sum of FP8 products out of the multiplier behind each 128 terms.

    python3 -I sass_fp8_sums.py --docker IMAGE OBJECT ...
    python3 -I sass_fp8_sums.py --sass FILE.sass ...      (already disassembled; the tests use this)

An H100's instruction for FP8 products (`wgmma` over e4m3) adds 32 products at a time to a running sum that keeps 14 digits, cut toward 0. The
trust row `h100-fp8-sums` says that every kernel here hands it blocks of 128 terms and takes its sum out behind each block. A sum that stays in the
multiplier over a whole depth falls short: over 2,048 terms of one sign by half a per cent. The kernel tests ask number by number and let that pass.

So for each object this tool counts, in the machine code (`cuobjdump -sass`, run in IMAGE, the nvcc image that the H100's toolchains.json pins) and
kernel by kernel, the FP8 multiply-adds that begin at 0 (`RZ, !UPT` in the place of the running sum) and those that go on. Four of 32 terms are a block, so a kernel
is refused where more than three go on for each that begins. One that begins only by a flag of the run (`R24, UP3`) counts as going on: nobody
sees here when it begins.

`cuda_rebuild.py` asks this of every object for a GPU with the instruction, as it builds it, Triton's too. One line per kernel; exit 1 if any is refused.
Stdlib only. Tests: test_sass_fp8_sums.py.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sass_fastmath import disassemble  # noqa: E402

# How many go on for each that begins: 32 terms each, 128 a block.
MOST = 3
FUNCTION = re.compile(r'\bFunction : (\S+)')
PRODUCT = re.compile(r'\b[QW]GMMA\.\S*E4M3\S*\s+([^;]*);')
AT_ZERO = re.compile(r',\s*RZ\s*,\s*!UPT\b')


def counts(sass: str) -> dict:
    """For each kernel of a `cuobjdump -sass` listing with FP8 products: (those that begin at 0, those that go on)."""
    out, kernel = {}, '?'
    for line in sass.splitlines():
        m = FUNCTION.search(line)
        if m:
            kernel = m.group(1)
        for p in PRODUCT.finditer(line):
            begin, go_on = out.get(kernel, (0, 0))
            out[kernel] = (begin + 1, go_on) if AT_ZERO.search(p.group(1)) else (begin, go_on + 1)
    return out


def problems(sass: str) -> list:
    """What is wrong with the kernels of a listing: a line for each whose sum goes on past a block."""
    return [f'{k}: {go_on} FP8 multiply-adds go on for {begin} that begin at 0: its sum stays in the multiplier past 128 terms'
            for k, (begin, go_on) in counts(sass).items() if go_on > MOST * begin]


def main(argv: list) -> int:
    image, from_sass, objects = None, False, []
    it = iter(argv)
    for a in it:
        if a == '--docker':
            image = next(it, None)
        elif a == '--sass':
            from_sass = True
        else:
            objects.append(a)
    if not objects or (image is None and not from_sass):
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    bad = asked = 0
    for obj in objects:
        try:
            sass = Path(obj).read_text() if from_sass else disassemble(obj, image)
        except (OSError, ValueError) as e:
            print(f'ERROR    {obj}: {e}')
            bad = 1
            continue
        wrong = problems(sass)
        for kernel, (begin, go_on) in counts(sass).items():
            asked += 1
            print(f'{"REFUSED " if any(w.startswith(kernel + ":") for w in wrong) else "ok      "} {obj}: {kernel}: {begin} begin at 0, {go_on} go on')
        bad |= bool(wrong)
    print(f'{asked} kernels with FP8 products in {len(objects)} objects')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
