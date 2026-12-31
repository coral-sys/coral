#!/usr/bin/env python3
"""Check that each sm_90 object's machine code matches its manifest's fast-math flag.

    python3 -I sass_fastmath.py --docker IMAGE OBJECT=MANIFEST ...
    python3 -I sass_fastmath.py --sass FILE.sass=MANIFEST ...      (already disassembled; the tests use this)

`nvcc --use_fast_math` (and `-ftz=true`) makes every single-precision add, multiply and fused multiply-add flush
denormals to zero, which the SASS shows as an `.FTZ` modifier on `FADD`, `FMUL` and `FFMA` (and their immediate forms).
A build without it emits those instructions without `.FTZ`, except where the source asks for an approximate
intrinsic. So for each object this tool disassembles it (`cuobjdump -sass`, run in IMAGE, the nvcc image the H100
toolchains.json pins), counts those f32 instructions and the ones carrying `.FTZ`, and compares with the manifest:

- the manifest's `provenance compiler` line names `--use_fast_math`, `-use_fast_math` or `ftz=true`: expected fast;
- otherwise: expected precise.

An object is refused when it is expected precise and at least `MIN_OPS` of its f32 instructions exist and 90% or more
carry `.FTZ` (the signature of a fast-math build, which flushes every one), or expected fast and fewer do. Precise
builds carry `.FTZ` only on the instructions an approximate intrinsic expands to: three model images measured 0.5%
to 2.6%, Triton objects (whose `ftz on` math option is libdevice's flush, not the arithmetic's) 0% except where
libdevice's exp dominates a small kernel (54% in one cumsum kernel), all far from a fast-math build. Objects with fewer
than `MIN_OPS` such instructions are reported as "too few to judge". One line per object; exit 1 if any is refused.
Stdlib only. Tests: test_sass_fastmath.py.
"""
import re
import subprocess
import sys
from pathlib import Path

MIN_OPS = 20
OPS = re.compile(r'\b(FADD|FMUL|FFMA)(32I)?((?:\.[A-Z0-9_]+)*)\b')
FAST_FLAGS = ('--use_fast_math', '-use_fast_math', 'ftz=true')


def expected_fast(manifest_text: str) -> bool:
    """Whether the manifest's compiler line asks for a fast-math (flush-to-zero) build."""
    for line in manifest_text.splitlines():
        if line.startswith('provenance compiler '):
            return any(f in line for f in FAST_FLAGS)
    return False


def ftz_counts(sass: str) -> tuple:
    """(f32 add/mul/fma instructions, those carrying .FTZ) in a `cuobjdump -sass` listing."""
    total = ftz = 0
    for m in OPS.finditer(sass):
        total += 1
        if 'FTZ' in m.group(3).split('.'):
            ftz += 1
    return total, ftz


def verdict(fast: bool, total: int, ftz: int) -> str:
    """'ok', 'refused' or 'too few to judge'."""
    if total < MIN_OPS:
        return 'too few to judge'
    looks_fast = 10 * ftz >= 9 * total
    return 'ok' if looks_fast == fast else 'refused'


def disassemble(obj: str, image: str) -> str:
    p = Path(obj).resolve()
    r = subprocess.run(['docker', 'run', '--rm', '--network', 'none', '-v', f'{p.parent}:/o:ro', image,
                        'cuobjdump', '-sass', f'/o/{p.name}'], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise ValueError(f'cuobjdump -sass {obj} failed: {r.stderr.strip()[:300]}')
    return r.stdout


def main(argv: list) -> int:
    image, from_sass, pairs = None, False, []
    it = iter(argv)
    for a in it:
        if a == '--docker':
            image = next(it, None)
        elif a == '--sass':
            from_sass = True
        elif '=' in a:
            pairs.append(a.split('=', 1))
        else:
            print(__doc__.strip().splitlines()[2], file=sys.stderr)
            return 2
    if not pairs or (image is None and not from_sass):
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    bad = 0
    for obj, manifest in pairs:
        try:
            sass = Path(obj).read_text() if from_sass else disassemble(obj, image)
            fast = expected_fast(Path(manifest).read_text())
        except (OSError, ValueError) as e:
            print(f'ERROR    {obj}: {e}')
            bad = 1
            continue
        total, ftz = ftz_counts(sass)
        v = verdict(fast, total, ftz)
        bad |= v == 'refused'
        want = 'fast' if fast else 'precise'
        print(f'{"REFUSED " if v == "refused" else "ok      "} {obj}: manifest {want}, {ftz}/{total} f32 ops .FTZ ({v})')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
