#!/usr/bin/env python3
"""Count the changed manifest lines of a `git diff -U0` that are neither an added `abi` line nor a Triton compiler line
gaining its math options.

    python3 -I manifest_drift.py DIFF        prints the count (0: the drift is only those two kinds)

A Triton compiler line `provenance compiler triton V ... line-info off` regenerated as the same line followed by
` ftz on|off fp-fusion on|off` is the same build, now recording the options cuda_rebuild.py read from Triton; it pairs
with the removed line. Anything else (a changed digest, argument, block or other provenance line) counts. Stdlib only.
Tests: test_manifest_drift.py.
"""
import re
import sys
from collections import Counter

MATH = re.compile(r' ftz (on|off) fp-fusion (on|off)$')


def other_lines(diff: str) -> int:
    removed, added, other = Counter(), Counter(), 0
    for line in diff.splitlines():
        if line.startswith(('---', '+++')) or not line[:1] in '+-':
            continue
        body = line[1:]
        if line[0] == '+':
            if body.startswith('abi '):
                continue
            if body.startswith('provenance compiler triton ') and MATH.search(body):
                added[MATH.sub('', body)] += 1
                continue
            other += 1
        else:
            if body.startswith('provenance compiler triton '):
                removed[body] += 1
                continue
            other += 1
    unpaired = (removed - added) + (added - removed)
    return other + sum(unpaired.values())


if __name__ == '__main__':
    print(other_lines(open(sys.argv[1]).read()))
