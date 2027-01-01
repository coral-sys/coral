#!/usr/bin/env python3
"""Which packages' planted controls shard K of N of lint.sh's `mutate` gate checks (coral-main-quick's mutate
matrix, CORAL_LINT_MUTATE_SHARD=K/N).

A control is checked with its package (`cargo verus-mutants compile -p PKG`), so the shards split packages, not
controls. Packages are dealt costliest first (by COST_S, its seconds, a package it does not list by OTHER_S; ties by name) to the
shard with the least cost so far (ties to the lowest shard): the N shards partition the packages, so together they
check every control exactly once. Not by control count: controls compile together, so a package costs its builds, not
its controls. Parked crates' controls (parked.list, tools/parked.py) are left
out unless CORAL_PARKED=1: per-change CI checks only unparked crates, and coral-main-quick, which sets CORAL_PARKED=1,
checks them all after merge. lint.sh's mutate gate with no package list runs shard 1/1, so "every control" passes
through this filter too.

lint.sh's manual gate shards the same way (CORAL_LINT_MANUAL_SHARD=K/N, coral-main-quick's lint-manual matrix), over its
own package list: --packages names them, each is dealt by its seconds (MANUAL_S; one it does not list by its count of manual
mutants), and no package is left out as parked (the gate names them itself).

  cargo verus-mutants list --planted-only --json ... | mutate_shard.py K/N    the packages of shard K, one per line
  cargo verus-mutants list --manual-only --json ... | mutate_shard.py --packages A,B,C K/N
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Seconds of the check of a package's controls, for the packages with over 5, in a target directory with nothing of them yet: the log
# says each build's (pool, 29 Dec). A package whose dependencies nobody else in its part builds pays for them here. They only balance the
# shards: a stale or missing row costs time, never a control.
COST_S: dict[str, int] = {
    "coral-witness-root-caller": 107, "coral-runtime-execution": 70, "coral-runtime-table-checks": 39, "coral-runtime-session": 30, "coral-runtime-plugin": 15,
    "coral-policy-prefix-cache": 15, "coral-simulated-backend": 14, "coral-plan-dataflow": 10, "coral-runtime-serving": 7, "coral-witness-block": 6,
}
OTHER_S = 2
# Seconds of a package's manual mutants in a kept directory, as each run of coral-main-quick has it but a host's first (three runs of 30 December, the slowest, with the package's
# share of the start). From nothing coral-oracle takes 264, coral-backend-gpu 172: dealt by those, coral-driver-ffi with 83 mutants stood beside both small ones and the checks of the last
# shard, and that shard took twice as long as the next. A package not listed counts MANUAL_BUILD_S and MANUAL_EACH_S a mutant. The eight of the TPU's programs: the second of two runs in one
# directory on a build machine. coral-lowering-stablehlo is built again for each of its 61 mutants, 4.5 s of reading its proofs alone, and twice that where the macros are not optimized.
MANUAL_S = {"coral-driver-ffi": 220, "coral-oracle": 150, "coral-backend-gpu": 55, "coral-driver-hip": 20, "coral-driver-cuda": 12,
            "coral-lowering-stablehlo": 851, "coral-backend-compiled": 71, "coral-runtime-session": 37, "coral-device-tpu": 12, "coral-shared-tpu": 10,
            "coral-backend-pjrt": 6, "coral-backend-compiled-fit": 5, "coral-simulated-programs": 5}
MANUAL_BUILD_S, MANUAL_EACH_S = 12, 3
# A package with more seconds than these is dealt in parts, PACKAGE#I/M, each with every M-th of its mutants: whole, it would take longer than a job may.
MANUAL_PART_S = 300


def assign(counts: dict[str, int], n: int) -> list[list[str]]:
    """The N shards (each a sorted package list) of packages with these weights."""
    shards: list[list[str]] = [[] for _ in range(n)]
    load = [0] * n
    for pkg in sorted(counts, key=lambda p: (-counts[p], p)):
        i = load.index(min(load))
        shards[i].append(pkg)
        load[i] += counts[pkg]
    return [sorted(s) for s in shards]


def parse_shard(arg: str) -> tuple[int, int]:
    m = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", arg)
    if not m or int(m.group(1)) > int(m.group(2)):
        raise ValueError(f"a shard is K/N with 1 <= K <= N, not '{arg}'")
    return int(m.group(1)), int(m.group(2))


def shard_packages(controls: list[dict], k: int, n: int, parked: list[str]) -> list[str]:
    """The packages of shard K of N of these controls (`verus-mutants list --json` entries), the parked packages
    left out."""
    packages = {c["package"] for c in controls} - set(parked)
    return assign({p: COST_S.get(p, OTHER_S) for p in packages}, n)[k - 1]


def parked_names() -> list[str]:
    """The parked crates' package names ([] when CORAL_PARKED=1, or in a tree without tools/parked.py)."""
    tool = HERE / "parked.py"
    if not tool.is_file():
        return []
    spec = importlib.util.spec_from_file_location("parked", tool)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.parked_names(HERE.parent)


def manual_loads(mutants: list[dict], packages: list[str], n: int) -> dict[str, float]:
    """The seconds of each of these packages (MANUAL_S, else from its count of these mutants), dealt over N shards. One over
    MANUAL_PART_S comes as its parts, never more than there are shards or than it has mutants."""
    counts = Counter(m["package"] for m in mutants)
    load = {}
    for p in packages:
        s = MANUAL_S.get(p, MANUAL_BUILD_S + MANUAL_EACH_S * counts[p])
        of = min(n, counts[p], -(-s // MANUAL_PART_S))
        load |= {f"{p}#{i}/{of}": s / of for i in range(1, of + 1)} if of > 1 else {p: s}
    return load


def manual_shard_packages(mutants: list[dict], packages: list[str], k: int, n: int) -> list[str]:
    """The packages, and the parts of long ones, of shard K of N; one with no mutant listed still lands in one shard."""
    return assign(manual_loads(mutants, packages, n), n)[k - 1]


def part_mutants(mutants: list[dict], part: str) -> list[str]:
    """The ids of the mutants of a part PACKAGE#I/M. Two neighbours go to two parts, since those of one file often cost the same."""
    package, _, shard = part.partition("#")
    i, of = parse_shard(shard)
    return sorted(m["id"] for m in mutants if m["package"] == package)[i - 1::of]


def main(argv: list[str]) -> int:
    packages = None
    if len(argv) == 2 and argv[0] == "--part":
        try:
            ids = part_mutants(json.load(sys.stdin), argv[1])
        except ValueError as e:
            print(f"mutate_shard.py: {e}", file=sys.stderr)
            return 2
        if not ids:
            print(f"mutate_shard.py: no mutant is in part {argv[1]}", file=sys.stderr)
            return 2
        print("\n".join(ids))
        return 0
    if len(argv) == 3 and argv[0] == "--packages":
        packages = [p for p in argv[1].split(",") if p]
        argv = argv[2:]
        if not packages:
            print("mutate_shard.py: --packages needs at least one package", file=sys.stderr)
            return 2
    if len(argv) != 1:
        print(f"usage: {sys.argv[0]} [--packages A,B,..] K/N < controls.json, or --part PACKAGE#I/M < controls.json", file=sys.stderr)
        return 2
    try:
        k, n = parse_shard(argv[0])
    except ValueError as e:
        print(f"mutate_shard.py: {e}", file=sys.stderr)
        return 2
    controls = json.load(sys.stdin)
    if packages is not None:
        print("\n".join(manual_shard_packages(controls, packages, k, n)))
        return 0
    parked = parked_names()
    left = sorted({c["package"] for c in controls} & set(parked))
    if left:
        print(f"mutate_shard: parked crates' controls left out (CORAL_PARKED=1 keeps them): {' '.join(left)}",
              file=sys.stderr)
    stale = sorted(set(COST_S) - {c["package"] for c in controls})
    if stale:
        print(f"mutate_shard: COST_S names packages with no control: {' '.join(stale)}", file=sys.stderr)
    print("\n".join(shard_packages(controls, k, n, parked)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
