"""Lays the cases of [`run_ranks`] as files for a run on real chips: inputs, expected numbers, limits, planted faults, sick rows. Computes in numpy alone and runs no program.

    lay_ranks.py FOLDER OUT [NAME-PART]

FOLDER as for run_ranks.py. OUT gets programs.txt and a folder a program with its .npy files and `cases.json`: `takes` and `gives` (slot name, element, shape, chip or null for all), `cases` (`name`, `inputs` by slot, `must` pass or fail, its own `wanted` or none)
and `wanted` (by slot: `numbers`, `limit` or null for equal bits, `rows` that count). Arrays of bf16 and ui16 lie as 16 bits.

**The limits for the chips, fixed before any run there.** They are run_ranks.py's, whose U |y| to spare is above what a chip's own functions lose (measured on v5e, hw-results 2226: logistic up to 49 x 2^-23 of the value for gates above -60, exp up to
44 x 2^-23), with two additions. An attention's weights: exp is off by up to 44 x 2^-23 in the numerator and in the sum, so 88 x 2^-23 of sum p |v| more. And 2^-126 for every number that is computed: the chips give 0 for a denormal."""
import json
import re
import sys
from pathlib import Path

import numpy as np

import run_ranks as rr

TINY, OF_EXP = 2.0**-126, 88 * 2.0**-23


def save(folder, name, x):
    """The rows that have a number are written, the others stay a hole of the file."""
    x = x.view(np.uint16) if x.dtype == rr.BF16 else x
    at = np.lib.format.open_memmap(folder / f"{name}.npy", "w+", x.dtype, x.shape)
    if x.nbytes > 1 << 26:
        rows = np.flatnonzero(x.reshape(len(x), -1).any(1))
        for part in np.array_split(rows, max(1, len(rows) // 4096)):
            at[part] = x[part]
    else:
        at[...] = x
    at.flush()
    return f"{name}.npy"


def told(folder, prefix, want):
    said = {}
    for slot, (numbers, limit, rows) in want.items():
        numbers = numbers.view(np.uint16) if numbers.dtype == rr.BF16 else numbers
        if limit is None:
            said[slot] = {"numbers": save(folder, f"{prefix}-{slot}", numbers), "limit": None, "rows": len(numbers)}
            continue
        rows = len(numbers) if rows is None else rows
        finite = np.isfinite(numbers).all(1)
        # The last row of the gates has infinities and NaN: a run on the chips compares the rows before it, which have to be free of them.
        rows = rows if finite[:rows].all() else int(np.argmin(finite))
        numbers, limit = np.where(np.isfinite(numbers), numbers, 0), np.where(np.isfinite(limit), limit, 0)
        said[slot] = {"numbers": save(folder, f"{prefix}-{slot}", numbers.astype(np.float32)), "limit": save(folder, f"limit-{prefix}-{slot}", (limit + TINY).astype(np.float32)), "rows": rows}
    return said


def tokens(want, sick=None):
    """The one choice of a row, the same on each chip."""
    out = {}
    for slot, (logits, _, _) in want.items():
        chosen = np.argmax(logits, 1).astype(np.int64)
        if sick is not None:
            chosen[sick] = -2
        out[slot] = (chosen, None, None)
    return out


def lay(p, stem, folder):
    folder.mkdir(parents=True)
    values = rr.given(p, stem, np.random.default_rng(7))
    want = rr.wanted(p, stem, values)
    of = {name: save(folder, name, x) for name, x in values.items() if name != "told"}
    cases = [{"name": "right", "inputs": dict(of), "must": "pass"}]
    for n, (fault, planted) in enumerate(rr.faults_of(p, stem, values)):
        inputs = dict(of)
        if "exchanged" in fault:
            a, b = re.match(r"(\w+) and (\w+)", fault).groups()
            inputs[a], inputs[b] = of[b], of[a]
        else:
            a = fault.split()[0]
            inputs[a] = save(folder, f"fault{n}-{a}", planted[a])
        cases.append({"name": fault, "inputs": inputs, "must": "fail"})
    also = {}
    if stem == "attend":
        for rank, (_, y, moved, _, middle, _) in enumerate(values["told"]):
            _, _, rows = want[f"out{rank}"]
            y_, limit, _ = want[f"out{rank}"]
            exp = values["told"][rank][3] / rr.U * OF_EXP
            want[f"out{rank}"] = (y_, limit + exp, rows)
            also[f"out{rank}"] = (y, moved + 2 * rr.U * np.abs(y) + middle + exp, rows)
    if stem.endswith("heads_sampled"):
        picks = values.get("pick_rows")
        row = 3 if picks is None else int(picks[3])
        sick = [("sick row on all chips", row, range(8), 3), ("sick row on chip 4 alone", row, [4], 3)]
        if picks is not None:
            sick.append(("sick row that is not picked", next(t for t in range(len(values["x0"])) if t not in picks), range(8), None))
        kept = {k: w for k, w in want.items() if k.startswith("k")}
        chosen = {k: w for k, w in want.items() if k.startswith("out")}
        want = {**kept, **tokens(chosen)}
        for n, (name, at, ranks, gone) in enumerate(sick):
            inputs, own = dict(of), {k: (w[0].copy(), None, None) for k, w in kept.items()}
            for rank in ranks:
                x = values[f"x{rank}"].copy()
                x[at, 11] = 0x7FC0
                inputs[f"x{rank}"] = save(folder, f"sick{n}-x{rank}", x)
                if gone is not None and kept:
                    own[f"k{rank}"][0][gone, 11] = 0x7FC0
            cases.append({"name": name, "inputs": inputs, "must": "pass", "wanted": told(folder, f"sick{n}", {**own, **tokens(chosen, gone)})})
    arrays = lambda all_: [[p.slots[s], next(n for n, t in rr.TYPES.items() if t is e), list(shape), chip] for s, e, shape, chip in all_]  # noqa: E731
    said = {"program": p.name, "takes": arrays(p.takes), "gives": arrays(p.gives), "cases": cases, "wanted": told(folder, "wanted", want)}
    if also:
        said["also"] = {"against weights rounded to bf16": told(folder, "rounded", also)}
    (folder / "cases.json").write_text(json.dumps(said, indent=1))


def main():
    source, out, part = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else ""
    slots = {line.split()[0]: line.split()[1:] for line in (source / "slots").read_text().splitlines()}
    names = dict(line.split() for line in (source / "names").read_text().splitlines())
    out.mkdir(parents=True, exist_ok=True)
    (out / "programs.txt").write_text("".join(f"{n}\n" for n in names))
    for name, digest in names.items():
        if part not in name:
            continue
        stem = re.match(r"all8_([a-z_]*?)_[a-z]+\d", name)[1]
        lay(rr.Program(name, (source / "texts" / f"{digest}.mlir").read_text(), slots[name]), stem, out / name)
        print("laid", name, flush=True)


if __name__ == "__main__":
    main()
