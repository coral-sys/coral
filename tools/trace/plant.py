#!/usr/bin/env python3
"""Plant a defect into a copy of a real nsys SQLite trace, to see that trace_check.py catches it there.

`plant.py IN OUT sync|malloc` copies IN to OUT and adds one host call on the decode loop's thread, in the middle of
a decode step past the warm-up steps: an extra `cudaStreamSynchronize` (`sync`) or a `cudaMalloc` (`malloc`).
`plant.py control TRACE WORKDIR` runs both on TRACE: the checker must count the planted call (one more sync in that
step, one more allocation after warm-up) and fail its check. A checker that misses either is broken, and the
exit code is 1.
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import trace_check as tc  # noqa: E402

API = {"sync": "cudaStreamSynchronize_v3020", "malloc": "cudaMalloc_v3020"}


def plant(src: Path, dst: Path, kind: str, warmup: int = 8) -> int:
    """Write `src` with one planted `kind` call to `dst`; return the decode step index it sits in."""
    steps, _ = tc.decode_steps(tc.load(src), warmup)
    if len(steps) < 3:
        raise ValueError(f"{src}: {len(steps)} decode steps after warm-up, too few to plant into")
    mid = len(steps) // 2
    s = steps[mid]
    end = s.window[-1].end if s.window else s.launch.end
    at = (s.launch.end + end) // 2
    shutil.copyfile(src, dst)
    db = sqlite3.connect(dst)
    row = db.execute("select id from StringIds where value = ?", (API[kind],)).fetchone()
    if row:
        nid = row[0]
    else:
        nid = db.execute("select coalesce(max(id), 0) + 1 from StringIds").fetchone()[0]
        db.execute("insert into StringIds (id, value) values (?, ?)", (nid, API[kind]))
    corr = db.execute("select coalesce(max(correlationId), 0) + 1 from CUPTI_ACTIVITY_KIND_RUNTIME").fetchone()[0]
    cols = [r[1] for r in db.execute("pragma table_info(CUPTI_ACTIVITY_KIND_RUNTIME)")]
    vals = {"start": at, "end": at + 1, "eventClass": 0, "globalTid": s.launch.tid, "correlationId": corr,
            "nameId": nid, "returnValue": 0}
    use = [c for c in cols if c in vals]
    db.execute(f"insert into CUPTI_ACTIVITY_KIND_RUNTIME ({', '.join(use)}) values ({', '.join('?' for _ in use)})",
               [vals[c] for c in use])
    db.commit()
    db.close()
    return mid + warmup


def control(src: Path, work: Path, warmup: int = 8) -> list[tc.Line]:
    """Both controls on real trace `src`, one line each. Sync: the checker's step model must count exactly one more
    sync in the planted step (whatever the loop's own syncs: on a fixture with none, test_plant.py shows that one call
    fails `sync.in_loop`). Allocation: the count after warm-up must grow by one and `alloc.after_warmup` FAIL."""
    t = tc.load(src)
    steps, _ = tc.decode_steps(t, warmup)
    out = []
    for kind in ("sync", "malloc"):
        dst = work / f"planted-{kind}.sqlite"
        try:
            step = plant(src, dst, kind, warmup)
        except ValueError as e:
            out.append(tc.Line("FAIL", f"control.{kind}", str(e)))
            continue
        pt = tc.load(dst)
        if kind == "sync":
            psteps, _ = tc.decode_steps(pt, warmup)
            i = step - warmup
            n0 = len(tc.step_syncs(steps[i]))
            n1 = len(tc.step_syncs(psteps[i])) if i < len(psteps) else -1
            ok = n1 == n0 + 1
            text = f"syncs the checker counts in step {step}: {n0} -> {n1}"
        else:
            def allocs(tr: tc.Trace) -> int:
                ss, _ = tc.decode_steps(tr, warmup)
                return sum(1 for c in tr.calls if ss and c.start >= ss[0].launch.start and tc.is_one_of(c.name, tc.ALLOC))
            a0, a1 = allocs(t), allocs(pt)
            ln = {x.name: x for x in tc.check(pt, warmup, 1, {}, False)}.get("alloc.after_warmup")
            ok = a1 == a0 + 1 and ln is not None and ln.status == "FAIL"
            text = f"allocations after warm-up: {a0} -> {a1}; alloc.after_warmup: {ln.status if ln else 'missing'}"
        out.append(tc.Line("PASS" if ok else "FAIL", f"control.{kind}", f"{API[kind]} planted in decode step {step}: {text}"))
    return out


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "control":
        lines = control(Path(argv[1]), Path(argv[2]))
        for ln in lines:
            print(ln)
        return 1 if any(ln.status == "FAIL" for ln in lines) else 0
    if len(argv) != 3 or argv[2] not in API:
        print("usage: plant.py IN OUT sync|malloc  |  plant.py control TRACE WORKDIR", file=sys.stderr)
        return 2
    step = plant(Path(argv[0]), Path(argv[1]), argv[2])
    print(f"planted {API[argv[2]]} in decode step {step}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
