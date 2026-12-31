#!/usr/bin/env python3
"""Check a serving run's GPU trace for the costs a replayed decode loop must not have.

Reads an Nsight Systems SQLite export (`nsys export --type sqlite`) of a coral-serve (or vLLM) run, collected over the
measured window only (`nsys launch`, then `nsys start` after the warm-up requests and `nsys stop` after the run), and
prints one line per assertion, `PASS`, `FAIL` or `NA`, with the measured value and its limit. Exit 0 when nothing
fails, 1 when an assertion fails, 2 when the trace cannot be read.

A **decode step** is one replay of a decode CUDA graph (`cuGraphLaunch`/`cudaGraphLaunch` of one of the graph execs
replayed most often). Step N's host window is the calls the launching thread makes from launch N up to launch N+1.
The first `--warmup-steps` steps are skipped. A window that also launches kernels eagerly is a mixed iteration. With
`--cuda-graph-trace=node`, each eager kernel is judged on its own: decode work, the fallback check 5 counts, when its
launch configuration (name, grid, block) is one the decode graph runs, or its name and block are and its window holds no
prefill-only kernel (a name the decode graph never runs); a launch with no kernel row counts as decode.

Assertions:
  gap.inter_step     GPU idle from the end of step N's graph to the start of step N+1's, p50 and p99 (ceiling).
  sync.in_loop       host synchronizations per decode step (stream, event, device, context syncs and blocking
                     copies); at most `--allowed-syncs` (default 1, the one delayed readback).
  alloc.after_warmup device or pinned host allocations inside the window: 0.
  api.per_step       runtime and driver calls per decode step, p99 (ceiling).
  eager.fallback     decode kernels launched eagerly inside decode steps: 0 (node trace needed to tell them from
                     prefill; NA in graph mode when any decode window launches eagerly).
  gap.intra_step     kernel-to-kernel gap inside a replayed step, p50 and p99 (ceiling; node trace only).
  streams            streams that run step work (ceiling).
  event_edges        cross-stream event waits per decode step (ceiling).
  overlap.collective per rank (one GPU of one process), the hidden fraction: collective (NCCL) kernel time that
                     overlaps a compute kernel on another stream of the same GPU, over all collective kernel time.
                     Reported (INFO) unless the profile records an `overlap.collective` floor; then judged over
                     the whole window and as the median over decode steps (both >= that floor). The worst step is
                     printed. NA with no collectives, as on one GPU. Collectives run on the compute stream (one
                     stream) until a profile shows overlap pays, so a recorded floor is what makes this a gate.

Ceilings come from `ceilings.json` next to this file, one profile per model, device and workload (`--profile`); a
check with no recorded ceiling prints its value as `NA (no ceiling)` and fails only under `--require-ceilings`.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent

GRAPH_LAUNCH = ("cuGraphLaunch", "cudaGraphLaunch")
KERNEL_LAUNCH = ("cuLaunchKernel", "cudaLaunchKernel", "cuLaunchCooperativeKernel", "cudaLaunchCooperativeKernel",
                 "hipLaunchKernel", "hipModuleLaunchKernel", "hipExtModuleLaunchKernel")
SYNC = ("cudaStreamSynchronize", "cuStreamSynchronize", "cudaEventSynchronize", "cuEventSynchronize",
        "cudaDeviceSynchronize", "cuCtxSynchronize", "hipStreamSynchronize", "hipEventSynchronize",
        "hipDeviceSynchronize")
# A copy the host waits for: the non-async runtime and driver copies.
BLOCKING_COPY = ("cudaMemcpy", "cudaMemcpy2D", "cudaMemcpyToSymbol", "cudaMemcpyFromSymbol", "cuMemcpyDtoH",
                 "cuMemcpyHtoD", "cuMemcpyDtoD", "cuMemcpy", "hipMemcpy")
ALLOC = ("cudaMalloc", "cudaMallocAsync", "cudaMallocHost", "cudaMallocManaged", "cudaMallocPitch", "cudaHostAlloc",
         "cudaHostRegister", "cuMemAlloc", "cuMemAllocAsync", "cuMemAllocHost", "cuMemAllocManaged", "cuMemAllocPitch",
         "cuMemHostAlloc", "cuMemHostRegister", "cuMemCreate", "cuMemAllocFromPoolAsync", "hipMalloc", "hipMallocAsync",
         "hipHostMalloc", "hipMallocManaged", "hipHostRegister")
EVENT_WAIT = ("cudaStreamWaitEvent", "cuStreamWaitEvent", "hipStreamWaitEvent")
COLLECTIVE = re.compile(r"nccl", re.IGNORECASE)  # collective kernels by name (--collective-regex)


def base_name(api: str) -> str:
    """The API name without nsys's version suffix (`cudaMemcpyAsync_v3020` -> `cudaMemcpyAsync`, `cuMemAlloc_v2`)."""
    head, sep, tail = api.rpartition("_v")
    return head if sep and tail.isdigit() else api


def is_one_of(api: str, names: tuple[str, ...]) -> bool:
    b = base_name(api)
    return b in names or any(b.startswith(n + "Ex") or b.startswith(n + "_") for n in names)


@dataclass
class Call:
    start: int
    end: int
    name: str
    tid: int
    corr: int


@dataclass
class Replay:
    start: int
    end: int
    exec_id: int
    corr: int
    stream: int


@dataclass
class Kernel:
    start: int
    end: int
    stream: int
    corr: int
    name: str
    graph: int | None
    sig: tuple = ()  # (name, grid, block): one launch configuration of one kernel
    device: int = 0
    pid: int = 0


@dataclass
class Trace:
    calls: list[Call]
    replays: list[Replay]
    kernels: list[Kernel]
    node_mode: bool
    notes: list[str] = field(default_factory=list)  # nsys's diagnostic messages (DIAGNOSTIC_EVENT text)
    # Kernel-table columns that tell ranks apart (deviceId, globalPid) the export lacks: without them every kernel
    # reads as GPU 0 of process 0, so overlap.collective fails closed rather than pooling GPUs.
    missing_rank_cols: list[str] = field(default_factory=list)


def tables(db: sqlite3.Connection) -> set[str]:
    return {r[0] for r in db.execute("select name from sqlite_master where type='table'")}


def columns(db: sqlite3.Connection, table: str) -> set[str]:
    return {r[1] for r in db.execute(f"pragma table_info({table})")}


def load(path: Path) -> Trace:
    """The calls, graph replays and kernels of nsys SQLite export `path` (raises ValueError when it has no CUDA
    runtime trace)."""
    db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    have = tables(db)
    if "CUPTI_ACTIVITY_KIND_RUNTIME" not in have or "StringIds" not in have:
        raise ValueError(f"{path}: no CUDA API trace (CUPTI_ACTIVITY_KIND_RUNTIME, StringIds); run nsys with -t cuda")
    names = dict(db.execute("select id, value from StringIds"))
    calls = [Call(s, e, names.get(n, str(n)), t, c) for s, e, n, t, c in db.execute(
        "select start, end, nameId, globalTid, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME order by start")]
    replays: list[Replay] = []
    if "CUPTI_ACTIVITY_KIND_GRAPH_TRACE" in have:
        key = "graphExecId" if "graphExecId" in columns(db, "CUPTI_ACTIVITY_KIND_GRAPH_TRACE") else "graphId"
        replays = [Replay(*r) for r in db.execute(
            f"select start, end, {key}, correlationId, streamId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE order by start")]
    kernels: list[Kernel] = []
    node_mode = False
    missing_rank_cols: list[str] = []
    if "CUPTI_ACTIVITY_KIND_KERNEL" in have:
        kc = columns(db, "CUPTI_ACTIVITY_KIND_KERNEL")
        missing_rank_cols = [c for c in ("deviceId", "globalPid") if c not in kc]
        gcol = "graphId" if "graphId" in kc else "NULL"
        ncol = "shortName" if "shortName" in kc else "demangledName"
        dims = ", ".join(d if d in kc else "NULL" for d in ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ"))
        dev = "deviceId" if "deviceId" in kc else "0"
        pid = "globalPid" if "globalPid" in kc else "0"
        kernels = []
        for s, e, st, c, n, g, dv, pd, *d in db.execute(
                f"select start, end, streamId, correlationId, {ncol}, {gcol}, {dev}, {pid}, {dims} "
                "from CUPTI_ACTIVITY_KIND_KERNEL order by start"):
            name = names.get(n, str(n))
            kernels.append(Kernel(s, e, st, c, name, g, (name, *d), dv or 0, pd or 0))
        node_mode = any(k.graph is not None for k in kernels)
    if "META_DATA_CAPTURE" in have:
        mode = db.execute("select value from META_DATA_CAPTURE where name like '%CUDA_GRAPH_TRACE_OPTIONS:MODE'").fetchone()
        if mode and mode[0].lower() == "node":
            node_mode = True
    if not replays and node_mode:
        # Node mode keeps no graph-level rows: rebuild each replay from the kernels its launch ran.
        launch_corr = {c.corr: c for c in calls if is_one_of(c.name, GRAPH_LAUNCH)}
        by: dict[int, list[Kernel]] = {}
        for k in kernels:
            if k.corr in launch_corr and k.graph is not None:
                by.setdefault(k.corr, []).append(k)
        replays = sorted((Replay(min(k.start for k in ks), max(k.end for k in ks), ks[0].graph or 0, corr, ks[0].stream)
                          for corr, ks in by.items()), key=lambda r: r.start)
    notes = []
    if "DIAGNOSTIC_EVENT" in have and "text" in columns(db, "DIAGNOSTIC_EVENT"):
        notes = [r[0] for r in db.execute("select text from DIAGNOSTIC_EVENT order by timestamp") if isinstance(r[0], str)]
    return Trace(calls, replays, kernels, node_mode, notes, missing_rank_cols)


@dataclass
class Step:
    replay: Replay
    launch: Call
    window: list[Call]
    replays: list[Replay] = field(default_factory=list)  # every decode replay of the step, in launch order

    @property
    def end(self) -> int:
        """When the step's last decode replay ends on the GPU."""
        return max(r.end for r in self.replays) if self.replays else self.replay.end


def exec_counts(t: Trace) -> dict[int, int]:
    """Replays per graph exec."""
    count: dict[int, int] = {}
    for r in t.replays:
        count[r.exec_id] = count.get(r.exec_id, 0) + 1
    return count


def decode_steps(t: Trace, warmup: int) -> tuple[list[Step], set[int]]:
    """The decode steps after the first `warmup`, and the decode graph execs: those replayed at least a quarter as
    often as the most replayed one. Execs replayed equally often (within 2%) are one engine step together, as in
    speculative decoding, delimited by the launches of the one with the longest replays."""
    count = exec_counts(t)
    if not count:
        return [], set()
    top = max(count.values())
    decode = {g for g, n in count.items() if 4 * n >= top}
    by_corr = {r.corr: r for r in t.replays if r.exec_id in decode}
    launches = [c for c in t.calls if is_one_of(c.name, GRAPH_LAUNCH) and c.corr in by_corr]
    if not launches:
        return [], decode
    tid = max({c.tid for c in launches}, key=lambda x: sum(1 for c in launches if c.tid == x))
    launches = [c for c in launches if c.tid == tid]
    # Speculative decoding replays several graph execs per engine step at equal counts (MTP: the target, then each
    # drafter). Those are one step, delimited by the exec with the longest replays (the target). Only the execs this
    # thread launches count: with one launching thread per GPU (tensor parallel), another rank's execs replay equally
    # often but never delimit this thread's steps.
    lead = None
    mine = {by_corr[c.corr].exec_id for c in launches}
    if len(mine) > 1 and max(count[g] for g in mine) <= 1.02 * min(count[g] for g in mine):
        dur = {g: sum(r.end - r.start for r in t.replays if r.exec_id == g) / count[g] for g in mine}
        lead = max(mine, key=lambda g: dur[g])
    all_launches = launches
    if lead is not None:
        launches = [c for c in launches if by_corr[c.corr].exec_id == lead]
    thread = [c for c in t.calls if c.tid == tid]
    steps: list[Step] = []
    j = 0
    for i, ln in enumerate(launches):
        nxt = launches[i + 1].start if i + 1 < len(launches) else None
        while j < len(thread) and thread[j].start < ln.start:
            j += 1
        w = []
        k = j
        while k < len(thread) and (nxt is None or thread[k].start < nxt):
            w.append(thread[k])
            k += 1
        if nxt is None:
            break  # the last launch has no closing launch: its window is open
        reps = [by_corr[c.corr] for c in all_launches if ln.start <= c.start and (nxt is None or c.start < nxt)]
        steps.append(Step(by_corr[ln.corr], ln, w, reps))
    return steps[warmup:], decode


def step_syncs(s: Step) -> list[str]:
    """The host synchronizations in step `s`'s window."""
    return [c.name for c in s.window if is_one_of(c.name, SYNC) or base_name(c.name) in BLOCKING_COPY]


def pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


@dataclass
class Line:
    status: str  # PASS, FAIL, NA, or INFO (a measurement with no limit, never a failure)
    name: str
    text: str

    def __str__(self) -> str:
        return f"{self.status:<4} {self.name}: {self.text}"


def ceiling_line(name: str, value: float, limit: float | None, unit: str, detail: str, require: bool,
                 floor: bool = False) -> Line:
    if limit is None:
        return Line("FAIL" if require else "NA", name, f"{value:g}{unit} {detail}(no ceiling recorded)")
    ok = value >= limit if floor else value <= limit
    rel = ">=" if floor else "<="
    return Line("PASS" if ok else "FAIL", name, f"{value:g}{unit} {detail}(limit {rel} {limit:g}{unit})")


def union(ivs: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    """The union of intervals `ivs` as disjoint sorted intervals, returned as their starts and their ends."""
    starts: list[int] = []
    ends: list[int] = []
    for s, e in sorted(ivs):
        if ends and s <= ends[-1]:
            ends[-1] = max(ends[-1], e)
        else:
            starts.append(s)
            ends.append(e)
    return starts, ends


def covered(starts: list[int], ends: list[int], s: int, e: int) -> int:
    """How much of [s, e) the disjoint sorted intervals (starts, ends) cover."""
    i = max(0, bisect.bisect_right(starts, s) - 1)
    cov = 0
    while i < len(starts) and starts[i] < e:
        cov += max(0, min(e, ends[i]) - max(s, starts[i]))
        i += 1
    return cov


def hidden_by_rank(kernels: list[Kernel], collective: re.Pattern = COLLECTIVE) -> dict[tuple[int, int], list[tuple[Kernel, int]]]:
    """Each collective kernel of `kernels` with the part of its time hidden under compute, grouped by rank (process,
    GPU). Hidden means overlapped by a compute (non-collective) kernel of the same process on the same GPU and on
    another stream: a kernel on the collective's own stream runs before or after it, never beside it, and another
    GPU's compute hides nothing on this one."""
    ranks: dict[tuple[int, int], list[Kernel]] = {}
    for k in kernels:
        ranks.setdefault((k.pid, k.device), []).append(k)
    out: dict[tuple[int, int], list[tuple[Kernel, int]]] = {}
    for rank, ks in ranks.items():
        coll = [k for k in ks if collective.search(k.name)]
        if not coll:
            continue
        comp = [k for k in ks if not collective.search(k.name)]
        cover = {st: union([(k.start, k.end) for k in comp if k.stream != st]) for st in {k.stream for k in coll}}
        out[rank] = [(k, covered(*cover[k.stream], k.start, k.end)) for k in coll]
    return out


def overlap_lines(t: Trace, steps: list[Step], t1: int, ceil: dict, collective: re.Pattern = COLLECTIVE,
                  warmup: int = 0) -> list[Line]:
    """The overlap.collective lines: one per rank that runs collectives, over the counted decode steps' GPU time
    (from the first counted step's replay to the last one's end). Step i's window runs from its replay's start to the
    next step's (numbered as sync.in_loop numbers them, warm-up steps included); a collective belongs to the window
    it starts in. The windows come from the launching thread's steps;
    the ranks run in lockstep through their collectives, so one set of windows serves every rank."""
    g0 = steps[0].replay.start
    # A floor only where the profile records one (ceilings_check.py keeps a recorded floor from being lowered);
    # otherwise each rank's line is reported, not judged: collectives run on the compute stream.
    floor = ceil.get("overlap.collective")
    window = [k for k in t.kernels if g0 <= k.start <= t1]
    if window and t.missing_rank_cols:
        # Fail closed: every kernel would read as one rank, and compute on one GPU would hide another's collectives.
        return [Line("FAIL", "overlap.collective", f"the kernel table has no {' or '.join(t.missing_rank_cols)} column: "
                     "ranks cannot be told apart")]
    hid = hidden_by_rank(window, collective)
    if not hid:
        ranks = sorted({(k.pid, k.device) for k in window})
        if len(ranks) > 1:
            # Several ranks (one process on one GPU each) and no collective matched: a wrong pattern or a renamed
            # library, never a pass. Two processes may each number their GPU 0, so a rank is the pair.
            return [Line("FAIL", "overlap.collective", f"kernels ran on {len(ranks)} ranks (process, GPU) {ranks} but "
                         f"none matches the collective pattern /{collective.pattern}/")]
        return [Line("NA", "overlap.collective", f"no collective kernels (/{collective.pattern}/) in the window, "
                     "one GPU")]
    bounds = [s.replay.start for s in steps]
    dup = len({d for _, d in hid}) < len(hid)
    out = []
    for (pid, dev), ks in sorted(hid.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        name = f"overlap.collective.gpu{dev}" + (f".pid{pid}" if dup else "")
        tot = sum(k.end - k.start for k, _ in ks)
        cov = sum(c for _, c in ks)
        frac = cov / tot if tot else 0.0
        per: dict[int, list[int]] = {}
        for k, c in ks:
            w = per.setdefault(max(0, bisect.bisect_right(bounds, k.start) - 1), [0, 0])
            w[0] += c
            w[1] += k.end - k.start
        fr = sorted((c / d if d else 0.0, i) for i, (c, d) in per.items())
        med = pct([f for f, _ in fr], 0.5)
        worst, wi = fr[0]
        if floor is None:
            status, limit = "INFO", "report only: the profile records no overlap.collective floor"
        else:
            status = "PASS" if frac >= floor and med >= floor else "FAIL"
            limit = f"limit >= {floor:g} for the window and the median"
        out.append(Line(status, name,
                        f"{frac:.3f} hidden ({cov / 1e6:.3f} of {tot / 1e6:.3f} ms of collective kernel time under compute "
                        f"on another stream of this GPU, {len(ks)} kernels); per step: median {med:.3f}, worst "
                        f"{worst:.3f} at step {wi + warmup} of {len(per)} steps with collectives ({limit})"))
    return out


def check(t: Trace, warmup: int, allowed_syncs: int, ceil: dict, require: bool, engine: str = "coral",
          collective: re.Pattern = COLLECTIVE) -> list[Line]:
    """Every assertion over trace `t`, in the order the module doc lists them."""
    steps, decode = decode_steps(t, warmup)
    out: list[Line] = []
    # 0. Completeness: nsys says when CUPTI ran out of buffers (events missing anywhere in the window: a dropped sync
    # or allocation would pass unseen). Events left incomplete at the stop, and calls in flight at the start, are
    # reported; the open last window and the warm-up steps already exclude them.
    missing = [n for n in t.notes if "events might be missing" in n]
    dropped = sum(int(m) for n in t.notes for m in re.findall(r"incomplete CUPTI events dropped: (\d+)", n))
    out.append(Line("FAIL" if missing else "PASS", "trace.complete",
                    ("nsys: " + missing[0].split(". To make sure")[0] + " (raise --cuda-flush-interval)") if missing
                    else f"no CUPTI buffer exhaustion reported; {dropped} incomplete events dropped at the stop"))
    if not steps:
        return [Line("FAIL", "steps", f"no decode step after {warmup} warm-up steps: no graph replay in the window "
                     "(a run that never replays fails every check, it is not a pass)")]
    counts = exec_counts(t)
    other = ", ".join(f"{g} x{n}" for g, n in sorted(counts.items()) if g not in decode) or "none"
    per = max(len(s.replays) for s in steps)
    grouped = f", {per} replays per engine step (speculative)" if per > 1 else ""
    out.append(Line("PASS", "steps", f"{len(steps)} decode steps (graph execs {sorted(decode)}{grouped}), {warmup} warm-up "
                    f"steps skipped, {'node' if t.node_mode else 'graph'} trace; other graph execs (replays): {other}"))
    # 1. inter-step GPU idle gap.
    gaps = [(b.replay.start - a.end) / 1e3 for a, b in zip(steps, steps[1:])]
    if gaps:
        out.append(ceiling_line("gap.inter_step.p50", round(pct(gaps, 0.5), 1), ceil.get("gap.inter_step.p50_us"),
                                " us", "", require))
        out.append(ceiling_line("gap.inter_step.p99", round(pct(gaps, 0.99), 1), ceil.get("gap.inter_step.p99_us"),
                                " us", "", require))
    # 2. host syncs per step.
    def eager(s: Step) -> bool:
        return any(is_one_of(c.name, KERNEL_LAUNCH) for c in s.window)

    per = [(i + warmup, step_syncs(s), eager(s)) for i, s in enumerate(steps)]
    bad = [p for p in per if len(p[1]) > allowed_syncs]
    pure = [len(p[1]) for p in per if not p[2]]
    worst = max(per, key=lambda p: len(p[1]))
    kinds = ", ".join(f"{sum(1 for x in worst[1] if base_name(x) == k)} {k}" for k in sorted({base_name(x) for x in worst[1]}))
    out.append(Line("FAIL" if bad else "PASS", "sync.in_loop",
                    f"{len(bad)} of {len(steps)} steps over {allowed_syncs} (pure decode steps: max "
                    f"{max(pure) if pure else 0}, median {pct(pure, 0.5) if pure else 0}); worst step {worst[0]}"
                    f"{' (mixed)' if worst[2] else ''}: {kinds or 'none'}"))
    # 3. allocations after warm-up: anywhere from the first counted step on.
    t0 = steps[0].launch.start
    allocs = [c for c in t.calls if c.start >= t0 and is_one_of(c.name, ALLOC)]
    early = [c for c in t.calls if c.start < t0 and is_one_of(c.name, ALLOC)]
    out.append(Line("FAIL" if allocs else "PASS", "alloc.after_warmup",
                    f"{len(allocs)} allocations after warm-up (allowed 0)"
                    + (": " + ", ".join(sorted({base_name(c.name) for c in allocs})) if allocs else "")
                    + (f"; {len(early)} in the window before it ("
                       + ", ".join(sorted({base_name(c.name) for c in early})) + ")" if early else "")))
    # 4. API calls per step.
    api = [len(s.window) for s in steps if not any(is_one_of(c.name, KERNEL_LAUNCH) for c in s.window)]
    kind = "pure"
    if not api:  # an engine whose every step launches eager work (vLLM): count over all steps, said so
        api, kind = [len(s.window) for s in steps], "mixed (no step is pure)"
    out.append(ceiling_line("api.per_step.p99", pct(api, 0.99), ceil.get("api.per_step.p99"), "",
                            f"calls over {len(api)} {kind} decode steps ", require))
    # 5. eager launches per step (information: an engine with by-design eager work per step shows it here), then the
    # fallback.
    per_eager = [sum(1 for c in s.window if is_one_of(c.name, KERNEL_LAUNCH)) for s in steps]
    out.append(Line("INFO", "eager.per_step", f"median {pct(per_eager, 0.5)}, max {max(per_eager)} eager kernel launches "
                    f"per decode step; {sum(1 for n in per_eager if n)} of {len(steps)} steps launch any"))
    mixed = [s for s in steps if any(is_one_of(c.name, KERNEL_LAUNCH) for c in s.window)]
    if not mixed:
        out.append(Line("PASS", "eager.fallback", "0 eager launches inside decode steps"))
    elif not t.node_mode:
        n = sum(1 for s in mixed for c in s.window if is_one_of(c.name, KERNEL_LAUNCH))
        out.append(Line("NA", "eager.fallback", f"{len(mixed)} decode windows launch {n} kernels eagerly; a graph-mode "
                        "trace cannot tell prefill from eager decode (rerun with --cuda-graph-trace=node)"))
    else:
        # Each eager kernel on its own. Decode work, the fallback: its launch configuration (name, grid, block) is one
        # the decode graph runs; or its name and block are, and its window holds no prefill-only kernel (a name the
        # decode graph never runs), as when a batch size with no captured graph runs the decode kernels eagerly at a
        # new grid. A decode-graph name at another grid counts as prefill only beside a prefill-only kernel (a
        # prefill's norms, ropes and adds share names with the decode graph's, at the prompt's rows). A launch with no
        # kernel row to judge counts as decode (fail closed).
        dec_sigs = {k.sig for k in t.kernels if k.graph is not None}
        dec_nb = {(k.sig[0], *k.sig[4:]) for k in t.kernels if k.graph is not None}
        dec_names = {k.name for k in t.kernels if k.graph is not None}
        launched = {k.corr: k for k in t.kernels if k.graph is None}
        fb = other = unmatched = 0
        for s in mixed:
            ks = []
            for c in s.window:
                if not is_one_of(c.name, KERNEL_LAUNCH):
                    continue
                k = launched.get(c.corr)
                if k is None:
                    unmatched += 1
                else:
                    ks.append(k)
            prefill = any(k.name not in dec_names for k in ks)
            for k in ks:
                if k.sig in dec_sigs or (not prefill and (k.sig[0], *k.sig[4:]) in dec_nb):
                    fb += 1
                else:
                    other += 1
        # vLLM launches input preparation, sampling and rejection eagerly every step by design, with generic kernels
        # its graphs also run: reported for the reference table, not judged.
        judged = "FAIL" if fb or unmatched else "PASS"
        out.append(Line("INFO" if engine == "vllm" else judged, "eager.fallback",
                        f"{fb} eager launches of a decode-graph kernel in {len(mixed)} mixed iterations "
                        f"(allowed 0), {unmatched} launches with no kernel row (allowed 0); {other} other (prefill) "
                        "kernels"))
    # 6a. intra-step kernel gaps.
    if t.node_mode:
        by: dict[int, list[Kernel]] = {}
        want = {r.corr for s in steps for r in (s.replays or [s.replay])}
        for k in t.kernels:
            if k.corr in want and k.graph is not None:
                by.setdefault(k.corr, []).append(k)
        ig: list[float] = []
        for ks in by.values():
            ks.sort(key=lambda k: k.start)
            end = ks[0].end
            for k in ks[1:]:
                ig.append(max(0, k.start - end) / 1e3)
                end = max(end, k.end)
        if ig:
            out.append(ceiling_line("gap.intra_step.p50", round(pct(ig, 0.5), 2), ceil.get("gap.intra_step.p50_us"),
                                    " us", "", require))
            out.append(ceiling_line("gap.intra_step.p99", round(pct(ig, 0.99), 2), ceil.get("gap.intra_step.p99_us"),
                                    " us", "", require))
    else:
        out.append(Line("NA", "gap.intra_step", "graph-mode trace (rerun with --cuda-graph-trace=node)"))
    # 6b. streams and event edges.
    t1 = steps[-1].replay.end
    streams = {s.replay.stream for s in steps} | {k.stream for k in t.kernels if t0 <= k.start <= t1}
    out.append(ceiling_line("streams", len(streams), ceil.get("streams"), "", f"{sorted(streams)} ", require))
    edges = [sum(1 for c in s.window if is_one_of(c.name, EVENT_WAIT)) for s in steps]
    out.append(ceiling_line("event_edges.per_step.max", max(edges), ceil.get("event_edges.per_step"), "", "", require))
    # 6c. collective/compute overlap, per rank.
    out += overlap_lines(t, steps, t1, ceil, collective, warmup)
    return out


def require(lines: list[Line], names: list[str]) -> list[Line]:
    """`lines` with every NA line matching one of `names` (exactly, or as a prefix before a dot) turned into a FAIL,
    plus a FAIL for each name no line matches: a required check that did not run is not a pass."""
    def hit(ln: Line, n: str) -> bool:
        return ln.name == n or ln.name.startswith(n + ".")
    out = [Line("FAIL", ln.name, ln.text + " (required)") if ln.status == "NA" and any(hit(ln, n) for n in names)
           else ln for ln in lines]
    out += [Line("FAIL", n, "required, but no such check ran") for n in names if not any(hit(ln, n) for ln in lines)]
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("trace", help="nsys SQLite export (nsys export --type sqlite)")
    ap.add_argument("--profile", help="the ceilings.json profile (model, device, workload) to check against")
    ap.add_argument("--ceilings", default=str(HERE / "ceilings.json"))
    ap.add_argument("--require-ceilings", action="store_true", help="a check with no recorded ceiling fails")
    ap.add_argument("--warmup-steps", type=int, default=8)
    ap.add_argument("--engine", choices=("coral", "vllm"), default="coral",
                    help="vllm: its by-design per-step eager kernels are reported (INFO), not judged as a fallback")
    ap.add_argument("--allowed-syncs", type=int, default=1, help="host syncs allowed per decode step (default 1)")
    ap.add_argument("--collective-regex", default=COLLECTIVE.pattern,
                    help="kernel names (case-insensitive regex) counted as collectives by overlap.collective")
    ap.add_argument("--require", default="", help="comma-separated assertion names (or prefixes) that must not be NA: "
                    "an NA among them fails, as does a name no line matches")
    a = ap.parse_args(argv)
    ceil: dict = {}
    if a.profile:
        try:
            ceil = json.loads(Path(a.ceilings).read_text())["profiles"][a.profile]
        except (OSError, KeyError, ValueError) as e:
            print(f"FAIL ceilings: profile {a.profile!r} not readable from {a.ceilings}: {e!r}")
            return 2
    try:
        t = load(Path(a.trace))
    except (ValueError, sqlite3.Error) as e:
        print(f"FAIL trace: {e}")
        return 2
    lines = require(check(t, a.warmup_steps, a.allowed_syncs, ceil, a.require_ceilings, a.engine,
                          re.compile(a.collective_regex, re.IGNORECASE)),
                    [r for r in a.require.split(",") if r])
    for ln in lines:
        print(ln)
    fails = sum(1 for ln in lines if ln.status == "FAIL")
    print(f"trace_check: {fails} FAIL, {sum(1 for ln in lines if ln.status == 'PASS')} PASS, "
          f"{sum(1 for ln in lines if ln.status == 'NA')} NA, {sum(1 for ln in lines if ln.status == 'INFO')} INFO")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
