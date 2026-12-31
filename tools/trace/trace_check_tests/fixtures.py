"""Small Nsight Systems SQLite traces for trace_check.py's tests: the tables and columns nsys's export writes, holding a
clean replayed decode loop, or one with a planted defect.

A clean step: the host launches the decode graph, queues the next step's inputs (`cudaMemcpyAsync`), records an event
and makes the one allowed readback sync (`cudaStreamSynchronize`). On the GPU the graph runs `KERNELS` kernels back to
back on stream 7, with a 30 us gap before the next step.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Callable

KERNELS = ("dec_norm", "dec_attn", "dec_mlp")
# A prefill shares the decode graph's elementwise kernels (here dec_norm) and adds its own.
PREFILL = ("dec_norm", "pf_attn", "pf_mlp")
STREAM = 7
TID = 4242
DECODE_EXEC = 17


def build(path: Path, steps: int = 24, *, node: bool = True, sync_at: int | None = None,
          malloc_at: int | None = None, eager_decode_at: int | None = None, prefill_at: int | None = None,
          no_graphs: bool = False, lost_launch_at: int | None = None, eager_rows: int = 32, drafters: int = 0,
          cupti_missing: bool = False) -> Path:
    """Write a trace of `steps` decode steps to `path`. Plants, by step index: an extra `cudaStreamSynchronize`
    (`sync_at`), a `cudaMalloc` (`malloc_at`), the decode kernels launched eagerly (`eager_decode_at`), an eager prefill
    iteration (`prefill_at`; at the same step as `eager_decode_at`, both in one window), an eager launch whose kernel
    row is missing (`lost_launch_at`). `eager_rows`: the grid rows of the eager decode kernels (32, the captured
    batch, or another: a batch size with no captured graph). `drafters`: that many more graph execs replayed after
    the decode graph in every step, one short kernel each (speculative decoding's drafter graphs). `cupti_missing`:
    nsys's diagnostic that CUPTI ran out of buffers. `no_graphs`: every step eager, no replay at all. `node`: kernels inside graphs
    carry their graph id (`--cuda-graph-trace=node`); else the export keeps one graph-level row per replay. Decode
    kernels run a 32-row grid (the batch), prefill kernels a 512-row grid (the prompt), names shared or not."""
    path.unlink(missing_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
        create table StringIds (id integer primary key, value text);
        create table CUPTI_ACTIVITY_KIND_RUNTIME (start int, end int, eventClass int, globalTid int, correlationId int,
            nameId int, returnValue int, callchainId int);
        create table CUPTI_ACTIVITY_KIND_GRAPH_TRACE (start int, end int, deviceId int, contextId int, greenContextId int,
            streamId int, correlationId int, globalPid int, graphId int, graphExecId int);
        create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int, deviceId int, contextId int, greenContextId int,
            streamId int, correlationId int, globalPid int, demangledName int, shortName int, mangledName int,
            graphNodeId int, graphId int, gridX int, gridY int, gridZ int, blockX int, blockY int, blockZ int);
        create table META_DATA_CAPTURE (name text, value text);
        create table DIAGNOSTIC_EVENT (timestamp int, timestampType int, source int, severity int, text text,
            globalPid int);
    """)
    ids: dict[str, int] = {}

    def sid(s: str) -> int:
        if s not in ids:
            ids[s] = len(ids) + 1
            db.execute("insert into StringIds values (?, ?)", (ids[s], s))
        return ids[s]

    corr = [1000]
    now = [1_000_000]

    def call(name: str, dur: int = 2_000) -> int:
        corr[0] += 1
        db.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?, ?, 0, ?, ?, ?, 0, 0)",
                   (now[0], now[0] + dur, TID, corr[0], sid(name)))
        now[0] += dur + 1_000
        return corr[0]

    gpu = [2_000_000]

    def kernel(name: str, c: int, graph: int | None, rows: int = 32) -> None:
        db.execute("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?, 0, 1, 0, ?, ?, 0, ?, ?, ?, ?, ?, ?, 1, 1, 128, 1, 1)",
                   (gpu[0], gpu[0] + 50_000, STREAM, c, sid(name), sid(name), sid(name),
                    None if graph is None else 1, graph, rows))
        gpu[0] += 52_000

    db.execute("insert into DIAGNOSTIC_EVENT values (0, 1, 3, 1, 'Profiling has started.', 0)")
    if cupti_missing:
        db.execute("insert into DIAGNOSTIC_EVENT values (9, 1, 1, 1, ?, 0)",
                   ("Number of CUPTI events produced: 659215, CUPTI buffers: 49 of 50. Some CUPTI events might be "
                    "missing. To make sure all the events are collected, let the application run until it quits.",))
    db.execute("insert into META_DATA_CAPTURE values ('PROCESS_0:CUDA_GRAPH_TRACE_OPTIONS:MODE', ?)",
               ("Node" if node else "Graph",))
    for i in range(steps):
        if i == prefill_at:
            for k in PREFILL:
                kernel(k, call("cuLaunchKernel"), None, rows=512)
        if no_graphs or i == eager_decode_at:
            for k in KERNELS:
                kernel(k, call("cuLaunchKernelEx"), None, rows=eager_rows)
        if i == lost_launch_at:
            call("cuLaunchKernel")
        if not no_graphs:
            c = call("cuGraphLaunch")
            start = gpu[0]
            if node:
                for k in KERNELS:
                    kernel(k, c, DECODE_EXEC)
            else:
                gpu[0] += 52_000 * len(KERNELS)
                db.execute("insert into CUPTI_ACTIVITY_KIND_GRAPH_TRACE values (?, ?, 0, 1, 0, ?, ?, 0, 16, ?)",
                           (start, gpu[0] - 2_000, STREAM, c, DECODE_EXEC))
        for d in range(drafters):
            c = call("cuGraphLaunch")
            if node:
                kernel(f"draft{d}", c, DECODE_EXEC + 1 + d)
            else:
                db.execute("insert into CUPTI_ACTIVITY_KIND_GRAPH_TRACE values (?, ?, 0, 1, 0, ?, ?, 0, 16, ?)",
                           (gpu[0], gpu[0] + 50_000, STREAM, c, DECODE_EXEC + 1 + d))
                gpu[0] += 52_000
        call("cudaMemcpyAsync_v3020")
        call("cudaEventRecord_v3020")
        if i == malloc_at:
            call("cudaMalloc_v3020")
        call("cudaStreamSynchronize_v3020", 40_000)
        if i == sync_at:
            call("cudaStreamSynchronize_v3020", 40_000)
        gpu[0] += 30_000
    db.commit()
    db.close()
    return path


COMPUTE_STREAM = 7
COMM_STREAM = 8


def build_tp(path: Path, steps: int = 24, *, ranks: int = 2, hidden: Callable[[int, int], float] = lambda r, i: 1.0,
             coll_us: Callable[[int, int], int] = lambda r, i: 100, same_stream: bool = False,
             cross_gpu: bool = False, drop_column: str | None = None, process_per_rank: bool = False) -> Path:
    """Write a node-mode trace of a tensor-parallel decode loop on `ranks` GPUs, one launching thread per GPU. Each
    step, each rank's decode graph runs a compute kernel on stream 7 and a collective (`ncclDevKernel_AllReduce`) on
    stream 8, with `hidden(rank, step)` of the collective's `coll_us(rank, step)` microseconds overlapping the compute
    kernel (0: the collective starts when compute ends, serialized). Negative controls: `same_stream` puts the
    overlapping compute kernel on the collective's own stream (the compute stream runs serialized before it);
    `cross_gpu` leaves every collective serialized on its own GPU and runs the next GPU's compute beside it. Each
    GPU's streams have their own ids (rank r: 7 + 10r, 8 + 10r), as nsys numbers them per context. `drop_column`:
    leave that column (`deviceId` or `globalPid`) out of the kernel table. `process_per_rank`: each rank is its own
    process (globalPid r) that numbers its GPU 0, as with one process per GPU under CUDA_VISIBLE_DEVICES."""
    path.unlink(missing_ok=True)
    db = sqlite3.connect(path)
    db.executescript("""
        create table StringIds (id integer primary key, value text);
        create table CUPTI_ACTIVITY_KIND_RUNTIME (start int, end int, eventClass int, globalTid int, correlationId int,
            nameId int, returnValue int, callchainId int);
        create table CUPTI_ACTIVITY_KIND_KERNEL (start int, end int, deviceId int, contextId int, greenContextId int,
            streamId int, correlationId int, globalPid int, demangledName int, shortName int, mangledName int,
            graphNodeId int, graphId int, gridX int, gridY int, gridZ int, blockX int, blockY int, blockZ int);
        create table META_DATA_CAPTURE (name text, value text);
    """)
    db.execute("insert into META_DATA_CAPTURE values ('PROCESS_0:CUDA_GRAPH_TRACE_OPTIONS:MODE', 'Node')")
    ids: dict[str, int] = {}
    cols = ("start", "end", "deviceId", "contextId", "greenContextId", "streamId", "correlationId", "globalPid",
            "demangledName", "shortName", "mangledName", "graphNodeId", "graphId", "gridX", "gridY", "gridZ", "blockX",
            "blockY", "blockZ")
    if drop_column:
        db.execute("drop table CUPTI_ACTIVITY_KIND_KERNEL")
        keep = [c for c in cols if c != drop_column]
        db.execute(f"create table CUPTI_ACTIVITY_KIND_KERNEL ({', '.join(keep)})")

    def sid(s: str) -> int:
        if s not in ids:
            ids[s] = len(ids) + 1
            db.execute("insert into StringIds values (?, ?)", (ids[s], s))
        return ids[s]

    corr = [1000]

    def call(name: str, tid: int, at: int, dur: int = 2_000) -> int:
        corr[0] += 1
        db.execute("insert into CUPTI_ACTIVITY_KIND_RUNTIME values (?, ?, 0, ?, ?, ?, 0, 0)",
                   (at, at + dur, tid, corr[0], sid(name)))
        return corr[0]

    def kernel(name: str, rank: int, stream: int, c: int, start: int, end: int) -> None:
        dev, pid = (0, rank) if process_per_rank else (rank, 0)
        row = dict(zip(cols, (start, end, dev, 1, 0, stream + 10 * rank, c, pid, sid(name), sid(name), sid(name), 1,
                              DECODE_EXEC + 100 * rank, 32, 1, 1, 128, 1, 1)))
        row.pop(drop_column, None)
        db.execute(f"insert into CUPTI_ACTIVITY_KIND_KERNEL ({', '.join(row)}) values ({', '.join('?' * len(row))})",
                   tuple(row.values()))

    host = 1_000_000
    gpu = 2_000_000
    for i in range(steps):
        span = 0
        for r in range(ranks):
            c = call("cuGraphLaunch", TID + r, host + 3_000 * r)
            call("cudaStreamSynchronize_v3020", TID + r, host + 3_000 * r + 3_000, 40_000)
            coll = coll_us(r, i) * 1_000
            comp = max(100_000, coll)
            if cross_gpu:
                # This GPU's collective runs after its own compute; the next GPU's compute runs beside it.
                c0 = gpu + comp * (r % 2)
                s0 = c0 + comp
            elif same_stream:
                # Compute stream serialized before the collective; a compute kernel on the collective's stream "beside" it.
                c0 = gpu
                s0 = gpu + comp
                kernel("dec_attn", r, COMM_STREAM, c, s0, s0 + coll)
            else:
                c0 = gpu
                s0 = gpu + comp - round(hidden(r, i) * coll)
            kernel("dec_mlp", r, COMPUTE_STREAM, c, c0, c0 + comp)
            kernel("ncclDevKernel_AllReduce_Sum_bf16_RING_LL", r, COMM_STREAM, c, s0, s0 + coll)
            span = max(span, s0 + coll - gpu, c0 + comp - gpu)
        gpu += span + 30_000
        host += 60_000
    db.commit()
    db.close()
    return path
