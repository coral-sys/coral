# trace_check: the replayed decode loop, checked from a GPU trace

`trace_check.py` reads an Nsight Systems SQLite export of a short serving run and prints one line per assertion
(`PASS`, `FAIL` or `NA`, the measured value and its limit), then a summary line. Exit 0 when nothing fails, 1 when an
assertion fails, 2 when the trace cannot be read. Python 3 standard library only; no GPU needed to check a trace.

| Assertion | What it measures | Limit |
|---|---|---|
| `gap.inter_step.p50`, `.p99` | GPU idle from the end of decode step N's graph to the start of step N+1's | ceiling |
| `sync.in_loop` | host synchronizations per decode step (stream, event, device and context syncs, blocking copies) | 1 (the delayed readback) |
| `alloc.after_warmup` | device or pinned host allocations after the warm-up steps | 0 |
| `api.per_step.p99` | CUDA runtime and driver calls per pure decode step | ceiling |
| `eager.fallback` | eager launches of a kernel configuration (name, grid, block) the decode graph runs, inside decode steps, plus eager launches with no kernel row (node trace needed) | 0 |
| `gap.intra_step.p50`, `.p99` | kernel-to-kernel gap inside a replayed step (node trace only) | ceiling |
| `streams`, `event_edges.per_step.max` | streams running step work; cross-stream event waits per step | ceiling |
| `trace.complete` | nsys reported no CUPTI buffer exhaustion (events missing anywhere would hide a sync) | none |
| `eager.per_step` | eager kernel launches per decode step (INFO, no limit) | none |
| `overlap.collective.gpu<N>` | per rank, the hidden fraction: NCCL kernel time overlapped by a compute kernel on another stream of the same GPU, over all NCCL kernel time; over the window and as the median over steps (NA with no collectives, as on one GPU) | reported; a floor only where the profile records one |

A decode step is one replay of a decode CUDA graph: the graph execs replayed at least a quarter as often as the most
replayed one (execs replayed equally often, as speculative decoding's target and drafters, are one engine step). Its host window is everything the launching thread calls from that launch to the next one. A run with
no replay fails (`steps`), it never passes by having nothing to check.

## The trace format (for any engine, vLLM included)

```
nsys launch --session=S -t cuda --cuda-graph-trace=node <server command>
# boot, then the warm-up requests
nsys start --session=S -o run
# the measured requests
nsys stop --session=S
nsys export --type sqlite -o run.sqlite run.nsys-rep
python3 trace_check.py run.sqlite --profile <profile>
```

Collect only the measured window (`nsys start`/`stop` after warm-up). Add `--cuda-flush-interval=2000` so nsys allocates CUPTI buffers as needed instead of dropping events (`trace.complete`
fails a trace where it dropped them). `--cuda-graph-trace=node` keeps each kernel
inside a replayed graph, which `eager.fallback` and `gap.intra_step` need; a graph-level trace
(`--cuda-graph-trace=graph`) still gives every other check, with those two `NA`. Use the same flags for both engines
so their numbers compare.

## Collective overlap (multi-GPU runs)

A rank is one GPU of one process (the kernel rows' `globalPid` and `deviceId`). For each rank, a collective kernel's
time counts as hidden where a compute kernel (any kernel not matching `--collective-regex`, default `nccl`) runs
beside it on the same GPU and on another stream. Overlap with a kernel on the collective's own stream never counts (one
stream runs its kernels one after another), and neither does compute on another GPU. Each rank prints one line: the
fraction over the whole measured window, and the median and worst over decode steps (a collective belongs to the step
window it starts in). Collectives run on the compute stream (one stream) until a profile shows overlap pays, so the
line is reported (INFO), not judged, unless the profile records an `overlap.collective` floor; then it fails when the
window fraction or the median is below that floor (`ceilings_check.py` keeps a recorded floor from being lowered). A
single exposed step is printed, not failed:
a rank waiting in its collective for a slower peer is a load imbalance, which the median still catches if it is the
common case. NCCL kernels spin while they wait for peers, so the wait for a slower rank counts as collective time.

The check fails closed in two cases. If the kernel table has no `deviceId` or `globalPid` column, ranks cannot be told
apart, so the line fails. If kernels ran on several ranks but none matches the collective pattern (a typo, or a renamed
library), the line also fails; ranks are counted as (process, GPU) pairs, since two processes may each number their
GPU 0. With one rank and no collective, it prints `NA`.

Collectives inside a replayed graph show only in a node trace (`--cuda-graph-trace=node`). For a multi-GPU trace add
`--require steps,overlap.collective`, so a trace with no NCCL kernel in the window fails
instead of passing with `NA`. Trace every rank in one nsys session (one process, or `nsys launch` around the launcher
of every rank) so all ranks share one clock.

## Ceilings

`ceilings.json` holds one profile per model, device and workload, each naming the trace it was recorded from
(commit, GPU, nsys version). Values are recorded, never raised to make a run pass. `ceilings_check.py` (and its test, `test_ceilings_check.py`) refuses a value moved the loose way (a ceiling raised, a
floor lowered, a key removed) relative to the merge base unless that profile's `_basis` names a new trace and a new
rule. `--require-ceilings` makes a missing
value fail, and `--require a,b` makes an `NA` on the named checks fail (for a node-level run ask
`steps`, `eager.fallback` and `gap.intra_step`), so a trace that cannot show a check never exits 0 for it.

## The launch diff: where vLLM's step is quicker than ours

`launch_diff.py OURS THEIRS word:8` (or `prompt:8000`) holds one step of our server against the same step of vLLM's,
launch by launch, and prints the largest loss on top. It reads the kernel recorder's folders, not an Nsight export, and
needs neither a GPU nor a build. For each launch, or each group of alike launches over the layers, it prints the ms of
both sides, the launches, the us of one, and a state: `the same`, `another build` (with the template numbers that
differ, ours|theirs), `another launch grid`, `ours alone` or `theirs alone`.

- Read the groups first, then the lines. A group is the same work on both sides; two lines of one name need not be: a
  routed product may hold the shared experts on one side and not on the other.
- A line that differs is a place to look, not an order to copy. The tool sees names, builds, grids and times, never
  whether two kernels compute the same function: read vLLM's source first. It may compute another one than the model's
  own configuration names; then only its form (rows a block, warps) can be taken.
- A launch without a recorded grid says `grid not recorded` and never `the same`. A kernel whose name carries no
  template numbers says `same name`, for its build is not known: a much longer time a launch at equal rows is the hint
  to look at its grid.
- Times are ms of the card, shared where two kernels run at once. The pauses between kernels are not in the table.
- vLLM's recording does not say how many requests a step holds. Where requests come and go, its mean may rest on smaller
  steps than ours: ask only stretches in which all requests write. Unequal rounds in the header show a hole in a recording.
- The two steps may hold different numbers of rows, and the table does not correct for it: each server fills a prompt
  step up to a size that it has. The header gives the tokens in our step, the further steps that a prompt took, and the
  size that vLLM may have filled its step up to. Ask a size that both have before copying a small loss.

## Tests

`python3 coral/tools/trace/test_launch_diff.py` (under a second) makes recordings of two servers and plants one
difference at a time: a template number, a grid, a launch left out in one layer, shared experts folded into the routed
product, two kernels at once. Each must come out by name, and two equal servers must show none.

`python3 coral/tools/trace/test_trace_check.py` (about 0.2 s) builds fixture traces (`trace_check_tests/fixtures.py`)
and checks a clean loop passes and the negative controls fail: a planted `cudaStreamSynchronize` in the loop, a planted
`cudaMalloc` after warm-up, decode kernels launched eagerly, and a run with no replay. Two-GPU fixtures
(`fixtures.build_tp`) check `overlap.collective`: with no recorded floor every case is reported, not failed; with a
floor of 0.50, fully hidden passes, serialized fails, 0.49 fails and 0.51 passes;
overlap with a kernel on the collective's own stream, or with compute on the other GPU, counts as 0 (both negative
controls fail); each rank is judged alone; and a few long hidden collectives do not mask most steps exposed.

## Known limits

- `eager.fallback` judges each eager kernel by its launch configuration against the decode graph's. An eager decode
  kernel at a grid the graph never ran, inside a window that also runs a prefill-only kernel, counts as prefill: that
  residual case needs an engine marker (an NVTX range per step kind) to tell apart.
- Collectives are found by kernel name (`nccl`). Coral's own communication kernels (a peer copy, a flag handshake) do
  not match: they would count as compute and never be judged. The collective set should come from the kernel
  declarations that are marked as communication, with the name pattern kept only for vLLM traces.
- `--engine vllm` reports vLLM's by-design per-step eager kernels (`eager.fallback` as INFO) rather than failing them.
