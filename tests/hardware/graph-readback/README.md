# graph-readback

## Role

A hardware probe of whole-step graph capture on MI210, through the HIP FFI (`std/drivers/hip`).
It opens the process's pinned ROCm closure (`std/kernels/mi210/kernels/rocm/closure-files`) before the runtime, as
the served engine does, and on two GPUs the reviewed RCCL tuner through `PinnedTuner`. It captures one whole served
step as one graph per GPU: every launch of one step class of a served program, in
program order (embed, every layer's kernels and hipBLASLt products, the in-place all-reduces, the head, the
all-gather, the logits permute and the sampler). The program comes from a program file (`src/program.rs` gives the
format), written from a served build's frozen lowered dump; the code objects are the served ones
(`std/kernels/mi210/kernels/gfx90a`, each checked against its manifest's digest) and the products run at their pinned
hipBLASLt picks (`.../hipblaslt`).

Before the first launch it reads the graph's nodes and edges back and compares them with the launch list:

- a kernel launch must add exactly one kernel node with its function, grid, block, dynamic shared bytes and parameter
  bytes (read through hip-ffi's `graph_node_params`); a library call (hipBLASLt, RCCL) one or more library nodes;
- between two consecutive calls, every last node of the first is ordered before every first node of the next. Edges
  are compared by closure: an extra read-back edge is accepted, and counted, only when the expected edges already give
  a path from its start to its end (RCCL links consecutive collectives on one communicator); any other extra edge, and
  every missing one, is reported.

Four controls run on the same read-back: one kernel node, and one edge between two calls, removed from the expected
list must each be reported; an edge the order implies must be accepted, and the same edge reversed reported. Every
re-capture's read-back is compared the same way. Then, against the same launches run eagerly:

- no compared activation value may be non-finite, each byte counted in the element type of the launch that last wrote
  it (the kernels' `.family` files; products and collectives bf16); bytes no launch writes are reported apart;
- 10,000 captured and 10,000 eager steps in alternating blocks; each block's last step runs on cleared outputs and
  is compared bit for bit with the eager reference (every activation byte, the picks, the error word and the KV slots
  the step writes); step latency, median and p99, captured against eager at most 1% slower, with the eager/eager
  noise floor;
- depth 2: step k + 1 launched before step k is synchronized;
- 100 re-captures, each read back and replayed once on cleared outputs: recording, instantiation and read-back time,
  and device free memory over the live graphs;
- the RESULT line is printed before the teardown, which then runs in the served order on every rank together, under
  the watchdog: barrier, stream sync, drop the runtime (which destroys every graph), barrier, then the communicator,
  which the HIP FFI aborts (a communicator torn down while its graphs live can hang, measured on MI210).

## Trust

Outside the claim, and nothing depends on it: evidence for the vendor rows the FFI trusts (`hip-vendor`,
`graph-edges`, `graph-faithful-replay`).

## Entry points

```
graph-readback dry|refusals|run --kernels coral/std/kernels/mi210/kernels --objs OBJ --lt-tree LT --program P0 [P1]
    [--rccl librccl.so.1 --rccl-sha HEX --tuner coral_tuner.so] [--out O --steps N --recaptures R --depth2 N --diag|--slots]
graph-readback lt-query --pick ENTRY --rows R,..   |   lt-time --table T     (same --kernels, --objs, --lt-tree)
```

One `--program` per rank. `dry` checks every call, object, library pin and the refused environment, loading nothing;
`refusals` feeds it bad inputs that must each be refused before any GPU call; it needs `--rccl`, which it offers as a
wrong tuner. After the read-back check, `--diag` runs a launch-by-launch typed check with planted values in place of the
timed runs. `--slots` likewise runs only two records in flight on separate buffers (one graph per slot, one stream, each
slot refilled after its own completion) for `--depth2` steps, each compared with an interleaved eager pass; with
`--chain` the two slots continue one sequence. `lt-query` and `lt-time` query and time hipBLASLt picks. GPU modes refuse
(exit 4) unless `CORAL_GPU_LEASE` equals `SLURM_JOB_ID`. Exit: 0 pass, 1 check failed, 2 error, 3 hang (120 s start-up, then 10 s idle), 4 refused.
