# simt-capture

## Role

A hardware probe of `coral-backend-gpu`'s graph capture on one MI210, through the backend's own `Backend` trait
(`pack`, `launch`, `capture`, `replay`, `destroy_graph`), the path the served engine takes.

It opens the GPU from the pinned ROCm closure (`std/kernels/mi210/kernels/rocm/closure-files`), loads the RMS-norm
code object `ind_86034d73` (checked against its manifest's `code-sha256`, its launch digest against the catalog's)
and builds four launches of it from the MI210 catalog's norm contract, 4 rows of hidden 4096 in bf16:

- ops A, B and C read disjoint inputs and weights and write disjoint outputs;
- op D reads A's output (a dependency inside the captured chain);
- with `--blaslt`, a fifth op, the hipBLASLt pick `lt_l31_tp1_o_m4_8c4e3458` (x is A's output, a 4096 x 4096
  weight), runs between C and D, so the graph holds library nodes between kernel nodes.

Inputs and weights are seeded bf16 values; outputs are poisoned (bf16 NaN) before every run. The ops run call by
call on stream 0 and every output is read back: it must be finite, and it is compared with a host f32 reference
within two bf16 steps (printed only). Then the same packed ops are captured once; the backend refuses a graph whose
read-back nodes and edges are not the ops in order. After the capture:

- default: 10 replays (`--replays N`), each on poisoned outputs, all outputs compared bit for bit with the eager run;
- `--varied [N]` (1,000 by default): before each replay new seeded inputs (`x_A`, `x_B`, `x_C`) and norm weights are
  written into the same buffers and the ops run call by call on them; the outputs are poisoned, the graph replayed,
  and every output compared bit for bit with that eager run. It prints `varied replays: K/N equal eager` and the
  first mismatch.

## Trust

Outside the claim, and nothing depends on it: evidence for the capture path's vendor rows (`graph-edges`,
`graph-faithful-replay`) as the backend runs them.

## Entry points

```
simt_capture [--dry-run] [--blaslt] [--replays N | --varied [N]] --repo R --objects O --rocm-root C [--lt-root L]
```

Each path flag falls back to a variable (`CORAL_REPO`, `CORAL_OBJECTS`, `CORAL_ROCM_ROOT`, `CORAL_LT_ROOT`; the module doc
says what each names). `--dry-run` checks every file against its pin and prints `DRY RUN OK`, opening no device.
A GPU run refuses (exit 4) unless `CORAL_GPU_LEASE` equals `SLURM_JOB_ID`. Output: one `replay i: outputs equal
eager: yes|no (...)` line per fixed replay or the varied summary, then `RESULT PASS` or `RESULT FAIL`. Exit: 0 pass,
1 a replay differs, 2 an error or a backend fault (printed with the backend's refusal name), 4 refused.

## Limits

No run of `simt_capture` with this norm is recorded. One device, one stream, one row class, no collective. The 32 MiB
matmul weight is written once. The host reference checks sanity, not a tolerance. The backend checks the graph's edges.

## The other probes

Their runs are the `*-probe` entries of `release/hardware-witnesses.toml`; each covers the commit it names, no later code.
- `src/event_probe/main.rs`: events, stream waits, queries, copies and slot reuse (ten statements, in its module doc). Two run
  alone, on either vendor: `--stored-again` (a slot that the GPU filled, uploaded again), `--beside` (copies beside a step).
- `src/driver_probe/main.rs`: whether the driver keeps what its pages trust it with, on either vendor, every byte of 25 cases (module doc). `tools/driver_runs.py` asks for a run.
- `src/word_probe/main.rs`: whether a step ever reads an old input token, on either vendor (module doc, with its limits).
- `src/abort_probe/main.rs`: half an all-reduce or all-gather on two MI210s, then the abort and teardown (module doc).
- `src/order_probe/main.rs`: the device orders that the engine's proofs trust, on one MI210 or two of one node (module
  doc). A test, never a proof: bit for bit what the same work gives with everything finished after each call.
- `src/replay_cost/main.rs`: what a graph's launch costs on two MI210s (module doc). A measurement, evidence for no row.
