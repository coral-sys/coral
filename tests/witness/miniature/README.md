# coral-witness-miniature

## Role

A small run, written out as data, on which every premise of `theorem_serve` and of the end-to-end theorem (`theorem_e2e`) holds,
so those premises do not contradict each other. Nothing is assumed: no open premise, no `admit`.

The deployment (`b1_` in the names of the code) has two GPUs and two host threads. Two requests share a prefix page, which their decode steps
find through a page table. The model has a duplicated norm, a row-split sum over an all-reduce, a register-fused unit and a two-launch
attention chain. There are four plan invocations: load, prefill, and one decode step for each request. Two runs come with it, one clean
and one in which request 0 overflows.

## Trust

Test code only. No shipped build reaches it, no premise row of the claim is closed by it, and no declared kernel, served path or
kernel contract may cite a contract of the miniature.

## Entry points

- `together::lemma_mini_together`: the clean run meets every premise set of `theorem_e2e`, and `lemma_mini_concludes` is what the
  theorem says of it. `lemma_mini_int_facts`: its integer entry facts are there and are carried.
- `rule::ArgmaxOne`: the step rule. A request gets one token, the index of the larger of two logits.
- `t1_witness::witness_t1(eps)`: every premise of `theorem_serve` on the overflow run, at every tolerance `eps >= 0`, and
  request 1's emission is clean.
- `t1_contained::witness_t1_contained(eps)`: request 0's attention value and token are faults, so not clean; request 1's
  emission is clean, and the valuation gives it `Ok` of what was emitted.
- `bindings_refused::witness_wrong_binding_refused`: the deployment's bindings are right (`bindings_static_ok`); with one output of the
  load step's unit misnamed they are not, by the step that ran.
- `joint::lemma_b1_joint`: both trusted rows about host work hold of each run.
- `deployment::b1_deployment` and `run_with::b1_run_with`: the data.
- `host_past`: what host work did in the trace's memory, it did on its own past; `tests/witness/one-gpu` and `tests/witness/two-gpus` read this one file too (`#[path]`), so it names no run and nothing of this crate

## Limits

It shows that the premises can hold together, not that they catch an error, but for one: a wrong binding (`bindings_refused`).

- `lemma_mini_together` takes plan data and model data that describe the miniature, and a checkpoint file that says its weights (`given`). That such
  data exists is not shown, and neither is that a server would open these plans.
- The step rule is this crate's own. No served rule is used.
- The integer fact is one word at a fixed address: the prefix's page number, 0. No record changes it. No page is freed or reused.
- `pad_slices_all` holds for nothing: the plans have no padded slice.
- The runs are serial: the host waits for each operation before it submits the next. They have no device wait, no
  `Submitted` token, no replayed graph, no staged upload and no two operations in flight, so `unordered_invocations_disjoint` has no unordered
  pair to check.
- Memory is initialized everywhere, and every buffer but the all-reduce's holds its final bytes from the start. Each other
  writer stores what it finds, so the runs would not notice a missing write.
- Nothing here asks whether a contract is declared; there is no kernel behind one.
- Request 0's overflowed token is not emitted in the overflow run, so every emission of that run is clean.
- The table and the page-table write are kernels on the GPUs. The host's one unit reads the emitted token.

## Open items

- Lemma docs: the crate-level `missing_docs` allow (Verus build only) goes with the last undocumented lemma.
