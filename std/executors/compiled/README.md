# coral-executor-compiled

**An experiment of expressiveness. No hardware, no simulation, outside Coral's release claim, and no server may link it** (`strata.toml`). There is no device behind it: the compiler checks that the parts fit, and no step has ever run.

## Role

Shows that an accelerator that runs one precompiled program for a whole step, as a TPU or Trainium does, fits Coral's public `Executor` and `BatchExecutor`, and so `Runtime` with a controller.

- `src/device.rs`: `CompiledDevice`, what a vendor's binding would do: load a program, make an empty state, submit a step, finish it, close. Program, state and running step are opaque. A step takes the state by value, so nobody can use one that a
  step has or had, whether the device takes the buffer over or writes another one. A submission is refused, or it is uncertain; the two are never one.
- `src/executor.rs`: `CompiledExecutor`, one request and one step on its way.
- `tests/compose.rs`: the example. It puts any `CompiledDevice` under Coral's `Runtime` with a small controller. Its own `NoDevice` refuses its program, and its states are of a type without a value, so it cannot pretend to run a step. That refusal is
  the one thing that runs.

## What it does not have

It has no clients: its request is given as it is made, and whoever asks its queue is refused. It has no batches, pages, prefix cache, kept states, auxiliary inputs, proposed tokens or preemption, and says so by the interface's own word: `None`, 0,
`false`, `Err`, or a refusal. Two calls have no word for "not supported": `set_proposed_tokens` and `swap_batched_requests` do nothing. A step that the device refuses stops
the executor, with the device's reason.

## Checked

Verus reads the crate for panics and overflows and holds it against the contracts of `coral-runtime-executor`. Of those facts `closed_by` is defined here: a close is of this executor's own device. `whole` keeps its default, `true`, which says nothing. Nothing is proved of a
device, of a program or of a token.

## Trust

None: no `external_body`, no axiom, no unsafe code, no trust assumption.

## Entry points

`device::CompiledDevice`, `executor::CompiledExecutor::open`, `tests/compose.rs`.
