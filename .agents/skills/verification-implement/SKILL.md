---
name: verification-implement
description: Writes or fixes Verus proofs and exec code for one scoped item against an existing design. Use when a task names the hypothesis or lemma to discharge and the work is lemmas, specs, carriers, wiring, and verifier runs. Not for deciding structure (verification-design), reviewing or auditing (verification-review), or cutting solver cost on one function (verus-proof-cost).
---

# Verification implement

Prove one scoped item against an existing design. If the item needs a design decision, stop and use [verification-design](../verification-design/SKILL.md). Inside a parallel proof effort, [prove-child-lemma](../prove-child-lemma/SKILL.md) adds the coordination rules. For trust or specification edits, use [spec-and-trust-change](../spec-and-trust-change/SKILL.md).

## Read first

- [Design principles](../../../docs/principles.md), [architecture](../../../docs/architecture.d/README.md), and the [guarantee](../../../docs/guarantee/README.md).
- `core/spec/` for the words of the claim. Operator meanings live in one place only, with the operator in `std/ops/`.
- What the claim still assumes: `core/spec/premises/` (see [core/spec/premises/README.md](../../../core/spec/premises/README.md)) and [trust/README.md](../../../trust/README.md). What it leaves out: [docs/guarantee/05g-what-is-not-claimed.md](../../../docs/guarantee/05g-what-is-not-claimed.md).

## Before editing

1. **Try the statement first.** Check that the statement was tested on recorded runs, with lying implementations that fail by name and an honest one that passes ([validate-spec](../validate-spec/SKILL.md)). If not, try it now. Return a false or vacuous statement to design with the run that shows it.
2. **Name the gap and draw the evidence path.** Identify the premise or gap your item closes, and trace the evidence path from the top theorem (`theorem_served` in `runtime/serving/src/claim.rs` and `theorem_release` in `core/theorems/src/end_to_end/release_claim.rs`, proving the claim statement `release_claim` in `core/spec/src/claim.rs`) back to the physical effect. A needed fact with no entry is a hole in the theorem: report it instead of working around it.
3. **Start from a green base.** Inventory any pre-existing proof failures first so feedback stays attributable.
4. **Carry facts from their source.** If the path needs a fact an upstream interface discards, make that carrier a prerequisite. Do not reconstruct it downstream or widen an assumption.
5. **Reuse the generic boot checker.** If the item discharges a fact about a structure fixed at server start for one model, check whether the generic verified boot checker covers it or can with a new clause. Extend that checker instead of writing a per-model proof. Per-step logic stays proved statically.
6. **Search before proving.** Use `git grep` to find exported lemmas. If a lemma exists but is not visible, export it; if a narrower or wider version exists, generalize it instead of copying. Arithmetic, sums, and index facts live in `support/math/`; lint `nlarith` refuses `nonlinear_arith` anywhere else.

## Prove against interfaces

- State each lemma over the `requires` and `ensures` of the lemmas it calls and the closed or opaque specs another crate exports, not the bodies behind them.
- Avoid calling `reveal` on a spec function defined in another crate in new code. If you need a fact about it, add or request a consumer lemma in the owning crate and call it.
- Make any new spec that names a representation (layout, encoding, table shape) `#[verifier::opaque]` from the start, and ship it with the consumer lemmas its readers need.

## While proving

- **Capabilities over Booleans.** Gate every memory, stream, or launch effect on a tracked permission token, not a Boolean or ghost flag. Diagnostic or compatibility paths never authorize an action.
- **Replacing a runtime check.** Before deleting a check, name the invariant that replaces it and every mutation that can invalidate it.
- **Reservations.** Every reservation must be consumed or released exactly once across success, refusal, cancel, and error paths. Do not change observable semantics just to ease a proof.
- **Edit loop.** Run `cargo check -p <crate>` between edits, then verify one module per batch (see [verus-traps.md](../verus-proof-cost/verus-traps.md#tooling-and-measurement-traps) for why `touch` is needed):
  ```sh
  touch <crate>/src/lib.rs && cargo verus focus -p <crate> --lib -- --verify-only-module <mod>
  ```
  Confirm the output prints `verifying module <mod>` and `N verified, 0 errors` with `N > 0`. Verify the full edited crate before finishing.
- **Solver cost.** If a function approaches the 1M rlimit line, switch to [verus-proof-cost](../verus-proof-cost/SKILL.md).

## Opaque, closed, and reveal ergonomics

Applies to new code and functions you are already editing; do not sweep untouched files. Follow [Reveal and visibility ergonomics](../verus-proof-cost/verus-traps.md#reveal-and-visibility-ergonomics) for scoped reveals, opaque-invariant accessor lemmas, and `closed-by-default` heavy specs. Keep exec functions readable as code: lint `exec-proof-readability` flags a `proof` block over 10 lines, a braced `assert .. by`, or more than 2 reveals in one exec function.

## Clean code in new and modified functions

Apply to new code and functions you are already changing; follow [naming rules](../../../docs/architecture.d/62-naming.md).

- Use one small `Copy` struct per item instead of parallel slices over one index space (`owners: &[usize]`, `kinds: &[bool]`).
- Return a named domain type across a module boundary, not a bare `Vec<usize>` or a wide homogeneous tuple of numbers (lints `tuple-as-data` for 4+ numbers in a field or alias, `tuple-in-signature` for 5+ in a parameter or return), such as `TensorMapArgs` in `std/drivers/ffi/src/gpu.rs`.
- Factor a multi-clause index quantifier in a public `requires` or `ensures` into one named spec predicate.
- Use domain names for exec and public parameters (`num_calls`, `call_idx`, `spans`), not `m`, `n`, `s`. Single-letter indices inside a local proof are fine.
- Encode invariants in Rust types (enum variants carrying data) before stating them as `requires`.
- Reuse buffers owned by a long-lived owner on per-step and per-request paths (as `FactScratch` in `runtime/table-checks/src/staged_facts.rs` does). Start-up and graph capture may allocate.
- Use `Copy` id newtypes (`RequestSlot` in `runtime/requests/src/id.rs`, `PlanIx`/`UnitIx`/`BufferIx` in `plan/ir/src/ids.rs`, `NodeIx` in `graph/ir/src/ids.rs`) and two-variant enums instead of clusters of raw integers and Booleans (lints `raw-id-param-ratchet`, `no-scalar-id-alias`). Raw primitives stay for loop counters and thin FFI.
- Keep vendor names in `std/drivers/`, `std/backends/`, and `std/kernels/` (lints `vendor-symbols`, `no-blas-vendor-words`). Inside a vendor crate, mirror official vendor API names in Rust casing and pass vendor enum parameters as typed Rust enums.

## Done conditions

- **On the served path.** Every new proof or exec item has a production caller on the served path; a test is evidence, not a user.
- **Negative controls.** Add failing fixtures for every new check ([negative-controls](../negative-controls/SKILL.md)).
- **Checks.** Format edited `.rs` files (including `verus!` blocks) with `python3 tools/rust_form.py --write FILE...`, then run the local format, lint, clippy, test, and Verus commands in [open-pr](../open-pr/SKILL.md#required-checks-and-running-them-locally) (see also [docs/verification.md](../../../docs/verification.md) and [docs/development.md](../../../docs/development.md)). Check for conflict markers with `git diff --check`.
- **Commits and PRs.** Follow [commit](../commit/SKILL.md) and [open-pr](../open-pr/SKILL.md). When asked only to investigate or discuss, do not edit code.
