---
name: prove-child-lemma
description: Closes one child lemma of a verified proof skeleton inside a parallel proof effort with own-module edits, module-scoped verification, prompt hand-in to the effort branch, and clean handback of false statements or cost problems. Use when assigned one child lemma or open hole in a larger proof effort. Not for splitting or coordinating an effort (run-proof-effort).
---

# Prove a child lemma

Proving itself follows [verification-implement](../verification-implement/SKILL.md); this skill adds the coordination rules that keep parallel provers from colliding. For how the parent skeleton and child list are set up, see [run-proof-effort](../run-proof-effort/SKILL.md).

## Start

1. Confirm your brief names one open child row, the parent proof that uses it, and the single file you own. If any is missing, ask before editing.
2. Confirm the child's statement and every definition or lemma it cites are frozen on the effort branch or on `main`. If not, stop and report the missing input.
3. Branch from the effort branch in your own checkout or worktree:
   ```sh
   git switch --no-track -c <your-branch> origin/<effort-branch>
   ```
   Edit only your child's file. Any edit outside your file is a request to that file's owner.

## Loop

- **Verify only your module while iterating** (see [verus-traps.md](../verus-proof-cost/verus-traps.md#tooling-and-measurement-traps) for why `touch` is needed):
  ```sh
  touch <crate>/src/lib.rs && cargo verus focus -p <crate> --lib -- --verify-only-module <mod>
  ```
  Confirm the output prints `verifying module <mod>` and `N verified, 0 errors` with `N > 0`.
- **Prove against interfaces.** Call the lemmas other crates export and rely on their `ensures`; avoid calling `reveal` on a spec function defined in another crate. If your proof needs a fact about another crate's spec, report it as a missing consumer lemma in that crate rather than opening the spec. Any new representation spec you add is `#[verifier::opaque]` with its reader lemmas.
- **Keep the statement unchanged.** If it looks false, run its decider (a function that evaluates the statement on a concrete recorded run; see [validate-spec](../validate-spec/SKILL.md) and [tests/premise-checker/README.md](../../../tests/premise-checker/README.md)) and hand it back with the failing evidence. Never weaken the statement or add a premise.
- **Search before proving.** Use `git grep` for existing lemmas. A lemma owed by another stream comes through its contract; do not prove it twice.
- **Escalate past the cap.** If the child passes about 4 hours, or lacks a fact no lemma provides, hand in a verified skeleton for your child ([run-proof-effort](../run-proof-effort/SKILL.md), "Skeleton first") or hand back the missing fact as a new child row.
- **Watch solver cost.** An rlimit near the 1M soft line is a design signal, not a reason to retry seeds ([verus-proof-cost](../verus-proof-cost/SKILL.md)). Report the cause.

## Hand in

- Verify the whole crate before handing in:
  ```sh
  touch <crate>/src/lib.rs && cargo verus focus -p <crate> --lib
  ```
  Format with `python3 tools/rust_form.py --write FILE...`, check with `tools/fmt_check.sh --all`, and run `tools/lint.sh --no-base --only strata,ast` and `cargo clippy -p <crate> --all-targets -- -D warnings`.
- Push each closed child to the effort branch promptly if you were given the right to push there; otherwise hand in the commit for the effort owner to integrate. Keep the proof and the removal of its open row in one change, following [commit](../commit/SKILL.md). The effort lands to `main` together once all children are closed.
- If two provers race a hard child in parallel, check the effort branch before pushing. If the other close landed first, stop and report; keep your branch only for a helper lemma the winner lacks.
- Report the closed row, commit hash, time spent, and any newly surfaced rows listed separately from the close.
