---
name: run-proof-effort
description: Plans and leads a large Verus proof effort by freezing statements against recorded runs, verifying top-down skeletons over small child lemmas, partitioning files so provers never collide, tracking closes, and handing back false statements. Use when splitting a large proof obligation, coordinating parallel provers (people or agents), or reporting proof progress. Not for proving a single child lemma (prove-child-lemma).
---

# Run a proof effort

Parallel proving works only when a large obligation is cut into small, frozen, independent pieces before anyone starts proving. This procedure works for human contributors, coding agents, or both.

Related skills: [verification-design](../verification-design/SKILL.md) (structure), [validate-spec](../validate-spec/SKILL.md) (testing statements on runs), [verification-implement](../verification-implement/SKILL.md) (proving), [verification-review](../verification-review/SKILL.md) (review), [verus-proof-cost](../verus-proof-cost/SKILL.md) (solver cost), [prove-child-lemma](../prove-child-lemma/SKILL.md) (each prover's loop), [negative-controls](../negative-controls/SKILL.md) (controls), [spec-and-trust-change](../spec-and-trust-change/SKILL.md) (spec and trust edits), [large-refactor](../large-refactor/SKILL.md) (moving a mechanism).

## 0. True by construction first

Before splitting a proof, check whether each property can be enforced by construction (types, ownership, capabilities, or a single source of truth) at zero serving cost ([docs/principles.md](../../../docs/principles.md)). A zero-cost construction replaces the proof plan for that property. Freeze and split only the properties that genuinely require proofs.

## 1. Freeze the statements

1. **Sweep against recorded runs.** A *decider* is a function that evaluates a statement on a concrete recorded run from a real execution (see [validate-spec](../validate-spec/SKILL.md) and [tests/premise-checker/README.md](../../../tests/premise-checker/README.md)). Evaluate every open statement's decider on the recorded runs in one batch. Fix every statement found false in that batch by restating it accurately, never by weakening the guarantee ([docs/guarantee/README.md](../../../docs/guarantee/README.md), [spec-and-trust-change](../spec-and-trust-change/SKILL.md)).
2. **Freeze after the sweep.** Once clean, freeze the statements. Later edits fix only a statement proved false, with the same review.
3. **Never staff an un-swept statement.** Do not assign provers to a statement that has not passed the sweep.

## 2. Continuous top-down skeleton first

Stay ahead of child proofs by verifying outer layers over stubbed child signatures before fanning out inner proofs. Re-verify calling upper crates immediately whenever any cross-crate `spec`, `requires`, or `ensures` changes.

For any obligation estimated over about 4 hours:

1. **Write a short blueprint (2 to 4 pages).** State goal and scope, state ownership and crate placement ([docs/architecture.d/README.md](../../../docs/architecture.d/README.md)), boundary interfaces and invariants, proof strategy sketch, trusted assumptions (`trust/assumptions/`, `core/spec/premises/`), 3 to 5 negative controls, and parallel work order. Use tiny Verus probes only when a specific verifier rule is uncertain; prove directly in real crates rather than building standalone toy models.
2. **Verify the skeleton on the effort branch.** Prove the parent theorem from named child lemmas, each estimated at most 4 hours with a decider and an owner. A child still over 4 hours gets its own skeleton. Keep open children on the effort branch until closed: `main` accepts no `assume` or `admit` (lint `tcb-markers`). An open fact becomes a named premise in `core/spec/premises/` only when the claim itself is meant to state it, never as a shortcut to land early.
3. **Review the skeleton with fresh eyes** ([verification-review](../verification-review/SKILL.md)):
   - **No vacuous child:** the holes-alone control (proving the conclusion from the children without the parent's proof) must fail.
   - **No false child:** every child's decider passed on the recorded runs.
   - **Every child is used:** dropping any one child makes the parent proof fail ([negative-controls](../negative-controls/SKILL.md)).
   - **No over-strong child:** no child demands more than the parent needs.
   - **Zero `requires` on plain-callable roots:** serving roots callable from plain Rust keep strict API safety (`tools/api_safety.py`, [docs/verification.md](../../../docs/verification.md)).

## 3. Partition to prevent collisions

- **One owner per child file.** Place each child in its own small module or leaf proof crate so module-scoped verification takes seconds and no two provers edit the same file.
- **Touch hub crates once.** Wire all child calls into any shared hub crate in the skeleton commit. Child provers never edit a hub crate.
- **Prove over closed interfaces.** State each child over opaque specs and exported lemmas, avoiding opening the body of another crate's spec. If a child needs another crate's spec opened, add a consumer lemma in that crate as its own child.
- **State pure technical dependencies.** Record only real code, interface, or contract edges so ready children can run in parallel without artificial phase barriers. Assign only children whose inputs are frozen on the effort branch or `main`.

## 4. Coordinate provers

When your setup and user allow parallel work (people or agents):

- Assign one prover per straightforward child, each following [prove-child-lemma](../prove-child-lemma/SKILL.md).
- For hard children (near the 4-hour cap, a failed attempt, or a new proof technique), optionally run two independent provers with different strategies or reasoning approaches in parallel. The first verified close on the effort branch wins; stop the other immediately.
- Use a fresh context for every independent review or critique rather than reusing the author's session.
- Move provers off a blocked row immediately and record the blocker with an owner.
- Record any cross-stream lemma as an explicit contract: statement, consumer, owner, and target order.

## 5. Track closes and watch for friction

- **Count real closes.** Progress is closed children, each proved with no open condition of its own, ending with the full effort merged to `main`. A rename, scope tweak, or split is not a close.
- **Report new rows separately.** List newly surfaced obligations beside closes; never net them against closes.
- **Hand back false statements.** When a prover shows a statement is false on a recorded run, pause dependent children, restate the interface without weakening the claim, and re-verify the calling skeleton before resuming.
- **Treat friction as a design signal.** Repeated rlimit near the 1M soft line ([verus-proof-cost](../verus-proof-cost/SKILL.md)), high effort per close in one area, or recurring defect classes mean the abstraction is wrong: step back and simplify the design ([verification-design](../verification-design/SKILL.md)) rather than throwing more provers at it.

## Checks on the effort branch

- Crate layers, source rules, and trust checks: use the local lint commands in [open-pr](../open-pr/SKILL.md#required-checks-and-running-them-locally) (never a bare `tools/lint.sh`).
- Planted negative controls: `tools/run_control.sh mut-<name> <function>`
- Safe single-module verification: `touch <crate>/src/lib.rs && cargo verus focus -p <crate> --lib -- --verify-only-module <mod>` (see [verus-traps.md](../verus-proof-cost/verus-traps.md#tooling-and-measurement-traps); confirm fresh `verifying module` and `N verified, 0 errors` lines)
- Full verification before opening the PR: see [docs/verification.md](../../../docs/verification.md) and [open-pr](../open-pr/SKILL.md).
