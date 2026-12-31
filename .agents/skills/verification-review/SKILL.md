---
name: verification-review
description: Reviews a pull request diff or finished design note, or audits the Coral codebase for soundness, proof structure, plugin openness, spec visibility, solver cost, and alignment with architecture and principles. Use for diff reviews, finished design-note reviews, periodic whole-tree audits, or duplication passes. Not for writing proofs (verification-implement), writing a design (verification-design), or interactive proof-design challenges (refine-proof-design).
---

# Verification review

One method, two scopes: a diff (review) or the codebase (periodic audit, whole-tree review, anti-pattern pass). Lead every report with soundness gaps, most severe first. Each finding names the invariant violated, the stale or forged behavior it enables, evidence (file, symbol, or command output), and the fix at the level of the cause. Style is not a proof gap.

## Read first

- [Design principles](../../../docs/principles.md), [architecture review guidance](../../../docs/architecture.d/70-review.md), and the [guarantee](../../../docs/guarantee/README.md).
- [`fault-catalog.md`](fault-catalog.md): fault kinds with the question or command that finds each, tools by smell, and reveal/clean-code checks.
- For whole-tree reviews and open-ended passes: [`whole-tree-review.md`](whole-tree-review.md).

## Review of a diff

- Changes to permissions, tokens, or ownership also apply [capability-design](../capability-design/SKILL.md). Changes with concurrent actors (streams, events, collectives, host/device overlap) also apply [concurrency-design](../concurrency-design/SKILL.md).
- Run the deterministic checks from `fault-catalog.md` ("Tools by smell"), then judge the manual questions by hand.
- **Platform neutrality check (by hand)** for every new or changed spec, contract, premise, or neutral-crate fact:
  - Is it true only on today's backend or hardware (a vendor call, library behavior, collective rounding, alignment, or tile size)? If so, move it to a backend parameter or per-backend obligation.
  - Is a backend guarantee attached to a general operation contract instead of declared separately? Every called operation's `ensures` enters every caller's context, widening the trusted base of unrelated proofs.
- **By-construction check:** for any design, outline, or item over ~8 hours, ask per property whether a zero-serving-cost construction (types, ownership, capabilities) replaces the proof. If so, flag it and return the item with that alternative.
- **Contrastive review:** when reviewing independently (different person or fresh agent session), look for defects behind passing checks: atomic steps hiding interleavings, shared oracles, vacuous inductiveness ([negative-controls](../negative-controls/SKILL.md)).

## Spec visibility in diffs and audits

When a diff closes a spec function or splits a lemma to get under the solver budget, check whether the root cause is the visibility of a shared definition (an open body growing with features, or a broad broadcast group). If so, the fix is a visibility decision for that definition with consumer lemmas, and a per-function patch is a structure finding ([verus-proof-cost](../verus-proof-cost/SKILL.md)). Audits list open spec functions unfolded across modules more than a few times.

## Design-note review

- **Alternatives considered:** require at least three candidates (at least one at a different abstraction level), scored on guarantees, proof burden, expressiveness, and migration, with a clear reason the chosen option wins. Missing or post-hoc alternatives are a structure finding.
- **Visibility table:** require a spec-visibility table ([verification-design](../verification-design/SKILL.md)). A missing table, an open spec whose body grows with features, or an unexplained module-wide `broadcast use` is a structure finding.
- **Parent promises:** check a sub-design against its parent design's interfaces, per-plugin cost promises, and stated generality. Every dropped promise is a finding unless recorded with an owner and removal plan.
- **Plugin walk:** walk one operation of every plugin kind (the folders of `std/` and implementations of `StoreSpec` in `plan/dataflow/src/stores.rs`) and check [Plugin scenarios](../../../docs/development.md#plugin-scenarios) on paper, including deferred kinds.

## Periodic audit and alignment audit

1. Run the deterministic tools in `fault-catalog.md` ("Tools by smell") and record exit status and output.
2. Run the manual checks, searching existing docs and code before calling an issue new.
3. Compare against the previous audit report (fixed, open, or worse) and route every finding to an owner (named item or delete).
4. **Alignment audit:** compare each page in `docs/architecture.d/` against the code and give every mismatch one verdict: *implementation drift* (fix code), *design gap* (revise design with review), *both wrong* (open design item), or *deliberate deferral* (owner and removal plan).
5. **Whole-tree review and open-ended pass:** follow [`whole-tree-review.md`](whole-tree-review.md) to check the codebase against `docs/principles.md` and `docs/guarantee/` and to find new anti-patterns not yet in the catalog.

## Root-cause pass

Group findings by shared cause: one predicate every caller unfolds, state owned at the wrong level, a closed enum matched everywhere, a module placed at the wrong tier. Any cause behind two or more findings, or recurring from an earlier audit, becomes an organization finding routed to [verification-design](../verification-design/SKILL.md) rather than per-finding patches.

## Report format

- **Header:** date, commit hash, tools run with exit status.
- **Findings table:** one row per finding with id, fault kind, severity (`soundness`, `structure`, `cost`, `hygiene`), evidence (command output or file and symbol), owner (named item or delete), and change since last audit.
- **Summary:** totals by severity, followed by findings fixed since last audit.
- After a review surfaces a new recurring fault kind or a stale rule, propose an update to `fault-catalog.md`.
