---
name: verification-design
description: Designs a new Coral feature, interface, or plugin, or redesigns an existing area before writing proofs or code. Use to decide state ownership, capabilities, checks, trusted boundaries, and per-plugin cost, or to write a design note. Not for proving a scoped item (verification-implement) or auditing a diff (verification-review).
---

# Verification design

Verification shapes the system; it does not decorate a finished design.

## Read first

- [`docs/principles.md`](../../../docs/principles.md): project-wide design principles.
- [`docs/guarantee/README.md`](../../../docs/guarantee/README.md#what-is-claimed): the top-level claim and what it leaves out ([`docs/guarantee/05g-what-is-not-claimed.md`](../../../docs/guarantee/05g-what-is-not-claimed.md)).
- [`docs/architecture.d/README.md`](../../../docs/architecture.d/README.md) and [`docs/architecture.d/70-review.md`](../../../docs/architecture.d/70-review.md): layer rules and design review questions.
- Open claim premises and trust base when relevant: [`core/spec/premises/`](../../../core/spec/premises/README.md) and [`trust/assumptions/`](../../../trust/assumptions/).

## Companion references and related skills

- [`design-craft.md`](design-craft.md): two-POV design, minimal basis, coding-agent expressiveness, zero hot-path overhead, merge-friendly layout, tier-compatible plugin seams, verbatim external kernels, per-concern state splitting, and honest hardware-abort boundaries.
- [`design-note-checks.md`](design-note-checks.md): the eight required design-note sections, reference architectures, pre-implementation readiness gates, and design-fit review.
- [`capability-design`](../capability-design/SKILL.md): any permission, token, share, or grant interface.
- [`concurrency-design`](../concurrency-design/SKILL.md): streams, events, collectives, uploads, preemption, multi-rank protocols, or liveness.
- [`spec-and-trust-change`](../spec-and-trust-change/SKILL.md): editing a shared spec, premise, or trust assumption.
- [`validate-spec`](../validate-spec/SKILL.md): checking a statement before proving it.
- [`add-plugin`](../add-plugin/SKILL.md): adding a model, operator, rewrite, or backend plugin.

## Core design principles

- **True by construction first.** Before designing a proof, ask for each property whether a zero-serving-cost construction makes it true (one owner, state fixed at boot, generation from one declaration, typed capabilities, write-once or append-only storage, immutable sharing, or a verified boot checker of the actual artifact). List each property with its construction, or why none exists; only the remainder gets a proof plan.
- **Boot-time checkers vs. per-step proofs.** Check structures fixed at startup once with one generic verified boot checker (`ensures r is Ok ==> valid(..)`) that mints the token consumers require, never a per-model proof. In each serving step, what decides which data enters which computation or which token is sent must be proved, or checked or filtered by proved code ([`docs/guarantee/50-trust.md`](../../../docs/guarantee/50-trust.md)), while scheduling policy (`Controller`) stays plain Rust.
- **Single source of truth and prerequisite carriers.** State operator meanings in [`std/ops/`](../../../std/ops/) and claim words in [`core/spec/`](../../../core/spec/). A fact an upstream interface discards becomes a prerequisite carrier in the design, never a downstream reconstruction or a wider assumption.
- **One responsibility per file, one concern per crate.** Verus verifies whole crates and parallel changes collide per crate. Name each new item's file and crate by concern (`python3 tools/hygiene.py --crates`), splitting mixed files or crates first.
- **Own invariants with their state.** Place each cross-cutting fact with its owning object as a per-concern opaque predicate established at construction, preserved by mutators, and read via an elimination lemma, never restated by pass-through functions. A fact relating two separately owned objects is a token both hold. Threading a new `requires` through every caller is a design defect.
- **Plugin purity and general interfaces.** Follow [`docs/architecture.d/50-purity.md`](../../../docs/architecture.d/50-purity.md) and [`docs/development.md#plugin-scenarios`](../../../docs/development.md#plugin-scenarios). Stop and design a general capability instead of patching when a change would add cases at more than about three dispatch sites, restate a fact true only for current models, duplicate lemmas per identity, or edit several layers for one feature. Build a mechanism with its first consumer; defer features via a **walking skeleton** (instantiate the general interface at trivial parameter values, never a special-case code path, with no unproved stubs).
- **No facade wrappers or interim placements.** Refuse facades that re-export internals, opaque wrappers without an owning concern, or temporary placements that leave two forms alive.

## Redesigning an existing area

1. State the guarantee the area owes in user terms.
2. Derive the minimal structure from that guarantee and [`docs/architecture.d/`](../../../docs/architecture.d/README.md) before reading current code, so existing structure does not bias the answer.
3. Diff the ideal structure against current code: missing, extra, or at the wrong layer.
4. Plan the migration so the old form is deleted in the same change ([`large-refactor`](../large-refactor/SKILL.md)).
5. Land the design note and its [`docs/architecture.d/`](../../../docs/architecture.d/README.md) update before implementation. Write notes as the current design: integrate revisions in place with no appended corrections or `file:line` citations.

## Before a proof

Skip this sequence only for a pure kernel swap behind an unchanged contract.

1. **Fix the statement.** Lock the theorem and contracts the item serves. Route any weakening or trust change through [`spec-and-trust-change`](../spec-and-trust-change/SKILL.md).
2. **Trial the statement.** Follow [`validate-spec`](../validate-spec/SKILL.md): write concrete runs in [`tests/witness/`](../../../tests/witness/) (assumptions satisfiable together) and [`tests/skeleton/`](../../../tests/skeleton/) (lies refused by name, plus an honest run that passes), backed by planted controls ([`negative-controls`](../negative-controls/SKILL.md)) and crate-level random tests.
3. **Exhaustive search** only where states are few enough to enumerate every interleaving.
4. **Resource check.** Derive per-GPU memory, startup work, and per-step host cost from the plan and compare against the baseline before hardware runs.
5. **Implement** with [`verification-implement`](../verification-implement/SKILL.md).

## Design note outputs and review

Keep a design note in the pull request description or on the subsystem page in [`docs/architecture.d/`](../../../docs/architecture.d/README.md).

**Short path:** a change that adds no new interface, trust assumption, or operator (such as a model built from existing operators) needs only the [`docs/development.md#plugin-scenarios`](../../../docs/development.md#plugin-scenarios) check rather than the full eight-section note.

Otherwise, a complete design note specifies: the target theorem, assumptions table, and non-goals; state and effect inventory; invariants, capability transitions, and introduction/elimination/frame lemmas; per-fact proved producer or online check with cost and invalidation; logical-to-physical resource binding and freshness; failure and concurrency behavior; evidence carriers and canonical cross-boundary representation; marginal proof cost per new plugin; statement trials; and proof, negative-control, integration, and measurement obligations.

Include all eight sections and check the readiness gates in [`design-note-checks.md`](design-note-checks.md). Before freezing, run an independent read-only design-fit review applying [`verification-review`](../verification-review/SKILL.md) and [`docs/architecture.d/70-review.md`](../../../docs/architecture.d/70-review.md) against current code.
