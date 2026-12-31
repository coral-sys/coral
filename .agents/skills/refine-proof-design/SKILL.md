---
name: refine-proof-design
description: Guides independent proof-design review to challenge a spec, component design, cross-component interface, or proof plan against real executions, tractability, and performance. Use before scaling a proof or after a late surprise; for a diff or a finished note use verification-review; to write the design use verification-design.
---

# Refine a proof design

Use this workflow to independently challenge a specification, component design, cross-component interface, or proof plan. Keep review work read-only apart from authorized probes and review notes. For Coral's area matrix, cross-area breakable combinations, and worked examples, see [`review-matrix.md`](review-matrix.md).

## 1. Discover risks broadly and prioritize

Start from the top-level claim ([`docs/guarantee/README.md`](../../../docs/guarantee/README.md#what-is-claimed)), supported configurations, and performance bar. Locate the relevant layers in [`docs/architecture.d/README.md`](../../../docs/architecture.d/README.md).

For each question, pin the git revision and a concrete case. Identify the current strategy, its highest-impact uncertain assumption, dependent work, and the observation that would change the decision. Include a difficult legal optimization or second deployment that separates competing designs. Keep `main`, individual branches, and combined candidates distinct.

## 2. Reconstruct the argument independently

Examine the same pinned case, revision, claim, and constraints from four angles. Request exact source locations and a distinguishing case from each:

- **Intent (top-down):** derive allowed outcomes, forbidden behavior, and required cases from the reference model or specification before reading the checker's inventory. Name a wrong execution the statement might admit and a legal one it might exclude.
- **Reality (bottom-up):** follow real inputs through production code to physical effects (layout, ordering, lifetime, failures, hardware limits). Identify the first divergence from the reference or the first missing observation.
- **Proof (formal):** work backwards from the public theorem (`theorem_served` asks `all_claimed`, ensured by `CheckedExecution::claimed` -> `CheckedExecution::serves` -> `theorem_claim` -> `theorem_release`; for Coral's own server, which never holds the session and a stream together, `RunningSession::answers` states the same of every client). List conclusions, premises, discharge sites, lost facts, cycles, uninhabited premises, or parallel copies proved equivalent instead of derived.
- **Cost:** identify what dominates proof effort, solver rlimit, runtime, or future extensions. Separate sunk cost from future marginal cost (fixed, linear per instance, or multiplicative) and state what evidence would refute the estimate.

Resolve disagreements by evidence; agreement alone establishes nothing.

## 3. Find the first design decision explaining the difficulty

Trace one obligation both ways across actual production callers: who establishes it, what is passed, when it remains valid, and which conclusion consumes it. For end-to-end work, join all accounts on the same execution through final observable effects and verify that producers' outputs supply consumers' inputs without cycles.

**Missing-obligation check:**

1. Derive required cases independently of the checker's input and compare against the full producer inventory, including filtered or skipped cases and ignored tests.
2. When an early refusal hides later checks, run independent predicates on real producer outputs in a diagnostic harness and mark unrun checks blocked.
3. Join accounts on use-time identity (multiplicity, position, owner, byte range, generation). Equal totals can hide a duplicate masking an omission.
4. Record one row per discrepancy class (`occurrence | required effect | actual effect | guard reached? | evidence at consumer | gap`), distinguishing missing, blocked upstream, checked on an empty set, and excluded by the claim.

Route findings by root cause:

- Statement admits a wrong run or excludes a legal one -> [`validate-spec`](../validate-spec/SKILL.md).
- Proposed change touches a shared spec or trust assumption -> [`spec-and-trust-change`](../spec-and-trust-change/SKILL.md).
- Fact disappears or parallel copies are proved equivalent -> drop the copy and derive by construction ([`docs/principles.md`](../../../docs/principles.md)).
- Proof cost is multiplicative across upcoming configurations -> recommend a first-principles redesign ([`verification-design`](../verification-design/SKILL.md)) rather than patching symptoms.

## 4. Test the choice before multiplying work

Compare the current approach and the smallest credible alternative against the same claim, trust assumptions, legal optimizations, proof dependencies, runtime cost, and next-instance cost. Reject shortcuts that silently weaken the claim, add a premise, or serialize an intended parallel path.

Run the cheapest test that could reverse the recommendation:

- **Proof tractability:** wire a minimal skeleton to the real consumer, expose every open premise, try the hardest representative child lemma, and confirm its inputs can be produced together (a compiling signature alone does not).
- **Performance:** measure the relevant path against the baseline.
- **Composition:** test a bad case that passes local checks and a valid optimized case that stresses the proposed fix ([`negative-controls`](../negative-controls/SKILL.md)).

## 5. Feed the result back

Record concisely, proportional to the change:

```text
Decision and rationale | evidence and limits | alternative ruled out
Affected producers and consumers | remaining premise | owner
Next discriminating check | result that would reopen the decision
```

Always label proposed, compiled, tested, proved, and measured results separately. Recommend the smallest change and its regression test.

## Roles and review rounds

The **review lead** owns the independent assessment; the **implementation owner** decides priorities, code, and delivery. Do not add approval gates or redirect implementers.

If your tools and user allow parallel readers, use fresh contexts and withhold proposed fixes and other readers' findings until first findings are recorded. Otherwise run the passes sequentially and note shared context.

- **Pass 1 (independent derivation):** assign matching scopes for Top-down (reference), Bottom-up (production path), and Formal (public theorem backwards) on the same pinned case, holding back the reserved challenge case until initial findings return.
- **Pass 2 (adversarial reconciliation):** join all accounts by request, step, occurrence, and resource generation. Try to construct a wrong execution allowed by the proof, a valid execution excluded by it, or an unsatisfiable premise, and test the reserved challenge case. Cross-review only disputed interfaces by having the producer and consumer perspectives instantiate each other's proposal.

## Ongoing review and architectural health

When reviewing an evolving effort across sessions, keep a compact checkpoint (`goal/revision | assumptions and invalidating changes | findings and next triggers`). Advance the reviewed revision only for the scope actually examined.

Run a **macro-structural health audit** regularly and whenever blockers grow or theorem closure stalls despite high commit volume:

1. **Effort distribution:** check proof-to-runtime size ratio, open blocker trend, and share of commits spent on break-fixes or solver-limit splits. High commit volume with flat closure signals an architectural flaw.
2. **Derive-by-construction audit:** flag parallel representations kept in sync manually or proved equivalent, and places where a producer flattens structure a verifier later reconstructs.
3. **Marginal scalability:** classify each layer as fixed, linear, or multiplicative for future models and optimizations; recommend a deep refactor when marginal cost is multiplicative.
4. **Execution-before-proof order:** flag leaf proofs expanding on configurations that do not yet execute end to end at target performance.

**Common-cause testing:** group symptoms across areas by the earliest point a fact was absent or lost, state a competing explanation, predict one new affected case and one valid control, and test the prediction before recommending a shared repair.

Pause when no useful independent check remains; record the next trigger (interface change, candidate integration, new measurement) rather than repeating unchanged recommendations.
