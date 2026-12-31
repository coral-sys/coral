---
name: process-decision-check
description: Audits a proposed gate, approval, blocking check, plan dependency, freeze, or resource hold before it takes effect so it does not slow iteration. Use before adopting a gate, approval, or hold; for scheduling use plan-critical-path, and for durations use estimate-time.
---

# Process decision check

Most slowdowns in a multi-person or multi-agent engineering effort come from
decisions that make work wait, not from slow coding. Run this check before
adopting any gate, approval, refusal, blocking step, plan dependency, freeze,
process metric, or hardware hold.

## Steps

1. **Inspect the critical path from live records.**
   If the decision touches a plan or schedule, check the live dependency graph
   (longest path, slack, and what each item waits on; see
   [`plan-critical-path`](../plan-critical-path/SKILL.md)) rather than judging
   from memory.
2. **Answer the checklist below**, one line per question, from records rather
   than assumptions.
3. **Challenge any flag with fresh eyes.**
   If any of questions 1 to 9 is "yes", question 10 is "no", or any question
   cannot be answered from records, redesign the proposal. Where your tools and
   team allow, hand the proposal, project rules, and relevant records to a
   fresh-context reviewer (a colleague or separate review agent) to return
   keep, change (how), or drop.
4. **Log the expected wait and falsifier.**
   Record the decision with the waiting time it may cause (who waits and how
   much) and the concrete measure that will show quickly if it was wrong.

## Checklist

1. **Innocent bystanders:** can it make anyone wait on something they did not
   cause (an existing failure, overage, or stale record on `main`, or another
   owner's lapse)? Existing defects on `main` should flag their owner and never
   block unrelated changes.
2. **Manual vs. automated:** does a person have to approve it manually where an
   automated check, or recording the change with periodic review, could enforce
   the rule without blocking?
3. **Pre-integration placement:** if it runs before integration, does it pass
   the tier-placement and fast-check rules in
   [`optimize-integration-velocity`](../optimize-integration-velocity/SKILL.md)?
4. **Timeout and load safety:** can it turn a timeout or host load spike into a
   false refusal instead of fixing the check's cost?
5. **Late end-to-end feedback:** does it put an end-to-end run, target
   configuration, or CPU/GPU smoke test behind proof depth or unrelated checks?
   Run end-to-end early in a mode that records gaps clearly.
6. **Artificial serialization:** does it make a proof, spec, or PR wait on a
   migration, landing order, freeze, or window? Build against frozen
   interfaces, land in independent slices, and split contended files instead of
   queueing on them.
7. **Idle capacity:** does it leave hardware or build slots idle, or bind work
   to one scarce machine when a compatible free resource exists?
8. **Duplicate truth:** does it add a second copy of a format, table, rule, or
   checker? Keep one canonical implementation and derive or round-trip test the
   rest ([`docs/principles.md`](../../../docs/principles.md), principle 2).
9. **Symptom patch or untested premise:** is it a workaround (a cap, split, or
   hold) added before diagnosing the root cause (for example, solver cost in
   [`verus-proof-cost`](../verus-proof-cost/SKILL.md))? Or does it staff work
   on a statement not yet tested against a real run? Diagnose, test, and
   review first.
10. **Goal-aligned metric and measured cost:** is success measured in the goal's
    own units (critical-path items closed, proof obligations closed, serving
    speed) rather than activity (commits, lines, agent count), and has its own
    cost (minutes per PR, hours of waiting) been measured?
11. **First-principles deletion:** if an existing gate, evidence rule, or
    process now dominates hardware time or queues, have you asked whether the
    mechanism should exist at all instead of tuning or working around it?
