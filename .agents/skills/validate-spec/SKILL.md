---
name: validate-spec
description: Tests whether a formal statement is worth proving, says the right thing, has satisfiable assumptions, and connects to running code. Use before starting a proof or when a proof passes suspiciously easily; to modify a shared spec or trust assumption, use spec-and-trust-change.
---

# Validate a spec

A passing Verus proof does not show that the statement matches intent, that its assumptions can hold together, or that the running server executes the proved code. Read [`docs/guarantee/README.md`](../../../docs/guarantee/README.md#what-is-claimed) for the top-level claim before validating a subordinate statement.

## Cheapest check first

Run these steps in order. Stop at the first failure and fix the statement, not the check. Exceeding a time box is a finding about the statement or tooling.

1. **Read it aloud with one example (10 minutes).** State what the theorem promises in plain words for one concrete input (for example: "for a batch of two requests of lengths 3 and 5, if the kernels' results are acceptable, each output token was picked from the scores of an evaluation of the graph on that request's own tokens"). If you cannot construct the input, the statement is unclear.
2. **Evaluate assumptions on recorded real data (30 minutes).** Check each assumption individually, then all of them together, on data recorded from a real or fake-device run (a trace, config, or checkpoint). An assumption that fails on real data or holds only on an empty set ends the proof attempt immediately ([`docs/principles.md`](../../../docs/principles.md), principle 6).
3. **Lies and an honest run (1 hour).** Write lying implementations that each violate one property the statement should forbid; each must be refused by the name of that property ([`negative-controls`](../negative-controls/SKILL.md)). Then write an honest implementation, which must pass (a statement that refuses everything also refuses every lie). For a protocol with few states, search every interleaving of two actors with each actor's step as an independent transition.
4. **Random tests (1 hour).** Test the implementation across random inputs and edge sizes (zero, one, maximum).
5. **Proof.** Start proving only after steps 1 through 4 pass.

## Checks on the statement itself

Run these before proving and again whenever the statement changes:

- **False conclusion fails.** Replace the conclusion with `false`. If it still verifies, the assumptions contradict each other and prove anything.
- **Each assumption matters.** Drop each assumption alone; the result must change (verification fails or a test finds a violation of the conclusion, not merely a reachability check). If nothing changes, decide whether the assumption is redundant or the conclusion is too weak, and record which ([`negative-controls`](../negative-controls/SKILL.md)).
- **Assumptions do not smuggle the conclusion.** Confirm no assumption states the conclusion, or a fact trivially implying it, under another name (for example, assuming "the output buffer holds reference values" to prove "the output equals the reference").
- **What is missing.** List what the running system actually does (inputs read, state changed, outputs, failure paths). Any behavior outside the statement is either an explicit non-goal or a gap.

## Connection to the running system

Demonstrate the connection with executable checks, never by code inspection alone:

- **Sabotage.** Small wrong edits in served code (flipping a comparison, dropping a check, shifting an index by one) must make verification or tests fail.
- **Coverage.** Ideally, executed functions minus verified functions minus trusted functions is empty. Coral has no automated execution-coverage tool for this yet, so verify reachability through witness runs and served tests.

If a check is repeatable, turn it into a codebase tool ([`craft-codebase-tools`](../craft-codebase-tools/SKILL.md)).

## Coral tools per step

| Check | Where in Coral |
| --- | --- |
| Assumptions satisfiable together | [`tests/witness/`](../../../tests/witness/): small deployments with runs where every claim premise holds |
| Assumptions on recorded data | [`tests/premise-checker/`](../../../tests/premise-checker/): judges a recorded fake-device run against the premises |
| Lies refused, honest run passes | [`tests/skeleton/`](../../../tests/skeleton/) and planted controls ([`negative-controls`](../negative-controls/SKILL.md)) |
| Open premises and trust base | [`core/spec/premises/`](../../../core/spec/premises/README.md) and [`trust/assumptions/`](../../../trust/assumptions/) |
| Sabotage check reaches shipped code | Lint rule `planted-checks-run` in [`config/lint-rules/planted-checks-run.toml`](../../../config/lint-rules/planted-checks-run.toml) |
| Executed vs verified/trusted coverage | No automated tool in the repository today; check manually via served tests |
