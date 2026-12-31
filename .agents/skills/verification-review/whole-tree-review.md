# Whole-tree review and open-ended anti-pattern pass

Two periodic procedures over the whole repository. Neither focuses on recent diffs. Use the report format in [`SKILL.md`](SKILL.md).

## Whole-tree review against principles and guarantee

Compare the entire current design and code against [docs/principles.md](../../../docs/principles.md), [docs/guarantee/README.md](../../../docs/guarantee/README.md), and [docs/architecture.d/README.md](../../../docs/architecture.d/README.md).

1. **List the claims.** Enumerate guarantees, extensibility and per-plugin cost promises, trust limits, and design rules.
2. **Read code, not status prose.** For each claim, locate where the design states it and where the code realizes it. Measure directly in the code (sites per plugin kind, parameters per function, lines per plugin, trusted assumption files in `trust/assumptions/`).
3. **Record every gap with evidence** (command output, file, and symbol).
4. **Assign exactly one verdict per gap:**
   - **planned:** an item exists with an owner and target phase (name both).
   - **accepted limit:** a load-bearing technical reason a reader can verify ("not needed yet" and "costly" are not reasons).
   - **problem:** becomes a design item ([verification-design](../verification-design/SKILL.md)) with the root cause named. Any gap with no planned change is a problem.
5. **Re-check prior verdicts:** a planned item with no progress, an accepted limit whose reason no longer holds, or a problem still lacking a design item is reported as worse.
6. **Rank problems** by impact on correctness and development velocity, not by ease of fix.
7. **Check doc consistency:** any contradiction between two architecture or guarantee pages is a finding; name which page wins.
8. **Check mechanism uniformity:** for each core concept (weights, inputs, cached values, metadata, outputs, samplers, formats, kernel classes, memory regions, cross-step facts, lifecycle events), list every mechanism that produces, checks, stores, or proves facts about it. More than one mechanism for one concept is a finding unless a design page records the reason or a scheduled removal, even when both paths are verified.

## Open-ended anti-pattern pass

[`fault-catalog.md`](fault-catalog.md) lists faults found in earlier reviews; it is never a closed list.

1. **Pick the largest and fastest-growing areas** by file size, fan-in, rlimit, signature width, and recent churn.
2. **Look for rising marginal cost:** anything copied per case, restated per layer, re-derived per use, or held only by convention. Measure counts by `git grep` or script rather than impression.
3. **Classify each pattern:** if already in `fault-catalog.md`, report it as recurring and run the root-cause pass; if new, document it.
4. **Report each new pattern** with symptom, evidence, whether it recurs per feature, and the cheapest automatic check (a count ratchet, a lint rule, or a negative control).
5. **Update the catalog:** propose adding each new pattern to `fault-catalog.md` with its symptom, detection question/command, and fix. Never drop a pattern just because no automated check exists yet: a manual question is a candidate for a future lint rule.
