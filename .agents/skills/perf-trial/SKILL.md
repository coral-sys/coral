---
name: perf-trial
description: "Decides whether a performance optimization is worth building by trialing it cheaply on an unmerged spike branch before writing proofs, evidence, or gates. Use for any speedup hypothesis, optimization trial, or when proof difficulty seems to block a promising optimization. For placing, gating, and landing a validated change, use optimize-performance."
---

# Performance trial

Most performance ideas should be filtered out cheaply by measurement before investing in proofs or gates. Once an idea clears the threshold here, switch to [optimize-performance](../optimize-performance/SKILL.md) to place, verify, and land it.

Hardware timing requires your own target GPU(s) with the pinned vendor runtime and model weights (see [tests/hardware/bench/README.md](../../../tests/hardware/bench/README.md) and [tests/hardware/bench/repro/README.md](../../../tests/hardware/bench/repro/README.md)).

## The loop

1. **Profile.** Attribute step time on the target workload.
2. **Bound the gain.** An optimization cannot save more than its share of step time. Drop any idea whose share cannot reach your threshold.
3. **Build a spike on a throwaway branch.** Put the spike in its own branch and worktree; build the cheapest fast version.
4. **Measure on hardware.** Time the spike with `tests/hardware/bench/bench_openai.py` (or `tests/hardware/bench/abba.py`) against a threshold stated before the run, following the measurement rules in [optimize-performance](../optimize-performance/SKILL.md) step 5. Even if a component benchmark passes, confirm the gain end to end before step 6.
5. **Decide.** Below threshold ends the idea, however easy it is to prove. Above threshold, proceed.
6. **Robustify.** Only after the gain is confirmed, build the real proofs, evidence, gates, and review on a clean branch.

## What a trial may skip

| Kind | May skip on the spike branch |
| --- | --- |
| Kernel or tiling | Full kernel qualification suite and contract review |
| Policy | Evidence for new shapes |
| Rewrite | Verified law certificate (hand-build the fused graph) |
| Engine | Verus proofs (accept/admit them only on the spike branch) |

## Trial rules

- **Never merge a spike branch.** Nothing unproved or unapproved reaches `main`. Do not edit `trust/assumptions/` for a trial, and keep host names, local paths, and credentials out of the branch.
- **Label every number timing only.**
- **Score tokens before timing.** Run the token check from [optimize-performance](../optimize-performance/SKILL.md) step 5 first: a broken kernel can look fast, and a few short prompts will miss it.
- **Include production costs.** Keep every extra launch, scratch buffer, and runtime check that production will pay.

## Proof is not a veto

Proof difficulty must never veto an optimization that delivers real speedup (see [principles.md](../../../docs/principles.md), principle 9). If a worthwhile optimization is hard to prove, the gap is in the design, not the idea:

1. Identify the general class of optimizations it belongs to and the abstraction the framework lacks.
2. Write a design for the whole class using [verification-design](../verification-design/SKILL.md), walking through other members of the class.
3. Put the optimization and its proofs in plugins; limit any framework change to the plugin interface so future members of the class need no framework edit.
4. Never weaken a specification, tolerance, or trust assumption to get past a proof obstacle (see [spec-and-trust-change](../spec-and-trust-change/SKILL.md)).

Record in a design note: the optimization, its measured gain, why it was hard to prove, the class it represents, and the proposed interface change.
