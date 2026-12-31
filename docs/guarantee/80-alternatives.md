## 8. Alternative formulations

| Formulation | What it would claim | Why not |
| --- | --- | --- |
| Bit equality with a reference run | the served tokens or logits equal one fixed run's | Needs deterministic, batch-invariant kernels (requirement 1). Atomics, collective algorithm choice and tile choice by batch shape make fast kernels nondeterministic; the claim would exclude every competitive engine, or force slow kernels. |
| Tolerance on logits against an exact or FP32 evaluation | each logit within `ε` of the reference's, then token admissibility | No useful bound is provable: worst-case low-precision bounds exceed 1 at real dot-product lengths, rounding of tensor-core instructions is undocumented, and argmax and expert top-k are discontinuous, so any nonzero error can change a token or an expert. Such a bound is measured instead (requirement 1), and an instance may state a measured bound as a separate, scoped result. |
| Differential testing against another engine | transcripts match a trusted engine's | Evidence, not proof: it samples workloads and cannot exclude a rare isolation bug. Two low-precision engines diverge at near-ties, so a mismatch is not a defect either. Kept as a measurement (requirement 1). |
| One explanation per request | a single evaluation explains the whole stream | False under recomputation with relational contracts (4.7). One explanation per run segment is a stronger property (`per_segment`, 4.5) a design may claim where true. |
| Refinement of internal steps | each engine step refines a reference step | Names mechanisms (steps, caches, batches), so it is design-dependent (requirement 3). A design may prove it as its route to 4.2. |
| Distributional statement for sampling | the token distribution equals the reference's | Needs a premise about random bits and a numerical bound on the logits; the set of allowed tokens (2.3) states what is provable; the pick and the distribution are out of scope. |
| Functional kernel contracts | each kernel computes a fixed function | Fixed functions over floating point are either the kernel itself (no abstraction) or false under batch-dependent rounding (requirement 1). Relations are the weakest form that still pins the operation (requirement 1). |

**Why this formulation.** Structural refinement covers what an engine
controls (which operations run, on which request's data, in which
composition) and leaves numerics to each operation's contract, where they can
be tested in isolation. It is provable for fast engines (requirement 1), observable at
the boundary (requirement 3), and degrades gracefully: with exact relations it is
reference equivalence (2.5).
