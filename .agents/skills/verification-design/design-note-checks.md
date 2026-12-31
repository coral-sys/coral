# Design note checks and readiness gates

Required sections for every design note, pre-implementation readiness gates, and the design-fit review procedure referenced from [`SKILL.md`](SKILL.md). Keep the note in the pull request description or on the subsystem page in [`docs/architecture.d/`](../../../docs/architecture.d/README.md). A change with no new interface, trust assumption, or operator uses the short path in [`SKILL.md`](SKILL.md) (check [`docs/development.md#plugin-scenarios`](../../../docs/development.md#plugin-scenarios) only).

## Required design-note sections

### 1. Trials

State how the statement was tried ([`validate-spec`](../validate-spec/SKILL.md)): concrete witness runs ([`tests/witness/`](../../../tests/witness/)), refusing lies and passing honest runs ([`tests/skeleton/`](../../../tests/skeleton/), [`negative-controls`](../negative-controls/SKILL.md)), random or exhaustive small-case tests, and the resource check against the baseline. If a note needs none (a pure kernel swap behind an unchanged contract), state why.

### 2. Alternatives considered

List at least three candidate designs spanning different abstraction levels or mechanisms (for example, logical vs. physical resources, ghost maps vs. tokenized state machines, closed specs with lemmas vs. checked boot facts). Score each on one rubric:

- **Guarantees:** identical to the main theorem, naming every required hypothesis; any loss disqualifies the option.
- **Proof burden:** where each fact is proved, what grows per stream, store, model, or feature, expected solver hotspots, and trusted surface.
- **Expressiveness and openness:** what plugin authors can express without framework edits.
- **Migration:** effort from today and what old code is deleted.

Explain why the chosen design wins on the rubric. "Matches existing docs" is not a reason; the existing mechanism is one candidate.

### 3. Openness and plugin burden

Decide every set's openness deliberately; neither open nor closed is the default.

1. List every set fixed by the design's types: enums, fixed-arity key tuples, partitions, counts (ranks, streams, slots), and literal constants.
2. Classify each as **open** (registered table, trait, or opaque type with plugin-supplied lemma, when plugins supply cases discharging one uniform obligation) or **closed** (when framework semantics or the trust boundary fix the cases: distinct proofs per case, small enumerated trusted device ops, or client-visible outcomes). Record the set table (`set | open/closed | reason`).
3. Walk [`docs/development.md#plugin-scenarios`](../../../docs/development.md#plugin-scenarios): every scenario requires zero framework edits, or is recorded as an explicit limit with its reason. Any framework edit counts as nonzero marginal cost.
4. **Burden walk:** walk the interface against at least three future plugins or models (such as a Mamba2 hybrid, multi-GPU MoE, or beam search) and report each one's framework lines, plugin lines, proof obligations, and trust assumptions.
5. **Three feature checks:** (a) mechanism reuse (for example, pages and recurrent states both as `StoreSpec` in [`plan/dataflow`](../../../plan/dataflow)); (b) instance-fact search across specs, contracts, and [`trust/assumptions/`](../../../trust/assumptions/) for hardcoded single-GPU, single-store, single-token-row, or literal slot assumptions; (c) per-pair feature interaction count (target zero, plus one test with all optimizations enabled).

### 4. Reference architectures

Check any design that fixes a shape (state layout, op/kernel set, cache policy, weight/format representation, parallelism kind) against all seven reference architectures:

| Architecture | What it varies |
| --- | --- |
| Dense (Llama 3.1) | KV pages only, dense MLP |
| Sliding window + pictures (Gemma 3) | Two page stores (one windowed), auxiliary input |
| Recurrent + attention + experts + MTP (Qwen3.6) | Pages and recurrent states, shared expert, FP8 weights, speculative decoding |
| Latent attention + experts (DeepSeek-V2) | One latent cache entry per layer, absorbed projections (up to 512 new tokens per request in a step; above that, latents are multiplied out to keys and values), YaRN |
| Sparse attention + 4-GPU experts (DeepSeek-V4) | Data-selected reads across stores, expert parallelism |
| Pure recurrent (Mamba, RWKV) | Recurrent state only, no KV pages |
| Pipeline and context parallelism | Parallelism forms not yet served |

Record the table (`architecture | supported / plugin-only / framework change | what breaks | cost`). Derive shapes from the model graph and plan rather than hand-written lists unless intentionally closed above.

### 5. Spec visibility

Decide visibility (`open`, `closed`, `#[verifier::opaque]`) and broadcast-group scope at design time, not after hitting solver limits.

- Keep small, stable **interface** specs (arithmetic, reference semantics, trigger terms) `open`.
- Close **representation** specs and any body that grows with features (conjunctive invariants, per-kind relations, footprint builders) by default:
  - Conjunctive invariant: one opaque clause per concern, open conjunction, one elimination lemma per concern.
  - Closure over a relation: close the growing base relation with elimination and per-case introduction lemmas; keep one crate-private definitional lemma for opaque projections.
  - Large-context producer: introduce through a lemma taking the clauses as `requires`.
- Count consumers first (`git grep -nw NAME`). Few shared facts -> close with lemmas; disjoint parts read by different callers -> split the definition; whole body read -> type-level carrier.
- Scope broadcast groups to the functions or modules that need them, never module-wide by default.

Record the visibility table (`spec fn / broadcast group | visibility / scope | reason | consumer count`).

### 6. Indexed parameters

For every new parameter (size, width, dtype, mapping, count, range), name its owner and index. Model parameters owned by an indexed entity as a family indexed by that owner from the first commit, even when initially uniform, behind an opaque accessor with an elimination lemma. Record the owner table (`parameter | owner | index | accessor`).

### 7. Hot-path cost

State what the design adds per serving step (indirection, launches, copies, host work). Plan-derived structure should resolve once at startup into fixed tables. For each existing served line, name the equality check confirming identical derived layout, kernels, and launch sequence, with a negative control. Measure any change to a served line per [`docs/development.md#how-a-performance-change-is-judged`](../../../docs/development.md#how-a-performance-change-is-judged).

### 8. Design docs land with the decision

Update the corresponding subsystem page in [`docs/architecture.d/`](../../../docs/architecture.d/README.md) in the same pull request, written as the current design (marking unbuilt parts as not built), and note the updated page in the pull request description.

## Pre-implementation readiness gates

Before freezing a blueprint for implementation, verify every applicable gate directly against the repository and real kernel or protocol artifacts:

1. **End-to-end wiring and tiers:** trace one full startup path and one serving-step path across every producer, table/trait, consumer, and target entry point. Check cardinality across every boundary (single vs. multiple outputs/states/stores/ranks) and crate-dependency tiers (`python3 tools/hygiene.py --crates`).
2. **Reference-kernel fit:** check every assumed layout, stride, alignment, index count, padding sentinel, and launch grid against the actual kernel source and manifest. Confirm uncertain hardware fault/overlap behavior on real hardware.
3. **Soundness continuity:** before retiring or narrowing any existing proof statement, list every property proved only by the old statement and confirm each stays proved. For two-stage evidence (device capture + offline judging), bind every single-stage input (fills, guard bands, read-only inputs, metadata) in one typed bundle and state that a digest checks integrity, not hardware origin. Never split a memory-safety invariant between an unverified wrapper and a porous verified checker.
4. **Failure, abort, and rollback realism:** trace partial speculative acceptance, rejected steps, refused cache hints, and faulting device calls end to end. Confirm rejected work never taints outputs and stale cells retire behind their last reader. Put fail-closed guards on any unsupported combination.
5. **Memory and workload reality:** compute concrete memory footprints at target concurrency (including spare capacity for prefix caching or candidate pools) and confirm no per-step scan grows with pool size or context length.
6. **Negative controls named up front:** list 3 to 5 concrete planted-fault controls covering every new check, refusal path, memory boundary, trust assumption, and claim clause.
7. **Pure technical work graph:** use only real code, type, contract, or artifact dependencies (no artificial wave barriers). Land claim-critical changes before overlapping feature changes.

## Design-fit review

After writing the note, an independent read-only reviewer applies [`verification-review`](../verification-review/SKILL.md) and [`docs/architecture.d/70-review.md`](../../../docs/architecture.d/70-review.md) against current code and reports:

- issues introduced or removed, including any set classified open/closed without a reason or spec visibility omitted;
- conflicts with current code or concurrent designs;
- whether alternatives span abstraction levels and the chosen design wins on the rubric;
- consumer counts for every changed fact;
- any reference architecture marked supported without justification, unrecorded single-instance shape, missing hot-path equality check, or missing/incomplete trials.
