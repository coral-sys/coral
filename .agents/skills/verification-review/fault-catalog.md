# Fault catalog

Kinds of faults a reviewer looks for in Coral, grouped by severity. Each entry gives the symptom, the question or command that finds it, and the fix. Commands run from the repository root. Lint rules named below live in `config/lint-rules/` and run under `tools/lint.sh`.

## Tools by smell

| Smell | Tool or command |
| --- | --- |
| Heavy or new open spec | Rules `closed-by-default`, `no-new-open-spec` |
| Module-wide `broadcast use` | Rule `no-module-broadcast-use` |
| High rlimit (near/over 1M soft line) | `cargo run -q -p cargo-coral -- coral cost -p <crate>` ([verus-proof-cost](../verus-proof-cost/SKILL.md)) |
| `spinoff_prover`, `nonlinear_arith` outside `support/math`, `choose` in spec | Rules `spinoff-prover-cap`, `nlarith`, `choose` |
| Trusted surface | Rules `tcb-external-body`, `tcb-markers`, `tcb-inventory`, `axioms-at-home`; `cargo run -q -p cargo-coral -- coral tcb --bin coral` |
| Layer or crate dependency breach | Rule `crate-classes`; `cargo-strata` (`strata.toml`, `config/layers/`) |
| Model, vendor, or kernel family in framework | Rules `model-name`, `vendor-symbols`, `layer-purity` |
| Check with no failing fixture or no shipped caller | `config/planted-faults/`; rules `planted-checks-run`, `refusal-causes-asserted` |
| Unreachable source file | Rule `unread-mod` |
| Item with no production caller | `git grep -nw NAME` |
| Set openness by default | Walk [Plugin scenarios](../../../docs/development.md#plugin-scenarios) |

## Soundness

- **Boolean standing for a capability.** A `requires` gates a device effect with a Boolean or ghost flag instead of a tracked token. *Question:* Which tracked permission token does this effect consume? (`git grep -nE "requires.*(held|quiet|ok|ready)"`). *Fix:* consume a linear tracked permission.
- **Check-to-use gap.** A fact is checked, then used after a possible mutation. *Question:* Which mutators can run between check and effect without being excluded by the carrier? *Fix:* re-check at use or pass an immutable carrier consumed by the effect; add a negative control that mutates in the gap.
- **Stale or unbound fact.** An id crosses a step/lifetime boundary without a generation, or a logical fact is not bound to physical byte ranges. *Question:* What proves this id was not reused, and which buffer and byte range does this fact constrain? *Fix:* add a generation to the id and bind facts to byte spans.
- **Reservation leak on failure.** A permission or reservation is released on success only, leaking on refusal, cancel, or error. *Question:* Where is this reservation released on each of success, refusal, cancel, and error? *Fix:* specify and prove release on every outcome, with planted controls in `config/planted-faults/`.
- **Assumption varying with the instance.** A trust assumption holds only for today's kernel, model, or device, so a new plugin inherits it silently. *Question:* What in this row changes when a new plugin is added? *Fix:* turn the instance fact into a binding-check input or split the row.
- **Widened or grown hypothesis.** A diff weakens a `requires`, adds a premise, or adds `assume`/`external_body`/`admit`. *Question:* What changed in `trust/`, `core/spec/premises/`, or `docs/guarantee/`? (Run the lint commands in [open-pr](../open-pr/SKILL.md#required-checks-and-running-them-locally) and `git diff -U0 -- trust core/spec/premises docs/guarantee`). *Fix:* prove the fact. An open fact becomes a named premise in `core/spec/premises/` only where the claim itself is meant to state it ([spec-and-trust-change](../spec-and-trust-change/SKILL.md)); filing a premise discloses the gap, it does not close it.
- **Claim stronger than the theorem.** Docs promise a guarantee no conjunct of `release_claim` (`core/spec/src/claim.rs`) uses. *Question:* Which conjunct of `release_claim` consumes this guarantee? *Fix:* narrow the claim or wire the consumer.
- **Hypothesis written as a lemma.** An unproved obligation sits in an `external_body` `lemma_*`. *Question:* Does any `external_body` proof fn hide an unproved assumption? (Rule `tcb-external-body`). *Fix:* move to a named premise in `core/spec/premises/`.
- **Joint satisfiability argued per row.** Premises are justified individually, never together. *Question:* Which session in `tests/witness/` satisfies the new row together with all other premises? *Fix:* extend a witness session.
- **Check passing via stub.** A test or control passes because a fake driver (`tests/fake-driver`, `tests/simulated-backend`) accepts everything. *Question:* Does the negative control run against production code, not a stub? (Rule `planted-checks-run`). *Fix:* enforce the real contract in the test double or delete the vacuous check.
- **Concurrency on an accidental order.** A proof relies on single-stream or single-thread execution. *Question:* Which explicit happens-before edge or event enforces this ordering? *Fix:* prove noninterference and state the event edge.
- **Untried statement.** A proof starts on a statement never tested on recorded runs. *Question:* Which honest run passed and which lying runs failed by name? *Fix:* validate before proving ([validate-spec](../validate-spec/SKILL.md)).
- **Evidence-column drift.** A trust assumption cites a test whose output does not measure the claimed quantity. *Question:* Does the named test print the exact quantity the assumption claims? *Fix:* align the assumption and test output.
- **Public raw entry points beside a keyed trait.** A backend crate exports `pub fn` items that bypass its verified trait protocol. *Question:* Which `pub fn` items in this backend crate are unreachable through the trait? *Fix:* restrict to `pub(crate)`.

## Structure, ownership, and placement

- **Proxy for a design mechanism.** A flag or counter stands in for a mechanism named in `docs/architecture.d/`. *Question:* Which architecture page defines this field or trait member? *Fix:* model the mechanism or update the architecture with review.
- **Second definition of a meaning.** A claim, operator, or model graph is redefined outside `core/spec/`, `std/ops/`, or `std/models/` (including in a kernel contract or test oracle). *Question:* Where is this meaning already defined? (`tools/claim_home.py`, `git grep`). *Fix:* reuse the single definition and delete the copy.
- **Facade presented as structure.** A wrapper re-exports another layer's internals or splits a proof while callers still reveal the same body. *Question:* Which concern owns this fact, and did caller reveals actually drop? *Fix:* give the fact an owner with intro/elim lemmas.
- **Proved or named theorem but unused.** A lemma, exec fn, or `theorem_*` has no served caller (only tests or nothing). *Question:* Which served path calls this item? (`git grep -nw NAME`, `tools/claim_roots.toml`, rule `planted-checks-run`). *Fix:* wire it into the served path or delete it.
- **State or wide trait spanning levels.** One struct or trait mixes fields or methods from different architectural levels. *Question:* Which zone and owner in `docs/architecture.d/` owns each field or method? *Fix:* split by level, one owner per piece of state.
- **Same fact proved at two levels.** One property is restated and proved twice. *Question:* What is the lowest level that names these definitions? *Fix:* prove once there, export, and delete the duplicate.
- **Placement against layers.** A design places an export in a crate whose layer forbids its consumers. *Question:* Do `config/layers/` and `deny_reach` in `strata.toml` allow every consumer to depend on this crate? *Fix:* move the export down ([45-dependencies.md](../../../docs/architecture.d/45-dependencies.md)).

## Plugins, openness, checks, and cost

- **Framework code naming a plugin.** Core or runtime matches on a model, vendor, or optimization by name or enum variant. *Question:* Can a third-party plugin register without editing this crate? (Rules `model-name`, `vendor-symbols`, `layer-purity`). *Fix:* replace with a trait and data.
- **Set openness chosen by default.** A plugin-owned set is a closed enum (forcing framework edits per plugin), or a framework-owned set (access modes, owner forms, trusted ops) is an open table (losing exhaustive matching or widening trust). *Question:* Who owns the variation of each enum, partition, or count? *Fix:* traits/tables for plugin variation; closed enums with recorded reasons for framework variation.
- **Proof interfaces not stated as traits / weak trait contract.** Plugins must unfold framework specs instead of implementing a trait with `requires`/`ensures`, or a trait method's `ensures` omits facts callers need. *Question:* What must a plugin prove, and does every caller rely only on trait `ensures`? *Fix:* state obligations as a trait (such as `SessionLibrary` in `runtime/table-checks/src/session_library.rs`) with complete `ensures`.
- **Unreachable refusal or replaceable runtime check.** A runtime refusal checks a fact already guaranteed by an invariant or stable across steps. *Question:* Can a planted fault reach this refusal, and what mutations could invalidate an invariant replacing it? *Fix:* replace with a structural invariant or record why the runtime check stays.
- **Downstream reconstruction.** A consumer rebuilds a fact from parallel indices or metadata. *Question:* Where was this fact originally known? *Fix:* carry it from its authoritative constructor.
- **Old and new mechanism side by side.** A migration leaves the old form in place. *Question:* Does this change delete the old form and prevent its return? *Fix:* finish the migration ([large-refactor](../large-refactor/SKILL.md)).
- **Input without provider.** A new field, argument, or hypothesis has no served caller setting it. *Question:* Which served config and end-to-end test supplies this input? *Fix:* wire the provider or remove the input.
- **Cost grows per added variant / wide fan-in open spec.** Rlimit rises with each new variant, or many modules unfold one open spec. *Question:* How many modules name or reveal this spec (`git grep -nw NAME`), and does `cargo run -q -p cargo-coral -- coral cost -p <crate> --base origin/main` grow per variant? *Fix:* close the spec with intro/elim lemmas or redesign ([verus-proof-cost](../verus-proof-cost/SKILL.md)).
- **Grandfathered exception without owner.** An `allow`/`exclude` entry in `config/lint-rules/` or an `Unresolved` file in `core/spec/premises/` has no owner or retirement plan. *Question:* Who owns retiring this exception and when? *Fix:* attach an owner and removal step, or delete it.

## Proof-structure anti-patterns

- **Premise relay and wide ghost signatures:** layers repeat callees' `requires` and pass separate state pieces. *Fix:* pass one invariant record per concern.
- **Inline nonlinear arithmetic:** layout bounds re-derived with `nonlinear_arith` (rule `nlarith`). *Fix:* shared lemma in `support/math/`.
- **Existential interfaces and witness recovery:** `ensures` uses `exists` and callers use `choose` (rule `choose`, `git grep -nE 'choose\||ensures.*exists\|'`). *Fix:* return the witness explicitly.
- **Fuel unrolling at use sites:** `reveal_with_fuel` outside the defining module (`git grep -n reveal_with_fuel`). *Fix:* export cons/append unfolding lemmas.
- **Ghost copies of tracked capabilities:** `Ghost<Tok>` passed where `Tracked<&Tok>` exists (`git grep -nE "Ghost<[A-Za-z]*(Tok|Perm|Cap)"`). *Fix:* pass the tracked reference.
- **Negative controls copying premise lists:** controls restate a lemma's `requires` instead of calling the real lemma with one carrier clause dropped. *Fix:* call the real lemma.
- **Unchecked absence claims in docs:** comments claiming "no `assume`" where lint rules already enforce it. *Fix:* delete the prose claim.

## Reveal ergonomics and clean code (new and modified code only)

- **Reveals and closed specs:** check against [Reveal and visibility ergonomics](../verus-proof-cost/verus-traps.md#reveal-and-visibility-ergonomics).
- **Clean code:** flag parallel primitive slices over one index space (use one `Copy` struct and two-variant enums), bare `Vec<usize>` or wide homogeneous number tuples across module boundaries (`tuple-as-data`, `tuple-in-signature`), inline multi-clause index quantifiers in public contracts (named spec predicate), single-letter exec/public parameter names ([62-naming.md](../../../docs/architecture.d/62-naming.md)), `requires` encodable in Rust types, per-step `Vec` allocations (reuse long-lived scratch buffers like `FactScratch`), raw id clusters (`raw-id-param-ratchet`, `no-scalar-id-alias`), and vendor names outside `std/drivers/`, `std/backends/`, and `std/kernels/` (`vendor-symbols`).
