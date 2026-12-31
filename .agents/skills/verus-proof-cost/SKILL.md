---
name: verus-proof-cost
description: Measures and reduces the Verus solver rlimit of a Coral function. Use when a function is near (over 800k) or over the 1M rlimit soft line, when a refactor raises caller cost, or when writing a new proof that must stay cheap across Z3 seeds. Not for general proof writing (verification-implement) or design structure (verification-design).
---

# Verus proof cost

Measure and cut a function's Z3 `rlimit`. A proof near the solver ceiling is a design signal, not a reason to retry seeds or add workarounds ([docs/principles.md](../../../docs/principles.md)). For Verus solver traps, `hide`/`spinoff_prover` tradeoffs, and structural cost patterns, read [`verus-traps.md`](verus-traps.md).

## Budget rules

- **Hard cap:** Verus's default per-function rlimit is the ceiling. `#[verifier::rlimit(N)]` may lower it, never raise it (lint `rlimit-cap` in `config/lint-rules/rlimit-cap.toml`, run by `tools/lint.sh`). Split any proof that needs more.
- **Refusal and soft lines:** 5,000,000 (5M) rlimit is the refusal line (`REFUSE_LINE` in `tools/cli/src/cost.rs`), and 1,000,000 (1M) at the worst seed is the soft line that is reported.
- **New functions:** keep under 700,000 (70% of 1M) at the worst seed, and investigate above 800,000 (80%). A rename, a merge that grows module context, or another Z3 seed can multiply cost by 4x to 9x.
- **Never read cost from a failing run.** A function verified after a failed proof in the same session can run to the limit even when it is cheap alone.

## Measure first

Run commands from the repository root (or inside the dev container; see [docs/development.md](../../../docs/development.md)).

1. **Seeded crate table (seeds 0 to 3, worst seed first):**
   ```sh
   cargo run -q -p cargo-coral -- coral cost -p <crate>
   ```
   Options: `--seeds 0,1,2,3`, `--top N`, `-- VERUS_ARGS`. It touches the crate's `src/lib.rs` before each seed so Cargo does not replay a cached run, and applies the seed only to `<crate>` (not `vstd`). Always judge by the **worst seed**; seed 0 is often far below it.
2. **Base against head:**
   ```sh
   cargo run -q -p cargo-coral -- coral cost -p <crate> --base origin/main
   ```
   Exports the base revision, measures both at the same seeds, and flags functions that newly reach 1M or exceed 1.5x base above 1M.
3. **One function alone at one seed (separates own cost from earlier module solver state):**
   ```sh
   touch <crate>/src/lib.rs && cargo verus focus -p <crate> --lib -- \
     --verify-only-module <mod> --verify-function '*Type::name' \
     --smt-option smt.random_seed=N --output-json --time-expanded
   ```
   Read `"rlimit-run"` from the JSON output (`"errors"` must be 0; missing `"rlimit-run"` means nothing was measured). Drop `--verify-function` for the in-module cost at the same seed.
4. **Profile quantifiers at the worst seed:** add `--profile-all` to step 3 and read `note: Profile statistics for module <mod>`: total instantiations and each quantifier's `Cost * Instantiations` with source location. (Drop `#[verifier::spinoff_prover]` on a scratch copy to profile it; if Verus panics under `--profile-all`, read the function without it.)
5. **Raw JSON for a whole crate:** `touch <crate>/src/lib.rs && cargo verus build -p <crate> -- --output-json --time-expanded` (read `function-breakdown[].rlimit`; without `--time-expanded` it is empty; see [verus-traps.md](verus-traps.md#tooling-and-measurement-traps) for `touch` and why `--verify-*` flags require `cargo verus focus`).
6. **Fan-in of a spec fn:** `git grep -n 'NAME'` for callers and `git grep -n 'reveal(NAME'` for reveal sites.

Record before and after per seed for every touched function and the worst seed per changed crate.

## Classify the cause

The numeric signals below are rules of thumb from experience; always confirm by reading the profile and function.

| Cause | Signal | Local fix | Structural fix |
| --- | --- | --- | --- |
| Solver state from earlier proofs in the module | Alone < 0.8x in-module cost (same seed) | `#[verifier::spinoff_prover]` (not always effective; requires `// verus-lint: allow(spinoff-prover-cap): rlimit <before> -> <after>; <why>` above it) | Smaller modules |
| Broad quantifier firing on many ground terms | One quantifier > 30% of all instances | Scoped `assert ... by`; `hide` only if profile confirms | Explicit triggers; closed predicate with intro/elim lemmas |
| Several machine states plus frame facts in one query | <= 3,000 instances yet >= 300k rlimit (search cost) | One lemma per state transition | Per-step lemmas as the standard machine shape |
| Several independent goals in one query | Many `ensures` conjuncts or one revealed multi-property predicate, low instance count | One lemma per goal group, plus short combiner | Separate predicates, each with its own lemma |
| Ground facts over a concrete literal (fixture graph) | Read function | Parameterize state; split walk and landing queries | Build fixtures from parameterized lemmas |
| Long `requires` proved from a literal | >= 10 `requires` clauses | Opaque bundled predicate introduced once | Per-feature invariants composed generically |
| Cost grows with each added feature | Read function across features | None (splitting only buys one feature) | Design fix: per-feature invariants and per-concern sub-structs ([verification-design](../verification-design/SKILL.md)) |
| Index-based well-formedness unfolded by callers | Read function | `hide` + scoped reveal (only if no ground literal fact needed) | Representation change, or closed spec with intro/elim lemmas |
| Arithmetic or collection views sharing query with sequence algebra | Read function | Split algebra into its own lemma | None needed |
| Unused facts in query | Callee facts unused in body | Delete unused lemma calls | None needed |
| Join lemma with many `ensures` | Callee ensures >= 5 clauses; caller reads <= 1/3 | Call owning layer's per-fact lemma | Delete join lemma; export one lemma per fact at its owner |
| Solver guessing an instantiation | Worst seed > 1.5x best seed | Explicit `assert forall ... by` per fact (one `forall` per trigger) | Lemma taking instantiated facts as premises |

A quantifier or definition topping the profile of three or more hot functions is a design finding, not a local patch.

## Decide and adopt

- **Local cause:** fix in the function's own commit.
- **Recurring or feature-scaling cause:** write a design finding and route to [verification-design](../verification-design/SKILL.md) instead of only splitting.
- **Before closing a definition:** list its hot callers and reveal sites, and run the seeded cost check on caller crates too; closing a definition can raise caller cost.
- **Adoption rule:** adopt a fix only when every seed verifies, no touched function is worse at its worst seed, and the changed modules' worst-seed total drops (compared against base at the same seeds across edited and caller crates).

## Known dead ends

- Adding `hide` or `opaque` without a profile showing the hidden clause is the cause: an unneeded `hide` can raise cost up to 10x or break proofs that needed ground facts. Always measure with and without.
- Replacing a split with a scoped `assert ... by` without measuring: it can raise cost.
- Raising an rlimit ceiling or adding a lint exception.

## Writing cheap new proofs

- Write the opaque interface (closed predicate, intro/elim lemmas, explicit triggers) before its callers.
- Parameterize state instead of proving over concrete literals.
- Call only lemmas the query uses; keep one query per state transition.
- Run `cargo run -q -p cargo-coral -- coral cost -p <crate>` before the first commit, not at the end, and follow [Reveal and visibility ergonomics](verus-traps.md#reveal-and-visibility-ergonomics).
