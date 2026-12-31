# coral-witness-assumed

## Role
The ten assumptions that the claim makes of a run (`assumptions`), and what they ask before they promise anything (`conditions`), written once for the witness crates. A witness proves both of its own run.

Two lemmas keep the lists from drifting away from the claim:
- `lemma_as_the_claim_says`: of a trace whose units all run declared contracts, the ten are just `execution_assumptions` and `kernel_assumption`.
- `lemma_conditions_suffice`: with `conditions`, each assumption says what it says at the end of the trace (`said_bare`). If the core puts one more condition in front of an assumption and `conditions` does not have it, this proof fails.

Its name does not begin with `coral-witness-`: in main's proof run the crates of that name are proved together on one runner, which first builds without proofs what they stand on (`LANE` in `ci/main_verus_plan.py`). This crate is one of those things.

It names no run and shows none: that the ten can hold together is for each witness to prove.

## Trust
Proofs only, with nothing assumed. A plain build is empty, and nothing that ships depends on this crate.

## Entry points
`src/lib.rs` has all: `conditions`, `assumptions`, `said_bare` and the two lemmas.
