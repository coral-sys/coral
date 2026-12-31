# external-block-run

## Role

A part of the outside block diffusion (`../README.md`): the tiny model, its loop over the engine's session, and how far a server's calls take it. Plain Rust, and tests.

Three of Coral's crates here are for tests. An author with a card has in their place:

| Crate | What it gives here | What a real author has |
|---|---|---|
| `coral-test-plans` | the model's small sizes and made-up weights, made-up declarations of kernels, a checkpoint in memory | the model's own files, and the declarations of their card's kernels |
| `coral-cpu-kernels` | kernels for the simulated CPU, and their catalog | their card's |
| `coral-simulated-backend`, `coral-simulated-driver` | the simulated device | the backend and the driver of their card |

## Trust

None: test code outside the claim.

## Entry points

`tests/rounds.rs`, `tests/ledger.rs`, `tests/parents.rs`, `tests/rounds_by_slots.rs`, `tests/answers.rs`, `tests/several.rs`, `tests/several_together.rs`, `tests/pages_at_exit.rs`, `tests/named_together.rs`, `tests/corals_scheduler.rs`, `tests/over_http.rs` and `tests/application.rs`, run by `tools/external_build.sh --test`.
