# external-state-session

## Role

The model of `../README.md` with made-up weights in a session of Coral's, on the simulated CPU, through the start that a server uses and with its scheduler; and
with a scheduler of its own that preempts each request once. A test run, not verified.

## Trust

None: test code outside the claim.

## Entry points

`src/model.rs` (`Values`), `src/kernels.rs` (`advance`), `src/lib.rs` (`Three`, `take_the_second`, `begun`), `src/preempting.rs` (`Preempting`, `run`), `src/card.rs` (`open`), `src/cost.rs` (`modeled`, `stored`),
`tests/tokens.rs`, `tests/preempted.rs`, `tests/plans.rs`, `tests/stored.rs`.
