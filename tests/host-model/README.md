# tests/host-model

A model of the serving host's step, walked through in every order: two request slots, pages of two cells, a store of cached states, plan invocations that run in stream order, pinned
blocks, and a page table on the GPU.

## Role

It says whether the rules of the design are enough in a small world, and whether each of them is needed, before anybody proves them. It is checked by value: each cell and each
state holds the text that it was made from, so a wrong read is heard by a client's token. A rule that the design gets goes into `src/moves.rs`, with a `ModelPlant` that takes it
away.

## Trust

None. It is outside the claim, has no line of the server in it, names no other crate and is no proof. How far it goes, and what it does not hold, stands at the head of
`src/lib.rs`.

## Entry points

- `cargo test -p coral-host-model`: the settings with one plan invocation in flight, and each rule taken away (half a minute).
- `cargo run --release -p coral-host-model --bin host-model`: all settings, and for each rule that is taken away the shortest way to what goes wrong (a few minutes).
- `walk::walk` over a `Setting`; the settings are `settings::all` and `settings::for_plant`.
