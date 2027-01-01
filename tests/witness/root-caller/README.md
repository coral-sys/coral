# coral-witness-root-caller

## Role

A checked caller of each serving root of a language model on a GPU (the roots of the TPU have none here; what is drawn from their contracts stands in `tests/witness/tpu-root`): `coral-shared-mi210`, `coral-gemma3-mi210-session`, `coral-shared-h100`, `coral-qwen36-h100-fp8-session` and `coral-deepseek4-h100-session`. It sees the root as any crate outside does, its closed specs shut, and proves of each
call what `coral-runtime-serving` proves of it: from the root's line `session().<call>_says(..)` and the lemmas that say what the root's types are in
`coral-runtime-serving`'s words. A root whose line or lemma is gone, or says less, does not get through here. Nothing is assumed.
The calls are one text (`src/calls.rs`), compiled once for each root in a module of its own (`src/mi210.rs`, `src/mi210_pictures.rs`, `src/h100.rs`, `src/h100_fp8.rs`, `src/h100_deepseek4.rs`).

## Trust

Test code only. No shipped build reaches it, and no claim rests on it.

It writes down no places of a session (where a buffer lies, what a record names), so it has no plain test that holds such places against a session.

## Entry points

`starts` and `ends` (the two answers that hold a type of the root), `take_record_back`, `asks` and `claims_for_stream`.

`claimed::reach` is a caller of `coral-runtime-serving` itself, not of a root. Two clients ask, the session delivers once, each reads. It proves that the items which each
client holds are what the release claim speaks of: the session's own trace, read from the files of the caller's own config, with the client's own question in it.

`claim_alone::output_has_owner`, `listed_has_owner` and `client_output_has_value` ask the claim alone, of any trace: whose each step is, and that a token of a client's output has its value in the graph.
`rows_alone::rows_are_counted`, `row_is_listed_step` and `picked_is_listed_step` ask it how many rows a unit computes, and which listed step each is.
