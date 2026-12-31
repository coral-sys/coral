# coral-witness-block

## Role

One small block diffusion deployment on one GPU, and what runs on it. It answers one question about the claim: can everything that the claim assumes be true at the same time when the step rule is the block rule? If not, the claim would hold for no block diffusion server and would say nothing.

It shows that a session of the engine reaches a state with a run in which everything holds that the release claim assumes.

The deployment has the weight `[1, 0, 0, 0, 2, 0]`. One request has the prompt `[1]` and gets one block of two places. The token 2 is the mask.

| Record | What it does | Block after it |
|---|---|---|
| 0 | loads the weight | |
| 1 | brings the prompt to the GPU | |
| 2 | first round, from two masks | `[2, 1]`: place 1 is filled, place 0 is not |
| 3 | second round, from the block of record 2 | `[0, 1]`: settled, and the request ends |

## The session

- **Proved.** Every session state with `parts_hold` has a run in which the ten assumptions of the release claim hold, with the conditions that they ask first, and which serves the two rounds (`session::together::lemma_one_run`). If the checked function `session::reached::block_reaches` answers `true`, there is such a state that keeps the session's whole invariant, of which the release claim holds (`claim_holds`), and in which the step rule ended the request.
- **Seen in a test, not proved.** `tests/session_run.rs` runs `block_reaches` on the CPU backend, and it answers `true`. It answers `false` for a kernel that fills in other tokens, for one that fills both places in the first round, and for another prompt. This model gives every prompt the same two blocks, so the other prompt is told apart by its own token.

With this, no row of the premise ledger is open for the block rule. That does not mean that the rule is served. There is no target of it, and no real kernel.

The rules about logs, traces and the host's work are the files of the token example (`tests/witness/one-gpu`), taken in by path.

## What it leaves out

- The scores come from one made-up operation (`toy_op`), not from a model with layers. The two-layer model of `std/models/diffusion` runs in the tests of `tests/plans`, which prove nothing.
- The kernel's code does not exist, and its digest and what is declared of it (`session/kernels`) are made up. Nothing here is evidence for a real kernel.
- The events run one after another. One GPU, so no collective. One request, so nothing about two in one batch.
- The only integer facts are the bounds of the round's four parameters. No attention, page table, KV cache, captured graph or replay.

## Trust

Nothing is assumed: no `admit`, no `assume`, no `external_body`. That the session's answer is `true` rests on a compiled run with the test's checkpoint, and on the readers of devices and checkpoints that a server trusts too. Nothing that ships depends on this crate.

## Entry points

| File | What it has |
|---|---|
| `model`, `toy_op`, `plans`, `run` | the graph and its operations, the contracts, plans and device rows, the first round |
| `startup_graph`, `startup_shape`, `rule_from_list`; `trace`, `ran`, `host_past` | what the startup check says of the graph and the rule; the logs, what the devices and the host did |
| `args`, `bytes`, `values`, `round_values`, `facts`, `unit_met`, `meets` | what each call receives and computes, and that each unit met its contract |
| `session/reached`, `session/together`, `session/run`, `session/data` | the session's calls and comparisons, its result, its run, the deployment as plan data |
| `tests/accepted.rs`, `tests/session_run.rs` | the startup checks on the deployment, on changed ones and on kernels that are not the declared one; `block_reaches` on the CPU backend |
