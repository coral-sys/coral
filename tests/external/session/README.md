# A session of one's own

## Role

The smallest whole use of Coral's session by somebody outside: a model, three kernels and a device of the user's own, Coral's real start, two requests at once, and their tokens held against tokens
that are known. `cargo run -p external-session-run` prints both.

| The user brings | Where | What Coral does with it |
|---|---|---|
| a model: one table, whose rows say the next token, and a sampler | `run/src/model.rs` | the plan is checked against its graph |
| three kernels in Rust, and what each is declared to do | `run/src/kernels.rs` | each contract of the plan is held against the declaration, which is believed |
| a device: a memory, and calls that run at once | `run/src/device.rs` | `EagerBackend` makes a whole backend of it; its records are believed |
| a device that runs compiled programs, in place of that one | `run-compiled/src/lib.rs` | Coral's `CompiledDevice` over a driver whose programs are Rust functions; the plans are the same, and a launch has pointers alone |
| picks: operators, formats, step rule, kinds of state | `src/lib.rs` (`Library`) | the plan is checked with them |

Coral gives the plan builder, the start with all its checks, the session, the policy by which no request reuses what another one computed (`NoReuse`), the host's own kernels and the scheduler.

**It needs the SDK (`coral-sdk`) and nothing else of Coral's.** `running_on_one` starts the session,
so no name of a request's number format or of a rule for several GPUs is needed. `run/` takes the plan builder and the scheduler from the SDK too.

## What a user stumbles over

- **A device without graphs.** The plan builder asks for a captured graph of each plan that serves, and such a device refuses one. `opens` sets `captured: None` in each plan.
- **Pages, though the model keeps none.** The scheduler counts pages for every model, and is not made with fewer than the longest request would fill. `scheduler` gives it as many as all request slots at their longest.
- **`PromptForm::OneToken`.** A token of a prompt before its last gives no output, so the sampler is asked for the output steps alone. A catalog entry for every step does not match that; `gaps` names such a kernel.

## A model with pages

`run/src/with_pages.rs` is a second model, whose logits are an attention over all tokens before them, and `run/src/pages.rs` has its two kernels: one keeps a row in a page, one reads a request's rows there. `cached/` runs it with Coral's prefix cache.

## Proved

By Verus, of `start` in `src/lib.rs`, for any device and any declarations: the session that runs was opened for the very config and on the very device that the caller gave, with the caller's settings,
and Coral's release claim stands behind all that it gives out. `lemma_answers_are_claimed` says what that is of an answer: what any client was given is what the
session's trace tells for the question that this client asked, and the release claim holds of that trace. The planted fault `mut-opened-for-another-config` changes the config on the way; Verus refuses it.

## Tested

`run/tests/tokens.rs`:

- the kernels cover each step of the model at each size of a record (`gaps`), and one that is listed for other steps is named as missing;
- two requests at once are given the tokens of the rule, which a plain loop works out with nothing of Coral's;
- a kernel that reads its neighbour's row gives other tokens. Coral cannot see that, for it believes the declaration;
- a plan that takes the next row's numbers is refused by the start, and so is one whose kernel nobody declares. The device is at rest after each.

## What it does not show

- The device is plain Rust, so nothing holds its calls against the contracts of the traits. It runs each call at once, so a missing wait would not show; `../simulator` is a device that shows one.
- No graphs, no second device, nothing kept from step to step, no HTTP and no speed.
- That the claim covers a real card: its rows about kernels and devices are here the author's word about the two files of the kernels and the device.

## Trust

None: test code outside the claim.

## Entry points

`start` and `Library` (`src/lib.rs`); `opens` and `run` (`run/src/lib.rs`).
