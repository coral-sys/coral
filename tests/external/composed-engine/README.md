# external-composed-engine

## Role

An engine that somebody outside Coral put together from parts of their own choice, and that answers requests with no GPU: one library with the operators of two outside models (`../rwkv7`, `../mamba2`), one table of kernels for both, no prefix cache, and an order of its own, the shortest request first. This crate is checked by Verus. `run/` is plain Rust: the scheduler, a third model with pages, the simulated card and the requests.

## Start here

`cargo test -p external-composed-engine --test first_check -- --nocapture`: no model, no weights, no device and none of Coral's test crates. It prints the order in which four requests come out of the policy, and by which name Coral's plan verifier refuses a plan of nothing under
this engine's library. No request runs in it: it is the smallest program in which both a part of your own and a checked entry point of Coral's answer.

Then `cargo run -p external-composed-engine-run`: three requests on each model, their tokens beside the reference's, and who ended when.

## Where a policy goes

`PageReusePolicy` chooses the prefix cache that a session has, and nothing else: it is never shown a request. This engine's is `NoPrefixes`. Who runs next is said by a `Scheduler` of `coral-server-worker`. This engine's (`ByLength` in `run/`) asks the queue `ShortestFirst`. **Or no scheduler at all:** `run/src/deadline.rs` is a `Controller` of `coral-runtime-executor`, one level below a scheduler: Coral's standard engine (`runtime`) drives the session with it, and nothing of Coral's server is in the run. It serves by deadline, which a client's side keeps under a label, and it looks for the end of a record without waiting.

**A long request can wait for ever** while shorter ones keep coming. Nothing here proves the contrary, and no contract of Coral's says that anybody gets a turn. **The two are chosen apart from each other.** `start` takes the cache as a type and is asked for nothing about a scheduler; a scheduler sees a session, and the trait does not tell it which cache that has. A scheduler may be told by who makes it: Coral's `BatchScheduler` is (`with_prefix_cache`), `ByLength` is not. `run/tests/two_by_two.rs` has all four pairs of two schedulers and two caches. No trait of Coral's had to be added for it.

## What is proved, by Verus

`start`, `ask`, `vouch` and `answer_alone` are proved for every prefix cache that is a `PageReusePolicy`, not for `NoPrefixes` alone.

| What | Where it stands |
|---|---|
| The queue gives a request that waits, none that waits goes before it (`goes_before`: fewer rows, or as many and an earlier number), and it alone is taken out | the `ensures` of `ShortestFirst::take_next` |
| A session that `compose` gives is over the very plan and model that were given, and they passed the plan verifier's check with library `L` | the `ensures` of `compose` |
| The engine that `start` gives was opened for the very config that was given | the `ensures` of `start` |
| So the deployment that it runs is one for that config's model, which passed the check under this engine's library, with each kernel among those that the library declares. The lemma ties it to the config's model and to this library alone: it says nothing of the config's weights, nor of its own bytes of the plan | `lemma_runs_a_checked_plan` |
| What the client of `answer_alone` read is what the engine's trace tells it for its own question, and Coral's release claim holds of that trace, which is of such a deployment. The loop proves its premises itself: the session's state is there, and the stream is this engine's | the `ensures` of `answer_alone` |
| The same behind Coral's standard engine, after any iterations of any controller, of the session that the engine holds then | the `ensures` of `vouch_behind` |
| The same after any scheduler, for a stream that is this engine's (`x.gate() == s.gate()`). `ask` proves that of the stream it gives. Between the two calls stands plain Rust, and that it is still the same session there is not proved | the `ensures` of `ask` and `vouch` |
| A root by an author from outside names its own plugins, by public names alone, and opens the very config and card that it was given | the `impl RootPicks` for `DenseRoot`, by the promise of `coral_runtime_serving::RootPicks` |

Only the queue of the policy is proved. That the scheduler asks it, and does what it says, is plain Rust and tested. The session checks each call of a scheduler, so a wrong one is refused or keeps somebody waiting.

The release claim rests on what Coral trusts: that a kernel does what is declared of it, and that the drivers' records are true. Here both are of a simulated card, so the claim says nothing of real hardware.

## What is tested

By the tests of `run/` (`run/README.md` says of each what it shows): the order in which requests end is the policy's, and is another one under Coral's scheduler; each client is given the reference's tokens; scheduler and cache are chosen apart from each other; an operator that the engine lacks is refused by its name.

Planted faults (`../planted-faults/PF-external-composed-engine.*`): the queue compares the wrong way round; the start overrules the config that it was given; `vouch` speaks for a stream that may be another engine's. Verus refuses each, by the words that its file names.

## What is simulated

The card is Coral's simulated CPU device. The kernels run there and are checked by nobody; what they are declared to be is made up by the test from the plans themselves. The models are tiny, and their weights are made up.

## What it does not show

No HTTP and no server's thread: the loop of `run/` is the test's own, so that the order of what comes is fixed. No sharing between requests that run at once, no pages that leave a request on the way, and no preemption when pages are short. No speed.

## Trust

None: test code outside the claim.

## Entry points

`src/parts.rs` (`Engine`, and `without_square_relu`, the one that lacks an operator), `src/lib.rs` (`compose`, `start`), `src/shortest.rs`, `src/root.rs` (`DenseRoot`), `src/claims.rs`; `run/README.md` for the rest.
