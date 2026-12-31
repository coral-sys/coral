# RWKV-7, from outside

## Role

A model of another kind than any that Coral has, written as a third party would: no attention, no keys, no pages. In each layer a request keeps a matrix for
each head and two rows, which the next token's step reads. A record takes one token of a request, or a piece of its prompt. It uses only what Coral's crates export, though `kernels` and `run` need a checkout for Coral's simulated device (`../README.md`). The weights are made up and tiny. It runs on Coral's simulated CPU
device alone.

| Crate | What it holds |
|---|---|
| `ops` | the seven operators that Coral does not have, by their exact meaning; what Coral asks of an operator is proved once for all of them (`shaped`) |
| `library` | the operators, formats, step rule and kept stores of a deployment, as one type |
| `model` | the graph of one token step, the checkpoint's names, and what a request keeps |
| `kernels` | the CPU kernels, one function that writes their contracts, for one row a request and for pieces, and the catalog |
| `run` | the model in Coral's own session and through the start that a server uses, and the tests |
| `reference` | the same model in 64-bit Python, from the paper and the authors' published step, with its tokens and logits |

## What the tests show

The model is small and its weights are made up. What its kernels are declared to be is made up too, so these are test runs and not verified ones. The device is Coral's simulated CPU.

| File | What it shows |
|---|---|
| `run/tests/session.rs` | Coral's session, driven by the test: each prompt alone, some side by side, and a request that takes the place of an ended one get the reference's tokens. The logits of the first and the last token of a prompt alone lie within 1e-4 of the reference's. Two planted faults, exchanged states and a state left over, give other tokens |
| `run/tests/server_start.rs` | the start that a server uses (`coral-runtime-serving`), with no store of pages in its config and the model's context as the longest request, and the server's scheduler on it: six requests at once with room for three get the reference's tokens, and none holds a page. A request longer than the config says is refused when it asks, and a longest request of no row at the start |
| `run/tests/pieces.rs` | the same start and scheduler, where a record takes up to 8, 16 or 64 tokens of a prompt. Prompts of 1 to 300 tokens, among them each of these lengths, one less and one more, get the reference's tokens and logits (within 1e-4) alone, and their tokens with room for three. 300 tokens take 38, 19 or 5 records, and 300 at one token a record. Pieces of two prompts go in beside a request that answers. A request gets the unit of one that left in the middle of its prompt. Three planted faults: a piece told one row too few gives other tokens; a state from the middle of a piece gives other logits, and other tokens but for one prompt; a wrong name for the requests' parameter is refused |
| `run/tests/pieces_own.rs` | in pieces, a request that goes on from another one's state is heard: from that of one that left in the middle of its prompt, whose unit the next one gets, and from that of one beside it, among three. A plan in which a piece finds the next request's state, by its name or by its place, is refused, also where the plan starts from the same wrong state |

`tools/external_build.sh --test` builds and runs them, and `--verus rwkv7` proves `ops` and `library`; the other crates are plain Rust. Both also run on main (`../README.md`).

## What they do not show

- A served RWKV-7: no real checkpoint, no GPU, no target of Coral's boot and no HTTP. The session keeps no pages for requests to come (`NoReuse`): Coral's
  serving roots take the prefix cache's sizes from a store of pages, so none of them starts such a model.
- A right number of pages in the server's counters: `pages=` tells the scheduler's own number for such a model, though it has none.

## Trust

None: test code outside the claim.
