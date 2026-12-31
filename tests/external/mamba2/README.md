# Mamba-2, from outside

## Role

A small made-up Mamba-2, tested on the CPU: a second model of a kind that Coral has none of, written as a third party would. It has a state-space step and a short convolution, a state
for each request, and no pages. A record takes one token of a request, or a piece of its prompt. `ops`, `library` and `model` need `coral-sdk` and nothing else of Coral's; `kernels` and `run` need a checkout for Coral's simulated device and test plans (`../README.md`). It uses what the outside RWKV-7 (`../rwkv7`) shows for a model with states: the proof for all operators,
the writer of contracts and the harness of the tests.

| Crate | What it holds |
|---|---|
| `ops` | the three operators that Coral does not have, by their exact meaning |
| `library` | the operators, formats, step rule and kept stores of a deployment, as one type |
| `model` | the graph of one token step, the checkpoint's names, and what a request keeps |
| `kernels` | two CPU kernels, and the catalog |
| `run` | the model through the start that a server uses, and the tests |
| `reference` | the same model in 64-bit Python as a plain forward over the whole text, with its tokens and logits. It gives the logits of the authors' published step |

## What the tests show

The weights and what the kernels are declared to be are made up, so these are test runs and not verified ones. The device is Coral's simulated CPU.

| File | What it shows |
|---|---|
| `run/tests/words.rs` | through `coral-runtime-serving`'s start and the server's scheduler: each prompt alone gets the reference's tokens, with logits within 1e-4; six requests at once with room for three get theirs. Three planted faults in the kernels, another request's state, a state one step old and the convolution's window one token off, give other tokens |
| `run/tests/pieces.rs` | the same start, where a record takes up to 8, 16 or 64 tokens of a prompt. Prompts of 1 to 300 tokens get the reference's tokens and logits (within 1e-4) alone, and their tokens with room for three, beside a request that answers, and in the unit of one that left in the middle of its prompt. 300 tokens take 38, 19 or 5 records, and 300 at one token a record. A piece told one row too few and a state from the middle of a piece give other tokens |
| `run/tests/pieces_own.rs` | in pieces, a request that goes on from another one's state is heard: from that of one that left in the middle of its prompt, whose unit the next one gets, and from that of one beside it, among three. A plan in which a piece finds the next request's state, by its name or by its place, is refused, also where the plan starts from the same wrong state |
| `run/tests/refused.rs` | the same three faults in the plan: the plan verifier refuses each, and takes the plan as it is. For pieces it refuses a kernel that leaves the state in front of the last row, and one that takes the store's state at every row |

`tools/external_build.sh --test` builds and runs them, and `--verus mamba2` proves `ops` and `library`; the other crates are plain Rust. Both also run on main (`../README.md`).

## What they do not show

- A served Mamba-2: no real checkpoint, no GPU, no target of Coral's boot and no HTTP.
- The family's other forms: several groups, a head of its own, a bias in the products. The model's reader refuses them. It also refuses a key that it does not know, and a real
  `config.json` has some.
- A model without a longest text. The family's `config.json` names none; the config here has to state one (`max_position_embeddings`).

## Trust

None: test code outside the claim.
