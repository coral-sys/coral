# A value from one step before and from three steps before, in Coral's session

## Role

A small made-up model: `y(t) = x(t) + near y(t - 1) + far y(t - 3)`, where `x(t)` is the token's row of a table. It runs in a session of Coral's as Coral is. A request keeps one state, its last three
values; each step reads the state that the step before left, takes the first and the last value out of it, and makes the next state.

**What this shows is that the values can be computed.** The graph that Coral runs is this one, with a state of three values as a node. A graph that names "the value of three steps before" itself is not
shown: the plan verifier refuses it (`../plan`).

| Folder | What it holds |
|---|---|
| `library` | the operator by its exact meaning, and the proof that the state always holds the last values of the plain recurrence |
| `run` | the model, its kernel, the session and the tests |
| `reference` | the same model in 64-bit Python over a plain list of all values, with no state, and its tokens and logits |

## Tested

- `run/tests/tokens.rs`: each of six prompts alone, and all six at once with room for three, hear the reference's tokens; two prompts are shorter than three tokens. For each prompt alone, the logits of its first and its last token are within 1e-4 of the reference's. Planted in the
  kernel: the value of two steps before in place of three gives the tokens of the model that reads so; another request's state, a stale one and that of an ended request give other tokens.
- `run/tests/preempted.rs`: a request is preempted after some tokens, others run at its place, and it comes back. It hears the reference's tokens, and the kernel is told to begin its later run without a state: that
  run takes in the prompt and the tokens given, from the first on. The scheduler that does so is this example's own, over Coral's public trait; no request of it is refused by the session.
- `run/tests/plans.rs`: the plan verifier refuses, each by its rule and cause: a key of the next row's request, by the rule on sources where the unit alone says so and by the rule on keys where the plan
  agrees with it; a kernel that reads unit 0 for every row, by the rule on sources; and a read in front of the store, which leaves its buffer.

What only the values show, since no plan can say it: that a unit has the state of its own request and of no ended one, and that it is not a stale one. A plan has no key for a state of two steps before. A state of another branch of a text is not tried here: a key names the step before
the row's own, along the request's own steps, so a plan has no way to name one.

## What it costs

A step writes every value that is kept, and only one is new. The numbers are for values of 32 bytes. They are **modeled**: read off the contracts of the plans, which the check accepts at each distance.
`run/tests/stored.rs` holds them against what the kernel stores on the simulated device in a session, launch by launch: it fills the states with numbers that all differ, and counts those that the kernel changed.
The measure does not see a number that is written back as it was, a write outside the states of the rows that run, how a request's first step writes (each row is measured as one with a state), or that a number is written twice.

| Steps back | Written a step, modeled | New | Kept a request |
|---|---|---|---|
| 1 | 32 | 32 | 32 |
| 3 | 96 | 32 | 96 |
| 8 | 256 | 32 | 256 |
| 32 | 1,024 | 32 | 1,024 |

A store that writes one value in its place, as `RingStore` does (`../src/store.rs`), would write the new one alone and keep as many bytes.

## What it does not show

- The server's own scheduler preempting somebody: it does that where pages run out, and this model has none.
- A GPU, a real checkpoint or HTTP. The weights and the kernel's declaration are made up.

## Trust

None: test code outside the claim.
