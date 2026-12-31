# An output rule from outside, run in a session

## Role

`OneAnswer` of `../plugin`, a proved step rule written outside Coral, in a real Coral session up to what a client reads, with the model, kernels and simulated device of `../session`. It is not Coral's sampling: a request gets one token and is done, though it asks for five. The expected token is the model's own table, worked out by plain Rust.

`tests/session.rs`: two requests at once, one that ends early, and the rule's calls counted; and four faults, each caught by its own name (another token, two answers swapped, a token twice, a token left out).

The first fault planted in the proved rule (`../planted-faults/PF-external-plugin.mut-rule-sends-another-word`) is refused by Verus. A rule written in plain Rust is held by nothing: `Rule` here is such a one, which counts and passes on, and Coral opens a session with it all the same.

## Trust

None: test code outside the claim.

## Entry points

`run`, `judge` and `Rule` (`src/lib.rs`).

## Why not `EchoRule`

`EchoRule` fixes its output at graph node 1, which can then read the input alone. No plan of such a graph is served: the session wants the input's token for every row and the output of the rows that give one.
