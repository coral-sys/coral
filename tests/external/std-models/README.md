# Models and operators of the standard library

## Role

Read the published settings of Llama 3.1 8B (a file of ours with the ones that Coral reads, not Meta's `config.json`) into its reference graph, hold the graph's products against the operator that `coral-std` has, and name all six models. The models and the operator come from `coral-std`; the traits that they implement come from `coral-sdk`. Coral has no other package here.

## Trust

None: test code outside the claim. It reads data and proves nothing.

## Entry points

The tests in [src/lib.rs](src/lib.rs). They also check that a configuration which the model does not implement is refused by its key.
