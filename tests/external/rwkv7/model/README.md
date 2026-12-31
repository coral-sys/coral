# rwkv7-model

## Role

A part of the outside RWKV-7 (`../README.md`). RWKV-7 as a server takes a model: the graph of one token step, its weights by their names in the authors' checkpoints, and what a request keeps from step to step.

## Trust

None: plain Rust outside the claim. It is held by the tests of `../run` against the reference.

## Entry points

`Rwkv7`, a `TokenFamily`.
