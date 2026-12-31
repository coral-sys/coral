# mamba2-model

## Role

A part of the outside Mamba-2 (`../README.md`). Mamba-2 as a server takes a model: the graph of one token step, its weights by the names of transformers' `Mamba2ForCausalLM`, and what a request keeps from step to step.

## Trust

None: plain Rust outside the claim. It is held by the tests of `../run` against the reference.

## Entry points

`Mamba2`, a `TokenFamily`.
