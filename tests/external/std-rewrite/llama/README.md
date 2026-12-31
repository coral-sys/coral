# One product of Llama 3.1 in two halves

## Role

Take the graph of Llama 3.1 8B from its published settings (a file of ours, not Meta's `config.json`), split one matrix product as two GPUs would, and give both to the check of `..`. The check takes the right split. It refuses the same split with the halves exchanged, by the law's own words.

This is a crate of its own beside the proved one: a model is plain data that nobody proved, and a proved crate may not name it.

## Trust

None: test code outside the claim.

## Entry points

The tests in [src/lib.rs](src/lib.rs).
