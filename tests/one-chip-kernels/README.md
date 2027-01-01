# coral-one-chip-kernels

## Role
The operators of the TPU's kernels as contracts over whole arrays: a second text of what each contract over eight ranks (`std/kernels/tpu/src/contracts/ranks`) says. No target serves them.

- `tests/ranks_alike`: a contract over eight ranks says for each rank what the text here says, at a rank's share of the sizes where the operator is cut.
- `tests/ranks_alike/within.rs`: every place that a contract of Gemma 3 27B names lies in its buffer, asked of the contract alone.
- `tests/ranks_layers`: the same for a layer whose ranks join inside one contract: the router with the experts, and the recurrent step.

`tests/tpu-sim` makes the kernels of its small models from the same parts and the same lists of arrays.

## Trust
Nothing here is trusted, and nothing of the claim rests on it. No shipped crate may depend on it (`config/layers/`), so a start cannot find one of these contracts: the table that it asks (`std/kernels/tpu/src/declared.rs`) has those over eight ranks alone.

## Entry points
- `contracts`: the contracts, each with the sizes that a test asks.
- `parts`: what an operator says, as a function over its sizes. `takes`: the arrays that a program of it takes.
- `programs!`: the programs of one operator, one for each number of rows.
