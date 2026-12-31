# coral-qwen36-defaults

## Role
What the servers of Qwen3.6-35B-A3B on one H100 have in common, whatever format their weights have: pages of 64 rows, 113 states of each recurrent layer, one plan invocation in flight, a prompt in pieces. The number of pages goes by
the weights, so `engines/qwen36/h100` (16 bits) and `engines/qwen36/h100-fp8` each say their own.

It is a crate of its own so that neither server takes its numbers from the other's list of deployments. It names no serving root.

## Trust
Plain Rust, no proof.

## Entry points
`on_one_h100`
