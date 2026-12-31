# coral-qwen36-h100-kernels

## Role
Which kernels of the H100 each server of Qwen3.6-35B-A3B on one card has: its contracts, in the order of the model's graph, and at which kind of step each. The card's crate (`std/kernels/h100`) says where a kernel is right and which builds it has.
The applications (`engines/qwen36/h100`, `engines/qwen36/h100-fp8`) say their step sizes, and which kernel runs where several are right.

It is a crate beside them since the two lists on FP8 weights share contracts with the one on 16-bit weights, and tests hold them against each other.

## Trust
Plain Rust, no proof. A list that lacks a contract is refused by the plan builder at the start.

## Entry points
`bf16::catalog_for`, `fp8::catalog_for`, `fp8_with_drafts::catalog_for`, `fp8_with_drafts::catalog_of_passes_for`
