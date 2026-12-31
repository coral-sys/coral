# rwkv7-kernels

## Role

A part of the outside RWKV-7 (`../README.md`). The kernels of RWKV-7 for Coral's simulated CPU device, their contracts, which one function writes, and the catalog of them beside Coral's own.

## Trust

None: plain Rust outside the claim. No tool that tests kernels ran on them.

## Entry points

`catalog`, `table` and `run`. For another outside model with states: `contract` (the one writer of contracts), `launch` (a launch's arguments, rows and states) and `listed` (a list of kernels
and its catalog).

To write a contract as Coral's text (`#[kernel_contract]`, `#[part]`) start at `text`: two of these kernels in that form, one of them over a number format of this crate too. `tests/text.rs` holds both against `contract`.
