# coral-kernel-h100-attention

## Role
Contracts of the H100's kernels: attention over pages of keys and values and over latents, and what is written there. It uses no other crate of contracts: a text that shares a function with another stands in the crate of that one.
`std/kernels/h100` shows it under its own paths, so nothing else names this crate.

## Trust
Plain Rust, no proof, `#![forbid(unsafe_code)]`. It is trusted (assumption `kernel-declarations`), and no start of a server finds a mistake in it.

## Entry points
`contracts`: one file a contract, by group. The `mod.rs` files are written by `cargo run -p coral-contract-scaffold -- sync`. How to add one: `std/kernels/h100/README.md`.
