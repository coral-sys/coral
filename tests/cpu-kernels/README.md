# coral-cpu-kernels

## Role
A small library of f32 kernels in plain Rust for the simulated CPU device of `coral-simulated-driver`, with their contracts
and a kernel catalog for the target `cpu`. It serves tests and never users; no shipped crate links it.

## Entry points
`catalog`, `table` (the device's functions by code digest), `TARGET`, `code::Code`.

## Trust
None. A kernel is tested against its contract. A kernel's digest is of its source, and a test recomputes it.
