# coral-kernel-h100-builds

## Role
What the contracts of the H100's kernels name: the builds, the library's builds by rows, and the sizes of the pools. It stands below the crates of the contracts, so that they build side by side.
`std/kernels/h100` shows it under its own paths, and the crates above that one name it by those.

## Trust
Plain Rust, no proof, `#![forbid(unsafe_code)]`. It is trusted (assumption `kernel-declarations`), and no start of a server finds a mistake in it.

## Entry points
`binaries` and `picks`, written by `cargo run -p coral-contract-scaffold -- sync` from the manifests of `std/kernels/h100`; `pools`, written by hand.
