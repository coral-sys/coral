# coral-kernel-tpu

## Role
The kernels of the TPU mesh. A kernel here is a whole program: Coral's lowering (`std/lowerings/stablehlo`) writes its StableHLO text, XLA compiles it, and one launch runs it once on all eight chips.

Where to start: [src/binaries/mod.rs](src/binaries/mod.rs) has the programs with the arrays that each takes, and [src/contracts/mod.rs](src/contracts/mod.rs) what each computes. [src/catalog.rs](src/catalog.rs) is what a planner is offered, [src/pools.rs](src/pools.rs) the sizes of the page pools, and all numbers of the forms for v6e, [src/declared.rs](src/declared.rs) what a start asks. The files `ranks.rs` have the programs for a plan of eight ranks, a chip each.

The contracts of a part that says the same of each chip can be written once: `make_eight.py` reads `src/contracts/ranks/v4_rows.toml`, where a part stands as one chip has it, or is named as the H100 has it in `contract-parts`, and writes `v4_rows.rs` and `parts/v4_rows.rs` for eight. Its head says how; `coral/tools/lint_tests/test_eight_chips.py` holds the files to it.

[src/launch_digests.rs](src/launch_digests.rs) has the SHA-256 of each program's text, made by a script. A program that has no text yet has a placeholder there, and a start refuses it.

## Trust
- **Proved:** nothing here; it is plain Rust.
- **Believed:** what `declared` says of a kernel (assumption `kernel-declarations`), so the contracts and the lists behind it. That a text computes what its contract says is not checked here; the lowering's tests hold the texts against the reference numbers.
- **Not believed:** the catalog. A start asks `declared` by itself and compares.
- **Not whole yet:** in the tables of digests, [src/launch_digests.rs](src/launch_digests.rs) and the `*_digests.rs` of each model in [src/v6e](src/v6e), many programs have a placeholder, the SHA-256 of `no text yet: ` and the name. Each is a program of one operator that no plan launches by itself, or one of a model whose texts are not written yet; the head of each table says which. A start finds no text by a placeholder and refuses. The merged programs of [src/programs/rows.rs](src/programs/rows.rs) all have their texts' digests; they are frozen.

## Entry points
`declared::declared`, `catalog`, `binaries::ALL`
