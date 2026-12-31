# coral-kernel-mi210

## Role
The MI210 (gfx90a) kernel plugin. The crate (`src/`) exports the kernel catalog value: each served kernel's contract,
written with `#[kernel_contract]`, with the digest of its launch. There is one file per kernel family, and each covers both
Llama 3.1 8B plans (1 GPU and 2 GPUs).

The rest of this directory is data:
- `kernels/`: the adopted kernel sources and their build specs and manifests. Vendored sources are never edited.
- `scripts/`: hardware litmus scripts.
- `LICENSES/`: the license texts the sources' `UPSTREAM.toml` entries name.

## Trust
Plain Rust, no Verus; no proof trusts it. A wrong contract is refused by the plan verifier or caught by the contract's
test on a card. The crate depends on the plan's data types, the contract attributes and the parts only.

## Entry points
- `catalog::KernelList`: the kernels for one shape of model on a number of GPUs, each with the steps at which it is right (`H4096_ONE_GPU`, `H4096_TWO_GPUS`, `H5376_TEXT`, `H5376_TEXT_ONLY`, `H5376_PLACES`). It names no step size.
- `catalog::KernelList::chosen`: takes what a target says of a list, its step sizes and which kernel runs at each where several are right (`KernelChoice` of `plan/schema`), checks it as the target's crate compiles and gives a `Chosen`, whose `catalog()` the plans are made from.
- `contracts`: one file a contract, written with `#[kernel_contract]`: `rows`, `paged` and `products`.
- `pools`: the pools of keys and values.
- `binaries`, `picks`, `launch_digests`, `collective_digests`: what each build takes, the library's lists, and the launch digests; generated. A start holds the rows that its plans use against the opened manifests (`std/backends/gpu-init/src/tables.rs`).
- `typed`: the constants of the builds that no file states, and the members of the lists that are not named after their builds; by hand, trusted.

## Launch digests
Every launch's `digest` is its launch digest (core's `Launch.digest`): `coral_backend_gpu::launch_digest` of the
code (the object's SHA-256, or the library set's) and its code-only key (`coral.simt/kernel-code`: symbol, shared
memory, cluster, attributes, descriptors; `coral.simt/blaslt` for a pick; `coral.simt/coll-code` for a collective).
Grid, block and a collective's count are not in it: `Launch` and its arguments state them. The values live in
`src/launch_digests.rs`, generated and never edited; read by entry name (`declared::table_digest_of`).
To add a kernel:
1. Commit its manifest under `kernels/` (its `entry`, `symbol`, `shared` and `code-sha256` lines).
2. Write its contract under `src/contracts/`, name it in the table of `src/declared.rs` with the most of each size, and add its row to the catalog (the list of its width under `src/catalog/`).
3. Run `cargo run -p coral-contract-scaffold -- sync`: it writes the generated files above. The catalog puts the
   digest of each build into its launch.
A test of that crate fails if a committed file differs from what the generator prints.

## Kernel data

`scripts/logits_permute_litmus.hip` (needs one gfx90a GPU; host code builds with any ROCm hipcc) loads a pinned
`coral_logits_permute` object (`kernels/gfx90a/manifests/logits_permute_bf16_w2_vh64128.manifest`) and checks it against
a host oracle of `logits.family`'s contract, with guard, poison, replay arms and three controls that must be caught.
