# coral-contract-scaffold

## Role

Writes the generated files of both kernel crates (the tables of the builds, the lists of contracts, the launch digests, the lists that an H100 opens) from the kernels'
manifests and the contracts, and checks a contract without a GPU. `launch_table` is the table of launch digests: what a launch's code and key give, made by the backend's own functions.
A collective's call, ranks and element type are those of its manifest's `family coll` line (`launch_table::manifest_call`), never of its name. `sync` refuses a contract's
row that calls it over another number of GPUs.

A kernel's `.family` file says what its pointers are to (`declared.rs`). A build's own entry goes before those of other builds of its source. Where two
entries of one source name different formats, each has a comment with the line of the source or the spec that says its own; a reader checks that.

## Trust

Plain Rust, no part of a server. A start finds by its table which kernel files to read, and makes each launch digest again from the file (`std/backends/gpu/src/table.rs`). The tests
hold the committed files against what the tool would write now, and each refusal against a real manifest with one thing changed.

## Entry points

From `coral/`, `cargo run -p coral-contract-scaffold -- VERB`:

| Verb | What it does |
|---|---|
| `sync` | writes the generated files of the kernel crates from the manifests and the contracts |
| `check ENTRY` | runs what the bar runs for a contract and needs no GPU: 30 s on a warm tree; a failure names its step and the line that runs it alone |

`check` knows the MI210's crate alone: for a build of the H100 it answers "no contract of the MI210 is written over" it.
