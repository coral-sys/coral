# coral-deepseek4-h100-pins

## Role
What a server of DeepSeek-V4 opens beside the vendor's files: the manifests of its kernels and library products and the tables of its kernels' structs (`kernels.txt`, `picks.txt`, `structs.txt`), a digest for
each list, and the whole `Pins` with the vendor's files of `coral-device-h100`. Data alone: no function (`config/lint-rules/model-pins-no-code.toml`). `../h100-session` is the one that opens with it; a checked root shows
no open data, so the data is a crate beside it, which the tests read too.

## Trust
No trusted code. The values are reviewed, not proved.

## Entry points
`H100_DEEPSEEK4`, the pins; the lists `DEEPSEEK4_KERNELS`, `DEEPSEEK4_PICKS`, `DEEPSEEK4_STRUCTS`, and their three digests.

## Changing it
`opened.txt` names the builds that the server opens; `contract-scaffold sync` writes the three lists from it. `tests/plans/tests/h100_pins.rs` holds the lists and digests to the tree and prints a new value.
