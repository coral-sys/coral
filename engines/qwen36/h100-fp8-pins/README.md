# coral-qwen36-h100-fp8-pins

## Role
What a server of Qwen3.6 on FP8 weights opens beside the vendor's files: the manifests of its kernels and library products and the tables of its kernels' structs (`kernels.txt`, `picks.txt`, `structs.txt`), a digest for
each list, and the whole `Pins` with the vendor's files of `coral-device-h100`. Data alone: no function (`config/lint-rules/model-pins-no-code.toml`). `../h100-fp8-session` is the one that opens with it; a checked root shows
no open data, so the data is a crate beside it, which the tests read too.

## Trust
No trusted code. The values are reviewed, not proved.

## Entry points
`H100_QWEN36_FP8`, the pins; the lists `QWEN36_FP8_KERNELS`, `QWEN36_FP8_PICKS`, `QWEN36_FP8_STRUCTS`, and their three digests.

## Changing it
It has no `opened.txt` yet, so nothing writes its lists. `tests/plans/tests/h100_pins.rs` holds the lists and digests to the tree and prints a new value.
