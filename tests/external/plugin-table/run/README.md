# external-plugin-table-run

## Role

The plain-Rust half of `..`: `../session`'s paged model with an attention whose contract and declaration read the plugin's table (`catalog`, `DeclaredWithTable`), its code (`attend`), mislaid table columns (`LaidWrong`), and the multi-request loop (`run`). `tests/table.rs` holds the work counts, answers, and planted faults (`../README.md`).

Plain Rust, tested and not proved.

## Trust

None: test code outside the claim.

## Entry points

`catalog`, `opens`, `attend`, and `run` (`src/lib.rs`).
