# external-session-run

## Role

The plain half of `..`: a model of one table and a sampler (`src/model.rs`), three kernels (`src/kernels.rs`) and a device (`src/device.rs`), and the loop that opens a session with them and answers two requests at once (`src/lib.rs`).

`cargo run -p external-session-run` prints each request's tokens, and whether they are those of the rule that the model holds. `tests/tokens.rs` checks them, and three faults that have to be caught (`../README.md`).

`src/with_pages.rs` and `src/pages.rs` are a model that keeps pages and its two kernels, which `../cached/run` uses.

Plain Rust, tested and not proved.

## Trust

None: test code outside the claim.

## Entry points

`opens`, `opens_with_pages`, `run` and `gaps` (`src/lib.rs`).
