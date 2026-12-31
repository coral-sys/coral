# external-session-cached-run

## Role

The plain half of `..`: requests that come one after another in one session with the prefix cache, and the count of the prompt tokens that were reused. The model, the kernels and the device are those of `../../run`. `tests/reuse.rs` says what is reused and what is not (`../README.md`).

Plain Rust, tested and not proved.

## Trust

None: test code outside the claim.

## Entry points

`run` (`src/lib.rs`).
