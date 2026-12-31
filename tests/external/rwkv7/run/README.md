# rwkv7-run

## Role

A part of the outside RWKV-7 (`../README.md`). The tiny RWKV-7 with made-up weights in Coral's own session (`with_session`) and through the start that a server uses (`served::start`), and the tests.

## Trust

None: test code outside the claim. What its kernels are declared to be is made up.

## Entry points

`tests/session.rs` and `tests/server_start.rs`, run by `tools/external_build.sh --test`.
