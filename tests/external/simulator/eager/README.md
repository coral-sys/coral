# external-simulator-eager

## Role

A part of the simulated device (`../README.md`). A served model on a device without graphs: the tiny RWKV-7 of `../../rwkv7` on Coral's simulated CPU as an `EagerBackend`.

## Trust

The crate is outside Coral's claim. Plain Rust, and nothing of it is proved. The tests hold its answers against the reference's tokens.

## Entry points

`Counted`: any device with its memory, streams and records handed on, and what it was asked counted.
