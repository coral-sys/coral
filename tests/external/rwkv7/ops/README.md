# rwkv7-ops

## Role

A part of the outside RWKV-7 (`../README.md`). The operators of RWKV-7 that Coral does not have, by their exact meaning over the real numbers. What Coral asks of an operator is proved once for all of them.

## Trust

The crate is outside Coral's claim. Verus proves it (`tools/external_build.sh --verus rwkv7`). That a meaning here is the one of the paper is read, and held by the tests of `../run` against the
reference.

## Entry points

`meanings` (each operator) and `shaped` (the proof for all).
