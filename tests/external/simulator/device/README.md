# external-simulator

## Role

A part of the simulated device (`../README.md`). Coral's backend traits over the proved memory and wait order of `../client`, two kernels on 32-bit words, and a session opened by Coral's own start.

## Trust

The crate is outside Coral's claim. Plain Rust: Verus proves nothing of it, and only its author says that it calls Coral's record functions when the contracts allow it. The tests run every allowed order.

## Entry points

`backend` (`Simulator`), `session` and `machine`.
