# external-simulator-client

## Role

A part of the simulated device (`../README.md`). All that is proved of it. Two functions over any device, from the contracts of Coral's backend traits alone: one launch behind another, and a
ticket that goes back after its wait. And what the device is built on: its memory, the order in which its queues may run their work, and the holders of its tokens.

## Trust

The crate is outside Coral's claim. Verus proves it (`tools/external_build.sh --verus simulator`) and believes what the traits promise. That a device keeps the promises, and uses the memory, the order and the tokens as they ask, is its author's word. Four planted
faults change it: a wait left out, a ticket of another handle, a ticket used twice, and a device without the traits for graphs and communicators.

## Entry points

`one_after_other` and `settle`; `memory` (`Memory`), `order` (`Queues`) and `tokens` (`Token`, `Finished`).
