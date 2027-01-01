# coral-runtime-staged-copies

## Role

A part of the engine (`runtime/execution`): what a GPU's log of submitted entries leaves in its memory (`log::log_left`), and the channel (`channel::channel`) by which the entries of the steps' queue deliver the bytes of one region of a GPU, as a list of patches. It names no table, page or store, and its layer forbids the crates that do.

## Trust

Verified code over `coral-spec`'s types; no trusted code.

## Entry points

`channel::{lemma_start, lemma_send, lemma_rest, lemma_grows, lemma_left}` build a channel along a log and read what it left. `coral-runtime-execution` and `coral-runtime-session` call them.

<!-- toolchain-pins: the toolchain table is put here at package and export time by coral/tools/publish.py from the pin files -->
