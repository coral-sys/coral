# coral-runtime-request-state

## Role

A part of the engine (`runtime/execution`): the request slots' pages and recurrent states (`request_cells`), and what they promise the cells of a record (`cells_given`). Beside `runtime/execution` it is the one part of the runtime that uses the memory pools (`std/memory/pools`). It is a crate of its own so that an edit reads and proves this part only.

## Trust

Verified code over `coral-spec`'s types; no trusted code.

## Entry points

The modules that `coral-runtime-execution` calls; use that crate to serve.

<!-- toolchain-pins: the toolchain table is put here at package and export time by coral/tools/publish.py from the pin files -->
