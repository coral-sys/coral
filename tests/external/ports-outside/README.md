# Checking unstated reads on an external kernel library

## Role

Shows how an external kernel library author runs `coral-ports-read` to check that every input cell of every declared kernel lies inside a stated read, using the library from `../session/run`. This example lives in its own directory because `coral-ports-read` is unpublished while `session/run` depends only on published crates.

## Trust

Untrusted and unproved. This is a test; an external contract that has never run it is still accepted as declared (see `trust/assumptions/kernel-contracts.md`).

## Entry points

- `tests/ports.rs`: verifies every kernel of the session device passes, and confirms that a planted contract missing the stated reads for its first input's buffer is refused with its kernel, buffer, input, and cell.
- `tests/plugin_table.rs`: runs the same check on the two kernels of `../plugin-table` (an attention that reads a plugin's table, and a slice kernel).
