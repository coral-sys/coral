# coral-kernel-h100-declarations

## Role
The H100's kernels as the verified startup asks for them: `H100Kernels` (`KernelDeclarations`, `plan/ir`). It asks the card's own table (`std/kernels/h100`) for a kernel, a row and sizes, and converts the
answer with `kernel_of` (`plan/kernel-declarations`), which serves every card. The card's device initialization (`std/devices/h100`) exports the type, and a root names it in its library.

## Trust
Two functions are trusted (assumption `kernel-declarations`), both `external_body`. Of `declared`'s answer one thing is said: that it is an answer (`answered`, which has no definition). `card` hands over the builds and the launch digests that `declared` reads,
and the lists of what no file states of them (`the_card`, which has no definition either); a start holds the rest against the pinned files (`std/backends/gpu-init/src/tables.rs`). The crate exists to hold these two alone, so `std/devices/h100` holds no trusted code.
Verus checks the other function, `target`. No `unsafe` (`#![forbid(unsafe_code)]`).

## Entry points
`H100Kernels`; `card`, for the start alone.

## Controls
`tests/plans/tests/kernel_declarations.rs`, over the card's real table, and `card_rows_h100.rs` and `card_tables_h100.rs` beside it, over the tables and the plans that a server opens. `tools/lint_tests/test_card_support.py`: another trusted function here or in `std/devices/h100`, and any way to another card's code, are refused.
