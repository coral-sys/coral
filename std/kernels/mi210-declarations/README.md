# coral-kernel-mi210-declarations

## Role
The MI210's kernels as the verified startup asks for them: `Mi210Kernels` (`KernelDeclarations`, `plan/ir`). It asks the card's own table (`std/kernels/mi210`) for a kernel, a row and sizes, and converts the
answer with `kernel_of` (`plan/kernel-declarations`), which serves every card. The card's device initialization (`std/devices/mi210`) exports the type, and a root names it in its library.

## Trust
Two functions are trusted (assumption `kernel-declarations`), both `external_body`: `declared`, of whose answer nothing is promised, and `card`, which hands over the builds that the card's contracts name, their digests and the short lists of what no file states of them. A start holds these builds against the opened files (`std/backends/gpu-init/src/tables.rs`). The crate exists to hold the two alone, so `std/devices/mi210` holds no trusted code.
Verus checks `target`. No `unsafe` (`#![forbid(unsafe_code)]`).

## Entry points
`Mi210Kernels`, `card`.

## Controls
`tests/plans/tests/kernel_declarations.rs`, over the card's real table. `tools/lint_tests/test_card_support.py`: another trusted function here or in `std/devices/mi210`, and any way to another card's code, are refused.
