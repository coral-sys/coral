# coral-plan-kernel-declarations

## Role
What a card's texts declare of a kernel (`DeclaredWire`, `plan/schema`), turned into what the verified startup takes (`DeclaredKernel`, `plan/ir`): one function, `kernel_of`, for every card. It names
no card and uses no card's catalog. A card's own crate (`std/kernels/h100-declarations`, `std/kernels/mi210-declarations`) asks its own card's table for a kernel, a row and sizes and converts the answer with this one. A plan has no part in it.

## Trust
Nothing of it is trusted. `kernel_of` promises `taken(x, k)`, which says of each field of the declaration `x` where it stands in what a startup gets, `k`:
- the contract is the same (`contract_on_devices` of the plan verifier), with each launch on the device of its rank; a text that names a device itself has no answer;
- a parameter whose range the text does not say at both ends: no answer, so no plan may run the kernel;
- a table with a row for each request, and a pool: their bytes hang on the plan, so none are told, and no other buffer of the kernel may lie in the same one;
- the byte at which a buffer may begin: a multiple of the largest power of two in the width of each number that the contract shows in it. What a build took for granted of a pointer is asked of every launch by the startup itself.
That the declaration is right, is what stays trusted (assumption `kernel-declarations`).

## Entry points
`kernel_of`.

## Controls
`tests/plans/tests/kernel_declarations.rs`, over both cards' real tables: a wrong name, row or size has no answer; every kernel of a card that has a range for each parameter has one, with its operators, formats,
buffers and ports as its text has them; and a declaration with a parameter that nothing bounds, or a launch that names a device, has none. `tools/lint_tests/test_card_support.py`: a dependency on a card's catalog is refused.
