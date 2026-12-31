# coral-made-up

## Role

Kernels that a test puts in while it runs, as the verified startup asks for them. A test opens plans whose kernels no card declares, the CPU's or those of a small model at widths that no kernel has.
The trait `KernelDeclarations` is asked of a type and not of a value, so what a test has put in is reached by a type of the test: it is made from a `Question` and gives a `MadeUpAnswer`.

## Trust

Nothing is trusted here: the impl stands inside `verus!`, without `external_body` or `assume`. Nothing is known of an answer: the relation of the trait (`answered`) is true of each here, so a proof about these kernels says nothing of a declaration. No
shipped crate may depend on this one or on `coral-test-plans` (`config/layers/`).

## Entry points

- `MadeUp<A>`: the kernels of the test that answers as `A`. `coral-test-plans` has the one `A` (`made_up::PutIn`) and names these kernels `made_up::Kernels`.
- `Question`: a kernel's name, row and sizes. `MadeUpAnswer`: the backend of the devices, and the declaration if there is one.
