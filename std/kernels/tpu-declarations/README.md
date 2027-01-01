# coral-kernel-tpu-declarations

## Role
The TPU's kernels as the verified startup asks for them: `TpuKernels<K>` (`KernelDeclarations`, `plan/ir`), for the kind of chip `K` (`ChipKind`: `V5e` or `V6e`). It asks the mesh's own table (`std/kernels/tpu`) for a kernel, a row and sizes, and converts the
answer with `kernel_of` (`plan/kernel-declarations`), which serves every device. The device's startup exports the type, and a root names it in its library.

## Trust
Two functions are trusted (assumption `kernel-declarations`), both `external_body`: `declared`, and `program`, which names the program that does the work of a merged unit. Each promises only that what it gave is its answer. The crate exists to hold these two alone, so the device's startup holds no trusted code.
A SIMT GPU's declarations hand over the builds of the card as well, which a start holds against the opened manifests of its code objects. There is none of that here: a launch names a program by the digest of its text, and the start hashes the text.
Verus checks `target` and the words of each kind. No `unsafe` (`#![forbid(unsafe_code)]`).

## Entry points
`ChipKind`, `V5e`, `V6e`, `TpuKernels`.

## Controls
The tests in `src/lib.rs`: a kernel, a variant or a size that the table does not hold is not declared.
