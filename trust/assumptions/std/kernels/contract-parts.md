| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/kernels/contract-parts` | Each part says what a kernel computes, for every device: from which inputs, by which operation, for which items. The declarations are written over it (assumption `kernel-declarations`), so a wrong part is a wrong declaration of each kernel that has it. | The whole crate. Plain Rust, no `unsafe` (a lint of the workspace), no file and no network. |
