| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/kernels/contract-forms` | The two attributes make of a text the calls of `plan/contract-builders` that `std/kernels/contract-forms/src/forms.rs` names for each form, all of them and in their order: a form that became another call, or none, would be a wrong declaration that nothing refuses (assumption `kernel-declarations`). What a call means is proved there. | The whole crate; it runs in the compiler and links into no server. Plain Rust, no `unsafe` (a lint of the workspace), no dependency, no file and no network. |
