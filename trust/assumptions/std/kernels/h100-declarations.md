| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/kernels/h100-declarations` | `declared` of `H100Kernels` hands over what the H100's own texts say of a kernel, a row and sizes, whole, and nothing of a plan: premise and limits in assumption `kernel-declarations`. | That one function, which is `external_body`; Verus checks the other, `target`. No `unsafe` (`#![forbid(unsafe_code)]`), no file and no network. |
