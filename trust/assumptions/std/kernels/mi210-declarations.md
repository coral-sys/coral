| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/kernels/mi210-declarations` | `declared` of `Mi210Kernels` hands over what the MI210's own texts say of a kernel, a row and sizes, whole, and nothing of a plan: premise and limits in assumption `kernel-declarations`. | That one function, which is `external_body`; Verus checks the other, `target`. No `unsafe` (`#![forbid(unsafe_code)]`), no file and no network. |
