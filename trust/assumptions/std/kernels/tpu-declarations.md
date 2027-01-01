| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/kernels/tpu-declarations` | `declared` of `TpuKernels` hands over what the TPU's own texts say of a kernel, a row and sizes, whole, and nothing of a plan: premise and limits in assumption `kernel-declarations`. `program` hands over the digest of the program that does what the parts of a merged unit do one after the other, wired as the question says: the paragraph "A merged unit" there. | These two functions, which are `external_body`; Verus checks the third, `target`. No `unsafe` (`#![forbid(unsafe_code)]`), no file and no network. |
