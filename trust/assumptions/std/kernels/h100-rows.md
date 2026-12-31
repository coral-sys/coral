| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/kernels/h100-rows` | What these texts say that the H100's kernels do is right (what works on each batch token of a step by itself, and the joins of several GPUs): premise and limits in assumption `kernel-declarations`. `coral-kernel-h100` hands them to a startup. | The whole crate. Plain Rust, no `unsafe` (a lint of the workspace), no file and no network. |
