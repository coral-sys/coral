| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/kernels/h100-experts-fp8` | What these texts say that the H100's kernels do is right (the experts on 8-bit and 4-bit weights): premise and limits in assumption `kernel-declarations`. `coral-kernel-h100` hands them to a startup. | The whole crate. Plain Rust, no `unsafe` (a lint of the workspace), no file and no network. |
