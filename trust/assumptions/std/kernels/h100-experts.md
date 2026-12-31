| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/kernels/h100-experts` | What these texts say that the H100's kernels do is right (the experts on 16-bit weights and their router): premise and limits in assumption `kernel-declarations`. `coral-kernel-h100` hands them to a startup. | The whole crate. Plain Rust, no `unsafe` (a lint of the workspace), no file and no network. |
