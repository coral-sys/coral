| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/kernels/h100-entries` | What these texts say that the H100's kernels do is right (DeepSeek-V4's attention over a window and over entries, and its drafter): premise and limits in assumption `kernel-declarations`. `coral-kernel-h100` hands them to a startup. | The whole crate. Plain Rust, no `unsafe` (a lint of the workspace), no file and no network. |
