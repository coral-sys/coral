| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/kernels/h100-attention` | What these texts say that the H100's kernels do is right (attention over pages of keys and values and over latents, and what is written there): premise and limits in assumption `kernel-declarations`. `coral-kernel-h100` hands them to a startup. | The whole crate. Plain Rust, no `unsafe` (a lint of the workspace), no file and no network. |
