| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/kernels/h100-builds` | Each build of the H100's kernels takes the parameters, has the constants and the block that its table says, each list of a library product names the build for each row count, and each pool has the sizes that it says. The declarations name them (assumption `kernel-declarations`), so a wrong one is a wrong declaration. | The whole crate; its tables and lists are generated from the manifests. Plain Rust, no `unsafe` (a lint of the workspace), no file and no network. |
