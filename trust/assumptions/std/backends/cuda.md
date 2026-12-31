| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/backends/cuda` | No premise of its own: its five trusted calls are assumption **cuda-open**'s, and what they run is the shared device's plain Rust (assumption `std/backends/gpu`) over the CUDA binding (assumption `std/drivers/cuda`). `std/backends/cuda/src/lib.rs` gives the shared backend's types their names for CUDA's driver and holds no function; `std/backends/cuda/src/nccl.rs` is plain Rust, NCCL's settings and what three of the five calls run. | Every file of `std/backends/cuda/src/`; no `unsafe`. |
