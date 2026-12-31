| Crate | Assumption | Scope |
| --- | --- | --- |
| `std/backends/hip` | No premise of its own: its four trusted calls are assumption **hip-open**'s, and what they run is the shared device's plain Rust (assumption `std/backends/gpu`) over the HIP binding (assumption `std/drivers/hip`). Its other file (`std/backends/hip/src/lib.rs`) gives the shared backend's types their names for HIP's driver and holds no function. | Every file of `std/backends/hip/src/`; no `unsafe`. |
