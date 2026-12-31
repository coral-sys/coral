# coral-backend-gpu

## Role
Coral's SIMT device backend: CUDA and HIP GPUs. It is the verified handle over one GPU, generic over the
vendor's driver (`std/drivers`); what opens a vendor's GPU is in `std/backends/hip` and `std/backends/cuda`. It holds `pack`, which
turns a launch's resolved argument slots (the plan's `LaunchData.args`: pointer, scalar of a stated width, or null, in
the kernel's slot order) into the bindings' argument slots, each checked against the manifest's parameter size; and `device`, one GPU driven from one host thread (open after the
GPU lease check, alloc, load a pinned kernel, launch, copy, capture and replay, event slots guarded by tickets); and `backend`, the verified handle over the vendor calls of `backend/vendor.rs`, which records each one. `backend::marks` is the question that every target asks of a plan before a GPU opens. `capture` holds the capture read-back check (a captured graph's nodes and edges against its calls).
`lt` holds a BLASLt pick's manifest facts (`LtProblem`, `LtRows`, `LtConfig`) and their one reader, `lt::lines::lt_family`
and `lt::lines::lt_rows`, verified with Verus to return what the `family lt-*` and `rows` lines spell, over
`coral-kernel-manifest`'s byte-span and decimal readers; the BLASLt launch and the table of launch digests (`tools/contract-scaffold`)
read a pick from it.

## Trust
Trusted: `src/backend/vendor/raw.rs` and `src/backend/vendor/raw/`, whose `raw_*` calls are `external_body` (assumption `simt-vendor-calls`, rule
`tcb-external-body`; only `src/backend/vendor.rs`, which is verified, calls them), and the plain Rust that these calls run, which nothing verifies: `src/device.rs` and `src/device/`, `src/capture.rs`,
`src/pack.rs`, `src/key.rs` and `src/table.rs` (assumption `std/backends/gpu`). Verified: the `impl Backend` (`src/backend.rs`), the record of each vendor call (`src/backend/vendor.rs`), the file checks (`src/files.rs`)
and the BLASLt reader (`src/lt/`). No file has `unsafe` (`#![forbid(unsafe_code)]`). The vendor bindings below are assumptions `std/drivers/ffi`,
`std/drivers/cuda`, `std/drivers/hip` and `graph-edges`.
Before any vendor library loads, `lease_refusal` checks `CORAL_GPU_LEASE`, `SLURM_JOB_ID`, and `CORAL_REQUIRE_GPU_LEASE`:
with neither lease variable set and `CORAL_REQUIRE_GPU_LEASE` unset or `0`, a GPU opens directly; inside a Slurm job
(`SLURM_JOB_ID` set) or under `CORAL_REQUIRE_GPU_LEASE=1`, `CORAL_GPU_LEASE` must equal `SLURM_JOB_ID`, and any
mismatched, stray, or malformed value is refused. A HIP GPU opens only from the pinned ROCm closure (assumption `std/drivers/hip`), a CUDA GPU only from the CUDA runtime's
pinned files and a driver of a listed build (assumption `std/drivers/cuda`), neither by soname. A wrong argument list fails closed: the packer refuses
a slot count, size or scalar value that does not match the manifest, and the launch refuses a slot whose size is not
the kernel's parameter size (`Registry::may_launch` of `std/drivers/ffi`, checked code).

## Entry points
`src/pack.rs`: `kernel_args` (resolved slots to the bindings' slots), `Slot`, `ArgumentPackingRefusal`. `src/layout/fields.rs` (verified): `field_values` and `struct_bytes`, from a launch's arguments
to the bytes of a struct passed by value. `src/device.rs`: `Gpu<V>`, one GPU over its vendor's driver `V`, which answers
the traits of `std/drivers/ffi/src/gpu.rs` (so the file names no vendor: `open_leased` runs `lease_refusal` over `CORAL_GPU_LEASE`, `SLURM_JOB_ID`, and `CORAL_REQUIRE_GPU_LEASE` and then runs what the vendor's crate opens, `std/backends/hip` or `std/backends/cuda`; `src/device/capturing.rs`: a capture and its read-back; `libraries_digest`, `target` (the device's own backend id), `alloc`, `alloc_host`, `write_host`, `read_host`, `load`, `launch`, `copy`,
`wait_device`, `wait`, `query`, `recycle`, `drain`; a drop closes the runtime first, which waits for both streams, and its allocations are freed after a wait that succeeded and leaked after one that failed), `open_blaslt`, `admit_blaslt`, `launch_blaslt` in
`src/device/blaslt.rs` (the pinned BLASLt library and its admitted picks), `HostSlot`, `Ticket` (one
device's event slot; a handle, not proof evidence), `KernelHandle` and `GraphHandle` (one device's kernel and graph; another
device's is refused by name), `LaunchFailed`, `lease_refusal`; `src/device/libs.rs`: `read_pinned` (a pinned set read from its directory; loads nothing); `src/files.rs` (verified, with `src/files/facts.rs` for a manifest's `cluster` and `pdl` lines): `kernel_files`
and `pick_files` (the files a device opens, checked from their bytes; a whole set with one pin is `coral-runtime-plugin`'s `plugin::pinned`); `src/backend/comms/bands.rs`: `BandTable` (what a collective library runs a call with, by its bytes) and `measured` (the reviewed one of a group);
`src/device/comm.rs`: `Collectives` (the open
collective library, whichever its vendor's crate opened), `CollSettings` (what it was opened under, which its driver says: the group's size, the environment, the element types), `coll_code` (the launch key of a collective, which names them), `Comm`, `join_group` (`src/device/comm/join.rs`: a rank's join, which returns whatever the other ranks do) on `join_comm`, `collective`, `end_comm` (refused while a live captured graph used
the communicator; no `Drop` ends one), `abort_comm` (after a fault between two halves of a collective), `abandon`; `src/device/watch.rs`: one watch a session (`SessionAbort`, `WaitLimits`),
a thread beside every vendor call that may stand still, each of which goes in through its GPU's slot. Past its limit every communicator of the session aborts, and a wait that comes back after that is an error; a call that no abort
brings back ends the process with exit code 4, and the clients' connections close without an end message. `a_step_is_late`: whether a call of this process is past its limit, or a GPU was given up, one atomic read.
`src/backend/marks.rs` (verified): `asked_of`, whether a
plan keeps what the builds of the kernels took for granted, by their manifests, or the sentence of the refusal: no buffer ends more than 2^31 - 2 bytes past a pointer
that a build keeps in 32 bits (`range32`), each argument is of its slot's kind (a pointer or NULL, NULL alone, a number of the width, a flag that is 0 or 1)
and a multiple of its `param` line's number at every size of the plan, every launch of a code object names a kernel
or pick given, and each struct of a launched kernel has its table, whose fields are asked by their own lines. `SimtOpener::new` requires the answer (`marks_kept`) for a plan that the target names, so a target that does not ask does not verify. That it names the plan which runs
is the target's promise (`ServedTarget::suits`; of each GPU, `SimtOpener::asked_for`), not the backend's.
A pick has the six words of its launch, each of its kind, and no marks; its numbers are those that the target states beside its matrix library's pin (`PickFile::takes`).
A kernel may ask for no more shared memory than the target says that a block of its GPU has, and a launch may need no more than its kernel is registered with
(`family shared-need <fixed> [<item> <parameter>]` in the manifest: fixed + item * argument bytes). A kernel that is built for clusters of blocks (`cluster X Y Z`) is launched in them: `Gpu::load_in` sets the manifest's shape for each of its
launches, and `asked_of` refuses a plan with a launch whose grid has not three numbers or can have a 0, or whose block is none that its code is registered with, and one with a launch of it whose grid is not whole clusters at every size of the plan, and one that is built for a larger cluster than the target
says that its GPU runs together (an MI210: none). Controls:
`src/pack/tests.rs` (each kind becomes its slot, each refusal), `src/device/tests.rs` (kernels keyed by digest, entry, block, shared memory and cluster; a ticket
of another device refused; a communicator with a live graph is not ended), and of each vendor's device initialization
`std/backends/hip/tests/open.rs` and `std/backends/cuda/tests/open.rs` (the lease check, before any vendor library loads).
