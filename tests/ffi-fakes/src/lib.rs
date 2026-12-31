//! **Test fakes for the FFI crates' unit tests**, outside the trusted base: a dev-dependency of
//! cuda-ffi and hip-ffi, and a dependency of coral-fake-driver, which no crate may reach. So none
//! of this compiles into a serving build.
//!
//! - [`test_support`]: a fake vendor runtime whose every entry point succeeds and does nothing
//!   (`fake_syms`), and the calling thread's recorded current device (`current_device`,
//!   `set_current_device`).
//! - [`recorder`]: a recording fake vendor (device address ranges, every launch, copy, event and
//!   graph launch in order) and fake hipBLASLt entry points, for a CPU run of a backend over the
//!   real FFI layer.
//! - [`graph`]: stream capture and graph replay in the recording fake: captured launches become
//!   kernel nodes (with copies of their arguments at the sizes [`graph::register_params`] gave) and
//!   hipBLASLt products library nodes; a graph launch replays them.
//! - [`rccl`]: a fake RCCL over two or more fake devices, each collective checked against its
//!   communicator's device and the live allocations, recorded, and paired across the ranks
//!   (`mismatches`); a host wait for a collective that misses another rank's half fails by name
//!   after a grace (`unpaired_waits`), where a GPU would hang. In it [`rccl::hang`]: a GPU that
//!   stands still, and how an abort lets go of it; [`rccl::fused`]: a call that has no abort.
//! - [`nccl`]: the same as NCCL, where a first call inside a capture voids it, and a captured call
//!   reads back as an NVIDIA library's.
//! - [`stub_library`]: a shared library of no-op C functions, one per name a binding's own source
//!   passes to `LoadedLibrary::get`, so a CPU test runs the real symbol loader.
//! - [`bodies`]: what a fake kernel does when a test gave it a body: it writes words where the
//!   launch's arguments say.
//! - [`faults`]: one vendor call that fails, by GPU and by the call's name.
//! - [`hang`]: work that never ends on one GPU, and the events behind it that do not come, for
//!   either vendor.
//! - [`mapped`]: the fake NVIDIA driver's memory that is mapped chunk by chunk, in units of the
//!   test's own.
//! - [`cuda`]: the recorder as a fake NVIDIA driver, whose captured cuBLASLt products read back as
//!   an H100's do.
//! - [`gpu_time`]: a fake GPU that takes time, for a test of a program that measures one.
//! - [`host_time`]: a fake GPU that takes time on the machine's own clock, and what the host does
//!   beside it.
//! - [`alone`]: the runner of a test file whose process may have one thread only.
//! - [`stand_ins`]: C libraries that stand in for a vendor's in a device initialization from pinned
//!   bytes.

pub mod alone;
pub mod bodies;
pub mod cuda;
pub mod faults;
pub mod gpu_time;
pub mod graph;
mod ground;
pub mod hang;
pub mod host_time;
pub mod mapped;
pub mod nccl;
pub mod plug_in;
pub mod rccl;
pub mod recorder;
pub mod stand_ins;
pub mod stub_library;
pub mod test_support;
