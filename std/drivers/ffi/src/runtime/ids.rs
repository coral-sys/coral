//! **The names a runtime gives its kernels and its graphs.** Each holds the serial of the runtime
//! that made it ([`DriverRuntime::serial`]) and its index in that runtime's table, both private:
//! only [`DriverRuntime::register_pinned`] makes a [`KernelHandle`] and only the end of a capture
//! makes a [`GraphHandle`]. Every call that takes one refuses another runtime's before any vendor
//! call, even when both runtimes are on the same device. A name owns nothing: dropping it frees
//! nothing, and the runtime frees what it names (at `destroy_graph` or at its teardown).
//!
//! The two types cannot be confused. A graph where a kernel is meant does not compile:
//!
//! ```compile_fail,E0308
//! fn wrong(rt: &mut coral_driver_ffi::DriverRuntime, g: coral_driver_ffi::GraphHandle) {
//!     rt.launch(g).unwrap();
//! }
//! ```
//!
//! nor a kernel where a graph is meant, nor a bare number for either:
//!
//! ```compile_fail,E0308
//! fn wrong(rt: &mut coral_driver_ffi::DriverRuntime, k: coral_driver_ffi::KernelHandle) {
//!     rt.graph_launch(k).unwrap();
//! }
//! ```
//!
//! ```compile_fail,E0308
//! fn wrong(rt: &mut coral_driver_ffi::DriverRuntime) {
//!     rt.graph_launch(0u64).unwrap();
//! }
//! ```
//!
//! Control: each in its place compiles.
//!
//! ```
//! fn right(rt: &mut coral_driver_ffi::DriverRuntime, k: coral_driver_ffi::KernelHandle, g: coral_driver_ffi::GraphHandle) {
//!     rt.launch(k).unwrap();
//!     rt.graph_launch(g).unwrap();
//! }
//! ```
use super::DriverRuntime;
use crate::VendorError;

/// **A kernel registered with one runtime** (module doc). It is valid for as long as that runtime
/// lives: no kernel is unloaded before.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct KernelHandle {
    serial: u64,
    index: usize,
}

/// **An executable graph one runtime captured** (module doc). Once [`DriverRuntime::destroy_graph`]
/// has destroyed it, every call refuses it, and its index is never reused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GraphHandle {
    serial: u64,
    index: usize,
}

impl KernelHandle {
    /// Whether the runtime with serial `serial` registered it.
    pub fn is_of(&self, serial: u64) -> bool {
        self.serial == serial
    }
}

impl DriverRuntime {
    /// The name of this runtime's kernel at index `index`.
    pub(super) fn kernel_id(&self, index: usize) -> KernelHandle {
        KernelHandle {
            serial: self.serial,
            index,
        }
    }

    /// The index of kernel `id` in this runtime's table; `NOT_FOUND` for another runtime's.
    pub(super) fn kernel_at(&self, id: KernelHandle) -> Result<usize, VendorError> {
        if id.serial == self.serial {
            Ok(id.index)
        } else {
            Err(VendorError::NOT_FOUND)
        }
    }

    /// The name of this runtime's graph at index `index`.
    pub(super) fn graph_id(&self, index: usize) -> GraphHandle {
        GraphHandle {
            serial: self.serial,
            index,
        }
    }

    /// The index of graph `id` in this runtime's table; `INVALID_VALUE` for another runtime's.
    pub(super) fn graph_at(&self, id: GraphHandle) -> Result<usize, VendorError> {
        if id.serial == self.serial {
            Ok(id.index)
        } else {
            Err(VendorError::INVALID_VALUE)
        }
    }

    /// The names of the kernel and the graph at index `index`, which need not exist, for a test.
    #[cfg(test)]
    pub(crate) fn ids_at(&self, index: usize) -> (KernelHandle, GraphHandle) {
        (self.kernel_id(index), self.graph_id(index))
    }
}
