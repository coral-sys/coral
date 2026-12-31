//! **The runtime over a test's fake entry points**: only in a build with `--cfg coral_fake_driver`,
//! which no served build sets (`tools/served_build_guard.sh`). A run on it is evidence only about
//! the calls that our code makes, not about a kernel or about CUDA.
use std::ffi::c_int;

use coral_driver_ffi::{CoreSyms, FfiErr, Handle, LoadedLibrary, DriverRuntime};

use crate::LiveCudaFfi;

/// **The marker of a fake-driver build**, the same bytes as in the HIP driver's: the served build's
/// guard refuses a binary that holds them.
#[used]
pub static CORAL_FAKE_DRIVER_MARKER: [u8; 24] = *b"coral-fake-driver-build!";

impl LiveCudaFfi {
    /// **A CUDA runtime over the entry points `sym`** (the fake ones are `coral-ffi-fakes`'
    /// `cuda`), with `instantiate` as `cudaGraphInstantiate`. The runtime keeps `lib` open.
    ///
    /// # Safety
    /// Every entry point of `sym` and `instantiate` has the C signature `CoreSyms` names for CUDA
    /// and writes only its out-pointers.
    pub unsafe fn with_syms(
        lib: LoadedLibrary,
        sym: CoreSyms,
        instantiate: unsafe extern "C" fn(*mut Handle, Handle, u64) -> c_int,
        device: i32,
    ) -> Result<Self, FfiErr> {
        // The marker is read, so the linker keeps it in any binary that can reach this constructor.
        std::hint::black_box(&CORAL_FAKE_DRIVER_MARKER);
        // SAFETY: the caller's contract above; `lib` is kept open by the runtime.
        Ok(LiveCudaFfi {
            rt: unsafe { DriverRuntime::new(sym, vec![lib], device)? },
            instantiate,
            name: None,
        })
    }
}
