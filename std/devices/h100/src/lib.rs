//! **The H100's checked device initialization** (see `README.md`): the one crate that names the
//! H100's vendor calls and its reviewed constants, for the device initialization that every SIMT
//! GPU shares (`coral-backend-gpu-init`). [`constants`] gives a plan builder what a plan for this
//! target must name; [`pins`] fixes the files that an H100 opens.
#![forbid(unsafe_code)]

mod collectives;
mod constants;
pub mod pins;
pub mod vendor;

use vstd::prelude::*;
pub use constants::constants;
pub use coral_kernel_h100_declarations::H100Kernels;
pub use coral_backend_gpu_init::a_step_is_late;
pub use vendor::H100Vendor;
pub use coral_backend_cuda::vendor::{untested_driver, DriverFiles};

/// **The H100 as a target**: the shared device initialization of a SIMT GPU with the H100's vendor.
pub type H100Target = coral_backend_gpu_init::GpuTarget<H100Vendor>;

verus! {

/// **The version of this machine's NVIDIA driver if it is not one of [`pins::DRIVERS`]**, before
/// anything is opened. Refused: it cannot be read, or is below [`pins::LEAST_DRIVER`].
pub fn unlisted_driver() -> (r: Result<Option<String>, String>) {
    coral_backend_cuda::vendor::unlisted_driver(pins::DRIVERS.as_slice(), pins::LEAST_DRIVER)
}

} // verus!
