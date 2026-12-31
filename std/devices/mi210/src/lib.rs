//! **The MI210's checked device initialization** (see `README.md`): the one crate that names the
//! MI210's vendor calls and its reviewed constants, for the device initialization that every SIMT
//! GPU shares (`coral-backend-gpu-init`). [`constants`] gives a plan builder what a plan for this
//! target must name; [`pins`] fixes the files that an MI210 opens.
#![forbid(unsafe_code)]

mod collectives;
mod constants;
pub mod pins;
pub mod vendor;

pub use constants::constants;
pub use coral_kernel_mi210_declarations::Mi210Kernels;
pub use coral_backend_gpu_init::a_step_is_late;
pub use vendor::{look_first, Mi210Vendor};

/// **The MI210 as a target**: the shared device initialization of a SIMT GPU with the MI210's
/// vendor.
pub type Mi210Target = coral_backend_gpu_init::GpuTarget<Mi210Vendor>;
