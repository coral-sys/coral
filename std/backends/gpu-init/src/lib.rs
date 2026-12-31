//! **Checked device initialization of a SIMT GPU** (see `README.md`): the one target type that the
//! GPUs of every vendor share. A device's own crate gives its [`VendorOpener`], its pins and its
//! constants.
#![forbid(unsafe_code)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod card;
pub mod joint;
pub mod tables;
pub mod target;
pub mod vendor;
mod wire_specs;

pub use target::GpuTarget;
pub use vendor::{collective_files, VendorOpener, Pins};
use vstd::prelude::*;

verus! {

/// **Whether a step has passed its time limit**, on any GPU of this process. The function has no
/// postcondition, so no proof can rest on its answer.
pub fn a_step_is_late() -> bool {
    coral_backend_gpu::backend::a_step_is_late()
}

} // verus!
