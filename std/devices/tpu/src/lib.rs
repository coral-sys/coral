//! **The TPU's checked startup** (see `README.md`): the files that the chips of a host open, held
//! against their pins, and each launch of a plan held against the text of its program. A program is
//! a kernel of a plan: a launch names it by the SHA-256 of its StableHLO text. The mesh of chips is
//! one device.
#![forbid(unsafe_code)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

mod constants;
mod line;
pub mod pins;
mod programs;
mod target;
pub mod vendor;

pub use constants::{constants_of, ChipBytes, Machine};
pub use coral_kernel_tpu_declarations::{ChipKind, TpuKernels, V5e, V6e};
pub use pins::MeshPins;
pub use programs::{CheckedPrograms, LaunchProgram};
#[cfg(verus_keep_ghost)]
pub use target::{
    data_held, is_for_kind, mesh_fits, mesh_pinned, pins_name, programs_fit, theorem_for_one_kind,
};
pub use target::{look_first, MeshDevices, MeshOpeners, MeshTarget, SENDS_BACK};
pub use vendor::ProgramVendor;
#[cfg(verus_keep_ghost)]
pub use vendor::{as_programs, files_of, has_its_ports, has_text_among, LoadedFile};
