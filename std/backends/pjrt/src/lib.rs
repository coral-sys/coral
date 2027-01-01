//! **The chips of a TPU host as one device** ([`TpuDriver`]): `ProgramDriver` over the PJRT
//! binding, checked by Verus.
//!
//! `objects.rs` has what is handed out, and under it stand the files that may look inside:
//! `objects/driver.rs` keeps the promises of `ProgramDriver`, over what one call of the library
//! promises (`coral_driver_pjrt::library`; the tests put a made-up library in its place).
//! `objects/device.rs` makes the calls, `objects/kinds.rs` says which target the chips are, by the
//! library's own word. `told.rs` says how its list of calls comes from the library's,
//! `objects/checks.rs` compares. `plain.rs` has the clock and `hlo.rs`, which reads what a compiled
//! program says of its inputs: no proof rests on either.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec-only imports erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

mod hlo;
mod objects;
mod plain;
mod told;

pub use objects::{Questions, TpuArray, TpuDriver, TpuEvent, TpuProgram, TpuReading};
#[cfg(verus_keep_ghost)]
pub use objects::target_of;
pub use plain::{PlainHelp, PlainRust};
pub use told::CallAt;
#[cfg(verus_keep_ghost)]
pub use told::told_from;
