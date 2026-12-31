//! coral-theorems: the core's proofs, over the definitions of coral-spec. Each module is named
//! after the module of coral-spec whose definitions it is about, so
//! `coral_theorems::execution::memory` proves things of `coral_spec::execution::memory`. A
//! definition that stands here is one that only proofs name. The release claim reads nothing of
//! this crate but the statements of three theorems, `theorem_serve`, `theorem_physical_safety` and
//! `theorem_serialization`.
#![forbid(unsafe_code)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);
pub mod optimization;
pub mod execution;
pub mod serving;
pub mod end_to_end;
