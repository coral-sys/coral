//! One page of a card goes to host memory and comes back, while steps run beside the two copies: a
//! run by hand, with proofs that all that the claim assumes of a run holds of it together. Proofs
//! only: a plain build of this crate is empty.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "every function is a spec or a proof, so a plain build uses none of the types and imports"
    )
)]
// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

mod deploy;
mod kept;
mod order;
mod rows;
mod rules;
mod run;
mod sealed;
pub mod together;
