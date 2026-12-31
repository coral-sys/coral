//! **Users of the chunk arena**, checked by Verus as a model's author would write them: several
//! kinds of state share one pool of GPU memory while the server runs ([`users`]). The tests run
//! them, and more, on a pretend card with bytes in it.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod users;

pub use users::FourKinds;
pub use users::PagedCache;
pub use users::PerRequest;
