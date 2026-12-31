//! **The simulated CPU device** ([`device`], trust assumption `cpu-device`): the driver under
//! `tests/simulated-backend`.
//!
//! - [`device`]: verified memory, the kernel table, `cpu_launch`, which runs a kernel and records
//!   it, and `cpu_replay`, which does so for the calls a captured graph kept.
//!
//! The records it writes are `runtime/submission`'s (`coral-runtime-submission`), and only that
//! crate makes a log, a token or a capture record.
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

pub mod device;
