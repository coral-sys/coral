//! **A launch over two stores of state in one piece of memory**, checked by Verus as an engine and
//! a model's author would write it, against `coral-slot-ownership` (leases that carry the value of
//! a region: `Free`, `Writing`, `ReadShare`) and `coral-runtime-plugin`'s `step_state` (how a
//! launch binds a store, and the one door for a store's own calls).
//!
//! - [`plan`]: the plans of the example, in one place: what each store's record reads, stores and
//!   leaves, read off the words of its index tables.
//! - [`batch`]: a batched request (a request slot and the positions the launch adds), and what a
//!   unit holds after a record, by the plan's exit fact.
//! - [`paged`], [`recurrent`]: pages that request slots share and a recurrent state per request
//!   slot, each a house of leases implementing `StepStateBinding` over the one authority, with one
//!   record a launch.
//! - [`mutations`]: a shared prefix, a page from the free list and a rejected draft step, as the
//!   paged store's own methods, which keep every other store's regions (`launch::call_kept`).
//! - [`launch`]: the generic launch of two stores: tables uploaded where each store's kind reads
//!   them, one step of the clock and one record a store, a session that is broken once a send
//!   fails.
//! - [`example`]: a run of it (`example_run`) in three phases: a prompt piece, then three steps
//!   that read it and go on across a page boundary while the first launch is in flight; a shared
//!   prefix; a batch of two request slots each adding a token and a proposed token, one of which is
//!   rejected.
//! - [`transfers`]: copies to the host that end in any order, a restore of one, and a failed copy.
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

pub mod batch;
pub mod example;
pub mod launch;
pub mod mutations;
pub mod paged;
pub mod plan;
pub mod recurrent;
pub mod transfers;

pub use example::{example_run, new_example};
pub use launch::{HybridSession, LaunchQueue, SendError};
