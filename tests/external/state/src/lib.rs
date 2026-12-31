//! A kind of state that Coral does not have, written outside Coral. **It runs in a verified runner
//! of this crate, not in a session of Coral's** ([`limit`] and the README say why).
//!
//! Each request keeps a ring of its last four values. A step writes one cell of it and reads two,
//! the value of the step before and that of three steps before. [`store`] is its driver behind
//! Coral's `StoreDriver`, and [`rings`] is the runner.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]

pub mod limit;
pub mod older;
pub mod rings;
pub mod store;
