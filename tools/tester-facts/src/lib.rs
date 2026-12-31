//! coral-tester-facts: a plan's integer facts decided on real memory, for `qualify`, the oracle and
//! the plan tests. `int_facts::ints_ok` checks a unit's integer facts against the bytes of a
//! device's memory (`ByteMemory`) by walking only the points of each fact's box whose guards can
//! hold (`guarded`, `narrow`), and proves what it accepts holds in the core's semantics. Serving
//! never links this crate: the engine decides its staged facts itself (coral-runtime-execution
//! `staged_facts`).
#![forbid(unsafe_code)]
#![allow(
    clippy::result_large_err,
    reason = "a refusal is built once, on the error path, and carries the site and values a user reads; boxing it buys nothing"
)]
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for enum variants that carry data; plain cargo still checks every written item"
    )
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_variables, reason = "ghost-only items erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec-only imports erased by plain cargo")
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "fields read only by spec functions, erased by plain cargo"
    )
)]

// Planted negative controls only: plain cargo must never build a sabotaged crate.
#[cfg(not(coral_mutant_check))]
#[cfg(all(feature = "mutant", not(verus_keep_ghost)))]
::core::compile_error!(
    "mut-* features are planted Verus negative controls: build them only with `cargo verus`"
);

pub mod box_points;
pub mod guarded;
pub mod int_facts;
pub mod ints_refusal;
pub mod known_bytes;
pub mod narrow;
