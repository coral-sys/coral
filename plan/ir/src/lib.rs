//! coral-plan-ir: a part of the plan verifier. Plan data: what every plugin, builder and check
//! reads. `coral-plan-verifier` holds the entry points and gives the rules their order; its README
//! has the map of the parts.
#![forbid(unsafe_code)]
#![allow(
    clippy::result_large_err,
    reason = "a Refusal is built once, on the error path, and carries the site and values a user reads; boxing it buys nothing"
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

pub mod bounds;
pub mod data;
pub mod derived_links;
pub mod each_part;
pub mod facts;
pub mod ids;
pub mod launch_refusal;
pub mod model;
pub mod place;
pub mod plugin;
pub mod program_types;
pub mod refusal;
pub mod plain_splits;
pub mod served_rewrite;
pub mod terms;
pub mod word_join;
