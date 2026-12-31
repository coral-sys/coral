//! coral-graph-verifier: the checks of a reference graph and of a rewrite certificate, with their
//! proofs. [`check_admissible`] joins them: it shows a certificate well formed and not that its
//! laws are true, which is the library's claim. [`check_rewrites`] asks that too, with the
//! library's operators and laws. No plan is read here.
#![forbid(unsafe_code)]
#![allow(
    clippy::result_large_err,
    reason = "a GraphRefusal is built once, on the error path, and carries the site and values a user reads; boxing it buys nothing"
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

pub mod certificate;
mod copies;
pub mod law;
pub mod lens;
pub mod model_graph;
pub mod rewrites;
mod same_step;
mod slice_lens;
pub mod split;

pub use crate::certificate::check_admissible;
pub use crate::rewrites::check_rewrites;
