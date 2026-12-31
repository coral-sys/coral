//! coral-graph-ir: a computation as a graph, the rewrites of it, and the interfaces by which
//! operators and laws give both a meaning. It knows no plan, kernel or device. The checks are in
//! `coral-graph-verifier`; the plan's data, which holds a graph, in `coral-plan-ir`.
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

pub mod data;
pub mod ids;
pub mod operator;
pub mod parts;
pub mod plugin;
pub mod refusal;
pub mod steps;
