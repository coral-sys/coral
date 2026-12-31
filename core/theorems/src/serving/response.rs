//! **What one client read is its answer** (`join::theorem_one_client`): the proof of
//! `coral_spec::serving::response::one_client` from the release claim, its two conditions and what
//! verified startup found of the graph, for every decode rule at once. `cone` cuts the valuation of
//! the batch to what one output was computed from; `history` has that its steps are one history,
//! and `leaves` that what came in from outside is this request's own; `own_miss` says whose a bad
//! item can be. `any` says it by every measure of an acceptable result, and `wrong_result` why that
//! is worth saying: a wrong result that a word was computed from leaves it out by one of them.
//! `untainted` says what an answer is worth none of whose outputs was computed from an item that
//! faulted or missed.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
pub mod any;
pub mod cone;
mod controls;
pub mod history;
pub mod join;
pub mod leaves;
pub mod own_miss;
pub mod untainted;
mod refused;
mod untainted_controls;
mod client_output_controls;
pub mod wrong_result;
