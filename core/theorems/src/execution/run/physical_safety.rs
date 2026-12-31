//! The proof of `theorem_physical_safety`. Private to `execution::run`:
//! `lemma_physical_safety`, on which the theorem rests, is one call to
//! [`holds::lemma_physical_safety_holds`]. The contract of the plan verifier's conflict check comes
//! from `plan_accesses_safe` (`lemma_events_within_buffers`, `lemma_unordered_spare_index_words`,
//! `lemma_unordered_writes_disjoint` in certify.rs).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
mod past_induction;
mod entry_carried;
mod int_pre_step;
mod own_args;
mod own_live;
mod ownership;
mod parts;
mod holds;
mod race_same_record;
mod record_level;
mod tl_entry;
mod trace_frame;
mod trace_live;

#[cfg(verus_keep_ghost)]
pub use ownership::{
    apart_ctx, host_built_given, int_carry_next, lemma_carry_next_from_plans,
    lemma_entry_facts_hold_at, lemma_entry_facts_hold_below_smaller, neighbour_args_agree,
};
#[cfg(verus_keep_ghost)]
pub(crate) use ownership::{lemma_pair_shares, n_args};
#[cfg(verus_keep_ghost)]
pub use own_live::lemma_ownership_live;
#[cfg(verus_keep_ghost)]
pub use holds::{
    lemma_edge_submission, lemma_hb_forward, lemma_hb_submission, lemma_physical_safety_holds,
};
#[cfg(verus_keep_ghost)]
pub use record_level::{lemma_invocation_physical, invocation_physical};
#[cfg(verus_keep_ghost)]
pub use race_same_record::{lemma_event_moves, lemma_ints_move, lemma_words_in_footprint};
#[cfg(verus_keep_ghost)]
pub use trace_frame::lemma_guard_bytes_in_footprint;
