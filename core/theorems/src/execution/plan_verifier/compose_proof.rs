//! Proof of `crate::execution::plan_verifier::lemma_compose`: the seal's facts, the per-unit
//! induction along the unit order, growth of the valuation, presence of every read member, the
//! value half and the assembly.
pub mod compose_holds;
pub mod compose_induct;
pub mod compose_reach;
pub mod compose_present;
pub mod compose_seal;
pub mod compose_top;
