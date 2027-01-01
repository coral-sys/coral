//! **What the engine's own calls show**: a slice is taken, made read-only or given back, a step let
//! go, and the policy asked. The readouts, the clients and the path stay, so all of them are one
//! turn (`engine_only`).
//!
//! | Lemma | Where | A false run that it refuses |
//! | --- | --- | --- |
//! | `lemma_engine_all` | proved in `first` | the policy raises the number of the steps that have finished |
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::{
    copies_filled::call_fills_match,
    copies_held::{holds_preserved_until_seen, offload_in_flight},
};
use super::super::*;
use super::quiet::*;
use super::run::*;
use vstd::prelude::*;

verus! {

/// **A call of the engine or of its policy**: each `EngineHandle` call keeps the session
/// (`same_except_copies`) and its steps as they were given (`given_same`).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn engine_only<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    &&& t.new.only_engine_or_read(&t.old) && t.new.handle.inv() && t.new.policy.inv(
        t.new.handle.name(),
    )
    &&& call_fills_match(
        t.old.copied(),
        t.old.copying,
        t.old.policy,
        t.new.policy,
    )
    // A step may have learned its token, if that was read.
    &&& learned_right(
        t.new.handle.steps(),
        t.w,
        t.old.links(),
    )
    // The end of a copy may have been told: that one was collected.
    &&& holds_preserved_until_seen(
        t.old.copied(),
        (t.old.handle.pages(), offload_in_flight(t.old.policy.host_cache)),
        (t.new.handle.pages(), offload_in_flight(t.new.policy.host_cache)),
        t.old.reads.collected(),
    )
}

} // verus!
