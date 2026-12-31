//! **No part is submitted twice** (`submissions_at_most_once`). This rests on the session's logs
//! alone: a later entry of a log holds only later occurrences, on whichever of the GPU's streams
//! the two are (`logs_in_order`). It uses no trusted statement about devices or host work, since
//! those require this rule first.
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::lemma_at_most_once;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use crate::session::producer::{holds_run, lemma_holds_run};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::Backend;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The session never submits one part of an event twice.
pub proof fn lemma_session_at_most_once<B: Backend>(
    sides: &Sides<B>,
    steps: &Lineage,
    d: Deployment,
    r: Run,
)
    requires
        holds_run(sides, steps, d, r),
    ensures
        submissions_at_most_once(r),
{
    lemma_holds_run(sides, steps, d, r);
    lemma_at_most_once(r);
}

} // verus!
