//! **Every log lists its occurrences in order** (`logs_ordered`), from the session's logs alone
//! (`logs_in_order`).
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::lemma_logs_ordered;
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

/// On each of the session's logs a later entry holds only later occurrences.
pub proof fn lemma_session_logs_ordered<B: Backend>(
    sides: &Sides<B>,
    steps: &Lineage,
    d: Deployment,
    r: Run,
)
    requires
        holds_run(sides, steps, d, r),
    ensures
        logs_ordered(r),
{
    lemma_holds_run(sides, steps, d, r);
    lemma_logs_ordered(r);
}

} // verus!
