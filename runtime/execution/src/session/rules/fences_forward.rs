//! **Every wait points to an earlier occurrence** (`fences_forward`), from the session's logs
//! (`logs_in_order`) and from what its calls held: each names only occurrences before its own
//! (`waits_name_earlier`).
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::lemma_fences_forward;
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

/// Every wait the session submits is on an occurrence before the one that waits.
pub proof fn lemma_session_fences_forward<B: Backend>(
    sides: &Sides<B>,
    steps: &Lineage,
    d: Deployment,
    r: Run,
)
    requires
        holds_run(sides, steps, d, r),
    ensures
        fences_forward(r),
{
    lemma_holds_run(sides, steps, d, r);
    lemma_fences_forward(r);
}

} // verus!
