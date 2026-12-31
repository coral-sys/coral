//! **What the session must provide about the plan's order in the logs** (`log_order_facts`), for
//! the lemmas of `producer`. The running session proves the line from its invariant
//! (`execution_state::steps::lines`).
#[cfg(verus_keep_ghost)]
use crate::session::rules::replays_match::reads_waited;
#[cfg(verus_keep_ghost)]
use crate::session::session_run::SessionParts;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use vstd::prelude::*;

verus! {

/// **The line of physical safety** about the plan's order in the logs.
#[verifier::opaque]
pub open spec fn log_order_facts<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
) -> bool {
    // `lemma_session_edges_joined` depends on this: the readback on which a host read waits is the
    // one that its plan names. The session's list would accept any readback of the read's record. A
    // startup check excludes the others: a plan whose exit fact the host reads has exactly one
    // readback.
    &&& reads_waited(h, r)
}

} // verus!
