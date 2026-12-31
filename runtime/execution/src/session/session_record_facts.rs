//! **What each record is**, as statements that a session must establish: its log entries, arguments
//! and checks, its names, and where the values that it reads come from. The session's lemmas
//! (`producer`) take them, and `execution_state::needs_proof` proves them for a running session.
//! The statements for physical safety use none of those for serving.
#[cfg(verus_keep_ghost)]
use crate::session::fed_ingress::arrivals_hold;
#[cfg(verus_keep_ghost)]
use crate::session::host_writes::records_placed;
#[cfg(verus_keep_ghost)]
use crate::session::names::in_session::{
    previous_step_ports_right, feeds_right, kinds_opened_to, names_recorded,
    batched_requests_end_right, batched_requests_all_give, batched_requests_rows_served,
    words_in_place,
};
#[cfg(verus_keep_ghost)]
use crate::session::producer::records_args_ok;
#[cfg(verus_keep_ghost)]
use crate::session::session_run::SessionParts;
#[cfg(verus_keep_ghost)]
use crate::session::sources::{others_sourced, pages_ready};
#[cfg(verus_keep_ghost)]
use crate::session::upload_checks::entries_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **What physical safety needs** of the records.
#[verifier::opaque]
pub open spec fn record_physical_facts<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    // Each log entry is its plan's.
    &&& submitted_launches_ok(d, r)
    // The arguments of every record fit.
    &&& records_args_ok(
        d,
        r,
    )
    // Where the buffers are: each record ran with homes of its plan.
    &&& records_placed(d, r, h.placed)
    // The record check's result.
    &&& entries_checked(d, r)
}

/// **What serving needs** of the records.
#[verifier::opaque]
pub open spec fn record_serving_facts<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    k: nat,
) -> bool {
    // The names of records 0 to k (`names::in_session::lemma_session_names`): what each record is
    // and names, its kind, where its batched requests end, and the words of its tables in memory. A
    // batched request that reads an output on the GPU reads the right one, and one that continues
    // after an older step reads the state of that step.
    &&& names_recorded(h, r, k)
    &&& kinds_opened_to(h, k)
    &&& batched_requests_end_right(h, r, k)
    &&& batched_requests_all_give(h, k)
    &&& batched_requests_rows_served(h, r, k)
    &&& words_in_place(h, d, r, k)
    &&& feeds_right(h, d, r, k)
    &&& previous_step_ports_right(
        h,
        d,
        r,
        k,
    )
    // Where the stored entry facts of records 0 to k come from. The facts about cached values find
    // their positions by the page table. The others arrive, or an earlier record left them.
    &&& pages_ready(h.opened.1.raw, r, k)
    &&& others_sourced(
        h.opened.1.raw,
        r,
        k,
    )
    // The client's values and the words that the engine fed back (`lemma_input_ingress_upto`, for
    // each): every value is where the plan says when it arrives.
    &&& arrivals_hold(h.fixed_at_startup.sem.codecs, d, r, k)
}

} // verus!
