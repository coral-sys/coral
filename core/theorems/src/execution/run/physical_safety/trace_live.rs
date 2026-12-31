//! **The trace facts of a run that is still going** (`lemma_device_trace_facts_live`): the two
//! facts about the trace's order that the ownership induction reads. None asks for finished
//! invocations: the submission rules hold at every moment of a run.
#![allow(unused_imports)]
use coral_spec::execution::plan_verifier::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The trace linearizes happens-before and its ops are in range, of a run that may have invocations
/// in flight.
pub proof fn lemma_device_trace_facts_live(d: Deployment, r: Run)
    requires
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        device_trace_wf_ok(d, r),
        device_ran_logged_calls(d, r),
        device_respects_waits(d, r),
        completion_reports_truthful(d, r),
        run_wf(d, r),
    ensures
        device_trace_linearizes_hb(d, r),
        device_trace_ops_wf(d, r.trace),
{
    lemma_device_trace_ops_wf(d, r);
    lemma_device_trace_linearizes_hb(d, r);
}

} // verus!
