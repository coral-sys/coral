//! The premises of the physical safety proof, one fact a lemma. A proof that opens
//! `physical_safety_premises` meets all of it at once, and then the check that its premises are not
//! contradictory (a proof of `false` from them) has no verdict. Each lemma here opens the bundle,
//! proves nothing else, and hands out one part. Only [`lemma_physical_safety_ownership`] hides the
//! other parts, which is costly: without its `hide` lines, the control that drops its premise runs
//! into the solver's limit instead of being refused.
#![allow(unused_imports)]
use super::holds::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The trace's memories follow one another, and an op changes only what it stores.
pub proof fn lemma_physical_safety_device_trace_wf(d: Deployment, r: Run)
    requires
        physical_safety_premises(d, r),
    ensures
        device_trace_wf(r.trace),
{
    reveal(physical_safety_premises);
}

/// What holds for every submission made so far.
pub proof fn lemma_physical_safety_rules(d: Deployment, r: Run)
    requires
        physical_safety_premises(d, r),
    ensures
        submission_prefix_rules(d, r),
{
    reveal(physical_safety_premises);
}

/// Every invocation was handed over and ran.
pub proof fn lemma_physical_safety_complete(d: Deployment, r: Run)
    requires
        physical_safety_premises(d, r),
    ensures
        invocations_complete(d, r, r.invocations.len() - 1),
{
    reveal(physical_safety_premises);
}

/// Every op is an event of its plan.
pub proof fn lemma_physical_safety_op_in_plan(d: Deployment, r: Run, i: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        op_in_plan(d, r.trace.ops[i]),
{
    reveal(physical_safety_premises);
}

/// Happens-before goes forward in the trace.
pub proof fn lemma_physical_safety_forward(d: Deployment, r: Run)
    requires
        physical_safety_premises(d, r),
    ensures
        device_trace_linearizes_hb(d, r),
{
    reveal(physical_safety_premises);
}

/// Of two ops of different invocations that nothing orders, neither stores a byte that the other
/// consults.
pub proof fn lemma_physical_safety_ownership(d: Deployment, r: Run)
    requires
        physical_safety_premises(d, r),
    ensures
        unordered_invocations_disjoint(d, r),
{
    // The premises are read by name: unfolded, the control that drops this one runs into the
    // solver's limit, not a refusal.
    hide(seal_physical);
    hide(run_wf);
    hide(device_trace_ok);
    hide(device_trace_linearizes_hb);
    hide(device_trace_ops_wf);
    hide(device_trace_wf);
    hide(ops_event_ok);
    hide(startup_ints_ok);
    hide(invocations_args_ok);
    hide(int_carry_ok);
    hide(unordered_invocations_disjoint);
    reveal(physical_safety_premises);
}

/// The arguments of invocation `k` fit its plan.
pub proof fn lemma_physical_safety_step_args(d: Deployment, r: Run, k: int)
    requires
        physical_safety_premises(d, r),
        0 <= k < r.invocations.len(),
    ensures
        invocation_args_ok(d, r.invocations[k]),
{
    reveal(physical_safety_premises);
}

/// Op `i` met the physical half of its contract (`event_ok`).
pub proof fn lemma_physical_safety_event_ok(d: Deployment, r: Run, i: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        event_ok(
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int],
            r.invocations[r.trace.ops[i].step as int].args,
            r.trace.ops[i].event,
        ),
{
    reveal(physical_safety_premises);
}

/// The plan's conflicts were checked.
pub proof fn lemma_physical_safety_conflicts(d: Deployment, r: Run)
    requires
        physical_safety_premises(d, r),
    ensures
        plan_accesses_safe(d),
{
    reveal(physical_safety_premises);
}

/// Invocation `k` has its plan's shape, and the next one starts where it ends.
pub proof fn lemma_physical_safety_step_shape(d: Deployment, r: Run, k: int)
    requires
        physical_safety_premises(d, r),
        0 <= k < r.invocations.len(),
    ensures
        invocation_shape_ok(d, r.invocations[k]),
        k + 1 < r.invocations.len() ==> invocation_exit(r.invocations[k]) == invocation_entry(
            r.invocations[k + 1],
        ),
{
    reveal(physical_safety_premises);
}

/// The trace starts at the first invocation's entry.
pub proof fn lemma_physical_safety_start(d: Deployment, r: Run)
    requires
        physical_safety_premises(d, r),
        r.invocations.len() > 0,
    ensures
        r.trace.mem0 == invocation_entry(r.invocations[0]),
{
    reveal(physical_safety_premises);
}

} // verus!
