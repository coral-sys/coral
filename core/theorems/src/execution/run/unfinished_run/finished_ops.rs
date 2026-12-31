//! What the finished part of a run says of the ops of invocations `0..=k` themselves, while a later
//! invocation may be under way: each loaded the bytes its invocation event holds
//! (`lemma_finished_loads`), and two that conflict are ordered by happens-before
//! (`lemma_finished_ordered`). Both are facts of the cut run, whose ops are the run's.
//!
//! They ask the physical half alone (`unfinished_physical`). That half does not ask that emissions
//! are backed, so a proof of `emission_backed`, which the serving half asks, may use them.
#[cfg(verus_keep_ghost)]
use super::prefix_c::lemma_cut_hb;
#[cfg(verus_keep_ghost)]
use super::serving_a::lemma_cut_agree_unit;
#[cfg(verus_keep_ghost)]
use super::trace::{kept_at, lemma_cut_op, lemma_kept_at, lemma_kept_order};
#[cfg(verus_keep_ghost)]
use crate::execution::run::unfinished_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
use vstd::prelude::*;

verus! {

/// **An op of a finished invocation loaded, at its own start memory, the bytes its invocation
/// event's start memory holds there**, and its invocation event replays it.
pub proof fn lemma_finished_loads(d: Deployment, r: Run, k: nat, i: int)
    requires
        unfinished_physical(d, r, k),
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].step <= k,
    ensures
        op_loads_agree(r, i),
        op_replayed(r, i),
{
    let c = cut(r, k);
    let (k2, u) = (r.trace.ops[i].step as int, r.trace.ops[i].unit as int);
    lemma_unfinished(d, r, k);
    lemma_cut_physical(d, r, k);
    lemma_cut_parts(r, k);
    crate::execution::run::emissions_explained::loads_agree::lemma_loads_agree(d, c);
    assert(unit_ops_agree(c, k2, u)) by {
        reveal(unit_ops_agree);
        assert forall|t: int|
            #![trigger c.trace.ops[t]]
            0 <= t < c.trace.ops.len() && c.trace.ops[t].step == k2 && c.trace.ops[t].unit
                == u implies op_loads_agree(c, t) && op_replayed(c, t) by {
            lemma_device_trace_ops_wf(d, c);
            lemma_submission_prefix_rules(d, c);
            reveal(ops_name_events);
            assert(op_in_plan(d, c.trace.ops[t]));
            assert(invocation_args_ok(d, c.invocations[k2]));
        }
    }
    lemma_cut_agree_unit(d, r, k, k2, u);
    reveal(unit_ops_agree);
}

/// **Two conflicting ops of finished invocations are ordered by happens-before**, the earlier in
/// the trace first.
pub proof fn lemma_finished_ordered(d: Deployment, r: Run, k: nat, i: int, i2: int)
    requires
        unfinished_physical(d, r, k),
        0 <= i < i2 < r.trace.ops.len(),
        r.trace.ops[i].step <= k,
        r.trace.ops[i2].step <= k,
        conflict(r.trace.ops[i].event, r.trace.ops[i2].event),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    let c = cut(r, k);
    let (t, t2) = (kept_at(r, k, i), kept_at(r, k, i2));
    lemma_unfinished(d, r, k);
    lemma_cut_physical(d, r, k);
    lemma_cut_parts(r, k);
    lemma_physical_safety(d, c);
    lemma_kept_at(r, k, i);
    lemma_kept_at(r, k, i2);
    lemma_cut_op(r, k, t);
    lemma_cut_op(r, k, t2);
    lemma_kept_order(r, k, t, t2);
    assert(conflict(c.trace.ops[t].event, c.trace.ops[t2].event));
    lemma_cut_hb(d, r, k, t, t2);
}

} // verus!
