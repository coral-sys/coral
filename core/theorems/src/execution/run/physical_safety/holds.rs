//! **Physical safety, whatever the bits of the numbers**: the proof of
//! `crate::execution::run::lemma_physical_safety`, from which `theorem_physical_safety` follows.
//! The conclusions split into:
//! - direct: memory unchanged outside the stores (`device_trace_wf`)
//!   [`lemma_physical_safety_direct`];
//! - the op's integer precondition at its trace memory [`lemma_physical_safety_int_pre`], by
//!   induction over (invocation, trace position), each fact from its reaching definition
//!   (`int_facts_sourced`) carried by the trace frame;
//! - views defined and every access inside the plan's allocated bytes
//!   [`lemma_physical_safety_views_frame`] (from `plan_accesses_safe`);
//! - race freedom [`lemma_physical_safety_race_free`]: across invocations from
//!   `unordered_invocations_disjoint`'s unordered-pair clause and the forward trace order; within
//!   an invocation from the contract of the plan verifier's conflict check (`race_same_record`).
#![allow(unused_imports)]
use coral_spec::execution::run::physical_safety::holds::*;
use super::parts::*;
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// What `lemma_physical_safety` concludes of one op.
pub open spec fn physical_safety_op_ok(d: Deployment, r: Run, i: int) -> bool {
    let o = r.trace.ops[i];
    let se = o.event;
    let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
    let args = r.invocations[o.step as int].args;
    &&& ints_hold(ae.int_pre, se.m0, args)
    &&& views_defined(se.m0, args, ae.reads)
    &&& views_defined(se.m0, args, ae.writes)
    &&& se.loads.subset_of(frame_bytes(d, o.plan, args))
    &&& se.stores.subset_of(frame_bytes(d, o.plan, args))
    &&& same_outside(se.m0, se.m1, se.stores)
}

/// The premises of `lemma_physical_safety`, with what follows from them of the trace: that it
/// linearizes happens-before, that it and its ops are well formed, and that every op stayed in its
/// event (`ops_event_ok`). Opaque: a lemma that reads a premise reveals it.
#[verifier::opaque]
pub open spec fn physical_safety_premises(d: Deployment, r: Run) -> bool {
    let owned = unordered_invocations_disjoint(d, r);
    &&& seal_physical(d)
    &&& run_wf(d, r)
    &&& device_trace_ok(d, r)
    &&& device_trace_linearizes_hb(d, r)
    &&& device_trace_ops_wf(d, r.trace)
    &&& device_trace_wf(r.trace)
    &&& ops_event_ok(d, r)
    &&& startup_ints_ok(d, r)
    &&& invocations_args_ok(d, r)
    &&& int_carry_ok(d, r)
    &&& owned
}

/// Direct conclusion: memory changes only at the op's stores (`device_trace_wf`).
pub proof fn lemma_physical_safety_direct(d: Deployment, r: Run, i: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        same_outside(r.trace.ops[i].event.m0, r.trace.ops[i].event.m1, r.trace.ops[i].event.stores),
{
    lemma_physical_safety_device_trace_wf(d, r);
}

/// **The step of the induction**: trace op `n`'s integer precondition holds at its trace memory,
/// given it for every op of an earlier invocation and for the ops of its own invocation that come
/// before it in the trace. That is all the proof needs. A source in the same invocation happens
/// before `n`, so it comes earlier in the trace. An earlier invocation's facts come from that
/// invocation's exit (`record_level::lemma_exit_facts`), which asks only for its ops and those
/// before it. A writer of `n`'s invocation that nothing orders with `n` and that comes before it is
/// covered too. Of a writer of another invocation that nothing orders with `n` no precondition is
/// needed (`unordered_invocations_disjoint`).
pub proof fn lemma_physical_safety_int_pre_step(d: Deployment, r: Run, n: int)
    requires
        physical_safety_premises(d, r),
        0 <= n < r.trace.ops.len(),
        forall|i: int|
            0 <= i < r.trace.ops.len() && r.trace.ops[i].step < r.trace.ops[n].step
                ==> #[trigger] op_entry_facts_hold(d, r, i),
        forall|i: int|
            0 <= i < n && r.trace.ops[i].step == r.trace.ops[n].step
                ==> #[trigger] op_entry_facts_hold(d, r, i),
    ensures
        op_entry_facts_hold(d, r, n),
{
    assert(super::tl_entry::earlier_ops_met_entry_facts(d, r, n));
    super::int_pre_step::lemma_tl_step(d, r, n);
}

/// Inner induction: given every op of an invocation below `k`, the ops of invocation `k` among the
/// first `n` trace positions have their int_pre.
pub proof fn lemma_physical_safety_int_pre_in_invocation(d: Deployment, r: Run, k: int, n: int)
    requires
        physical_safety_premises(d, r),
        0 <= n <= r.trace.ops.len(),
        forall|i: int|
            0 <= i < r.trace.ops.len() && r.trace.ops[i].step < k
                ==> #[trigger] op_entry_facts_hold(d, r, i),
    ensures
        forall|i: int|
            0 <= i < n && r.trace.ops[i].step == k ==> #[trigger] op_entry_facts_hold(d, r, i),
    decreases n,
{
    if n > 0 {
        lemma_physical_safety_int_pre_in_invocation(d, r, k, n - 1);
        if r.trace.ops[n - 1].step == k {
            lemma_physical_safety_int_pre_step(d, r, n - 1);
        }
    }
}

/// Outer induction: every op of an invocation below `k` has its int_pre.
pub proof fn lemma_physical_safety_int_pre_invocations(d: Deployment, r: Run, k: int)
    requires
        physical_safety_premises(d, r),
        0 <= k,
    ensures
        forall|i: int|
            0 <= i < r.trace.ops.len() && r.trace.ops[i].step < k
                ==> #[trigger] op_entry_facts_hold(d, r, i),
    decreases k,
{
    if k > 0 {
        lemma_physical_safety_int_pre_invocations(d, r, k - 1);
        lemma_physical_safety_int_pre_in_invocation(d, r, k - 1, r.trace.ops.len() as int);
    }
}

/// The op's integer precondition holds at its trace memory.
pub proof fn lemma_physical_safety_int_pre(d: Deployment, r: Run, i: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        ({
            let o = r.trace.ops[i];
            ints_hold(
                contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre,
                o.event.m0,
                r.invocations[o.step as int].args,
            )
        }),
{
    lemma_physical_safety_int_pre_invocations(d, r, r.trace.ops[i].step as int + 1);
    assert(op_entry_facts_hold(d, r, i));
}

/// Under the op's integer precondition, its views are defined and its accesses lie in the plan's
/// allocated bytes. From `lemma_events_within_buffers` (of `plan_accesses_safe`) at the op's trace
/// memory; the loads and stores halves follow from `event_ok` (`ops_event_ok`), whose views that
/// lemma bounds.
pub proof fn lemma_physical_safety_views_frame(d: Deployment, r: Run, i: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
        ({
            let o = r.trace.ops[i];
            ints_hold(
                contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre,
                o.event.m0,
                r.invocations[o.step as int].args,
            )
        }),
    ensures
        ({
            let o = r.trace.ops[i];
            let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
            let args = r.invocations[o.step as int].args;
            &&& views_defined(o.event.m0, args, ae.reads)
            &&& views_defined(o.event.m0, args, ae.writes)
            &&& o.event.loads.subset_of(frame_bytes(d, o.plan, args))
            &&& o.event.stores.subset_of(frame_bytes(d, o.plan, args))
        }),
{
    let o = r.trace.ops[i];
    let args = r.invocations[o.step as int].args;
    // The op names its invocation's plan (`submission_prefix_rules`) and an event of it
    // (`device_trace_ops_wf`); the invocation's arguments fit that plan's frame
    // (`invocations_args_ok`).
    lemma_physical_safety_rules(d, r);
    lemma_ops_name_events(d, r);
    lemma_physical_safety_op_in_plan(d, r, i);
    lemma_physical_safety_step_args(d, r, o.step as int);
    lemma_physical_safety_conflicts(d, r);
    lemma_events_within_buffers(d, o.plan, o.unit as int, o.local as int, args, o.event.m0);
    // The kernel's physical contract bounds the op's loads and stores by its views
    // (`ops_event_ok`), under int_pre.
    lemma_physical_safety_event_ok(d, r, i);
}

/// Along a path of direct edges, every op after the first comes later in the trace than the first.
pub proof fn lemma_path_forward(d: Deployment, r: Run, path: Seq<int>, k: int)
    requires
        device_trace_linearizes_hb(d, r),
        path.len() >= 2,
        1 <= k < path.len(),
        forall|j: int| 0 <= j < path.len() ==> 0 <= #[trigger] path[j] < r.trace.ops.len(),
        forall|j: int|
            #![trigger path[j]]
            0 <= j < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[j]],
                r.trace.ops[path[j + 1]],
            ),
    ensures
        path[0] < path[k],
    decreases k,
{
    assert(hb_edge(d, run_fences(r), r.trace.ops[path[k - 1]], r.trace.ops[path[k]]));
    assert(path[k - 1] < path[k]);
    if k > 1 {
        lemma_path_forward(d, r, path, k - 1);
    }
}

/// A happens-before path runs forward in the trace: every direct edge does
/// (`device_trace_linearizes_hb`), so the last op of a path comes after its first.
pub proof fn lemma_hb_forward(d: Deployment, r: Run, i: int, i2: int)
    requires
        device_trace_linearizes_hb(d, r),
        hb(d, run_fences(r), r.trace, i, i2),
    ensures
        i < i2,
{
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ));
    lemma_path_forward(d, r, path, path.len() - 1);
    assert(path[path.len() - 1] == path.last());
}

/// One direct happens-before edge between two trace ops goes forward in submission order (step,
/// unit, event).
pub proof fn lemma_edge_submission(d: Deployment, r: Run, i: int, i2: int)
    requires
        plans_forward(d),
        fences_forward(r),
        device_trace_ops_wf(d, r.trace),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
    ensures
        ref_lt(op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2])),
{
    let a = r.trace.ops[i];
    let b = r.trace.ops[i2];
    assert(op_in_plan(d, r.trace.ops[i]));
    assert(op_in_plan(d, r.trace.ops[i2]));
    if a.step == b.step && a.unit == b.unit && contract_of(
        d,
        a.plan,
        a.unit as int,
    ).events[b.local as int].preds.contains(EventId(a.local)) {
        let c = plan_unit(d, a.plan, a.unit as int).contract;
        let ps = d.contracts[c].events[b.local as int].preds;
        let p = choose|p: int| 0 <= p < ps.len() && ps[p] == EventId(a.local);
        assert(b.plan == a.plan);  // ops of one invocation share its plan (device_trace_ops_wf)
        assert(d.contracts[c].events[b.local as int].preds[p].0 < b.local);
    } else if a.step == b.step && d.plans[a.plan as int].sync.contains((a.unit, b.unit)) {
        assert(a.unit < b.unit);
    } else {
        assert(run_fences(r).contains((op_ref(a), op_ref(b))));
    }
}

/// Submission order on event occurrences is transitive.
pub proof fn lemma_ref_lt_trans(a: EventRef, b: EventRef, c: EventRef)
    requires
        ref_lt(a, b),
        ref_lt(b, c),
    ensures
        ref_lt(a, c),
{
}

/// Along a path of direct edges, every op after the first comes after it in submission order.
pub proof fn lemma_path_submission(d: Deployment, r: Run, path: Seq<int>, k: int)
    requires
        plans_forward(d),
        fences_forward(r),
        device_trace_ops_wf(d, r.trace),
        path.len() >= 2,
        1 <= k < path.len(),
        forall|j: int| 0 <= j < path.len() ==> 0 <= #[trigger] path[j] < r.trace.ops.len(),
        forall|j: int|
            #![trigger path[j]]
            0 <= j < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[j]],
                r.trace.ops[path[j + 1]],
            ),
    ensures
        ref_lt(op_ref(r.trace.ops[path[0]]), op_ref(r.trace.ops[path[k]])),
    decreases k,
{
    assert(hb_edge(d, run_fences(r), r.trace.ops[path[k - 1]], r.trace.ops[path[k]]));
    lemma_edge_submission(d, r, path[k - 1], path[k]);
    if k > 1 {
        lemma_path_submission(d, r, path, k - 1);
        lemma_ref_lt_trans(
            op_ref(r.trace.ops[path[0]]),
            op_ref(r.trace.ops[path[k - 1]]),
            op_ref(r.trace.ops[path[k]]),
        );
    }
}

/// **Happens-before implies submission order**: the agreement lemma's footing (invocation memory is
/// the submission-order replay; hb orders a pair the same way in the trace and in submission).
pub proof fn lemma_hb_submission(d: Deployment, r: Run, i: int, i2: int)
    requires
        plans_forward(d),
        fences_forward(r),
        device_trace_ops_wf(d, r.trace),
        hb(d, run_fences(r), r.trace, i, i2),
    ensures
        ref_lt(op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2])),
{
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ));
    lemma_path_submission(d, r, path, path.len() - 1);
    assert(path[path.len() - 1] == path.last());
}

/// Two ops of different invocations that nothing orders: neither stores what the other consults.
proof fn lemma_unordered_apart(d: Deployment, r: Run, i: int, i2: int)
    requires
        unordered_invocations_disjoint(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        unordered(d, r, i, i2),
    ensures
        op_writes(d, r, i).disjoint(op_consults(d, r, i2)),
{
}

/// An op consults what it loads and stores.
proof fn lemma_consults_accesses(d: Deployment, r: Run, i: int)
    ensures
        r.trace.ops[i].event.loads.union(r.trace.ops[i].event.stores).subset_of(
            op_consults(d, r, i),
        ),
{
}

/// Events whose stores miss what the other consults do not conflict.
proof fn lemma_no_conflict(a: EventExecution, b: EventExecution, ca: ISet<Addr>, cb: ISet<Addr>)
    requires
        a.loads.union(a.stores).subset_of(ca),
        b.loads.union(b.stores).subset_of(cb),
        a.stores.disjoint(cb),
        b.stores.disjoint(ca),
    ensures
        !conflict(a, b),
{
    assert(a.stores.disjoint(b.loads.union(b.stores)));
    assert forall|x: Addr| b.stores.contains(x) implies !a.loads.contains(x) by {
        assert(a.loads.union(a.stores).contains(x) ==> ca.contains(x));
    }
}

/// A conflicting pair of ops of different invocations is ordered by happens-before: otherwise it is
/// `unordered` (the reverse order is impossible, [`lemma_hb_forward`]), and
/// `unordered_invocations_disjoint` makes each op's writes disjoint from what the other consults,
/// which rules the conflict out.
pub proof fn lemma_physical_safety_race_cross_invocation(d: Deployment, r: Run, i: int, i2: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < i2 < r.trace.ops.len(),
        r.trace.ops[i].step != r.trace.ops[i2].step,
        conflict(r.trace.ops[i].event, r.trace.ops[i2].event),
    ensures
        hb(d, run_fences(r), r.trace, i, i2),
{
    if !hb(d, run_fences(r), r.trace, i, i2) {
        if hb(d, run_fences(r), r.trace, i2, i) {
            lemma_physical_safety_forward(d, r);
            lemma_hb_forward(d, r, i2, i);
        }
        lemma_physical_safety_ownership(d, r);
        lemma_unordered_apart(d, r, i, i2);
        lemma_unordered_apart(d, r, i2, i);
        lemma_consults_accesses(d, r, i);
        lemma_consults_accesses(d, r, i2);
        lemma_no_conflict(
            r.trace.ops[i].event,
            r.trace.ops[i2].event,
            op_consults(d, r, i),
            op_consults(d, r, i2),
        );
    }
}

/// No two conflicting trace ops are unordered by happens-before.
pub proof fn lemma_physical_safety_race_free(d: Deployment, r: Run)
    requires
        physical_safety_premises(d, r),
    ensures
        race_free(d, run_fences(r), r.trace),
{
    assert forall|i: int, i2: int|
        0 <= i < i2 < r.trace.ops.len() && conflict(
            #[trigger] r.trace.ops[i].event,
            #[trigger] r.trace.ops[i2].event,
        ) implies hb(d, run_fences(r), r.trace, i, i2) by {
        if r.trace.ops[i].step == r.trace.ops[i2].step {
            assert forall|w: int|
                0 <= w <= i2 && #[trigger] r.trace.ops[w].step
                    == r.trace.ops[i].step implies op_entry_facts_hold(d, r, w) by {
                lemma_physical_safety_int_pre(d, r, w);
            }
            super::race_same_record::lemma_physical_safety_race_same_invocation(d, r, i, i2);
        } else {
            lemma_physical_safety_race_cross_invocation(d, r, i, i2);
        }
    }
}

/// One op's conclusion, assembled.
pub proof fn lemma_physical_safety_op(d: Deployment, r: Run, i: int)
    requires
        physical_safety_premises(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        physical_safety_op_ok(d, r, i),
{
    lemma_physical_safety_direct(d, r, i);
    lemma_physical_safety_int_pre(d, r, i);
    lemma_physical_safety_views_frame(d, r, i);
}

/// The statement of `lemma_physical_safety`, proved.
pub proof fn lemma_physical_safety_holds(d: Deployment, r: Run)
    requires
        seal_physical(d),
        run_wf(d, r),
        device_trace_ok(d, r),
        ops_in_events(d, r),
        startup_ints_ok(d, r),
        invocations_args_ok(d, r),
        int_carry_ok(d, r),
        unordered_invocations_disjoint(d, r),
    ensures
        forall|i: int|
            #![trigger r.trace.ops[i]]
            0 <= i < r.trace.ops.len() ==> {
                let o = r.trace.ops[i];
                let se = o.event;
                let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
                let args = r.invocations[o.step as int].args;
                &&& ints_hold(ae.int_pre, se.m0, args)
                &&& views_defined(se.m0, args, ae.reads)
                &&& views_defined(se.m0, args, ae.writes)
                &&& se.loads.subset_of(frame_bytes(d, o.plan, args))
                &&& se.stores.subset_of(frame_bytes(d, o.plan, args))
                &&& same_outside(se.m0, se.m1, se.stores)
            },
        race_free(d, run_fences(r), r.trace),
{
    lemma_ops_event_ok(d, r);
    lemma_device_trace_linearizes(d, r);
    lemma_device_trace_ops_wf(d, r);
    lemma_device_trace_wf(d, r);
    reveal(physical_safety_premises);
    assert(physical_safety_premises(d, r));
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() implies physical_safety_op_ok(d, r, i) by {
        lemma_physical_safety_op(d, r, i);
    }
    lemma_physical_safety_race_free(d, r);
}

} // verus!
