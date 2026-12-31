//! **The step of the induction over the trace** (`tl`, trace level, in the names here): trace op
//! `n`'s integer precondition holds at its trace memory, given it for every op of an earlier
//! invocation and for the ops of its own invocation before it in the trace. Each fact has a
//! verbatim source (`int_facts_sourced`, part of `reaching_defs_ok` in `seal_physical`):
//! - an earlier event's `int_post` in the same invocation ([`lemma_tl_post`]): the source op is
//!   trace-earlier, so it met its contract; the trace frame
//!   ([`super::trace_frame::lemma_physical_safety_device_trace_frame`]) carries the fact to op `n`,
//!   every writer in between being covered by the no-writer clause of `int_facts_sourced`, by
//!   `unordered_spare_index_words`, or by ownership against the source (pairs below `n`,
//!   `unordered_invocations_disjoint_below`) or op `n` (`pre_fp_apart`);
//! - an entry fact ([`lemma_entry_fact_case`]): it holds at invocation memory and moves to trace
//!   memory, since the two agree on its bytes;
//! - the arguments alone (`args_fact`).
#![allow(unused_imports)]
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use crate::execution::run::*;
use coral_spec::execution::run::*;
use crate::execution::run::plan_edges::*;
use coral_spec::execution::run::plan_edges::*;
use vstd::prelude::*;
use super::holds::*;
use coral_spec::execution::run::physical_safety::holds::*;
use super::trace_frame::*;
#[cfg(verus_keep_ghost)]
use super::tl_entry::{lemma_entry_fact_case, earlier_ops_met_entry_facts};

verus! {

/// A fact of a list is inside the list's footprint.
pub proof fn lemma_fp_in_asserts(m: Mem, args: Args, s: Seq<MemAssert>, k: int)
    requires
        0 <= k < s.len(),
    ensures
        footprint(m, args, s[k]).subset_of(asserts_footprint(m, args, s)),
{
    assert forall|x: Addr| footprint(m, args, s[k]).contains(x) implies asserts_footprint(
        m,
        args,
        s,
    ).contains(x) by {
        assert(footprint(m, args, s[k]).contains(x));
    }
}

/// Invocation event `(k, u, j)`.
pub open spec fn ev_at(r: Run, k: int, u: int, j: int) -> EventExecution {
    r.invocations[k].units[u].events[j]
}

/// The trace op running event `(k, u, j)` of the invocations.
pub proof fn lemma_op_at(d: Deployment, r: Run, k: int, u: int, j: int) -> (i: int)
    requires
        submission_prefix_rules(d, r),
        invocations_complete(d, r, r.invocations.len() - 1),
        0 <= k < r.invocations.len(),
        0 <= u < r.invocations[k].units.len(),
        0 <= j < r.invocations[k].units[u].events.len(),
    ensures
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].step == k,
        r.trace.ops[i].unit == u,
        r.trace.ops[i].local == j,
{
    lemma_event_op(d, r, r.invocations.len() - 1, k, u, j);
    assert(r.invocations[k].units[u].events[j] == ev_at(r, k, u, j));
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == j;
    assert(r.trace.ops[i].unit == u && r.trace.ops[i].local == j);
    i
}

/// Two trace ops running one event are the same op.
pub proof fn lemma_same_event_same_op(d: Deployment, r: Run, i: int, i2: int)
    requires
        submission_prefix_rules(d, r),
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        r.trace.ops[i].step == r.trace.ops[i2].step,
        r.trace.ops[i].unit == r.trace.ops[i2].unit,
        r.trace.ops[i].local == r.trace.ops[i2].local,
    ensures
        i == i2,
{
    lemma_ops_name_events(d, r);
    if i < i2 {
        assert(r.trace.ops[i].step != r.trace.ops[i2].step || r.trace.ops[i].unit
            != r.trace.ops[i2].unit || r.trace.ops[i].local != r.trace.ops[i2].local);
    } else if i2 < i {
        assert(r.trace.ops[i2].step != r.trace.ops[i].step || r.trace.ops[i2].unit
            != r.trace.ops[i].unit || r.trace.ops[i2].local != r.trace.ops[i].local);
    }
}

/// A plan-level happens-before between the events of two ops of one invocation is a direct trace
/// edge.
pub proof fn lemma_plan_hb_edge(d: Deployment, r: Run, i: int, i2: int)
    requires
        0 <= i < r.trace.ops.len(),
        0 <= i2 < r.trace.ops.len(),
        r.trace.ops[i].step == r.trace.ops[i2].step,
        r.trace.ops[i].plan == r.trace.ops[i2].plan,
        plan_hb(
            d,
            r.trace.ops[i2].plan,
            r.trace.ops[i].unit as int,
            r.trace.ops[i].local as int,
            r.trace.ops[i2].unit as int,
            r.trace.ops[i2].local as int,
        ),
    ensures
        hb_edge(d, run_fences(r), r.trace.ops[i], r.trace.ops[i2]),
{
}

/// Every op below `n` stayed inside its contract event (`op_event_ok`: all of it if it finished,
/// else its stores so far): what the post case ([`lemma_tl_post`]) reads. A reader of an op's
/// `int_post` shows the op finished (`lemma_op_event_full`).
#[verifier::opaque]
pub open spec fn ops_within_events_below(d: Deployment, r: Run, n: int) -> bool {
    forall|i: int| #![trigger r.trace.ops[i]] 0 <= i < n ==> op_event_ok(d, r, i)
}

/// `ops_event_ok` gives it at every `n` up to the trace's length.
pub proof fn lemma_ops_within_events_below(d: Deployment, r: Run, n: int)
    requires
        ops_event_ok(d, r),
        n <= r.trace.ops.len(),
    ensures
        ops_within_events_below(d, r, n),
{
    reveal(ops_within_events_below);
}

/// A shorter prefix keeps it.
pub proof fn lemma_ops_within_events_below_smaller(d: Deployment, r: Run, n0: int, n: int)
    requires
        ops_within_events_below(d, r, n),
        n0 <= n,
    ensures
        ops_within_events_below(d, r, n0),
{
    reveal(ops_within_events_below);
}

/// A writer of op `n`'s own invocation between the source and op `n`: the no-writer clause of
/// `int_facts_sourced` if plan-ordered before op `n`, else `unordered_spare_index_words` (unordered
/// in the plan); either way it misses the fact at any memory, in particular at the source's exit.
#[verifier::spinoff_prover]
pub proof fn lemma_tl_post_writer_same(
    d: Deployment,
    r: Run,
    n: int,
    f: int,
    si: int,
    g: int,
    w: int,
)
    requires
        device_trace_linearizes_hb(d, r),
        device_trace_ops_wf(d, r.trace),
        submission_prefix_rules(d, r),
        ops_within_events_below(d, r, n),
        plan_accesses_safe(d),
        plans_closed(d),
        plans_have_contracts(d),
        args_ok(d, r.trace.ops[n].plan, r.invocations[r.trace.ops[n].step as int].args),
        op_entry_facts_hold(d, r, w),
        0 <= si < w < n < r.trace.ops.len(),
        r.trace.ops[si].step == r.trace.ops[n].step,
        r.trace.ops[si].plan == r.trace.ops[n].plan,
        r.trace.ops[w].step == r.trace.ops[n].step,
        ({
            let o = r.trace.ops[n];
            let q = o.plan;
            let args = r.invocations[o.step as int].args;
            let a = contract_of(d, q, o.unit as int).events[o.local as int].int_pre[f];
            let s = IntFactSource::Post(r.trace.ops[si].unit, r.trace.ops[si].local, g as nat);
            &&& 0 <= f < contract_of(d, q, o.unit as int).events[o.local as int].int_pre.len()
            &&& 0 <= g < contract_of(
                d,
                q,
                r.trace.ops[si].unit as int,
            ).events[r.trace.ops[si].local as int].int_post.len()
            &&& contract_of(
                d,
                q,
                r.trace.ops[si].unit as int,
            ).events[r.trace.ops[si].local as int].int_post[g] == a
            &&& plan_hb(
                d,
                q,
                r.trace.ops[si].unit as int,
                r.trace.ops[si].local as int,
                o.unit as int,
                o.local as int,
            )
            &&& no_writer_between(d, q, args, o.unit as int, o.local as int, a, s)
        }),
    ensures
        ({
            let o = r.trace.ops[n];
            let args = r.invocations[o.step as int].args;
            let a = contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre[f];
            r.trace.ops[w].event.stores.disjoint(footprint(r.trace.ops[si].event.m1, args, a))
                || r.trace.ops[w].event.stores.disjoint(footprint(o.event.m0, args, a))
        }),
{
    let o = r.trace.ops[n];
    let ow = r.trace.ops[w];
    let osi = r.trace.ops[si];
    let k = o.step as int;
    let q = o.plan;
    let args = r.invocations[k].args;
    let ae_n = contract_of(d, q, o.unit as int).events[o.local as int];
    let a = ae_n.int_pre[f];
    let (uw, jw) = (ow.unit as int, ow.local as int);
    let (u2, j2) = (osi.unit as int, osi.local as int);
    assert(device_trace_ops_wf(d, r.trace));
    assert(op_in_plan(d, r.trace.ops[w]));
    assert(op_in_plan(d, r.trace.ops[n]));
    assert(ow.plan == q);
    let ae_w = contract_of(d, q, uw).events[jw];
    // The writer's own int_pre (same invocation, before op n) and its physical contract.
    reveal(ops_within_events_below);
    assert(ints_hold(ae_w.int_pre, ow.event.m0, args));
    assert(op_event_ok(d, r, w));
    lemma_op_partial(d, r, w);
    assert(event_partial_ok(ae_w, args, ow.event));
    assert(ow.event.stores.subset_of(views_write_bytes(ow.event.m0, args, ae_w.writes)));
    if plan_hb(d, q, uw, jw, o.unit as int, o.local as int) {
        if uw == u2 && jw == j2 {
            lemma_same_event_same_op(d, r, w, si);
        } else if plan_hb(d, q, uw, jw, u2, j2) {
            lemma_plan_hb_edge(d, r, w, si);
        } else {
            let s = IntFactSource::Post(osi.unit, osi.local, g as nat);
            assert(plan_event(d, q, uw, jw));
            assert(may_run_between(d, q, uw, jw, o.unit as int, o.local as int, s));
            assert(writes_disjoint_from_fact(ae_w, args, a));
            assert(views_write_bytes(ow.event.m0, args, ae_w.writes).disjoint(
                footprint(osi.event.m1, args, a),
            ));
        }
    } else if plan_hb(d, q, o.unit as int, o.local as int, uw, jw) {
        lemma_plan_hb_edge(d, r, n, w);
    } else if uw == o.unit && jw == o.local {
        lemma_same_event_same_op(d, r, w, n);
    } else {
        assert(plan_unordered(d, q, uw, jw, o.unit as int, o.local as int));
        lemma_unordered_spare_index_words(
            d,
            q,
            args,
            uw,
            jw,
            o.unit as int,
            o.local as int,
            ow.event.m0,
            osi.event.m1,
        );
        lemma_fp_in_asserts(osi.event.m1, args, ae_n.int_pre, f);
        assert(footprint(osi.event.m1, args, a).subset_of(pre_tables(osi.event.m1, args, ae_n)));
    }
}

/// Ownership for the pairs of ops below `n` (what [`lemma_tl_post`] reads of ownership against the
/// source).
#[verifier::opaque]
pub open spec fn unordered_invocations_disjoint_below(d: Deployment, r: Run, n: int) -> bool {
    forall|i: int, i2: int|
        0 <= i < n && 0 <= i2 < n && #[trigger] unordered(d, r, i, i2) ==> op_writes(
            d,
            r,
            i,
        ).disjoint(op_consults(d, r, i2))
}

/// No op below `n` that happens-before leaves unordered with op `n` stores in op `n`'s `int_pre`
/// footprint at its start memory (what [`lemma_tl_post`] reads of ownership against op `n`).
#[verifier::opaque]
pub open spec fn pre_fp_apart(d: Deployment, r: Run, n: int) -> bool {
    let o = r.trace.ops[n];
    forall|w: int|
        0 <= w < n && #[trigger] unordered(d, r, w, n) ==> op_writes(d, r, w).disjoint(
            asserts_footprint(
                o.event.m0,
                r.invocations[o.step as int].args,
                contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre,
            ),
        )
}

/// `unordered_invocations_disjoint` gives both at every `n`.
pub proof fn lemma_own_gives_post(d: Deployment, r: Run, n: int)
    requires
        unordered_invocations_disjoint(d, r),
        0 <= n < r.trace.ops.len(),
    ensures
        unordered_invocations_disjoint_below(d, r, n),
        pre_fp_apart(d, r, n),
{
    reveal(unordered_invocations_disjoint_below);
    reveal(pre_fp_apart);
    let o = r.trace.ops[n];
    assert forall|w: int| 0 <= w < n && #[trigger] unordered(d, r, w, n) implies op_writes(
        d,
        r,
        w,
    ).disjoint(
        asserts_footprint(
            o.event.m0,
            r.invocations[o.step as int].args,
            contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre,
        ),
    ) by {
        assert(op_writes(d, r, w).disjoint(op_consults(d, r, n)));
    }
}

/// A writer of another invocation between the source and op `n`: if it happens before op `n` it is
/// from an earlier invocation and unordered with the source, so it misses the source's int_post
/// footprint (unordered_invocations_disjoint against the source); otherwise it is unordered with op
/// `n` and misses op `n`'s int_pre footprint (unordered_invocations_disjoint against op `n`).
#[verifier::spinoff_prover]
pub proof fn lemma_tl_post_writer_other(
    d: Deployment,
    r: Run,
    n: int,
    f: int,
    si: int,
    g: int,
    w: int,
)
    requires
        device_trace_linearizes_hb(d, r),
        device_trace_ops_wf(d, r.trace),
        fences_forward(r),
        plans_forward(d),
        unordered_invocations_disjoint_below(d, r, n),
        pre_fp_apart(d, r, n),
        0 <= si < w < n < r.trace.ops.len(),
        r.trace.ops[si].step == r.trace.ops[n].step,
        r.trace.ops[si].plan == r.trace.ops[n].plan,
        r.trace.ops[w].step != r.trace.ops[n].step,
        ({
            let o = r.trace.ops[n];
            let q = o.plan;
            let a = contract_of(d, q, o.unit as int).events[o.local as int].int_pre[f];
            &&& 0 <= f < contract_of(d, q, o.unit as int).events[o.local as int].int_pre.len()
            &&& 0 <= g < contract_of(
                d,
                q,
                r.trace.ops[si].unit as int,
            ).events[r.trace.ops[si].local as int].int_post.len()
            &&& contract_of(
                d,
                q,
                r.trace.ops[si].unit as int,
            ).events[r.trace.ops[si].local as int].int_post[g] == a
        }),
    ensures
        ({
            let o = r.trace.ops[n];
            let args = r.invocations[o.step as int].args;
            let a = contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre[f];
            r.trace.ops[w].event.stores.disjoint(footprint(r.trace.ops[si].event.m1, args, a))
                || r.trace.ops[w].event.stores.disjoint(footprint(o.event.m0, args, a))
        }),
{
    let o = r.trace.ops[n];
    let ow = r.trace.ops[w];
    let osi = r.trace.ops[si];
    let k = o.step as int;
    let q = o.plan;
    let args = r.invocations[k].args;
    let ae_n = contract_of(d, q, o.unit as int).events[o.local as int];
    let a = ae_n.int_pre[f];
    if hb(d, run_fences(r), r.trace, n, w) {
        super::holds::lemma_hb_forward(d, r, n, w);
    } else if hb(d, run_fences(r), r.trace, w, n) {
        lemma_hb_submission(d, r, w, n);
        if hb(d, run_fences(r), r.trace, si, w) {
            lemma_hb_submission(d, r, si, w);
        }
        if hb(d, run_fences(r), r.trace, w, si) {
            super::holds::lemma_hb_forward(d, r, w, si);
        }
        assert(unordered(d, r, w, si));
        reveal(unordered_invocations_disjoint_below);
        assert(op_writes(d, r, w).disjoint(op_consults(d, r, si)));
        let ae_si = contract_of(d, osi.plan, osi.unit as int).events[osi.local as int];
        lemma_fp_in_asserts(osi.event.m1, args, ae_si.int_post, g);
        assert(asserts_footprint(osi.event.m1, args, ae_si.int_post).subset_of(
            op_consults(d, r, si),
        ));
    } else {
        assert(unordered(d, r, w, n));
        reveal(pre_fp_apart);
        assert(op_writes(d, r, w).disjoint(asserts_footprint(o.event.m0, args, ae_n.int_pre)));
        lemma_fp_in_asserts(o.event.m0, args, ae_n.int_pre, f);
    }
}

/// Every writer between a post source and its consumer misses the fact's guard bytes, and its
/// footprint at the source's exit or at the consumer's entry (the trace frame's premise), from the
/// two classification lemmas.
#[verifier::spinoff_prover]
pub proof fn lemma_tl_post_writers(d: Deployment, r: Run, n: int, f: int, si: int, g: int)
    requires
        tl_ctx(d, r),
        unordered_invocations_disjoint_below(d, r, n),
        pre_fp_apart(d, r, n),
        ops_within_events_below(d, r, n),
        args_ok(d, r.trace.ops[n].plan, r.invocations[r.trace.ops[n].step as int].args),
        0 <= si < n < r.trace.ops.len(),
        r.trace.ops[si].step == r.trace.ops[n].step,
        r.trace.ops[si].plan == r.trace.ops[n].plan,
        forall|w: int|
            si + 1 <= w < n && #[trigger] r.trace.ops[w].step == r.trace.ops[n].step
                ==> op_entry_facts_hold(d, r, w),
        ({
            let o = r.trace.ops[n];
            let q = o.plan;
            let args = r.invocations[o.step as int].args;
            let a = contract_of(d, q, o.unit as int).events[o.local as int].int_pre[f];
            let s = IntFactSource::Post(r.trace.ops[si].unit, r.trace.ops[si].local, g as nat);
            &&& 0 <= f < contract_of(d, q, o.unit as int).events[o.local as int].int_pre.len()
            &&& 0 <= g < contract_of(
                d,
                q,
                r.trace.ops[si].unit as int,
            ).events[r.trace.ops[si].local as int].int_post.len()
            &&& contract_of(
                d,
                q,
                r.trace.ops[si].unit as int,
            ).events[r.trace.ops[si].local as int].int_post[g] == a
            &&& plan_hb(
                d,
                q,
                r.trace.ops[si].unit as int,
                r.trace.ops[si].local as int,
                o.unit as int,
                o.local as int,
            )
            &&& no_writer_between(d, q, args, o.unit as int, o.local as int, a, s)
        }),
    ensures
        ({
            let o = r.trace.ops[n];
            let args = r.invocations[o.step as int].args;
            let a = contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre[f];
            forall|w: int|
                si + 1 <= w < n ==> (#[trigger] r.trace.ops[w]).event.stores.disjoint(
                    guard_bytes(args, a),
                ) && (r.trace.ops[w].event.stores.disjoint(
                    footprint(r.trace.ops[si + 1].event.m0, args, a),
                ) || r.trace.ops[w].event.stores.disjoint(footprint(o.event.m0, args, a)))
        }),
{
    reveal(tl_ctx);
    let o = r.trace.ops[n];
    let args = r.invocations[o.step as int].args;
    let a = contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre[f];
    let t1 = si + 1;
    assert(r.trace.ops[si].event.m1 == r.trace.ops[t1].event.m0);
    assert forall|w: int| t1 <= w < n implies (#[trigger] r.trace.ops[w]).event.stores.disjoint(
        guard_bytes(args, a),
    ) && (r.trace.ops[w].event.stores.disjoint(footprint(r.trace.ops[t1].event.m0, args, a))
        || r.trace.ops[w].event.stores.disjoint(footprint(o.event.m0, args, a))) by {
        if r.trace.ops[w].step == r.trace.ops[n].step {
            lemma_tl_post_writer_same(d, r, n, f, si, g, w);
        } else {
            lemma_tl_post_writer_other(d, r, n, f, si, g, w);
        }
        lemma_guard_bytes_in_footprint(r.trace.ops[t1].event.m0, args, a);
        lemma_guard_bytes_in_footprint(o.event.m0, args, a);
    }
}

/// The premises the post case passes along. Opaque: each helper reveals what it reads.
#[verifier::opaque]
pub open spec fn tl_ctx(d: Deployment, r: Run) -> bool {
    &&& device_trace_wf(r.trace)
    &&& device_trace_linearizes_hb(d, r)
    &&& device_trace_ops_wf(d, r.trace)
    &&& submission_prefix_rules(d, r)
    &&& complete_or_live(d, r)
    &&& plan_accesses_safe(d)
    &&& plans_closed(d)
    &&& plans_have_contracts(d)
    &&& fences_forward(r)
    &&& plans_forward(d)
}

/// `tl_ctx` gives the trace's well-formedness (for the trace frame).
pub proof fn lemma_tl_ctx_device_trace_wf(d: Deployment, r: Run)
    requires
        tl_ctx(d, r),
    ensures
        device_trace_wf(r.trace),
{
    reveal(tl_ctx);
}

/// The trace op running a post source: it exists (`complete_or_live`), it is in op `n`'s
/// invocation, it comes earlier in the trace (its plan edge to op `n` is a direct hb edge), and it
/// finished if it states an exit fact.
pub proof fn lemma_tl_post_source(d: Deployment, r: Run, n: int, u2: nat, j2: nat) -> (si: int)
    requires
        tl_ctx(d, r),
        0 <= n < r.trace.ops.len(),
        invocation_shape_ok(d, r.invocations[r.trace.ops[n].step as int]),
        invocation_args_ok(d, r.invocations[r.trace.ops[n].step as int]),
        plan_event(d, r.trace.ops[n].plan, u2 as int, j2 as int),
        plan_hb(
            d,
            r.trace.ops[n].plan,
            u2 as int,
            j2 as int,
            r.trace.ops[n].unit as int,
            r.trace.ops[n].local as int,
        ),
    ensures
        0 <= si < n,
        r.trace.ops[si].step == r.trace.ops[n].step,
        r.trace.ops[si].plan == r.trace.ops[n].plan,
        r.trace.ops[si].unit == u2,
        r.trace.ops[si].local == j2,
        r.trace.ops[n].step < r.invocations.len(),
        r.trace.ops[n].plan == r.invocations[r.trace.ops[n].step as int].plan,
        contract_of(
            d,
            r.trace.ops[si].plan,
            r.trace.ops[si].unit as int,
        ).events[r.trace.ops[si].local as int].int_post.len() > 0 ==> finished(r.trace.ops[si]),
{
    reveal(tl_ctx);
    lemma_ops_name_events(d, r);
    let o = r.trace.ops[n];
    let k = o.step as int;
    assert(o.step < r.invocations.len() && o.plan == r.invocations[k].plan);
    assert((u2 as int) < r.invocations[k].units.len());
    assert((j2 as int) < r.invocations[k].units[u2 as int].events.len());
    let e1 = EventRef { step: k as nat, unit: u2, local: j2 };
    reveal(complete_or_live);
    let si = if invocations_complete(d, r, r.invocations.len() - 1) {
        let i = lemma_op_at(d, r, k, u2 as int, j2 as int);
        lemma_invocations_complete(d, r, r.invocations.len() - 1);
        assert(r.trace.ops[i].step <= r.invocations.len() - 1);
        i
    } else {
        assert(op_in_plan(d, r.trace.ops[n]));
        assert(plan_edge(d, r, e1, op_ref(r.trace.ops[n]))) by {
            assert(is_event(d, r, e1));
            assert(is_event(d, r, op_ref(r.trace.ops[n])));
        }
        let i = lemma_plan_edge_ran(d, r, e1, n);
        lemma_ops_name_events(d, r);
        let x = choose|x: DeviceId|
            parts(d, r, e1).contains(x) && !r.trace.ops[i].unfinished.contains(x);
        if event_of(d, r, e1).int_post.len() > 0 {
            reveal(live_ok);
            reveal(walk_ctx);
            assert(unfinished_in_parts(d, r));
            lemma_post_op_finished(d, r, i, x);
        }
        i
    };
    assert(r.trace.ops[si].plan == r.invocations[k].plan);
    lemma_plan_hb_edge(d, r, si, n);
    si
}

/// A post source's int_post fact holds right after it (its int_pre, then its physical contract).
pub proof fn lemma_tl_post_at_source(d: Deployment, r: Run, si: int, g: int)
    requires
        tl_ctx(d, r),
        0 <= si < r.trace.ops.len() - 1,
        op_entry_facts_hold(d, r, si),
        ops_within_events_below(d, r, si + 1),
        finished(r.trace.ops[si]),
        ({
            let o = r.trace.ops[si];
            0 <= g < contract_of(d, o.plan, o.unit as int).events[o.local as int].int_post.len()
        }),
    ensures
        ({
            let o = r.trace.ops[si];
            let b = contract_of(d, o.plan, o.unit as int).events[o.local as int].int_post[g];
            !(b is Stores) && holds(
                no_codecs(),
                r.trace.ops[si + 1].event.m0,
                r.invocations[o.step as int].args,
                IMap::empty(),
                b,
                IMap::empty(),
            )
        }),
{
    reveal(tl_ctx);
    reveal(ops_within_events_below);
    let o = r.trace.ops[si];
    let ae = contract_of(d, o.plan, o.unit as int).events[o.local as int];
    assert(op_event_ok(d, r, si));
    lemma_op_event_full(d, r, si);
    assert(event_ok(ae, r.invocations[o.step as int].args, o.event));
    assert(ints_hold(ae.int_post, o.event.m1, r.invocations[o.step as int].args));
    assert(o.event.m1 == r.trace.ops[si + 1].event.m0);
}

/// **A post-sourced fact holds at its consumer's trace memory.**
#[verifier::spinoff_prover]
pub proof fn lemma_tl_post(d: Deployment, r: Run, n: int, f: int, u2: nat, j2: nat, g: nat)
    requires
        tl_ctx(d, r),
        unordered_invocations_disjoint_below(d, r, n),
        pre_fp_apart(d, r, n),
        ops_within_events_below(d, r, n),
        0 <= n < r.trace.ops.len(),
        invocation_shape_ok(d, r.invocations[r.trace.ops[n].step as int]),
        invocation_args_ok(d, r.invocations[r.trace.ops[n].step as int]),
        forall|i: int|
            0 <= i < n && r.trace.ops[i].step == r.trace.ops[n].step
                ==> #[trigger] op_entry_facts_hold(d, r, i),
        ({
            let o = r.trace.ops[n];
            let q = o.plan;
            let args = r.invocations[o.step as int].args;
            let a = contract_of(d, q, o.unit as int).events[o.local as int].int_pre[f];
            &&& 0 <= f < contract_of(d, q, o.unit as int).events[o.local as int].int_pre.len()
            &&& int_fact_source_valid(
                d,
                q,
                o.unit as int,
                o.local as int,
                a,
                IntFactSource::Post(u2, j2, g),
            )
            &&& no_writer_between(
                d,
                q,
                args,
                o.unit as int,
                o.local as int,
                a,
                IntFactSource::Post(u2, j2, g),
            )
        }),
    ensures
        ({
            let o = r.trace.ops[n];
            let a = contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre[f];
            !(a is Stores) && holds(
                no_codecs(),
                o.event.m0,
                r.invocations[o.step as int].args,
                IMap::empty(),
                a,
                IMap::empty(),
            )
        }),
{
    let o = r.trace.ops[n];
    let k = o.step as int;
    let q = o.plan;
    let args = r.invocations[k].args;
    let ae_n = contract_of(d, q, o.unit as int).events[o.local as int];
    let a = ae_n.int_pre[f];
    let si = lemma_tl_post_source(d, r, n, u2, j2);
    assert(op_entry_facts_hold(d, r, si));
    lemma_ops_within_events_below_smaller(d, r, si + 1, n);
    lemma_tl_post_at_source(d, r, si, g as int);
    let t1 = si + 1;
    assert(args_ok(d, q, args));
    assert forall|w: int|
        t1 <= w < n && #[trigger] r.trace.ops[w].step
            == r.trace.ops[n].step implies op_entry_facts_hold(d, r, w) by {}
    lemma_tl_post_writers(d, r, n, f, si, g as int);
    lemma_tl_ctx_device_trace_wf(d, r);
    lemma_physical_safety_device_trace_frame(r, args, a, t1, n);
}

/// One fact of op `n`'s integer precondition holds at its trace memory: its source
/// (`int_facts_sourced`) is an earlier event's int_post ([`lemma_tl_post`]), an entry fact
/// (`lemma_entry_fact_case`), or the arguments alone (`args_fact`, at the op's invocation
/// arguments, which `args_ok` admits).
#[verifier::spinoff_prover]
pub proof fn lemma_tl_fact(d: Deployment, r: Run, n: int, f: int)
    requires
        physical_safety_premises(d, r),
        earlier_ops_met_entry_facts(d, r, n),
        0 <= n < r.trace.ops.len(),
        device_trace_wf(r.trace),
        device_trace_linearizes_hb(d, r),
        device_trace_ops_wf(d, r.trace),
        device_trace_submits_ok(d, r),
        ops_event_ok(d, r),
        plan_accesses_safe(d),
        plans_closed(d),
        plans_have_contracts(d),
        fences_forward(r),
        plans_forward(d),
        unordered_invocations_disjoint(d, r),
        int_facts_sourced(d),
        invocation_shape_ok(d, r.invocations[r.trace.ops[n].step as int]),
        invocation_args_ok(d, r.invocations[r.trace.ops[n].step as int]),
        args_ok(d, r.trace.ops[n].plan, r.invocations[r.trace.ops[n].step as int].args),
        r.trace.ops[n].plan < d.plans.len(),
        plan_event(d, r.trace.ops[n].plan, r.trace.ops[n].unit as int, r.trace.ops[n].local as int),
        0 <= f < contract_of(
            d,
            r.trace.ops[n].plan,
            r.trace.ops[n].unit as int,
        ).events[r.trace.ops[n].local as int].int_pre.len(),
    ensures
        ({
            let o = r.trace.ops[n];
            let a = contract_of(d, o.plan, o.unit as int).events[o.local as int].int_pre[f];
            !(a is Stores) && holds(
                no_codecs(),
                o.event.m0,
                r.invocations[o.step as int].args,
                IMap::empty(),
                a,
                IMap::empty(),
            )
        }),
{
    let o = r.trace.ops[n];
    let q = o.plan;
    let args = r.invocations[o.step as int].args;
    let a = contract_of(d, q, o.unit as int).events[o.local as int].int_pre[f];
    assert(int_fact_sourced(d, q, args, o.unit as int, o.local as int, f));
    let s = choose|s: IntFactSource| #[trigger]
        int_fact_source_valid(d, q, o.unit as int, o.local as int, a, s) && no_writer_between(
            d,
            q,
            args,
            o.unit as int,
            o.local as int,
            a,
            s,
        );
    assert(forall|i: int|
        0 <= i < n && r.trace.ops[i].step == r.trace.ops[n].step ==> #[trigger] op_entry_facts_hold(
            d,
            r,
            i,
        ));
    match s {
        IntFactSource::Post(u2, j2, g) => {
            reveal(tl_ctx);
            reveal(complete_or_live);
            lemma_own_gives_post(d, r, n);
            lemma_ops_within_events_below(d, r, n);
            lemma_tl_post(d, r, n, f, u2, j2, g);
        },
        IntFactSource::Entry(x) => {
            lemma_entry_fact_case(d, r, n, f, x);
        },
        IntFactSource::Args => {
            reveal(args_fact);
            assert(holds(no_codecs(), o.event.m0, args, IMap::empty(), a, IMap::empty()));
        },
    }
}

/// **The step**: every fact of op `n`'s integer precondition holds at its trace memory
/// ([`lemma_tl_fact`]).
#[verifier::spinoff_prover]
pub proof fn lemma_tl_step(d: Deployment, r: Run, n: int)
    requires
        physical_safety_premises(d, r),
        earlier_ops_met_entry_facts(d, r, n),
        0 <= n < r.trace.ops.len(),
    ensures
        op_entry_facts_hold(d, r, n),
{
    let o = r.trace.ops[n];
    let k = o.step as int;
    let q = o.plan;
    let args = r.invocations[k].args;
    let ae = contract_of(d, q, o.unit as int).events[o.local as int];
    lemma_physical_safety_premise_parts(d, r, n);
    assert forall|f: int| 0 <= f < ae.int_pre.len() implies !(#[trigger] ae.int_pre[f] is Stores)
        && holds(no_codecs(), o.event.m0, args, IMap::empty(), ae.int_pre[f], IMap::empty()) by {
        lemma_tl_fact(d, r, n, f);
    }
}

/// What the step reads of `physical_safety_premises` at op `n`.
pub proof fn lemma_physical_safety_premise_parts(d: Deployment, r: Run, n: int)
    requires
        physical_safety_premises(d, r),
        0 <= n < r.trace.ops.len(),
    ensures
        device_trace_wf(r.trace),
        device_trace_linearizes_hb(d, r),
        device_trace_ops_wf(d, r.trace),
        device_trace_submits_ok(d, r),
        ops_event_ok(d, r),
        plan_accesses_safe(d),
        plans_closed(d),
        plans_have_contracts(d),
        fences_forward(r),
        plans_forward(d),
        unordered_invocations_disjoint(d, r),
        int_facts_sourced(d),
        invocation_shape_ok(d, r.invocations[r.trace.ops[n].step as int]),
        invocation_args_ok(d, r.invocations[r.trace.ops[n].step as int]),
        args_ok(d, r.trace.ops[n].plan, r.invocations[r.trace.ops[n].step as int].args),
        r.trace.ops[n].plan < d.plans.len(),
        plan_event(d, r.trace.ops[n].plan, r.trace.ops[n].unit as int, r.trace.ops[n].local as int),
{
    reveal(physical_safety_premises);
    lemma_ops_name_events(d, r);
    let o = r.trace.ops[n];
    let k = o.step as int;
    assert(device_trace_ok(d, r));
    assert(device_trace_ops_wf(d, r.trace));
    assert(op_in_plan(d, r.trace.ops[n]));
    assert(o.step < r.invocations.len() && o.plan == r.invocations[k].plan);
    assert(run_wf(d, r));
    assert(invocations_ok(d, r));
    assert(invocation_shape_ok(d, r.invocations[k]));
    assert(invocations_args_ok(d, r));
    assert(invocation_args_ok(d, r.invocations[k]));
    assert(seal_physical(d));
    assert(reaching_defs_ok(d));
}

} // verus!
