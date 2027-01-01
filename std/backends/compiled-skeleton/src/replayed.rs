//! **An invocation's own memories have the bytes that its ops saw** (`lemma_events_replay`),
//! wherever the op's contract looks. The invocations of a run are the trace replayed in the order
//! of the plans; the trace is in the order in which the calls began. Two calls that touch one byte
//! stand in one order in both, since nothing races. It holds of a run whose last invocations have
//! not finished too: an event without an op changes nothing.
//!
//! And **what an event did on its own past it does at any memory with the same bytes there**
//! (`lemma_event_moved`).
#[cfg(verus_keep_ghost)]
use coral_backend_compiled_model::history::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::emissions_explained::loads_agree::{
    lemma_op_index, lemma_perm_len, lemma_run_refs, op_index, recorded_event_of, ref_valid,
    run_refs, sorted_refs,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::{lemma_event_at_device_trace, lemma_past_hb};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::theorem_serialization;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The run's invocations are those that were submitted, written over its trace.
#[verifier::opaque]
pub open spec fn written_over(
    d: Deployment,
    r: Run,
    l: Seq<SubmittedInvocation>,
    b: BodyValues,
) -> bool {
    plans_run(d, l) && r.invocations == written(d, l, r.trace, b) && ops_name_events(r)
}

/// The ops of a history name events of the invocations, each its own.
pub proof fn lemma_names_events(d: Deployment, r: Run, h: History)
    requires
        tells(d, r, h),
    ensures
        ops_name_events(r),
{
    reveal(tells);
    reveal(act_named);
    reveal(ops_name_events);
    assert forall|i: int| #![trigger r.trace.ops[i]] 0 <= i < r.trace.ops.len() implies {
        let o = r.trace.ops[i];
        &&& o.step < r.invocations.len() && o.plan == r.invocations[o.step as int].plan
        &&& o.unit < r.invocations[o.step as int].units.len()
        &&& o.local < r.invocations[o.step as int].units[o.unit as int].events.len()
    } by {
        assert(act_named(d, r, h.acts[i]));
        assert(is_event(d, r, h.acts[i].at));
    }
    assert forall|i: int, i2: int| 0 <= i < i2 < r.trace.ops.len() implies (
    #[trigger] r.trace.ops[i]).step != (#[trigger] r.trace.ops[i2]).step || r.trace.ops[i].unit
        != r.trace.ops[i2].unit || r.trace.ops[i].local != r.trace.ops[i2].local by {
        assert(h.acts[i].at != h.acts[i2].at);
    }
}

/// The trace, each op with all that its contract names on its own past as what it loaded: so two
/// calls that share a byte are in conflict, whichever of them only might have read it.
spec fn widened(d: Deployment, r: Run) -> DeviceTrace {
    DeviceTrace { ops: Seq::new(r.trace.ops.len(), |i: int| wide_op(d, r, i)), ..r.trace }
}

/// Op `i` of it.
spec fn wide_op(d: Deployment, r: Run, i: int) -> DeviceOp {
    let o = r.trace.ops[i];
    DeviceOp {
        event: EventExecution { loads: contract_consults(d, past_run(d, r), i), ..o.event },
        ..o
    }
}

/// Some op of the trace runs `e`.
spec fn has_op_of(r: Run, e: EventRef) -> bool {
    exists|i: int| 0 <= i < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[i]) == e
}

/// The ops of the first `n` of the events `refs`, those that have one, in that order.
spec fn listed(r: Run, refs: Seq<EventRef>, n: nat) -> Seq<nat>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        let before = listed(r, refs, (n - 1) as nat);
        if has_op_of(r, refs[n - 1]) {
            before.push(op_index(r, refs[n - 1]) as nat)
        } else {
            before
        }
    }
}

/// The op that `op_index` finds.
proof fn lemma_found(r: Run, e: EventRef)
    requires
        has_op_of(r, e),
    ensures
        0 <= op_index(r, e) < r.trace.ops.len(),
        op_ref(r.trace.ops[op_index(r, e)]) == e,
{
    lemma_op_index(r, e);
}

/// What the list has: ops of the events, by rising names, and one for each event that has one.
proof fn lemma_listed(r: Run, refs: Seq<EventRef>, n: nat)
    requires
        sorted_refs(refs),
        n <= refs.len(),
    ensures
        forall|j: int|
            0 <= j < listed(r, refs, n).len() ==> #[trigger] listed(r, refs, n)[j]
                < r.trace.ops.len() && exists|k: int|
                0 <= k < n && #[trigger] refs[k] == op_ref(
                    r.trace.ops[listed(r, refs, n)[j] as int],
                ),
        forall|i: int, j: int|
            0 <= i < j < listed(r, refs, n).len() ==> ref_lt(
                op_ref(r.trace.ops[#[trigger] listed(r, refs, n)[i] as int]),
                op_ref(r.trace.ops[#[trigger] listed(r, refs, n)[j] as int]),
            ),
    decreases n,
{
    if n > 0 {
        let (was, now) = (listed(r, refs, (n - 1) as nat), listed(r, refs, n));
        lemma_listed(r, refs, (n - 1) as nat);
        if has_op_of(r, refs[n - 1]) {
            lemma_found(r, refs[n - 1]);
            assert forall|j: int| 0 <= j < now.len() implies #[trigger] now[j] < r.trace.ops.len()
                && exists|k: int|
                0 <= k < n && #[trigger] refs[k] == op_ref(r.trace.ops[now[j] as int]) by {
                if j < was.len() {
                    assert(now[j] == was[j]);
                    let k = choose|k: int|
                        0 <= k < n - 1 && #[trigger] refs[k] == op_ref(r.trace.ops[was[j] as int]);
                    assert(refs[k] == op_ref(r.trace.ops[now[j] as int]));
                } else {
                    assert(refs[n - 1] == op_ref(r.trace.ops[now[j] as int]));
                }
            }
            assert forall|i: int, j: int| 0 <= i < j < now.len() implies ref_lt(
                op_ref(r.trace.ops[#[trigger] now[i] as int]),
                op_ref(r.trace.ops[#[trigger] now[j] as int]),
            ) by {
                assert(now[i] == was[i]);
                if j < was.len() {
                    assert(now[j] == was[j]);
                } else {
                    let k = choose|k: int|
                        0 <= k < n - 1 && #[trigger] refs[k] == op_ref(r.trace.ops[was[i] as int]);
                    assert(ref_lt(refs[k], refs[n - 1]));
                }
            }
        }
    }
}

/// A shorter list is the beginning of a longer one.
proof fn lemma_listed_front(r: Run, refs: Seq<EventRef>, n: nat, m: nat)
    requires
        n <= m <= refs.len(),
    ensures
        listed(r, refs, n).is_prefix_of(listed(r, refs, m)),
    decreases m,
{
    if n < m {
        lemma_listed_front(r, refs, n, (m - 1) as nat);
        let (a, b, c) = (listed(r, refs, n), listed(r, refs, (m - 1) as nat), listed(r, refs, m));
        assert(b.is_prefix_of(c));
        assert(a =~= c.subrange(0, a.len() as int)) by {
            assert(a =~= b.subrange(0, a.len() as int));
        }
    }
}

/// The place in the list of an op whose event is the `n`-th.
proof fn lemma_place(r: Run, refs: Seq<EventRef>, n: int, i: int)
    requires
        ops_name_events(r),
        0 <= n < refs.len(),
        0 <= i < r.trace.ops.len(),
        op_ref(r.trace.ops[i]) == refs[n],
    ensures
        listed(r, refs, n as nat).len() < listed(r, refs, refs.len()).len(),
        listed(r, refs, refs.len())[listed(r, refs, n as nat).len() as int] == i,
{
    assert(has_op_of(r, refs[n]));
    lemma_found(r, refs[n]);
    let k = op_index(r, refs[n]);
    assert(k == i) by {
        reveal(ops_name_events);
        if i < k {
            assert(r.trace.ops[i].step == r.trace.ops[k].step);
        } else if k < i {
            assert(r.trace.ops[k].step == r.trace.ops[i].step);
        }
    }
    let next = listed(r, refs, (n + 1) as nat);
    lemma_listed_front(r, refs, (n + 1) as nat, refs.len());
    assert(next.last() == i);
}

/// The list is the trace in the order of the plans.
proof fn lemma_serial(d: Deployment, r: Run, refs: Seq<EventRef>)
    requires
        sorted_refs(refs),
        ops_name_events(r),
        forall|i: int|
            0 <= i < r.trace.ops.len() ==> refs.contains(op_ref(#[trigger] r.trace.ops[i])),
    ensures
        serial_perm(widened(d, r), listed(r, refs, refs.len())),
{
    let (p, n, t) = (listed(r, refs, refs.len()), r.trace.ops.len(), widened(d, r));
    lemma_listed(r, refs, refs.len());
    assert(p.no_duplicates()) by {
        assert forall|i: int, j: int| 0 <= i < p.len() && 0 <= j < p.len() && i != j implies p[i]
            != p[j] by {
            if i < j {
                assert(ref_lt(op_ref(r.trace.ops[p[i] as int]), op_ref(r.trace.ops[p[j] as int])));
            } else {
                assert(ref_lt(op_ref(r.trace.ops[p[j] as int]), op_ref(r.trace.ops[p[i] as int])));
            }
        }
    }
    assert forall|v: nat| v < n implies #[trigger] p.contains(v) by {
        let e = op_ref(r.trace.ops[v as int]);
        assert(refs.contains(e));
        let k = choose|k: int| 0 <= k < refs.len() && refs[k] == e;
        lemma_place(r, refs, k, v as int);
    }
    lemma_perm_len(p, n);
    assert forall|j: int| 0 <= j < p.len() - 1 implies op_submitted_before(
        t.ops[(#[trigger] p[j]) as int],
        t.ops[p[j + 1] as int],
    ) by {
        assert(ref_lt(op_ref(r.trace.ops[p[j] as int]), op_ref(r.trace.ops[p[j + 1] as int])));
        assert(t.ops[p[j] as int] == wide_op(d, r, p[j] as int));
        assert(t.ops[p[j + 1] as int] == wide_op(d, r, p[j + 1] as int));
    }
}

/// One op's stores are the same from its event and from the widened one.
proof fn lemma_wide_apply(d: Deployment, r: Run, i: int, m: Mem)
    ensures
        apply(m, r.trace.ops[i].event) == apply(m, wide_op(d, r, i).event),
{
    assert(apply(m, r.trace.ops[i].event).bytes =~= apply(m, wide_op(d, r, i).event).bytes);
}

/// Event `e` of the invocations ends where its op's stores, laid over its start, end; and where it
/// starts if it has no op.
proof fn lemma_event_ends(
    d: Deployment,
    r: Run,
    l: Seq<SubmittedInvocation>,
    b: BodyValues,
    e: EventRef,
)
    requires
        written_over(d, r, l, b),
        ref_valid(r, e),
    ensures
        ({
            let ev = recorded_event_of(r, e);
            ev.m1 == if has_op_of(r, e) {
                apply(ev.m0, wide_op(d, r, op_index(r, e)).event)
            } else {
                ev.m0
            }
        }),
{
    reveal(written_over);
    let ev = recorded_event_of(r, e);
    if has_op_of(r, e) {
        lemma_found(r, e);
        let i = op_index(r, e);
        lemma_ops_once(r);
        lemma_written_replays(d, l, b, r);
        let o = r.trace.ops[i];
        assert(ev == r.invocations[o.step as int].units[o.unit as int].events[o.local as int]);
        assert(op_replayed(r, i)) by {
            reveal(invocations_replay);
        }
        lemma_wide_apply(d, r, i, ev.m0);
    } else {
        lemma_written_shape(d, l, r.trace, b);
        assert forall|i: int| 0 <= i < r.trace.ops.len() implies op_ref(#[trigger] r.trace.ops[i])
            != e by {}
        lemma_written_no_op(d, l, r.trace, b, e);
    }
}

/// The events of the invocations, in their order: each is one, the first starts at the trace's
/// first memory, and each starts where the one before it ends.
proof fn lemma_chain(d: Deployment, r: Run, l: Seq<SubmittedInvocation>, b: BodyValues, n: int)
    requires
        written_over(d, r, l, b),
        0 <= n < run_refs(r, r.invocations.len()).len(),
    ensures
        ({
            let refs = run_refs(r, r.invocations.len());
            &&& ref_valid(r, refs[n])
            &&& n == 0 ==> recorded_event_of(r, refs[n]).m0 == r.trace.mem0
            &&& n > 0 ==> recorded_event_of(r, refs[n - 1]).m1 == recorded_event_of(r, refs[n]).m0
        }),
{
    reveal(written_over);
    lemma_written_shape(d, l, r.trace, b);
    lemma_run_refs(d, r, r.invocations.len());
    let refs = run_refs(r, r.invocations.len());
    if n == 0 {
        assert(refs[0] == EventRef { step: 0, unit: 0, local: 0 });
        assert(invocation_entry(r.invocations[0]) == r.invocations[0].units[0].events[0].m0);
    } else {
        assert(recorded_event_of(r, refs[n - 1]).m1 == recorded_event_of(r, refs[n - 1 + 1]).m0);
    }
}

/// **The `n`-th event of the invocations starts where the ops of the events before it, replayed,
/// end.**
proof fn lemma_starts(d: Deployment, r: Run, l: Seq<SubmittedInvocation>, b: BodyValues, n: nat)
    requires
        written_over(d, r, l, b),
        n < run_refs(r, r.invocations.len()).len(),
    ensures
        ({
            let refs = run_refs(r, r.invocations.len());
            recorded_event_of(r, refs[n as int]).m0 == replay(
                r.trace.mem0,
                permute(widened(d, r).ops, listed(r, refs, refs.len())),
                listed(r, refs, n).len(),
            )
        }),
    decreases n,
{
    let refs = run_refs(r, r.invocations.len());
    lemma_chain(d, r, l, b, n as int);
    if n > 0 {
        let e = refs[n - 1];
        lemma_starts(d, r, l, b, (n - 1) as nat);
        lemma_chain(d, r, l, b, n - 1);
        lemma_event_ends(d, r, l, b, e);
        if has_op_of(r, e) {
            lemma_found(r, e);
            assert(ops_name_events(r)) by {
                reveal(written_over);
            }
            lemma_place(r, refs, n - 1, op_index(r, e));
            assert(listed(r, refs, n).len() == listed(r, refs, (n - 1) as nat).len() + 1);
        }
    }
}

/// The order of two calls takes nothing from what they loaded.
proof fn lemma_wide_order(d: Deployment, r: Run, i: int, i2: int)
    requires
        hb(d, run_fences(r), r.trace, i, i2),
    ensures
        hb(d, run_fences(r), widened(d, r), i, i2),
{
    let (f, t) = (run_fences(r), widened(d, r));
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == i2 && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                f,
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ));
    assert forall|k: int| #![trigger path[k]] 0 <= k < path.len() - 1 implies hb_edge(
        d,
        f,
        t.ops[path[k]],
        t.ops[path[k + 1]],
    ) by {
        assert(0 <= path[k] < r.trace.ops.len() && 0 <= path[k + 1] < r.trace.ops.len());
        assert(hb_edge(d, f, r.trace.ops[path[k]], r.trace.ops[path[k + 1]]));
        assert(t.ops[path[k]] == wide_op(d, r, path[k]));
        assert(t.ops[path[k + 1]] == wide_op(d, r, path[k + 1]));
    }
    assert(path.len() >= 2 && path[0] == i);
}

/// Two ops that share a byte, which one of them stores, are ordered.
proof fn lemma_wide_apart(d: Deployment, r: Run)
    requires
        unordered_ops_apart_before(d, past_run(d, r), r.trace.ops.len() as int),
        forall|i: int|
            0 <= i < r.trace.ops.len() ==> #[trigger] op_writes(d, r, i).subset_of(
                contract_writes(d, past_run(d, r), i),
            ),
        forall|i: int, j: int|
            0 <= j < i < r.trace.ops.len() ==> !#[trigger] hb(d, run_fences(r), r.trace, i, j),
    ensures
        race_free(d, run_fences(r), widened(d, r)),
{
    let (p, t) = (past_run(d, r), widened(d, r));
    assert forall|i: int, i2: int|
        0 <= i < i2 < t.ops.len() && conflict(
            #[trigger] t.ops[i].event,
            #[trigger] t.ops[i2].event,
        ) implies hb(d, run_fences(r), t, i, i2) by {
        assert(t.ops[i] == wide_op(d, r, i) && t.ops[i2] == wide_op(d, r, i2));
        assert(op_writes(d, r, i).subset_of(contract_writes(d, p, i)));
        assert(op_writes(d, r, i2).subset_of(contract_writes(d, p, i2)));
        if !hb(d, run_fences(r), r.trace, i, i2) {
            lemma_past_hb(d, r, i, i2);
            lemma_past_hb(d, r, i2, i);
            assert(ops_unordered(d, p, i, i2) && ops_unordered(d, p, i2, i));
            reveal(unordered_ops_apart_before);
            assert(contract_writes(d, p, i).disjoint(contract_consults(d, p, i2)));
            assert(contract_writes(d, p, i2).disjoint(contract_consults(d, p, i)));
            assert(contract_writes(d, p, i2).subset_of(contract_consults(d, p, i2)));
            assert(false);
        }
        lemma_wide_order(d, r, i, i2);
    }
}

/// **Nothing races in run `r`, and its trace is a whole one**: what the order of the calls gives.
#[verifier::opaque]
pub open spec fn ran_apart(d: Deployment, r: Run) -> bool {
    &&& device_trace_wf(r.trace) && plans_have_contracts(d) && device_trace_ops_wf(d, r.trace)
    &&& hb_forward(d, run_fences(r)) && unordered_ops_apart_before(
        d,
        past_run(d, r),
        r.trace.ops.len() as int,
    )
    &&& forall|i: int|
        0 <= i < r.trace.ops.len() ==> #[trigger] op_writes(d, r, i).subset_of(
            contract_writes(d, past_run(d, r), i),
        )
    &&& forall|i: int, j: int|
        0 <= j < i < r.trace.ops.len() ==> !#[trigger] hb(d, run_fences(r), r.trace, i, j)
}

/// The widened trace is a trace of the plans too.
proof fn lemma_wide_shape(d: Deployment, r: Run)
    requires
        device_trace_wf(r.trace),
        device_trace_ops_wf(d, r.trace),
    ensures
        device_trace_wf(widened(d, r)),
        device_trace_ops_wf(d, widened(d, r)),
{
    let t = widened(d, r);
    assert forall|k: int| 0 <= k < t.ops.len() implies #[trigger] t.ops[k] == wide_op(d, r, k) by {}
    assert forall|k: int| 0 <= k < t.ops.len() - 1 implies #[trigger] t.ops[k].event.m1 == t.ops[k
        + 1].event.m0 by {
        assert(r.trace.ops[k].event.m1 == r.trace.ops[k + 1].event.m0);
    }
    assert forall|k: int| 0 <= k < t.ops.len() implies op_in_plan(d, #[trigger] t.ops[k]) by {
        assert(op_in_plan(d, r.trace.ops[k]));
    }
    assert forall|k: int, k2: int|
        0 <= k < t.ops.len() && 0 <= k2 < t.ops.len() && (#[trigger] t.ops[k]).step == (
        #[trigger] t.ops[k2]).step implies t.ops[k].plan == t.ops[k2].plan by {
        assert(r.trace.ops[k].step == r.trace.ops[k2].step);
    }
}

/// Replayed in the order of the plans, op `j` of that order starts with the bytes that it saw,
/// wherever its contract looks.
proof fn lemma_serialized(d: Deployment, r: Run, refs: Seq<EventRef>, j: int)
    requires
        ran_apart(d, r),
        ops_name_events(r),
        sorted_refs(refs),
        forall|i: int|
            0 <= i < r.trace.ops.len() ==> refs.contains(op_ref(#[trigger] r.trace.ops[i])),
        0 <= j < listed(r, refs, refs.len()).len(),
    ensures
        ({
            let (t, p) = (widened(d, r), listed(r, refs, refs.len()));
            agree_on(
                replay(t.mem0, permute(t.ops, p), j as nat),
                t.ops[p[j] as int].event.m0,
                t.ops[p[j] as int].event.loads,
            )
        }),
{
    lemma_serial(d, r, refs);
    reveal(ran_apart);
    lemma_wide_apart(d, r);
    lemma_wide_shape(d, r);
    theorem_serialization(d, run_fences(r), widened(d, r), listed(r, refs, refs.len()));
}

/// Every op of the run is one of its invocations' events.
proof fn lemma_all_refs(d: Deployment, r: Run, l: Seq<SubmittedInvocation>, b: BodyValues)
    requires
        written_over(d, r, l, b),
    ensures
        ops_name_events(r),
        sorted_refs(run_refs(r, r.invocations.len())),
        forall|i: int|
            0 <= i < r.trace.ops.len() ==> run_refs(r, r.invocations.len()).contains(
                op_ref(#[trigger] r.trace.ops[i]),
            ),
{
    reveal(written_over);
    lemma_written_shape(d, l, r.trace, b);
    lemma_run_refs(d, r, r.invocations.len());
    reveal(ops_name_events);
    assert forall|i: int| 0 <= i < r.trace.ops.len() implies run_refs(
        r,
        r.invocations.len(),
    ).contains(op_ref(#[trigger] r.trace.ops[i])) by {
        assert(ref_valid(r, op_ref(r.trace.ops[i])));
    }
}

/// **The memory that an invocation says its event began with has the bytes that the op saw,
/// wherever the event's contract looks**, for each op of a run in which nothing races.
pub proof fn lemma_events_replay(
    d: Deployment,
    r: Run,
    l: Seq<SubmittedInvocation>,
    b: BodyValues,
    i: int,
)
    requires
        written_over(d, r, l, b),
        ran_apart(d, r),
        0 <= i < r.trace.ops.len(),
    ensures
        agree_on(
            recorded_event_of(r, op_ref(r.trace.ops[i])).m0,
            r.trace.ops[i].event.m0,
            contract_consults(d, past_run(d, r), i),
        ),
{
    let refs = run_refs(r, r.invocations.len());
    lemma_all_refs(d, r, l, b);
    let e = op_ref(r.trace.ops[i]);
    assert(refs.contains(e));
    let n = choose|n: int| 0 <= n < refs.len() && refs[n] == e;
    lemma_place(r, refs, n, i);
    lemma_starts(d, r, l, b, n as nat);
    lemma_serialized(d, r, refs, listed(r, refs, n as nat).len() as int);
    assert(widened(d, r).ops[i] == wide_op(d, r, i));
}

/// **What op `i` did on its own past, it does from any memory `m` that has the same bytes where its
/// contract looks**: its facts hold there, and it keeps to its event.
pub proof fn lemma_event_moved(d: Deployment, r: Run, i: int, m: Mem)
    requires
        0 <= i < r.trace.ops.len(),
        op_entry_facts_hold(d, past_run(d, r), i),
        op_event_ok(d, past_run(d, r), i),
        same_outside(r.trace.ops[i].event.m0, r.trace.ops[i].event.m1, r.trace.ops[i].event.stores),
        agree_on(past_mem(d, r, i), m, contract_consults(d, past_run(d, r), i)),
    ensures
        ({
            let (o, e) = (r.trace.ops[i], ev_of(d, r, i));
            let args = r.invocations[o.step as int].args;
            let ev = EventExecution { m0: m, m1: apply(m, o.event), ..o.event };
            ints_hold(e.int_pre, m, args) && (if finished(o) {
                event_ok(e, args, ev)
            } else {
                event_partial_ok(e, args, ev)
            })
        }),
{
    // A trace of this one op, which starts at its past: so its past is the same, and the trace's
    // memory is `m`.
    let (o, pm) = (r.trace.ops[i], past_mem(d, r, i));
    let ev = EventExecution { m0: m, m1: apply(m, o.event), ..o.event };
    let one = DeviceOp { event: ev, ..o };
    let r1 = Run { trace: DeviceTrace { mem0: pm, ops: seq![one] }, ..r };
    assert(past_mem(d, r1, 0) == pm);
    assert(apply(pm, ev).bytes =~= apply(pm, o.event).bytes);
    assert(past_run(d, r1).trace.ops[0] == past_op(d, r1, 0));
    assert(past_run(d, r).trace.ops[i] == past_op(d, r, i));
    assert(past_op(d, r1, 0) == past_op(d, r, i));
    assert(same_outside(ev.m0, ev.m1, ev.stores));
    lemma_event_at_device_trace(d, r1, 0);
}

} // verus!
