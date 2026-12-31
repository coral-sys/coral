//! **The records are the trace's operations**: each event of a record starts from the memory that
//! the serial run has there (`stand_at`), and does what its operation did.
use super::build::*;
use super::rows::*;
use super::scene::*;
use super::*;
use coral_spec::execution::run::written::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::*;

verus! {

/// Event `e`'s record.
// verus-lint: allow(no-new-open-spec): open in serial/ alone, where units read its body.
pub open(super) spec fn rec(w: Run, e: EventRef) -> EventExecution {
    w.invocations[e.step as int].units[e.unit as int].events[e.local as int]
}

/// What the records' shape gives: units and events there are, and each starts where the one before
/// it ends.
#[verifier::opaque]
pub open spec fn chained(d: Deployment, w: Run) -> bool {
    &&& w.invocations.len() > 0 ==> invocation_entry(w.invocations[0]) == w.trace.mem0
    &&& forall|k: int|
        0 <= k < w.invocations.len() ==> invocation_shape_ok(d, #[trigger] w.invocations[k])
    &&& forall|k: int, u: int|
        0 <= k < w.invocations.len() && 0 <= u < w.invocations[k].units.len() ==> (
        #[trigger] w.invocations[k].units[u]).events.len() >= 1
    &&& forall|k: int|
        0 <= k < w.invocations.len() - 1 ==> invocation_exit(#[trigger] w.invocations[k])
            == invocation_entry(w.invocations[k + 1])
    &&& forall|k: int, u: int|
        0 <= k < w.invocations.len() && 0 <= u < w.invocations[k].units.len() ==> (
        #[trigger] w.invocations[k].units[u]).events.len() == contract_of(
            d,
            w.invocations[k].plan,
            u,
        ).events.len()
}

/// Each op of the trace did what the record says of its event, and an event without an op changed
/// no memory.
#[verifier::opaque]
pub open spec fn replayed(w: Run) -> bool {
    &&& forall|i: int|
        0 <= i < w.trace.ops.len() ==> op_replayed(w, i) && in_range(
            w.invocations,
            op_ref(#[trigger] w.trace.ops[i]),
        )
    &&& forall|e: EventRef| #[trigger]
        in_range(w.invocations, e) && !op_present(w, e) ==> rec(w, e).m1 == rec(w, e).m0
}

/// Records that were written so (`written_so`) have that shape and replay the trace.
pub proof fn lemma_chained(d: Deployment, w: Run)
    requires
        written_so(d, w) && ops_name_events(w),
    ensures
        chained(d, w) && replayed(w),
{
    let (l, bodies) = lemma_written_parts(d, w);
    lemma_written_shape(d, l, w.trace, bodies);
    lemma_ops_once(w);
    lemma_written_replays(d, l, bodies, w);
    assert(chained(d, w)) by {
        reveal(chained);
        assert forall|k: int, u: int|
            0 <= k < w.invocations.len() && 0 <= u < w.invocations[k].units.len() implies (
        #[trigger] w.invocations[k].units[u]).events.len() >= 1 by {
            assert(invocation_shape_ok(d, w.invocations[k]));
            assert(event_chain_ok(w.invocations[k].units[u]));
        }
    }
    reveal(replayed);
    assert forall|i: int| 0 <= i < w.trace.ops.len() implies op_replayed(w, i) && in_range(
        w.invocations,
        op_ref(#[trigger] w.trace.ops[i]),
    ) by {
        reveal(ops_name_events);
        reveal(invocations_replay);
    }
    assert forall|e: EventRef| #[trigger]
        in_range(w.invocations, e) && !op_present(w, e) implies rec(w, e).m1 == rec(w, e).m0 by {
        assert forall|i: int| 0 <= i < w.trace.ops.len() implies op_ref(#[trigger] w.trace.ops[i])
            != e by {
            if op_ref(w.trace.ops[i]) == e {
                assert(op_present(w, e)) by {
                    reveal(op_present);
                }
            }
        }
        lemma_written_no_op(d, l, w.trace, bodies, e);
    }
}

/// `written_so`, opened.
proof fn lemma_written_parts(d: Deployment, w: Run) -> (r: (Seq<SubmittedInvocation>, BodyValues))
    requires
        written_so(d, w),
    ensures
        plans_run(d, r.0) && w.invocations == written(d, r.0, w.trace, r.1),
{
    reveal(written_so);
    let (l, bodies) = choose|l: Seq<SubmittedInvocation>, bodies: BodyValues|
        plans_run(d, l) && w.invocations == #[trigger] written(d, l, w.trace, bodies);
    (l, bodies)
}

/// If `c` comes before event `n` and no event of the order lies between them, `c` is the event
/// right before it.
proof fn lemma_next(es: Seq<EventRef>, n: int, c: EventRef)
    requires
        rising(es) && 0 < n < es.len() && es.contains(c),
        ref_lt(c, es[n]),
        forall|x: EventRef| #[trigger] es.contains(x) && ref_lt(c, x) ==> !ref_lt(x, es[n]),
    ensures
        es[n - 1] == c,
{
    let p = choose|p: int| 0 <= p < es.len() && es[p] == c;
    if n <= p {
        if n < p {
            assert(ref_lt(es[n], es[p]));
        }
    } else if p < n - 1 {
        assert(es.contains(es[n - 1]));
        assert(ref_lt(es[p], es[n - 1]));
        assert(ref_lt(es[n - 1], es[n]));
    }
}

/// The event before `e` in the order.
#[verifier::opaque]
pub open(super) spec fn before(steps: Seq<PlanInvocation>, e: EventRef) -> EventRef {
    if e.local > 0 {
        EventRef { local: (e.local - 1) as nat, ..e }
    } else if e.unit > 0 {
        let u = (e.unit - 1) as nat;
        EventRef {
            step: e.step,
            unit: u,
            local: (steps[e.step as int].units[u as int].events.len() - 1) as nat,
        }
    } else {
        let k = (e.step - 1) as nat;
        let u = (steps[k as int].units.len() - 1) as nat;
        EventRef {
            step: k,
            unit: u,
            local: (steps[k as int].units[u as int].events.len() - 1) as nat,
        }
    }
}

/// Event `c` of the run comes before `e` with no event of the run between them, and `e` starts
/// where it ends.
#[verifier::opaque]
spec fn runs_directly_after(w: Run, c: EventRef, e: EventRef) -> bool {
    &&& in_range(w.invocations, c) && ref_lt(c, e)
    &&& rec(w, e).m0 == rec(w, c).m1
    &&& forall|x: EventRef| #[trigger] in_range(w.invocations, x) && ref_lt(c, x) ==> !ref_lt(x, e)
}

/// The event before `e`, where it is one of `e`'s own unit.
proof fn lemma_before_in_unit(d: Deployment, w: Run, e: EventRef)
    requires
        chained(d, w) && in_range(w.invocations, e) && e.local > 0,
    ensures
        runs_directly_after(w, before(w.invocations, e), e),
{
    reveal(before);
    reveal(runs_directly_after);
    let ev = w.invocations[e.step as int].units[e.unit as int];
    assert(event_chain_ok(ev)) by {
        reveal(chained);
        assert(invocation_shape_ok(d, w.invocations[e.step as int]));
    }
    assert(ev.events[e.local - 1].m1 == ev.events[e.local - 1 + 1].m0);
}

/// The event before `e`, where `e` is the first of its unit and has one before it in its record.
proof fn lemma_before_in_record(d: Deployment, w: Run, e: EventRef)
    requires
        chained(d, w) && in_range(w.invocations, e) && e.local == 0 && e.unit > 0,
    ensures
        runs_directly_after(w, before(w.invocations, e), e),
{
    reveal(before);
    reveal(runs_directly_after);
    let st = w.invocations[e.step as int];
    assert(st.units[e.unit - 1].events.len() >= 1 && exit(st.units[e.unit - 1]) == entry(
        st.units[e.unit as int],
    )) by {
        reveal(chained);
        assert(invocation_shape_ok(d, st));
        assert(exit(st.units[e.unit - 1]) == entry(st.units[e.unit - 1 + 1]));
    }
}

/// The event before `e`, where `e` is the first of its record and has one before it in the run.
proof fn lemma_before_in_run(d: Deployment, w: Run, e: EventRef)
    requires
        chained(d, w) && in_range(w.invocations, e) && e.local == 0 && e.unit == 0 && e.step > 0,
    ensures
        runs_directly_after(w, before(w.invocations, e), e),
{
    reveal(before);
    reveal(runs_directly_after);
    let st = w.invocations[e.step - 1];
    assert(st.units.len() >= 1 && st.units.last().events.len() >= 1 && exit(st.units.last())
        == entry(w.invocations[e.step as int].units[0])) by {
        reveal(chained);
        assert(invocation_shape_ok(d, st));
        assert(st.units[st.units.len() - 1].events.len() >= 1);
        assert(invocation_exit(st) == invocation_entry(w.invocations[e.step - 1 + 1]));
    }
}

/// No event of the run lies between `before(e)` and `e`, and `e` starts from the memory that
/// `before(e)` left.
pub proof fn lemma_before(d: Deployment, w: Run, es: Seq<EventRef>, n: int)
    requires
        chained(d, w) && es == run_events(w.invocations, w.invocations.len()),
        0 < n < es.len(),
    ensures
        es[n - 1] == before(w.invocations, es[n]),
        rec(w, es[n]).m0 == rec(w, es[n - 1]).m1,
{
    lemma_run_events(w.invocations, w.invocations.len());
    let e = es[n];
    assert(es.contains(e) && ref_lt(es[n - 1], e));
    if e.local > 0 {
        lemma_before_in_unit(d, w, e);
    } else if e.unit > 0 {
        lemma_before_in_record(d, w, e);
    } else {
        lemma_before_in_run(d, w, e);
    }
    reveal(runs_directly_after);
    lemma_next(es, n, before(w.invocations, e));
}

/// The first event starts at the first memory.
proof fn lemma_first_event(d: Deployment, w: Run, es: Seq<EventRef>)
    requires
        chained(d, w) && es == run_events(w.invocations, w.invocations.len()) && es.len() > 0,
    ensures
        rec(w, es[0]).m0 == w.trace.mem0,
{
    reveal(chained);
    lemma_run_events(w.invocations, w.invocations.len());
    let e = es[0];
    assert(es.contains(e));
    assert(invocation_shape_ok(d, w.invocations[0]));
    let f = EventRef { step: 0, unit: 0, local: 0 };
    assert(w.invocations[0].units[0].events.len() >= 1);
    assert(in_range(w.invocations, f));
    assert(es.contains(f));
    let p = choose|p: int| 0 <= p < es.len() && es[p] == f;
    if p > 0 {
        assert(ref_lt(es[0], es[p]));
    }
}

/// The two runs have one order of events.
proof fn lemma_same_events(a: Seq<PlanInvocation>, b: Seq<PlanInvocation>, n: nat)
    requires
        n <= a.len() && a.len() == b.len(),
        forall|k: int| 0 <= k < a.len() ==> (#[trigger] a[k]).units.len() == b[k].units.len(),
        forall|k: int, u: int|
            0 <= k < a.len() && 0 <= u < a[k].units.len() ==> (
            #[trigger] a[k].units[u]).events.len() == b[k].units[u].events.len(),
    ensures
        run_events(a, n) == run_events(b, n),
    decreases n,
{
    if n > 0 {
        lemma_same_events(a, b, (n - 1) as nat);
        lemma_same_record(a, b, (n - 1) as nat, a[n - 1].units.len());
        assert(a[n - 1].units.len() == b[n - 1].units.len());
    }
}

proof fn lemma_same_record(a: Seq<PlanInvocation>, b: Seq<PlanInvocation>, k: nat, n: nat)
    requires
        k < a.len() && a.len() == b.len() && n <= a[k as int].units.len(),
        forall|k: int, u: int|
            0 <= k < a.len() && 0 <= u < a[k].units.len() ==> (
            #[trigger] a[k].units[u]).events.len() == b[k].units[u].events.len(),
    ensures
        record_events(a, k, n) == record_events(b, k, n),
    decreases n,
{
    if n > 0 {
        lemma_same_record(a, b, k, (n - 1) as nat);
        assert(a[k as int].units[n - 1].events.len() == b[k as int].units[n - 1].events.len());
    }
}

/// Before event `n` the records' memory is that of the serial run.
pub proof fn lemma_record_stands(c: SerialRunInputs, w: Run, mem0: Mem, n: nat)
    requires
        over(c, w, mem0) && chained(c.d, w) && replayed(w) && n < events_of(c).len(),
    ensures
        rec(w, events_of(c)[n as int]).m0 == stand_at(c, mem0, n),
    decreases n,
{
    let es = events_of(c);
    lemma_over_events(c, w, mem0);
    if n == 0 {
        lemma_first_event(c.d, w, es);
    } else {
        let m = (n - 1) as nat;
        lemma_record_stands(c, w, mem0, m);
        lemma_before(c.d, w, es, n as int);
        lemma_after_event(c, w, mem0, m);
    }
}

/// The run's events are `w`'s, and its trace starts at `mem0`.
pub proof fn lemma_over_events(c: SerialRunInputs, w: Run, mem0: Mem)
    requires
        over(c, w, mem0),
    ensures
        events_of(c) == run_events(w.invocations, w.invocations.len()) && w.trace.mem0 == mem0,
{
    reveal(over);
    assert forall|k: int| 0 <= k < c.r.invocations.len() implies (
    #[trigger] c.r.invocations[k]).units.len() == w.invocations[k].units.len() by {
        assert(w.invocations[k].units.len() == c.r.invocations[k].units.len());
    }
    assert forall|k: int, u: int|
        0 <= k < c.r.invocations.len() && 0 <= u < c.r.invocations[k].units.len() implies (
    #[trigger] c.r.invocations[k].units[u]).events.len()
        == w.invocations[k].units[u].events.len() by {
        assert(w.invocations[k].units[u].events.len() == c.r.invocations[k].units[u].events.len());
    }
    lemma_same_events(c.r.invocations, w.invocations, c.r.invocations.len());
}

/// Event `m` leaves the same memory in the records as in the serial run.
proof fn lemma_after_event(c: SerialRunInputs, w: Run, mem0: Mem, m: nat)
    requires
        over(c, w, mem0) && replayed(w) && m < events_of(c).len(),
        rec(w, events_of(c)[m as int]).m0 == stand_at(c, mem0, m),
    ensures
        rec(w, events_of(c)[m as int]).m1 == stand_at(c, mem0, m + 1),
{
    let (es, pick) = (events_of(c), can_run(c.d, c.r));
    let e = es[m as int];
    lemma_run_events(c.r.invocations, c.r.invocations.len());
    lemma_over_events(c, w, mem0);
    assert(es.contains(e));
    assert(in_range(w.invocations, e)) by {
        lemma_run_events(w.invocations, w.invocations.len());
    }
    lemma_present(c, w, mem0, e);
    lemma_place(es, m as int);
    if pick(e) {
        let i = choose|i: int| 0 <= i < w.trace.ops.len() && #[trigger] op_ref(w.trace.ops[i]) == e;
        assert(op_present(w, e));
        assert(0 <= i < w.trace.ops.len() && op_ref(w.trace.ops[i]) == e) by {
            reveal(op_present);
        }
        let n = lemma_op_at(c, w, mem0, i);
        assert(es[n] == e);
        lemma_place(es, n);
        assert(op_replayed(w, i)) by {
            reveal(replayed);
        }
        let (s, x) = (stand_at(c, mem0, m), effect(c, e));
        assert(apply(s, moved(x, s)).bytes =~= apply(s, x).bytes);
    } else {
        reveal(replayed);
    }
}

/// An event has an operation in the trace exactly if it can run.
pub proof fn lemma_present(c: SerialRunInputs, w: Run, mem0: Mem, e: EventRef)
    requires
        over(c, w, mem0),
    ensures
        can_run(c.d, c.r)(e) <==> op_present(w, e),
{
    reveal(over);
    lemma_does_whole(c);
    theorem_over_device_trace(c.d, c.r, w, does(c), mem0);
}

/// **Each record is what its operation did.**
pub proof fn lemma_records_are_ops(c: SerialRunInputs, w: Run, mem0: Mem)
    requires
        over(c, w, mem0),
    ensures
        forall|i: int| 0 <= i < w.trace.ops.len() ==> #[trigger] rec_is_op(w, i),
{
    assert(written_so(c.d, w) && ops_name_events(w)) by {
        reveal(over);
    }
    lemma_chained(c.d, w);
    assert forall|i: int| 0 <= i < w.trace.ops.len() implies #[trigger] rec_is_op(w, i) by {
        let n = lemma_op_at(c, w, mem0, i);
        lemma_record_stands(c, w, mem0, n as nat);
        assert(op_replayed(w, i)) by {
            reveal(replayed);
        }
        let (s, x) = (stand_at(c, mem0, n as nat), effect(c, events_of(c)[n]));
        assert(apply(s, moved(x, s)).bytes =~= apply(s, x).bytes);
        let (a, b) = (rec(w, op_ref(w.trace.ops[i])), w.trace.ops[i].event);
        assert(a.m0 == b.m0 && a.m1 == b.m1 && a.loads == b.loads && a.stores == b.stores);
    }
}

} // verus!
