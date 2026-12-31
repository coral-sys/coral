//! **Bytes that no op stores into are the same everywhere**: in every invocation's memories and in
//! the memory every op saw, they are the trace's first ones. An invocation's memory and the trace's
//! differ in general (a later invocation's op may stand between two ops of an earlier one), so this
//! is the simple case where they agree: a range that only the host fills, before the run reads it,
//! such as an inbox block or a weight's host buffer. When such memory is used again later, it is
//! enough that no op stored into it up to the read (`source_kept`, `lemma_kept_agree`).
//!
//! `unstored` speaks of every op of the trace, one still running included. That no op stores into a
//! source follows only once every op is known to stay in its contract's bytes, so nothing that
//! helps to prove that may use these lemmas.
#[cfg(verus_keep_ghost)]
use crate::execution::run::written::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, agree_on};
use vstd::prelude::*;

verus! {

/// No op of the trace stores into `s`.
#[verifier::opaque]
pub open spec fn unstored(t: DeviceTrace, s: ISet<Addr>) -> bool {
    forall|i: int, x: Addr|
        0 <= i < t.ops.len() && #[trigger] s.contains(x) ==> !(
        #[trigger] t.ops[i]).event.stores.contains(x)
}

/// No op of an invocation up to `at.0`, and no op before place `at.1` of the trace, stores into
/// `s`. A later op may: memory that was read is used again.
#[verifier::opaque]
pub open spec fn unstored_until(t: DeviceTrace, s: ISet<Addr>, at: (nat, int)) -> bool {
    forall|j: int, x: Addr|
        0 <= j < t.ops.len() && #[trigger] s.contains(x) && (t.ops[j].step <= at.0 || j < at.1)
            ==> !(#[trigger] t.ops[j]).event.stores.contains(x)
}

/// No op stores into `s` before op `i` ran: none of the ops before it in the trace, and none of its
/// invocation or an earlier one.
pub open spec fn source_kept(r: Run, s: ISet<Addr>, i: int) -> bool {
    unstored_until(r.trace, s, (r.trace.ops[i].step, i))
}

/// Bytes that no op of the trace stores into are not stored into up to any point.
proof fn lemma_unstored_until(t: DeviceTrace, s: ISet<Addr>, at: (nat, int))
    requires
        unstored(t, s),
    ensures
        unstored_until(t, s, at),
{
    reveal(unstored);
    reveal(unstored_until);
}

proof fn lemma_agree_trans(a: Mem, b: Mem, c: Mem, s: ISet<Addr>)
    requires
        agree_on(a, b, s),
        agree_on(b, c, s),
    ensures
        agree_on(a, c, s),
{
}

/// The invocation's event `e`, by name.
spec fn event_at(w: Seq<PlanInvocation>, e: EventRef) -> EventExecution {
    w[e.step as int].units[e.unit as int].events[e.local as int]
}

/// Occurrence `e` is an event of the invocations.
spec fn in_written(w: Seq<PlanInvocation>, e: EventRef) -> bool {
    &&& e.step < w.len()
    &&& e.unit < w[e.step as int].units.len()
    &&& e.local < w[e.step as int].units[e.unit as int].events.len()
}

/// One event changes nothing in `s`.
proof fn lemma_event_keeps(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    s: ISet<Addr>,
    at: (nat, int),
    e: EventRef,
)
    requires
        plans_run(d, l),
        unstored_until(t, s, at),
        e.step <= at.0,
        in_written(written(d, l, t, bodies), e),
    ensures
        agree_on(
            event_at(written(d, l, t, bodies), e).m0,
            event_at(written(d, l, t, bodies), e).m1,
            s,
        ),
{
    reveal(coral_spec::execution::run::written::event_from);
    reveal(coral_spec::execution::run::written::op_at);
    lemma_written_shape(d, l, t, bodies);
    lemma_event_at(d, l, t, bodies, e);
    lemma_last_op(t.ops, e);
    reveal(unstored_until);
}

/// From a unit's start to the start of its event `e`.
proof fn lemma_unit_keeps(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    s: ISet<Addr>,
    at: (nat, int),
    e: EventRef,
)
    requires
        plans_run(d, l),
        unstored_until(t, s, at),
        e.step <= at.0,
        in_written(written(d, l, t, bodies), e),
    ensures
        agree_on(
            entry(written(d, l, t, bodies)[e.step as int].units[e.unit as int]),
            event_at(written(d, l, t, bodies), e).m0,
            s,
        ),
    decreases e.local,
{
    if e.local > 0 {
        let w = written(d, l, t, bodies);
        let b = EventRef { local: (e.local - 1) as nat, ..e };
        lemma_unit_keeps(d, l, t, bodies, s, at, b);
        lemma_event_keeps(d, l, t, bodies, s, at, b);
        lemma_written_shape(d, l, t, bodies);
        let un = w[e.step as int].units[e.unit as int];
        assert(invocation_shape_ok(d, w[e.step as int]));
        assert(event_chain_ok(un));
        assert(un.events[b.local as int].m1 == un.events[b.local as int + 1].m0);
        lemma_agree_trans(entry(un), event_at(w, b).m0, event_at(w, b).m1, s);
    }
}

/// Unit `ku.1` of invocation `ku.0`: its events are a chain, and it starts where the unit before it
/// ends, or where the invocation starts.
proof fn lemma_unit_at(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    ku: (nat, nat),
)
    requires
        plans_run(d, l),
        ku.0 < l.len(),
        ku.1 < written(d, l, t, bodies)[ku.0 as int].units.len(),
    ensures
        written(d, l, t, bodies)[ku.0 as int].units[ku.1 as int].events.len() >= 1,
        ku.1 == 0 ==> entry(written(d, l, t, bodies)[ku.0 as int].units[ku.1 as int])
            == invocation_entry(written(d, l, t, bodies)[ku.0 as int]),
        ku.1 > 0 ==> entry(written(d, l, t, bodies)[ku.0 as int].units[ku.1 as int]) == exit(
            written(d, l, t, bodies)[ku.0 as int].units[ku.1 - 1],
        ),
{
    lemma_written_shape(d, l, t, bodies);
    let st = written(d, l, t, bodies)[ku.0 as int];
    assert(invocation_shape_ok(d, st));
    assert(event_chain_ok(st.units[ku.1 as int]));
    if ku.1 > 0 {
        assert(exit(st.units[ku.1 - 1]) == entry(st.units[ku.1 - 1 + 1]));
    }
}

/// From a unit's start to its end.
proof fn lemma_unit_through(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    s: ISet<Addr>,
    at: (nat, int),
    ku: (nat, nat),
)
    requires
        plans_run(d, l),
        unstored_until(t, s, at),
        ku.0 <= at.0,
        ku.0 < l.len(),
        ku.1 < written(d, l, t, bodies)[ku.0 as int].units.len(),
        written(d, l, t, bodies)[ku.0 as int].units[ku.1 as int].events.len() >= 1,
    ensures
        agree_on(
            entry(written(d, l, t, bodies)[ku.0 as int].units[ku.1 as int]),
            exit(written(d, l, t, bodies)[ku.0 as int].units[ku.1 as int]),
            s,
        ),
{
    let w = written(d, l, t, bodies);
    let un = w[ku.0 as int].units[ku.1 as int];
    let e = EventRef { step: ku.0, unit: ku.1, local: (un.events.len() - 1) as nat };
    assert(w.len() == l.len()) by {
        lemma_written_shape(d, l, t, bodies);
    }
    lemma_unit_keeps(d, l, t, bodies, s, at, e);
    lemma_event_keeps(d, l, t, bodies, s, at, e);
    lemma_agree_trans(entry(un), event_at(w, e).m0, exit(un), s);
}

/// From the start of invocation `ku.0` to the start and the end of its unit `ku.1`.
proof fn lemma_invocation_keeps(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    s: ISet<Addr>,
    at: (nat, int),
    ku: (nat, nat),
)
    requires
        plans_run(d, l),
        unstored_until(t, s, at),
        ku.0 <= at.0,
        ku.0 < l.len(),
        ku.1 < written(d, l, t, bodies)[ku.0 as int].units.len(),
    ensures
        agree_on(
            invocation_entry(written(d, l, t, bodies)[ku.0 as int]),
            entry(written(d, l, t, bodies)[ku.0 as int].units[ku.1 as int]),
            s,
        ),
        agree_on(
            invocation_entry(written(d, l, t, bodies)[ku.0 as int]),
            exit(written(d, l, t, bodies)[ku.0 as int].units[ku.1 as int]),
            s,
        ),
    decreases ku.1,
{
    let st = written(d, l, t, bodies)[ku.0 as int];
    let un = st.units[ku.1 as int];
    lemma_unit_at(d, l, t, bodies, ku);
    if ku.1 > 0 {
        lemma_invocation_keeps(d, l, t, bodies, s, at, (ku.0, (ku.1 - 1) as nat));
    }
    lemma_unit_through(d, l, t, bodies, s, at, ku);
    lemma_agree_trans(invocation_entry(st), entry(un), exit(un), s);
}

/// From the trace's first memory to record `k`'s start.
proof fn lemma_invocations_keep(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    s: ISet<Addr>,
    at: (nat, int),
    k: nat,
)
    requires
        plans_run(d, l),
        unstored_until(t, s, at),
        k <= at.0,
        k < l.len(),
    ensures
        agree_on(t.mem0, invocation_entry(written(d, l, t, bodies)[k as int]), s),
    decreases k,
{
    lemma_written_shape(d, l, t, bodies);
    let w = written(d, l, t, bodies);
    if k > 0 {
        let j = (k - 1) as nat;
        lemma_invocations_keep(d, l, t, bodies, s, at, j);
        assert(invocation_shape_ok(d, w[j as int]));
        lemma_invocation_keeps(d, l, t, bodies, s, at, (j, (w[j as int].units.len() - 1) as nat));
        assert(invocation_exit(w[j as int]) == invocation_entry(w[j as int + 1]));
        lemma_agree_trans(t.mem0, invocation_entry(w[j as int]), invocation_exit(w[j as int]), s);
    }
}

/// At the start and at the end of every event of an invocation up to `at.0`, the invocation's
/// memory agrees on `s` with the trace's first one.
proof fn lemma_written_until(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    s: ISet<Addr>,
    at: (nat, int),
    e: EventRef,
)
    requires
        plans_run(d, l),
        unstored_until(t, s, at),
        e.step <= at.0,
        in_written(written(d, l, t, bodies), e),
    ensures
        agree_on(t.mem0, event_at(written(d, l, t, bodies), e).m0, s),
        agree_on(t.mem0, event_at(written(d, l, t, bodies), e).m1, s),
{
    lemma_written_shape(d, l, t, bodies);
    let w = written(d, l, t, bodies);
    let st = w[e.step as int];
    lemma_invocations_keep(d, l, t, bodies, s, at, e.step);
    lemma_invocation_keeps(d, l, t, bodies, s, at, (e.step, e.unit));
    lemma_unit_keeps(d, l, t, bodies, s, at, e);
    lemma_event_keeps(d, l, t, bodies, s, at, e);
    let un = st.units[e.unit as int];
    lemma_agree_trans(t.mem0, invocation_entry(st), entry(un), s);
    lemma_agree_trans(t.mem0, entry(un), event_at(w, e).m0, s);
    lemma_agree_trans(t.mem0, event_at(w, e).m0, event_at(w, e).m1, s);
}

/// **An invocation's memories keep what no op stores into**: at the start and at the end of every
/// event they agree on `s` with the trace's first memory.
pub proof fn lemma_written_unstored(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    s: ISet<Addr>,
    e: EventRef,
)
    requires
        plans_run(d, l),
        unstored(t, s),
        e.step < l.len(),
        e.unit < written(d, l, t, bodies)[e.step as int].units.len(),
        e.local < written(d, l, t, bodies)[e.step as int].units[e.unit as int].events.len(),
    ensures
        agree_on(
            t.mem0,
            written(d, l, t, bodies)[e.step as int].units[e.unit as int].events[e.local as int].m0,
            s,
        ),
        agree_on(
            t.mem0,
            written(d, l, t, bodies)[e.step as int].units[e.unit as int].events[e.local as int].m1,
            s,
        ),
{
    lemma_written_shape(d, l, t, bodies);
    lemma_unstored_until(t, s, (e.step, 0));
    lemma_written_until(d, l, t, bodies, s, (e.step, 0), e);
}

/// One op leaves the bytes that it does not store into.
proof fn lemma_op_keeps(t: DeviceTrace, s: ISet<Addr>, i: int)
    requires
        device_trace_wf(t),
        0 <= i < t.ops.len(),
        forall|x: Addr| #[trigger] s.contains(x) ==> !t.ops[i].event.stores.contains(x),
    ensures
        agree_on(t.ops[i].event.m0, t.ops[i].event.m1, s),
{
    let v = t.ops[i].event;
    assert(coral_spec::execution::memory::same_outside(v.m0, v.m1, v.stores));
    assert forall|x: Addr| #[trigger] s.contains(x) implies (v.m0.bytes.contains_key(x)
        <==> v.m1.bytes.contains_key(x)) && (v.m0.bytes.contains_key(x) ==> v.m0.bytes[x]
        == v.m1.bytes[x]) by {
        assert(v.stores.complement().contains(x));
    }
}

/// The memory op `i` saw agrees on `s` with the trace's first one, when no op before `i` stores
/// into `s`.
proof fn lemma_device_trace_until(t: DeviceTrace, s: ISet<Addr>, at: (nat, int), i: int)
    requires
        device_trace_wf(t),
        unstored_until(t, s, at),
        0 <= i <= at.1,
        i < t.ops.len(),
    ensures
        agree_on(t.mem0, t.ops[i].event.m0, s),
    decreases i,
{
    if i > 0 {
        lemma_device_trace_until(t, s, at, i - 1);
        assert forall|x: Addr| #[trigger] s.contains(x) implies !t.ops[i - 1].event.stores.contains(
            x,
        ) by {
            reveal(unstored_until);
        }
        lemma_op_keeps(t, s, i - 1);
        assert(t.ops[i - 1].event.m1 == t.ops[i - 1 + 1].event.m0);
        lemma_agree_trans(t.mem0, t.ops[i - 1].event.m0, t.ops[i - 1].event.m1, s);
    }
}

/// **The trace keeps what no op stores into**: the memory every op saw and left agrees on `s` with
/// the first one.
pub proof fn lemma_device_trace_unstored(t: DeviceTrace, s: ISet<Addr>, i: int)
    requires
        device_trace_wf(t),
        unstored(t, s),
        0 <= i < t.ops.len(),
    ensures
        agree_on(t.mem0, t.ops[i].event.m0, s),
        agree_on(t.mem0, t.ops[i].event.m1, s),
{
    lemma_unstored_until(t, s, (0, i));
    lemma_device_trace_until(t, s, (0, i), i);
    assert forall|x: Addr| #[trigger] s.contains(x) implies !t.ops[i].event.stores.contains(x) by {
        reveal(unstored);
    }
    lemma_op_keeps(t, s, i);
    lemma_agree_trans(t.mem0, t.ops[i].event.m0, t.ops[i].event.m1, s);
}

/// **Invocation and trace agree on bytes that nothing stored into before**: op `i`'s event in the
/// invocations starts from the bytes of `s` that the op saw. Later invocations may store into `s`.
pub proof fn lemma_kept_agree(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    bodies: BodyValues,
    r: Run,
    s: ISet<Addr>,
    i: int,
)
    requires
        plans_run(d, l),
        r.invocations == written(d, l, r.trace, bodies),
        device_trace_wf(r.trace),
        0 <= i < r.trace.ops.len(),
        source_kept(r, s, i),
        r.trace.ops[i].step < r.invocations.len(),
        r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len(),
        r.trace.ops[i].local
            < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len(),
    ensures
        agree_on(
            r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events[r.trace.ops[i].local as int].m0,
            r.trace.ops[i].event.m0,
            s,
        ),
{
    lemma_written_shape(d, l, r.trace, bodies);
    let at = (r.trace.ops[i].step, i);
    lemma_written_until(d, l, r.trace, bodies, s, at, op_ref(r.trace.ops[i]));
    lemma_device_trace_until(r.trace, s, at, i);
}

} // verus!
