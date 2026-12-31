//! Proofs about what `coral_spec::execution::run::written` defines, and what only they name.
//!
//! `bodies`: a written unit has the inner values that `bodies` chose for it.
//! `unstored`: bytes that no op stores into are the same in every invocation memory and in every
//! op's.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
pub mod bodies;
pub mod unstored;

use coral_spec::execution::run::written::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Mem;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The definition
/// Trace op `i` is the op of occurrence `e`.
pub closed spec fn op_is(t: DeviceTrace, i: int, e: EventRef) -> bool {
    0 <= i < t.ops.len() && op_ref(t.ops[i]) == e
}

/// `last_op` finds an op of that name, if there is one.
proof fn lemma_last_op(ops: Seq<DeviceOp>, e: EventRef)
    ensures
        last_op(ops, e) matches Some(o) ==> exists|i: int|
            0 <= i < ops.len() && #[trigger] ops[i] == o && op_ref(o) == e,
        last_op(ops, e) is None ==> forall|i: int|
            0 <= i < ops.len() ==> op_ref(#[trigger] ops[i]) != e,
    decreases ops.len(),
{
    reveal(last_op);
    if ops.len() > 0 {
        let b = ops.drop_last();
        lemma_last_op(b, e);
        if op_ref(ops.last()) == e {
            assert(ops[ops.len() - 1] == ops.last());
        } else if last_op(b, e) is Some {
            let i = choose|i: int| 0 <= i < b.len() && #[trigger] b[i] == last_op(b, e)->0;
            assert(ops[i] == b[i]);
        } else {
            assert forall|i: int| 0 <= i < ops.len() implies op_ref(#[trigger] ops[i]) != e by {
                if i < b.len() {
                    assert(ops[i] == b[i]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------- Shape
proof fn lemma_events_from(t: DeviceTrace, k: nat, u: nat, m: Mem, n: nat)
    ensures
        events_from(t, k, u, m, n).len() == n,
        n > 0 ==> events_from(t, k, u, m, n)[0].m0 == m,
        forall|j: int|
            0 <= j < n ==> (#[trigger] events_from(t, k, u, m, n)[j]) == event_from(
                t,
                EventRef { step: k, unit: u, local: j as nat },
                events_from(t, k, u, m, n)[j].m0,
            ),
        forall|j: int|
            0 <= j < n - 1 ==> #[trigger] events_from(t, k, u, m, n)[j].m1 == events_from(
                t,
                k,
                u,
                m,
                n,
            )[j + 1].m0,
    decreases n,
{
    reveal(event_from);
    reveal(events_from);
    if n > 0 {
        lemma_events_from(t, k, u, m, (n - 1) as nat);
        let b = events_from(t, k, u, m, (n - 1) as nat);
        let a = events_from(t, k, u, m, n);
        assert forall|j: int| 0 <= j < n - 1 implies #[trigger] a[j].m1 == a[j + 1].m0 by {
            assert(a[j] == b[j]);
            if j + 1 < n - 1 {
                assert(a[j + 1] == b[j + 1]);
            }
        }
        assert forall|j: int| 0 <= j < n implies (#[trigger] a[j]) == event_from(
            t,
            EventRef { step: k, unit: u, local: j as nat },
            a[j].m0,
        ) by {
            if j < n - 1 {
                assert(a[j] == b[j]);
            }
        }
    }
}

proof fn lemma_units_from(
    d: Deployment,
    t: DeviceTrace,
    bodies: BodyValues,
    k: nat,
    s: SubmittedInvocation,
    m: Mem,
    n: nat,
)
    requires
        forall|u: int| 0 <= u < n ==> (#[trigger] contract_of(d, s.plan, u)).events.len() >= 1,
    ensures
        units_from(d, t, bodies, k, s, m, n).len() == n,
        n > 0 ==> entry(units_from(d, t, bodies, k, s, m, n)[0]) == m,
        forall|u: int|
            0 <= u < n ==> (#[trigger] units_from(d, t, bodies, k, s, m, n)[u]) == unit_from(
                d,
                t,
                bodies,
                k,
                s,
                u as nat,
                entry(units_from(d, t, bodies, k, s, m, n)[u]),
            ),
        forall|u: int|
            0 <= u < n - 1 ==> exit(#[trigger] units_from(d, t, bodies, k, s, m, n)[u]) == entry(
                units_from(d, t, bodies, k, s, m, n)[u + 1],
            ),
    decreases n,
{
    reveal(unit_from);
    reveal(units_from);
    if n > 0 {
        lemma_units_from(d, t, bodies, k, s, m, (n - 1) as nat);
        let b = units_from(d, t, bodies, k, s, m, (n - 1) as nat);
        let a = units_from(d, t, bodies, k, s, m, n);
        let at = if n == 1 {
            m
        } else {
            exit(b.last())
        };
        assert(contract_of(d, s.plan, n - 1).events.len() >= 1);
        lemma_events_from(t, k, (n - 1) as nat, at, contract_of(d, s.plan, n - 1).events.len());
        assert(a[n - 1] == unit_from(d, t, bodies, k, s, (n - 1) as nat, at));
        assert forall|u: int| 0 <= u < n implies (#[trigger] a[u]) == unit_from(
            d,
            t,
            bodies,
            k,
            s,
            u as nat,
            entry(a[u]),
        ) by {
            if u < n - 1 {
                assert(a[u] == b[u]);
            }
        }
        assert forall|u: int| 0 <= u < n - 1 implies exit(#[trigger] a[u]) == entry(a[u + 1]) by {
            assert(a[u] == b[u]);
            if u + 1 < n - 1 {
                assert(a[u + 1] == b[u + 1]);
            }
        }
    }
}

/// One invocation's shape.
proof fn lemma_invocation_from(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    k: nat,
    m: Mem,
)
    requires
        plans_run(d, l),
        k < l.len(),
    ensures
        invocation_shape_ok(d, invocation_from(d, t, bodies, k, l[k as int], m)),
        invocation_entry(invocation_from(d, t, bodies, k, l[k as int], m)) == m,
        forall|u: int|
            0 <= u < invocation_from(d, t, bodies, k, l[k as int], m).units.len() ==> (
            #[trigger] invocation_from(d, t, bodies, k, l[k as int], m).units[u]) == unit_from(
                d,
                t,
                bodies,
                k,
                l[k as int],
                u as nat,
                entry(invocation_from(d, t, bodies, k, l[k as int], m).units[u]),
            ),
        forall|u: int|
            0 <= u < invocation_from(d, t, bodies, k, l[k as int], m).units.len() ==> (
            #[trigger] invocation_from(d, t, bodies, k, l[k as int], m).units[u]).events.len()
                == contract_of(d, l[k as int].plan, u).events.len(),
{
    reveal(unit_from);
    reveal(invocation_from);
    reveal(plans_run);
    let s = l[k as int];
    let n = d.plans[s.plan as int].units.len();
    let st = invocation_from(d, t, bodies, k, s, m);
    assert forall|u: int| 0 <= u < n implies (#[trigger] contract_of(d, s.plan, u)).events.len()
        >= 1 by {
        assert(contract_of(d, l[k as int].plan, u).events.len() >= 1);
    }
    lemma_units_from(d, t, bodies, k, s, m, n);
    assert forall|u: int| 0 <= u < n implies (#[trigger] st.units[u]).args == st.args
        && event_chain_ok(st.units[u]) && st.units[u].events.len() == contract_of(
        d,
        s.plan,
        u,
    ).events.len() by {
        lemma_events_from(
            t,
            k,
            u as nat,
            entry(st.units[u]),
            contract_of(d, s.plan, u).events.len(),
        );
    }
}

proof fn lemma_invocations_from(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    n: nat,
)
    requires
        plans_run(d, l),
        n <= l.len(),
    ensures
        invocations_from(d, l, t, bodies, n).len() == n,
        n > 0 ==> invocation_entry(invocations_from(d, l, t, bodies, n)[0]) == t.mem0,
        forall|k: int|
            0 <= k < n ==> (#[trigger] invocations_from(d, l, t, bodies, n)[k]) == invocation_from(
                d,
                t,
                bodies,
                k as nat,
                l[k],
                invocation_entry(invocations_from(d, l, t, bodies, n)[k]),
            ),
        forall|k: int|
            0 <= k < n - 1 ==> invocation_exit(#[trigger] invocations_from(d, l, t, bodies, n)[k])
                == invocation_entry(invocations_from(d, l, t, bodies, n)[k + 1]),
    decreases n,
{
    reveal(invocations_from);
    if n > 0 {
        lemma_invocations_from(d, l, t, bodies, (n - 1) as nat);
        let b = invocations_from(d, l, t, bodies, (n - 1) as nat);
        let a = invocations_from(d, l, t, bodies, n);
        let at = if n == 1 {
            t.mem0
        } else {
            invocation_exit(b.last())
        };
        lemma_invocation_from(d, l, t, bodies, (n - 1) as nat, at);
        assert(a[n - 1] == invocation_from(d, t, bodies, (n - 1) as nat, l[n - 1], at));
        assert forall|k: int| 0 <= k < n implies (#[trigger] a[k]) == invocation_from(
            d,
            t,
            bodies,
            k as nat,
            l[k],
            invocation_entry(a[k]),
        ) by {
            if k < n - 1 {
                assert(a[k] == b[k]);
            }
        }
        assert forall|k: int| 0 <= k < n - 1 implies invocation_exit(#[trigger] a[k])
            == invocation_entry(a[k + 1]) by {
            assert(a[k] == b[k]);
            if k + 1 < n - 1 {
                assert(a[k + 1] == b[k + 1]);
            }
        }
    }
}

/// **The invocations' shape**: one invocation for each submitted one, with its steps, plan,
/// arguments and names; its units are its plan's, back to back, each with its contract's number of
/// events; it starts where the invocation before it ends, the first at the trace's first memory.
pub proof fn lemma_written_shape(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
)
    requires
        plans_run(d, l),
    ensures
        written(d, l, t, bodies).len() == l.len(),
        l.len() > 0 ==> invocation_entry(written(d, l, t, bodies)[0]) == t.mem0,
        forall|k: int|
            0 <= k < l.len() ==> {
                let st = #[trigger] written(d, l, t, bodies)[k];
                &&& st.steps == l[k].steps && st.plan == l[k].plan && st.args == l[k].args
                    && st.names == l[k].names
                &&& invocation_shape_ok(d, st)
                &&& forall|u: int|
                    0 <= u < st.units.len() ==> (#[trigger] st.units[u]).events.len()
                        == contract_of(d, st.plan, u).events.len()
            },
        forall|k: int|
            0 <= k < l.len() - 1 ==> invocation_exit(#[trigger] written(d, l, t, bodies)[k])
                == invocation_entry(written(d, l, t, bodies)[k + 1]),
{
    reveal(invocation_from);
    reveal(written);
    lemma_invocations_from(d, l, t, bodies, l.len());
    let w = written(d, l, t, bodies);
    assert forall|k: int| 0 <= k < l.len() implies {
        let st = #[trigger] w[k];
        &&& st.steps == l[k].steps && st.plan == l[k].plan && st.args == l[k].args && st.names
            == l[k].names
        &&& invocation_shape_ok(d, st)
        &&& forall|u: int|
            0 <= u < st.units.len() ==> (#[trigger] st.units[u]).events.len() == contract_of(
                d,
                st.plan,
                u,
            ).events.len()
    } by {
        lemma_invocation_from(d, l, t, bodies, k as nat, invocation_entry(w[k]));
    }
}

// ---------------------------------------------------------------- Replay
/// No two ops of the trace have one name (`ops_name_events`'s second clause).
#[verifier::opaque]
pub closed spec fn ops_once(t: DeviceTrace) -> bool {
    forall|i: int, i2: int, e: EventRef| #[trigger]
        op_is(t, i, e) && #[trigger] op_is(t, i2, e) ==> i == i2
}

/// `ops_once`, from the submitter's rule.
pub proof fn lemma_ops_once(r: Run)
    requires
        ops_name_events(r),
    ensures
        ops_once(r.trace),
{
    reveal(ops_name_events);
    reveal(ops_once);
    assert forall|i: int, i2: int, e: EventRef| #[trigger]
        op_is(r.trace, i, e) && #[trigger] op_is(r.trace, i2, e) implies i == i2 by {
        assert(op_ref(r.trace.ops[i]) == op_ref(r.trace.ops[i2]));
        if i < i2 {
            assert(r.trace.ops[i].step != r.trace.ops[i2].step || r.trace.ops[i].unit
                != r.trace.ops[i2].unit || r.trace.ops[i].local != r.trace.ops[i2].local);
        } else if i2 < i {
            assert(r.trace.ops[i2].step != r.trace.ops[i].step || r.trace.ops[i2].unit
                != r.trace.ops[i].unit || r.trace.ops[i2].local != r.trace.ops[i].local);
        }
    }
}

/// Looking an op up by op `i`'s own name (`op_at`) finds op `i`.
proof fn lemma_op_at(t: DeviceTrace, i: int)
    requires
        ops_once(t),
        0 <= i < t.ops.len(),
    ensures
        op_at(t, op_ref(t.ops[i])) == Some(t.ops[i]),
{
    reveal(op_at);
    reveal(ops_once);
    let e = op_ref(t.ops[i]);
    assert(op_is(t, i, e));
    lemma_last_op(t.ops, e);
    let j = choose|j: int| 0 <= j < t.ops.len() && #[trigger] t.ops[j] == op_at(t, e)->0;
    assert(op_is(t, j, e));
}

/// A recorded event is what `event_from` makes of its start memory.
proof fn lemma_event_at(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    e: EventRef,
)
    requires
        plans_run(d, l),
        e.step < l.len(),
        e.unit < written(d, l, t, bodies)[e.step as int].units.len(),
        e.local < written(d, l, t, bodies)[e.step as int].units[e.unit as int].events.len(),
    ensures
        ({
            let v = written(
                d,
                l,
                t,
                bodies,
            )[e.step as int].units[e.unit as int].events[e.local as int];
            v == event_from(t, e, v.m0)
        }),
{
    reveal(unit_from);
    reveal(written);
    lemma_invocations_from(d, l, t, bodies, l.len());
    let st = written(d, l, t, bodies)[e.step as int];
    lemma_invocation_from(d, l, t, bodies, e.step, invocation_entry(st));
    let un = st.units[e.unit as int];
    lemma_events_from(
        t,
        e.step,
        e.unit,
        entry(un),
        contract_of(d, l[e.step as int].plan, e.unit as int).events.len(),
    );
}

/// **The invocations replay the trace**, whatever is still in flight.
pub proof fn lemma_written_replays(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    bodies: BodyValues,
    r: Run,
)
    requires
        plans_run(d, l),
        r.invocations == written(d, l, r.trace, bodies),
        ops_once(r.trace),
    ensures
        invocations_replay(d, r),
{
    reveal(event_from);
    lemma_written_shape(d, l, r.trace, bodies);
    reveal(invocations_replay);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step < r.invocations.len()
            && r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len()
            && r.trace.ops[i].local
            < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len() implies op_replayed(
    r, i) by {
        lemma_op_at(r.trace, i);
        lemma_event_at(d, l, r.trace, bodies, op_ref(r.trace.ops[i]));
    }
}

/// An event with no op in the trace loads and stores nothing, and leaves memory as it was.
pub proof fn lemma_written_no_op(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    e: EventRef,
)
    requires
        plans_run(d, l),
        e.step < l.len(),
        e.unit < written(d, l, t, bodies)[e.step as int].units.len(),
        e.local < written(d, l, t, bodies)[e.step as int].units[e.unit as int].events.len(),
        forall|i: int| 0 <= i < t.ops.len() ==> op_ref(#[trigger] t.ops[i]) != e,
    ensures
        ({
            let v = written(
                d,
                l,
                t,
                bodies,
            )[e.step as int].units[e.unit as int].events[e.local as int];
            v.loads == ISet::<coral_spec::execution::memory::Addr>::empty() && v.stores == ISet::<
                coral_spec::execution::memory::Addr,
            >::empty() && v.m1 == v.m0
        }),
{
    reveal(event_from);
    reveal(op_at);
    lemma_last_op(t.ops, e);
    lemma_event_at(d, l, t, bodies, e);
}

// ---------------------------------------------------------------- Later runs
/// Trace `t2` is `t` later: the same first memory, `t`'s ops first and in their order, each one
/// that had finished in `t` unchanged. One still running may store more and finish.
#[verifier::opaque]
pub open spec fn device_trace_grew(t: DeviceTrace, t2: DeviceTrace) -> bool {
    &&& t2.mem0 == t.mem0
    &&& t.ops.len() <= t2.ops.len()
    &&& forall|i: int|
        0 <= i < t.ops.len() ==> op_ref(#[trigger] t2.ops[i]) == op_ref(t.ops[i]) && (finished(
            t.ops[i],
        ) ==> t2.ops[i] == t.ops[i])
}

/// Every event of invocations `0..=k` has a finished op.
#[verifier::opaque]
pub closed spec fn finished_through(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    k: nat,
) -> bool {
    forall|e: EventRef|
        #![trigger op_at(t, e)]
        e.step <= k && e.step < l.len() && e.unit
            < d.plans[l[e.step as int].plan as int].units.len() && e.local < contract_of(
            d,
            l[e.step as int].plan,
            e.unit as int,
        ).events.len() ==> op_at(t, e) is Some && finished(op_at(t, e)->0)
}

/// A finished op is the same in a later trace.
proof fn lemma_op_kept(t: DeviceTrace, t2: DeviceTrace, e: EventRef)
    requires
        device_trace_grew(t, t2),
        ops_once(t2),
        op_at(t, e) is Some,
        finished(op_at(t, e)->0),
    ensures
        op_at(t2, e) == op_at(t, e),
{
    reveal(op_at);
    reveal(device_trace_grew);
    lemma_last_op(t.ops, e);
    let i = choose|i: int| 0 <= i < t.ops.len() && #[trigger] t.ops[i] == op_at(t, e)->0;
    assert(t2.ops[i] == t.ops[i]);
    lemma_op_at(t2, i);
}

proof fn lemma_events_same(t: DeviceTrace, t2: DeviceTrace, k: nat, u: nat, m: Mem, n: nat)
    requires
        forall|j: nat|
            j < n ==> #[trigger] op_at(t2, EventRef { step: k, unit: u, local: j }) == op_at(
                t,
                EventRef { step: k, unit: u, local: j },
            ),
    ensures
        events_from(t2, k, u, m, n) == events_from(t, k, u, m, n),
    decreases n,
{
    reveal(event_from);
    reveal(events_from);
    if n > 0 {
        lemma_events_same(t, t2, k, u, m, (n - 1) as nat);
        assert(op_at(t2, EventRef { step: k, unit: u, local: (n - 1) as nat }) == op_at(
            t,
            EventRef { step: k, unit: u, local: (n - 1) as nat },
        ));
    }
}

/// `b` and `b2` give the units of invocations `0..=k` the same inner values. (A host unit's are
/// computed from its invocation's memory, so they change with it while its invocation is in
/// flight.)
#[verifier::opaque]
pub open spec fn same_bodies(b: BodyValues, b2: BodyValues, k: nat) -> bool {
    forall|k2: nat, u: int| k2 <= k ==> #[trigger] b2(k2, u) == b(k2, u)
}

proof fn lemma_units_same(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    ts: (DeviceTrace, DeviceTrace),
    bs: (BodyValues, BodyValues),
    k: nat,
    m: Mem,
    n: nat,
)
    requires
        k < l.len(),
        n <= d.plans[l[k as int].plan as int].units.len(),
        finished_through(d, l, ts.0, k),
        device_trace_grew(ts.0, ts.1),
        ops_once(ts.1),
        same_bodies(bs.0, bs.1, k),
    ensures
        units_from(d, ts.1, bs.1, k, l[k as int], m, n) == units_from(
            d,
            ts.0,
            bs.0,
            k,
            l[k as int],
            m,
            n,
        ),
    decreases n,
{
    reveal(unit_from);
    reveal(units_from);
    let (t, t2) = (ts.0, ts.1);
    if n > 0 {
        lemma_units_same(d, l, ts, bs, k, m, (n - 1) as nat);
        let s = l[k as int];
        let u = (n - 1) as nat;
        let b = units_from(d, t, bs.0, k, s, m, u);
        let at = if n == 1 {
            m
        } else {
            exit(b.last())
        };
        let c = contract_of(d, s.plan, u as int).events.len();
        assert forall|j: nat| j < c implies #[trigger] op_at(
            t2,
            EventRef { step: k, unit: u, local: j },
        ) == op_at(t, EventRef { step: k, unit: u, local: j }) by {
            reveal(finished_through);
            let e = EventRef { step: k, unit: u, local: j };
            assert(op_at(t, e) is Some && finished(op_at(t, e)->0));
            lemma_op_kept(t, t2, e);
        }
        assert(bs.1(k, u as int) == bs.0(k, u as int)) by {
            reveal(same_bodies);
        }
        lemma_events_same(t, t2, k, u, at, c);
    }
}

proof fn lemma_invocations_same(
    d: Deployment,
    ls: (Seq<SubmittedInvocation>, Seq<SubmittedInvocation>),
    ts: (DeviceTrace, DeviceTrace),
    bs: (BodyValues, BodyValues),
    k: nat,
    n: nat,
)
    requires
        n <= k + 1,
        k < ls.0.len(),
        ls.0.is_prefix_of(ls.1),
        finished_through(d, ls.0, ts.0, k),
        device_trace_grew(ts.0, ts.1),
        ops_once(ts.1),
        same_bodies(bs.0, bs.1, k),
    ensures
        invocations_from(d, ls.1, ts.1, bs.1, n) == invocations_from(d, ls.0, ts.0, bs.0, n),
    decreases n,
{
    reveal(invocation_from);
    reveal(invocations_from);
    let (l, l2) = (ls.0, ls.1);
    let (t, t2) = (ts.0, ts.1);
    if n > 0 {
        lemma_invocations_same(d, ls, ts, bs, k, (n - 1) as nat);
        assert(l2[n - 1] == l[n - 1]);
        let b = invocations_from(d, l, t, bs.0, (n - 1) as nat);
        let at = if n == 1 {
            t.mem0
        } else {
            invocation_exit(b.last())
        };
        assert(t2.mem0 == t.mem0) by {
            reveal(device_trace_grew);
        }
        assert(finished_through(d, l, t, (n - 1) as nat)) by {
            reveal(finished_through);
        }
        assert(same_bodies(bs.0, bs.1, (n - 1) as nat)) by {
            reveal(same_bodies);
        }
        lemma_units_same(
            d,
            l,
            ts,
            bs,
            (n - 1) as nat,
            at,
            d.plans[l[n - 1].plan as int].units.len(),
        );
    }
}

/// The first invocations do not depend on how many follow.
proof fn lemma_invocations_prefix(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    bodies: BodyValues,
    n: nat,
    n2: nat,
)
    requires
        plans_run(d, l),
        n <= n2 <= l.len(),
    ensures
        invocations_from(d, l, t, bodies, n2).take(n as int) == invocations_from(
            d,
            l,
            t,
            bodies,
            n,
        ),
    decreases n2,
{
    reveal(invocations_from);
    lemma_invocations_from(d, l, t, bodies, n);
    lemma_invocations_from(d, l, t, bodies, n2);
    if n < n2 {
        lemma_invocations_prefix(d, l, t, bodies, n, (n2 - 1) as nat);
        lemma_invocations_from(d, l, t, bodies, (n2 - 1) as nat);
    }
    assert(invocations_from(d, l, t, bodies, n2).take(n as int) =~= invocations_from(
        d,
        l,
        t,
        bodies,
        n,
    ));
}

/// **Finished invocations do not change.** Once invocations `0..=k` have finished, their plan
/// invocations are the same in every later run: one with more invocations submitted and a trace
/// that grew.
pub proof fn lemma_written_settled(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    l2: Seq<SubmittedInvocation>,
    t: DeviceTrace,
    t2: DeviceTrace,
    bs: (BodyValues, BodyValues),
    k: nat,
)
    requires
        k < l.len(),
        l.is_prefix_of(l2),
        plans_run(d, l2),
        finished_through(d, l, t, k),
        device_trace_grew(t, t2),
        ops_once(t2),
        same_bodies(bs.0, bs.1, k),
    ensures
        written(d, l2, t2, bs.1).take(k as int + 1) == written(d, l, t, bs.0).take(k as int + 1),
{
    reveal(written);
    assert(plans_run(d, l)) by {
        reveal(plans_run);
        assert forall|k2: int| 0 <= k2 < l.len() implies (#[trigger] l[k2]).plan < d.plans.len()
            && d.plans[l[k2].plan as int].units.len() >= 1 by {
            assert(l2[k2] == l[k2]);
        }
        assert forall|k2: int, u: int|
            0 <= k2 < l.len() && 0 <= u < d.plans[l[k2].plan as int].units.len() implies (
        #[trigger] contract_of(d, l[k2].plan, u)).events.len() >= 1 by {
            assert(l2[k2] == l[k2]);
            assert(contract_of(d, l2[k2].plan, u).events.len() >= 1);
        }
    }
    lemma_invocations_same(d, (l, l2), (t, t2), bs, k, k + 1);
    lemma_invocations_prefix(d, l, t, bs.0, k + 1, l.len());
    lemma_invocations_prefix(d, l2, t2, bs.1, k + 1, l2.len());
}

/// An occurrence that has an op in the trace, read by its name.
proof fn lemma_has_op_at(r: Run, k: int, u: int, j: int)
    requires
        ops_once(r.trace),
        has_op(r, k, u, j),
        0 <= k && 0 <= u && 0 <= j,
    ensures
        exists|i: int|
            0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step == k && op_at(
                r.trace,
                EventRef { step: k as nat, unit: u as nat, local: j as nat },
            ) == Some(r.trace.ops[i]),
{
    reveal(has_op);
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == j;
    assert(op_ref(r.trace.ops[i]) == EventRef { step: k as nat, unit: u as nat, local: j as nat });
    lemma_op_at(r.trace, i);
}

/// Every event of a finished invocation has a finished op.
proof fn lemma_event_done(d: Deployment, r: Run, k: nat, e: EventRef)
    requires
        invocations_complete(d, r, k as int),
        ops_once(r.trace),
        e.step <= k,
        e.step < r.invocations.len(),
        e.unit < r.invocations[e.step as int].units.len(),
        e.local < r.invocations[e.step as int].units[e.unit as int].events.len(),
    ensures
        op_at(r.trace, e) is Some,
        finished(op_at(r.trace, e)->0),
{
    reveal(invocations_complete);
    assert(has_op(r, e.step as int, e.unit as int, e.local as int));
    lemma_has_op_at(r, e.step as int, e.unit as int, e.local as int);
}

/// `finished_through`, from the core's `invocations_complete`: every event of invocations `0..=k`
/// has an op, and none of theirs is running.
pub proof fn lemma_finished_through(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    bodies: BodyValues,
    r: Run,
    k: nat,
)
    requires
        plans_run(d, l),
        r.invocations == written(d, l, r.trace, bodies),
        invocations_complete(d, r, k as int),
        ops_once(r.trace),
    ensures
        finished_through(d, l, r.trace, k),
{
    lemma_written_shape(d, l, r.trace, bodies);
    let w = written(d, l, r.trace, bodies);
    assert forall|e: EventRef|
        #![trigger op_at(r.trace, e)]
        e.step <= k && e.step < l.len() && e.unit
            < d.plans[l[e.step as int].plan as int].units.len() && e.local < contract_of(
            d,
            l[e.step as int].plan,
            e.unit as int,
        ).events.len() implies op_at(r.trace, e) is Some && finished(op_at(r.trace, e)->0) by {
        let st = w[e.step as int];
        assert(st.plan == l[e.step as int].plan && invocation_shape_ok(d, st));
        assert(st.units[e.unit as int].events.len() == contract_of(
            d,
            st.plan,
            e.unit as int,
        ).events.len());
        lemma_event_done(d, r, k, e);
    }
    reveal(finished_through);
}

} // verus!
