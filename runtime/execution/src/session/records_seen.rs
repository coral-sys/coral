//! **Records `0..=k` ran to the end** (`invocations_complete`), from what the session saw
//! (`seen_upto`) and the premises about devices. The session has waited for the last call of record
//! `k` on every device and host, and logged what it saw: a `Saw`, which names no occurrence and
//! knows that call's `Done`. The `Done` of a host fill is known to the upload that reads its slot.
//! This is seen for each queue of a GPU separately: the end of a later call on the other queue says
//! nothing about this one.
//!
//! The proof walks back from the last call. On a GPU, the second clause of
//! `completion_reports_truthful` puts every occurrence of the seen entry in the trace, finished
//! there, and `device_waits_ran` gives every earlier entry of the same stream. On a host, the
//! second clause of `host_order_ok` and `host_waits_ran` do the same.
//!
//! Each occurrence has one op (`device_trace_logged`), and `unfinished` is a subset of the parts
//! (`device_trace_wf_ok`), so each op of these records is finished.
//!
//! This is no rule of `submission_prefix_rules`, so it may use the premises about devices (it is
//! not in `rules/`).
//!
//! Its premises come from elsewhere: `seen_upto` from the session's list (every part of records
//! `0..=k` is logged) and its `Saw`s; the rules from `holds_run`; `host_order_ok` and
//! `host_waits_ran` from the trusted `host_thread_logged`.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::invocations_ok_through;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// Entry `m2` of `dev`'s log holds an occurrence, and the `Done` of every occurrence that it holds,
/// on `dev`, is known to some entry of some log (a `Saw` on that device, or an upload that holds
/// the `Done` of a host fill).
// verus-lint: allow(no-new-open-spec): opaque: a piece of seen_upto; a proof reveals it
#[verifier::opaque]
pub open spec fn entry_seen(r: Run, dev: DeviceId, m2: int) -> bool {
    &&& exists|e2: EventRef| #[trigger] logged(r.logs, dev, m2, e2)
    &&& forall|e2: EventRef| #[trigger]
        logged(r.logs, dev, m2, e2) ==> exists|dev2: DeviceId, n: int| #[trigger]
            knew_done(r, dev2, n, e2, dev)
}

/// **What the session saw of records `0..=k`**: every part of each of their events is logged on its
/// row. At or after its entry, **on the same queue**, that row's log has an entry for which some
/// entry knows the `Done` of every occurrence (the queue's last call of record `k`). A later entry
/// on the other queue of the GPU says nothing, since it may end first.
// verus-lint: allow(no-new-open-spec): opaque: what `invocations_complete` needs from the session; a proof reveals it
#[verifier::opaque]
pub open spec fn seen_upto(d: Deployment, r: Run, k: nat) -> bool {
    forall|k2: int, u: int, j: int, dev: DeviceId|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ).contains(dev) ==> exists|m: int, m2: int|
            #![trigger logged(r.logs, dev, m, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }), entry_seen(r, dev, m2)]
            logged(r.logs, dev, m, EventRef { step: k2 as nat, unit: u as nat, local: j as nat })
                && m <= m2 && entry_stream(r.logs[dev][m2]) == entry_stream(r.logs[dev][m])
                && entry_seen(r, dev, m2)
}

/// **Refused: a part with no seen entry at or after it.** If a part of an event of records `0..=k`
/// is logged at `m` and no entry of its row's log at or after `m` is seen (a run at rest whose last
/// call nobody saw), the session did not see records `0..=k`.
pub proof fn lemma_unseen_refused(d: Deployment, r: Run, k: nat, e: EventRef, dev: DeviceId)
    requires
        e.step <= k,
        e.step < r.invocations.len(),
        e.unit < r.invocations[e.step as int].units.len(),
        e.local < r.invocations[e.step as int].units[e.unit as int].events.len(),
        parts(d, r, e).contains(dev),
        forall|m: int, m2: int| #[trigger]
            logged(r.logs, dev, m, e) && m <= m2 ==> !#[trigger] entry_seen(r, dev, m2),
    ensures
        !seen_upto(d, r, k),
{
    reveal(seen_upto);
    let (k2, u, j) = (e.step as int, e.unit as int, e.local as int);
    assert(e == (EventRef { step: k2 as nat, unit: u as nat, local: j as nat }));
    assert(parts(d, r, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }).contains(
        dev,
    ));
}

/// **Refused: a copy whose own queue was seen only up to before it.** In the faulty server that
/// this excludes, a step submitted after the copy ends first and its end is seen while the copy
/// still runs. The session counts the copy as finished, and its page enters the cache for another
/// request to read. Here every seen entry at or after the copy's is on the other queue, so the
/// session did not see records `0..=k`.
pub proof fn lemma_other_queue_refused(d: Deployment, r: Run, k: nat, e: EventRef, dev: DeviceId)
    requires
        e.step <= k,
        e.step < r.invocations.len(),
        e.unit < r.invocations[e.step as int].units.len(),
        e.local < r.invocations[e.step as int].units[e.unit as int].events.len(),
        parts(d, r, e).contains(dev),
        forall|m: int, m2: int| #[trigger]
            logged(r.logs, dev, m, e) && m <= m2 && #[trigger] entry_seen(r, dev, m2)
                ==> entry_stream(r.logs[dev][m2]) != entry_stream(r.logs[dev][m]),
    ensures
        !seen_upto(d, r, k),
{
    reveal(seen_upto);
    let (k2, u, j) = (e.step as int, e.unit as int, e.local as int);
    assert(e == (EventRef { step: k2 as nat, unit: u as nat, local: j as nat }));
    assert(parts(d, r, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }).contains(
        dev,
    ));
}

/// The premises that the walk back uses, under one opaque name.
// verus-lint: allow(no-new-open-spec): opaque: the premises about devices and the rules that `invocations_complete` needs; a proof reveals it
#[verifier::opaque]
pub open spec fn walk_back_pre(d: Deployment, r: Run) -> bool {
    &&& submission_prefix_rules(d, r)
    &&& invocations_args_ok(d, r)
    &&& seal_physical(d)
    &&& completion_reports_truthful(d, r)
    &&& device_respects_waits(d, r)
    &&& host_order_ok(d, r)
    &&& host_waits_ran(d, r)
}

/// If a logged part `(e, dev)` has a seen entry at or after it on the same stream, `e` has an op in
/// the trace that is finished on `dev`.
proof fn lemma_part_ran(d: Deployment, r: Run, e: EventRef, dev: DeviceId, m: int, m2: int) -> (i:
    int)
    requires
        walk_back_pre(d, r),
        logged(r.logs, dev, m, e),
        m <= m2 && entry_stream(r.logs[dev][m2]) == entry_stream(r.logs[dev][m]),
        entry_seen(r, dev, m2),
    ensures
        0 <= i < r.trace.ops.len(),
        op_ref(r.trace.ops[i]) == e,
        !r.trace.ops[i].unfinished.contains(dev),
{
    reveal(walk_back_pre);
    reveal(entry_seen);
    reveal(completion_reports_truthful);
    reveal(host_order_ok);
    reveal(device_waits_ran);
    reveal(host_waits_ran);
    reveal(entry_has);
    if m == m2 {
        let (dev2, n) = choose|dev2: DeviceId, n: int| #[trigger] knew_done(r, dev2, n, e, dev);
        if is_host(d.devices, dev) {
            choose|i: int|
                0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
                    && !r.trace.ops[i].unfinished.contains(dev)
        } else {
            choose|i: int|
                0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
                    && !r.trace.ops[i].unfinished.contains(dev)
        }
    } else {
        let e2 = choose|e2: EventRef| #[trigger] logged(r.logs, dev, m2, e2);
        let (dev2, n) = choose|dev2: DeviceId, n: int| #[trigger] knew_done(r, dev2, n, e2, dev);
        let i2 = choose|i2: int|
            0 <= i2 < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i2]) == e2
                && !r.trace.ops[i2].unfinished.contains(dev);
        if is_host(d.devices, dev) {
            assert(logged(r.logs, dev, m2, op_ref(r.trace.ops[i2])));
            choose|i: int|
                0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                    && !r.trace.ops[i].unfinished.contains(dev)
        } else {
            reveal(stream_wait);
            let a: Part = (e, dev);
            let b: Part = (op_ref(r.trace.ops[i2]), dev);
            assert(a.0 == e && a.1 == dev && b.1 == dev);
            assert(m < m2 && logged(r.logs, a.1, m, a.0) && logged(r.logs, b.1, m2, b.0)
                && entry_stream(r.logs[a.1][m]) == entry_stream(r.logs[a.1][m2]));
            assert(stream_wait(r.logs, a, b));
            assert(device_order_wait(r.logs, a, b));
            choose|i: int|
                0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
                    && !r.trace.ops[i].unfinished.contains(dev)
        }
    }
}

/// Every part of every event of records `0..=k` ran: an op of the event is in the trace, finished
/// on that part's device.
// verus-lint: allow(no-new-open-spec): opaque: the walk back's result, read by two steps; a proof reveals it
#[verifier::opaque]
pub open spec fn parts_ran(d: Deployment, r: Run, k: nat) -> bool {
    forall|k2: int, u: int, j: int, dev: DeviceId|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ).contains(dev) ==> exists|i: int|
            0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == (EventRef {
                step: k2 as nat,
                unit: u as nat,
                local: j as nat,
            }) && !r.trace.ops[i].unfinished.contains(dev)
}

/// The walk back, for every part of records `0..=k`.
proof fn lemma_parts_ran(d: Deployment, r: Run, k: nat)
    requires
        seen_upto(d, r, k),
        walk_back_pre(d, r),
    ensures
        parts_ran(d, r, k),
{
    reveal(seen_upto);
    reveal(parts_ran);
    assert forall|k2: int, u: int, j: int, dev: DeviceId|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() && #[trigger] parts(
            d,
            r,
            EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
        ).contains(dev) implies exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == (EventRef {
            step: k2 as nat,
            unit: u as nat,
            local: j as nat,
        }) && !r.trace.ops[i].unfinished.contains(dev) by {
        let e = EventRef { step: k2 as nat, unit: u as nat, local: j as nat };
        let (m, m2) = choose|m: int, m2: int|
            #![trigger logged(r.logs, dev, m, e), entry_seen(r, dev, m2)]
            logged(r.logs, dev, m, e) && m <= m2 && entry_stream(r.logs[dev][m2]) == entry_stream(
                r.logs[dev][m],
            ) && entry_seen(r, dev, m2);
        let i = lemma_part_ran(d, r, e, dev, m, m2);
    }
}

/// An event of records `0..=k` has a part: the device of its first launch.
proof fn lemma_event_has_part(d: Deployment, r: Run, k: nat, k2: int, u: int, j: int) -> (dev:
    DeviceId)
    requires
        invocations_ok_through(d, r, k),
        invocations_args_ok(d, r),
        seal_physical(d),
        0 <= k2 <= k,
        k2 < r.invocations.len(),
        0 <= u < r.invocations[k2].units.len(),
        0 <= j < r.invocations[k2].units[u].events.len(),
    ensures
        parts(d, r, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }).contains(dev),
{
    reveal(invocations_ok_through);
    let e = EventRef { step: k2 as nat, unit: u as nat, local: j as nat };
    let st = r.invocations[k2];
    assert(invocation_shape_ok(d, st));
    assert(invocation_args_ok(d, st));
    let q = st.plan as int;
    assert(events_touch_own_devices(d));
    assert(0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= j < contract_of(
        d,
        q as nat,
        u,
    ).events.len());
    let ae = contract_of(d, q as nat, u).events[j];
    assert(ae.launches.len() > 0);
    assert(event_of(d, r, e) == ae);
    ae.launches[0].device
}

/// Every event of records `0..=k` has an op: it has a launch, so it has a part, and that part ran.
proof fn lemma_events_ran(d: Deployment, r: Run, k: nat)
    requires
        parts_ran(d, r, k),
        invocations_ok_through(d, r, k),
        invocations_args_ok(d, r),
        seal_physical(d),
    ensures
        forall|k2: int, u: int, j: int|
            0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0
                <= j < r.invocations[k2].units[u].events.len() ==> #[trigger] has_op(r, k2, u, j),
{
    reveal(parts_ran);
    reveal(has_op);
    assert forall|k2: int, u: int, j: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len() && 0 <= j
            < r.invocations[k2].units[u].events.len() implies #[trigger] has_op(r, k2, u, j) by {
        let e = EventRef { step: k2 as nat, unit: u as nat, local: j as nat };
        let dev = lemma_event_has_part(d, r, k, k2, u, j);
        let i = choose|i: int|
            0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
                && !r.trace.ops[i].unfinished.contains(dev);
        assert(r.trace.ops[i].step == k2 && r.trace.ops[i].unit == u && r.trace.ops[i].local == j);
    }
}

/// Every op of records `0..=k` is finished: each of its parts is finished in the one op of its
/// occurrence.
proof fn lemma_ops_finished(d: Deployment, r: Run, k: nat)
    requires
        parts_ran(d, r, k),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        device_trace_wf_ok(d, r),
        device_trace_logged(d, r),
    ensures
        forall|i: int|
            0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step <= k ==> finished(
                r.trace.ops[i],
            ),
{
    broadcast use vstd::iset::group_iset_lemmas;

    reveal(parts_ran);
    reveal(unfinished_in_parts);
    reveal(device_trace_logged);
    lemma_submission_prefix_rules(d, r);
    lemma_ops_name_events(d, r);
    assert forall|i: int|
        0 <= i < r.trace.ops.len() && (#[trigger] r.trace.ops[i]).step <= k implies finished(
        r.trace.ops[i],
    ) by {
        let o = r.trace.ops[i];
        let e = op_ref(o);
        assert(e == (EventRef { step: o.step, unit: o.unit, local: o.local }));
        assert forall|dev: DeviceId| !o.unfinished.contains(dev) by {
            if o.unfinished.contains(dev) {
                assert(o.unfinished.subset_of(parts(d, r, e)));
                let (k2, u, j) = (o.step as int, o.unit as int, o.local as int);
                assert(0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u
                    < r.invocations[k2].units.len() && 0 <= j
                    < r.invocations[k2].units[u].events.len());
                assert(e == (EventRef { step: k2 as nat, unit: u as nat, local: j as nat }));
                assert(parts(
                    d,
                    r,
                    EventRef { step: k2 as nat, unit: u as nat, local: j as nat },
                ).contains(dev));
                let i2 = choose|i2: int|
                    0 <= i2 < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i2]) == e
                        && !r.trace.ops[i2].unfinished.contains(dev);
                if i2 < i {
                    assert(op_ref(r.trace.ops[i2]) != op_ref(r.trace.ops[i]));
                } else if i < i2 {
                    assert(op_ref(r.trace.ops[i]) != op_ref(r.trace.ops[i2]));
                }
            }
        }
        assert(o.unfinished =~= ISet::<DeviceId>::empty());
    }
}

/// **Records `0..=k` ran to the end**, from what the session saw and the premises about devices.
pub proof fn lemma_session_records_complete(d: Deployment, r: Run, k: nat)
    requires
        seen_upto(d, r, k),
        invocations_ok_through(d, r, k),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        completion_reports_truthful(d, r),
        device_respects_waits(d, r),
        host_order_ok(d, r),
        host_waits_ran(d, r),
        device_trace_wf_ok(d, r),
        device_trace_logged(d, r),
    ensures
        invocations_complete(d, r, k as int),
{
    assert(walk_back_pre(d, r)) by {
        reveal(walk_back_pre);
    }
    lemma_parts_ran(d, r, k);
    lemma_events_ran(d, r, k);
    lemma_ops_finished(d, r, k);
    reveal(seen_upto);
    reveal(invocations_complete);
}

} // verus!
