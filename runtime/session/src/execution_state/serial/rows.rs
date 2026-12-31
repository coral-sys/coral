//! **All ten trust assumptions of a serial run, from what each of its ops did.**
//!
//! The conditions are on each op alone, in the trace's own memory: it received what its log entries
//! hold (`received`), it stayed in its contract's event (`stayed_in`, `joints_home`), and a host op
//! did its entry's work (`host_did`). `units_met` says that each unit that the engine did not build
//! met its contract. This file does not show that such ops exist.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::on_past::{did_in_device_trace, lemma_host_work_on_past};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::*;
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;

verus! {

// ---------------------------------------------------------------- What is asked
/// The ops stand in the one order, and each ended.
#[verifier::opaque]
pub open spec fn in_ref_order(r: Run) -> bool {
    &&& forall|i: int, j: int|
        0 <= i < j < r.trace.ops.len() ==> ref_lt(
            op_ref(#[trigger] r.trace.ops[i]),
            op_ref(#[trigger] r.trace.ops[j]),
        )
    &&& forall|i: int|
        0 <= i < r.trace.ops.len() ==> (#[trigger] r.trace.ops[i]).unfinished == ISet::<
            DeviceId,
        >::empty()
}

/// Every event for which some call held a `Done` ran, and so did every event that a host row
/// logged.
#[verifier::opaque]
pub open spec fn dones_ran(d: Deployment, r: Run) -> bool {
    &&& forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) ==> op_present(r, e)
    &&& forall|h: DeviceId, n: int, e: EventRef|
        is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, e) ==> op_present(r, e)
}

/// Each part of an op on a GPU ran an entry of that GPU's log, and what was staged is there.
#[verifier::opaque]
pub open spec fn received(d: Deployment, r: Run) -> bool {
    &&& forall|i: int, dev: DeviceId|
        0 <= i < r.trace.ops.len() && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(dev)
            && !is_host(d.devices, dev) ==> exists|n: int| #[trigger]
            logged(r.logs, dev, n, op_ref(r.trace.ops[i])) && entry_ran(
                d,
                r,
                dev,
                n,
                r.trace.ops[i],
            )
    &&& forall|i: int| 0 <= i < r.trace.ops.len() ==> staged_op_ok(#[trigger] r.trace.ops[i])
}

/// Each op stayed inside its contract's bytes, and a call of a kernel kept its contract whole, its
/// integer facts at the end too. Of host work and of a staged copy the rows ask no integer fact.
#[verifier::opaque]
pub open spec fn stayed_in(d: Deployment, r: Run) -> bool {
    forall|i: int| 0 <= i < r.trace.ops.len() ==> #[trigger] op_stayed(d, r, i)
}

/// `stayed_in` for one op.
// verus-lint: allow(no-new-open-spec): two flat clauses of one op, which the proof of each op gives whole
pub open spec fn op_stayed(d: Deployment, r: Run, i: int) -> bool {
    let o = r.trace.ops[i];
    &&& event_partial_ok(ev_of(d, r, i), r.invocations[o.step as int].args, o.event)
    &&& !op_engine_built(d, o) ==> op_event_ok(d, r, i)
}

/// The host rows' work, and that each entry of a host row's log has its work in `ran`.
#[verifier::opaque]
pub open spec fn host_did(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& forall|h: DeviceId, e: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            e,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, e)) ==> did_in_device_trace(r, ran, (h, e), i)
    &&& forall|h: DeviceId, n: int, e: EventRef|
        is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, e) ==> ran.contains_key((h, n))
}

/// A collective touched its own devices alone.
#[verifier::opaque]
pub open spec fn joints_home(d: Deployment, r: Run) -> bool {
    forall|i: int| 0 <= i < r.trace.ops.len() ==> #[trigger] collective_on_participants(d, r, i)
}

/// Each unit that no host code and no staged copy did met its contract.
#[verifier::opaque]
pub open spec fn units_met(sem: Sem, d: Deployment, r: Run) -> bool {
    forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && !unit_engine_built(
            d,
            r,
            k,
            u,
        ) && unit_finished(r, k, u) ==> meets(
            contract_of(d, r.invocations[k].plan, u),
            sem,
            #[trigger] r.invocations[k].units[u],
        )
}

/// What the logs and the order give. It says nothing of what an op did.
#[verifier::opaque]
pub open spec fn order_facts(d: Deployment, r: Run) -> bool {
    &&& log_rules(d, r) && tokens_ok(r)
    &&& in_ref_order(r) && dones_ran(d, r)
    &&& device_respects_waits(d, r) && device_trace_wf_ok(d, r) && device_trace_logged(d, r)
        && ops_name_events(r)
    &&& device_trace_wf(r.trace)
    // Every op's parts are in logs.
    &&& forall|e: EventRef, w: DeviceId|
        op_present(r, e) && #[trigger] parts(d, r, e).contains(w) ==> part_logged(r.logs, (e, w))
}

// ---------------------------------------------------------------- Order
proof fn lemma_op_of(r: Run, e: EventRef) -> (i: int)
    requires
        op_present(r, e),
    ensures
        0 <= i < r.trace.ops.len() && op_ref(r.trace.ops[i]) == e,
{
    reveal(op_present);
    choose|i: int| 0 <= i < r.trace.ops.len() && #[trigger] op_ref(r.trace.ops[i]) == e
}

/// Of two ops the one with the earlier event stands first.
proof fn lemma_first(r: Run, i: int, j: int)
    requires
        in_ref_order(r) && 0 <= i < r.trace.ops.len() && 0 <= j < r.trace.ops.len(),
        ref_lt(op_ref(r.trace.ops[i]), op_ref(r.trace.ops[j])),
    ensures
        i < j && r.trace.ops[i].unfinished == ISet::<DeviceId>::empty(),
{
    reveal(in_ref_order);
    if j < i {
        assert(ref_lt(op_ref(r.trace.ops[j]), op_ref(r.trace.ops[i])));
    }
}

/// A `Done` that a call held is of an earlier event.
proof fn lemma_done_is_earlier(
    r: Run,
    x: DeviceId,
    n: int,
    n2: int,
    e: EventRef,
    y: DeviceId,
    e2: EventRef,
)
    requires
        tokens_ok(r) && knew_done(r, x, n, e, y) && n <= n2 && logged(r.logs, x, n2, e2),
    ensures
        ref_lt(e, e2),
{
    reveal(tokens_ok);
    reveal(knew_done);
    let num = choose|num: nat| #[trigger] knew(r, x, n, Know::Done(r.sid, num, e, y));
    assert(knew(r, x, n, Know::Done(r.sid, num, e, y)));
}

/// **`completion_reports_truthful`**, and the host's order.
proof fn lemma_order_rows(d: Deployment, r: Run)
    requires
        order_facts(d, r),
    ensures
        completion_reports_truthful(d, r) && host_order_ok(d, r) && host_waits_ran(d, r),
{
    reveal(order_facts);
    assert forall|x: DeviceId, n: int, n2: int, e: EventRef, y: DeviceId, i: int, i2: int|
     #[trigger]
        knew_done(r, x, n, e, y) && 0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len()
            && op_ref(#[trigger] r.trace.ops[i]) == e && n <= n2 && #[trigger] logged(
            r.logs,
            x,
            n2,
            op_ref(r.trace.ops[i2]),
        ) implies i < i2 && !r.trace.ops[i].unfinished.contains(y) by {
        lemma_done_is_earlier(r, x, n, n2, e, y, op_ref(r.trace.ops[i2]));
        lemma_first(r, i, i2);
    }
    assert forall|x: DeviceId, n: int, e: EventRef, y: DeviceId| #[trigger]
        knew_done(r, x, n, e, y) implies exists|i: int|
        0 <= i < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(y) by {
        assert(op_present(r, e)) by {
            reveal(dones_ran);
        }
        let i = lemma_op_of(r, e);
        reveal(in_ref_order);
        assert(op_ref(r.trace.ops[i]) == e && !r.trace.ops[i].unfinished.contains(y));
    }
    assert forall|h: DeviceId, n: int, n2: int, e: EventRef, e2: EventRef|
        n < n2 && #[trigger] logged(r.logs, h, n, e) && #[trigger] logged(
            r.logs,
            h,
            n2,
            e2,
        ) implies ref_lt(e, e2) by {
        reveal(logs_ordered);
    }
    assert(completion_reports_truthful(d, r)) by {
        reveal(completion_reports_truthful);
    }
    assert(host_order_ok(d, r)) by {
        reveal(host_order_ok);
        assert forall|h: DeviceId, n: int, n2: int, i: int, i2: int|
            is_host(d.devices, h) && n < n2 && 0 <= i < r.trace.ops.len() && 0 <= i2
                < r.trace.ops.len() && #[trigger] logged(r.logs, h, n, op_ref(r.trace.ops[i]))
                && #[trigger] logged(r.logs, h, n2, op_ref(r.trace.ops[i2])) implies i < i2
            && !r.trace.ops[i].unfinished.contains(h) by {
            lemma_first(r, i, i2);
        }
    }
    reveal(host_waits_ran);
    assert forall|h: DeviceId, n: int, n2: int, e: EventRef, i2: int|
        is_host(d.devices, h) && n < n2 && 0 <= i2 < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            e,
        ) && #[trigger] logged(r.logs, h, n2, op_ref(r.trace.ops[i2])) implies exists|i: int|
        0 <= i < i2 && #[trigger] op_ref(r.trace.ops[i]) == e
            && !r.trace.ops[i].unfinished.contains(h) by {
        assert(op_present(r, e)) by {
            reveal(dones_ran);
        }
        let i = lemma_op_of(r, e);
        lemma_first(r, i, i2);
        assert(op_ref(r.trace.ops[i]) == e);
    }
}

/// **`device_ran_logged_calls`.**
proof fn lemma_launches_row(d: Deployment, r: Run)
    requires
        received(d, r),
    ensures
        device_ran_logged_calls(d, r),
{
    reveal(received);
}

/// **`host_thread_logged`.**
proof fn lemma_thread_row(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        order_facts(d, r) && host_did(d, r, ran),
    ensures
        host_thread_logged(d, r, ran),
{
    lemma_order_rows(d, r);
    reveal(order_facts);
    reveal(host_thread_logged);
    assert forall|h: DeviceId, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] parts(
            d,
            r,
            op_ref(r.trace.ops[i]),
        ).contains(h) implies exists|n: int| #[trigger]
        logged(r.logs, h, n, op_ref(r.trace.ops[i])) && ran.contains_key((h, n)) by {
        let e = op_ref(r.trace.ops[i]);
        assert(op_present(r, e)) by {
            reveal(op_present);
        }
        assert(part_logged(r.logs, (e, h)));
        reveal(part_logged);
        let n = choose|n: int| #[trigger] logged(r.logs, h, n, e);
        reveal(host_did);
        assert(logged(r.logs, h, n, op_ref(r.trace.ops[i])));
    }
    assert forall|i: int, i2: int| 0 <= i < i2 < r.trace.ops.len() implies op_ref(
        #[trigger] r.trace.ops[i],
    ) != op_ref(#[trigger] r.trace.ops[i2]) by {
        reveal(in_ref_order);
        assert(ref_lt(op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2])));
    }
}

// ---------------------------------------------------------------- Bytes
/// Under the duties the trace runs in the order that they fix.
proof fn lemma_linear(d: Deployment, r: Run)
    requires
        order_facts(d, r) && received(d, r) && engine_duties(d, r),
    ensures
        device_trace_linearizes_hb(d, r) && device_trace_ops_wf(d, r.trace) && device_trace_wf(
            r.trace,
        ),
{
    lemma_order_rows(d, r);
    lemma_launches_row(d, r);
    reveal(order_facts);
    lemma_ops_in_plan_by_logs(d, r);
    lemma_device_trace_linearizes_hb(d, r);
}

/// A path of the order goes forward in the trace.
proof fn lemma_path_rises(d: Deployment, r: Run, path: Seq<int>, k: int)
    requires
        device_trace_linearizes_hb(d, r),
        1 <= k < path.len(),
        forall|k: int| 0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len(),
        forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ),
    ensures
        path[0] < path[k],
    decreases k,
{
    assert(hb_edge(d, run_fences(r), r.trace.ops[path[k - 1]], r.trace.ops[path[k - 1 + 1]]));
    assert(path[k - 1] < path[k]);
    if k > 1 {
        lemma_path_rises(d, r, path, k - 1);
    }
}

proof fn lemma_forward_all(d: Deployment, r: Run)
    requires
        device_trace_linearizes_hb(d, r),
    ensures
        forall|a: int, b: int| #[trigger] hb(d, run_fences(r), r.trace, a, b) ==> a < b,
{
    assert forall|a: int, b: int| #[trigger] hb(d, run_fences(r), r.trace, a, b) implies a < b by {
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == a && path.last() == b && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|
                k: int,
            |
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(
                    d,
                    run_fences(r),
                    r.trace.ops[path[k]],
                    r.trace.ops[path[k + 1]],
                ));
        lemma_path_rises(d, r, path, path.len() - 1);
    }
}

/// **What `past_run::lemma_past_at_cut` gives, for the bytes alone**: below `n` each op stored
/// inside its contract on its own past.
proof fn lemma_writes_on_past(d: Deployment, r: Run, n: int, t: int)
    requires
        unordered_ops_apart_before(d, past_run(d, r), n) && device_trace_wf(r.trace) && stayed_in(
            d,
            r,
        ),
        forall|a: int, b: int| #[trigger] hb(d, run_fences(r), r.trace, a, b) ==> a < b,
        0 <= t <= n <= r.trace.ops.len(),
        entry_facts_hold_below(d, past_run(d, r), n),
    ensures
        forall|w: int|
            0 <= w < t ==> #[trigger] op_writes(d, r, w).subset_of(
                contract_writes(d, past_run(d, r), w),
            ),
    decreases t,
{
    if t > 0 {
        let w = t - 1;
        let p = past_run(d, r);
        lemma_writes_on_past(d, r, n, w);
        lemma_apart_less(d, p, n, w + 1);
        lemma_past_is_device_trace(d, r, w, w);
        assert(op_entry_facts_hold(d, p, w)) by {
            reveal(entry_facts_hold_below);
        }
        lemma_op_on_past(d, r, w);
    }
}

/// The same for one op, once the two memories agree on what it consults.
proof fn lemma_op_on_past(d: Deployment, r: Run, w: int)
    requires
        0 <= w < r.trace.ops.len(),
        device_trace_wf(r.trace) && stayed_in(d, r),
        op_entry_facts_hold(d, past_run(d, r), w),
        agree_on(
            past_mem(d, r, w),
            r.trace.ops[w].event.m0,
            contract_consults(d, past_run(d, r), w),
        ),
    ensures
        op_writes(d, r, w).subset_of(contract_writes(d, past_run(d, r), w)),
        finished(r.trace.ops[w]) && !op_engine_built(d, r.trace.ops[w]) ==> op_event_ok(
            d,
            past_run(d, r),
            w,
        ),
{
    let p = past_run(d, r);
    let (o, pm) = (r.trace.ops[w], past_mem(d, r, w));
    let (ae, args) = (ev_of(d, r, w), r.invocations[o.step as int].args);
    assert(op_stayed(d, r, w)) by {
        reveal(stayed_in);
    }
    assert(p.trace.ops[w] == past_op(d, r, w));
    assert(contract_consults(d, p, w) == contract_reads(ae, args, pm, apply(pm, o.event)));
    lemma_event_to(ae, args, o.event, pm);
}

/// The two memories agree on what op `i` consults, if `i` stands before the cut.
proof fn lemma_agree_at_cut(d: Deployment, r: Run, i: int, n: int)
    requires
        order_facts(d, r) && received(d, r) && engine_duties(d, r) && stayed_in(d, r),
        op_before(d, r, i, n),
        entry_facts_hold_below(d, past_run(d, r), n) && unordered_ops_apart_before(
            d,
            past_run(d, r),
            n,
        ),
    ensures
        op_entry_facts_hold(d, past_run(d, r), i),
        agree_on(
            past_mem(d, r, i),
            r.trace.ops[i].event.m0,
            contract_consults(d, past_run(d, r), i),
        ),
        forall|j: int| 0 <= j < i ==> !#[trigger] hb(d, run_fences(r), r.trace, i, j),
        forall|j: int|
            0 <= j < i ==> #[trigger] op_writes(d, r, j).subset_of(
                contract_writes(d, past_run(d, r), j),
            ),
{
    lemma_linear(d, r);
    lemma_before_cut(d, r, i, n);
    lemma_agree_from(d, r, i, n);
}

/// `i` stands before the cut, and is not ordered before anything earlier.
proof fn lemma_before_cut(d: Deployment, r: Run, i: int, n: int)
    requires
        device_trace_linearizes_hb(d, r) && op_before(d, r, i, n),
    ensures
        0 <= i < n <= r.trace.ops.len(),
        forall|j: int| 0 <= j < i ==> !#[trigger] hb(d, run_fences(r), r.trace, i, j),
{
    lemma_forward_all(d, r);
}

/// `lemma_agree_at_cut`, for what op `i` reads.
proof fn lemma_agree_from(d: Deployment, r: Run, i: int, n: int)
    requires
        unordered_ops_apart_before(d, past_run(d, r), n) && device_trace_wf(r.trace) && stayed_in(
            d,
            r,
        ) && device_trace_linearizes_hb(d, r),
        0 <= i < n <= r.trace.ops.len(),
        entry_facts_hold_below(d, past_run(d, r), n),
    ensures
        op_entry_facts_hold(d, past_run(d, r), i),
        agree_on(
            past_mem(d, r, i),
            r.trace.ops[i].event.m0,
            contract_consults(d, past_run(d, r), i),
        ),
        forall|j: int|
            0 <= j < i ==> #[trigger] op_writes(d, r, j).subset_of(
                contract_writes(d, past_run(d, r), j),
            ),
{
    lemma_forward_all(d, r);
    lemma_writes_on_past(d, r, n, i);
    lemma_apart_less(d, past_run(d, r), n, i + 1);
    lemma_past_is_device_trace(d, r, i, i);
    assert(op_entry_facts_hold(d, past_run(d, r), i)) by {
        reveal(entry_facts_hold_below);
    }
}

/// A kernel's op that kept its event in the trace also kept it on its own past, and so did each
/// part of it.
proof fn lemma_part_on_past(d: Deployment, r: Run, i: int, dev: DeviceId, n: int)
    requires
        order_facts(d, r) && received(d, r) && engine_duties(d, r) && stayed_in(d, r),
        part_before(d, r, i, dev, n) && !op_engine_built(d, r.trace.ops[i]),
        entry_facts_hold_below(d, past_run(d, r), n) && unordered_ops_apart_before(
            d,
            past_run(d, r),
            n,
        ),
    ensures
        op_event_ok(d, part_run(d, past_run(d, r), i, dev), i),
{
    lemma_linear(d, r);
    assert(op_before(d, r, i, n));
    lemma_agree_at_cut(d, r, i, n);
    lemma_op_on_past(d, r, i);
    let p = past_run(d, r);
    let o = r.trace.ops[i];
    let ae = ev_of(d, r, i);
    assert(p.trace.ops[i] == past_op(d, r, i));
    assert(finished(o)) by {
        reveal(order_facts);
        reveal(in_ref_order);
    }
    let q = part_run(d, p, i, dev).trace.ops[i];
    assert(ev_of(d, p, i) == ae);
    if ae.launches.len() > 1 {
        assert(op_in_plan(d, o));
        assert(plan_event(d, o.plan, o.unit as int, o.local as int));
        assert(ae.int_post.len() == 0) by {
            reveal(joints_plain);
            reveal(joint_plain);
        }
        assert(q.event.loads.subset_of(p.trace.ops[i].event.loads) && q.event.stores.subset_of(
            p.trace.ops[i].event.stores,
        ));
        assert(same_outside(q.event.m0, q.event.m1, q.event.stores));
    } else {
        assert(q.event == p.trace.ops[i].event);
    }
}

/// **`device_safe`.**
proof fn lemma_safe_row(d: Deployment, r: Run)
    requires
        order_facts(d, r) && received(d, r) && stayed_in(d, r) && joints_home(d, r),
    ensures
        device_safe(d, r),
{
    reveal(device_safe);
    let p = past_run(d, r);
    if engine_duties(d, r) {
        assert forall|i: int, n: int| #[trigger]
            op_before(d, r, i, n) && entry_facts_hold_below(
                d,
                p,
                n,
            ) implies collective_on_participants(d, r, i) by {
            reveal(joints_home);
        }
        assert forall|i: int, dev: DeviceId, n: int| #[trigger]
            part_before(d, r, i, dev, n) && !op_engine_built(d, r.trace.ops[i])
                && entry_facts_hold_below(d, p, n) && unordered_ops_apart_before(
                d,
                p,
                n,
            ) implies op_event_ok(d, #[trigger] part_run(d, p, i, dev), i) by {
            lemma_part_on_past(d, r, i, dev, n);
        }
    }
}

/// **All that `lemma_memory_row` has in hand for one host op**: op `i`, whose entry is `k`, had
/// ended before the cut `n`. It is one name, so that the witness of `tests/witness/picture`
/// (`lemma_read_is_asked`) speaks of these very facts: they hold together of a run that is written
/// out.
#[verifier::opaque]
pub open spec fn past_work_asked(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: (DeviceId, int),
    i: int,
    n: int,
) -> bool {
    &&& order_facts(d, r) && received(d, r) && engine_duties(d, r) && stayed_in(d, r)
    &&& host_works_in_views(d, r, ran) && is_host(d.devices, k.0)
    &&& part_before(d, r, i, k.0, n)
    &&& entry_facts_hold_below(d, past_run(d, r), n) && unordered_ops_apart_before(
        d,
        past_run(d, r),
        n,
    )
    &&& logged(r.logs, k.0, k.1, op_ref(r.trace.ops[i])) && ran.contains_key(k)
    &&& did_in_device_trace(r, ran, k, i)
}

/// One host op did its work on its own past too.
proof fn lemma_asked_work_on_past(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: (DeviceId, int),
    i: int,
    n: int,
)
    requires
        past_work_asked(d, r, ran, k, i, n),
    ensures
        host_work_did(
            ran[k],
            past_run(d, r).trace.ops[i],
            names_honest(ran) && source_contract_unwritten(d, r, ran[k], i) && sources_apart(ran),
        ),
{
    reveal(past_work_asked);
    assert(op_before(d, r, i, n));
    lemma_agree_at_cut(d, r, i, n);
    assert(op_stayed(d, r, i)) by {
        reveal(stayed_in);
    }
    lemma_host_work_on_past(d, r, ran, k, i);
}

/// **`host_memory_truthful`.**
proof fn lemma_memory_row(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        order_facts(d, r) && received(d, r) && stayed_in(d, r) && host_did(d, r, ran),
    ensures
        host_memory_truthful(d, r, ran),
{
    reveal(host_memory_truthful);
    if engine_duties(d, r) && host_entries_own(d, r) && host_works_in_views(d, r, ran) {
        lemma_linear(d, r);
        assert(host_back_to_back(d, r)) by {
            reveal(host_back_to_back);
        }
        assert forall|h: DeviceId, e: int, i: int, n: int|
            is_host(d.devices, h) && #[trigger] part_before(d, r, i, h, n)
                && entry_facts_hold_below(d, past_run(d, r), n) && unordered_ops_apart_before(
                d,
                past_run(d, r),
                n,
            ) && #[trigger] logged(r.logs, h, e, op_ref(r.trace.ops[i])) && ran.contains_key(
                (h, e),
            ) implies host_work_did(
            ran[(h, e)],
            past_run(d, r).trace.ops[i],
            names_honest(ran) && source_contract_unwritten(d, r, ran[(h, e)], i) && sources_apart(
                ran,
            ),
        ) by {
            assert(did_in_device_trace(r, ran, (h, e), i)) by {
                reveal(host_did);
            }
            assert(past_work_asked(d, r, ran, (h, e), i, n)) by {
                reveal(past_work_asked);
            }
            lemma_asked_work_on_past(d, r, ran, (h, e), i, n);
        }
    }
}

/// What was sent back from each slot that a readback had filled is what that readback left there,
/// read on its own past.
#[verifier::opaque]
pub open spec fn kept_left(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, k: int, k0: int, i: int, i0: int|
        #![trigger kept_from(d, r, dev, (k, op_ref(r.trace.ops[i])), (k0, op_ref(r.trace.ops[i0])))]
        0 <= i < r.trace.ops.len() && 0 <= i0 < r.trace.ops.len() && kept_upload(
            d,
            r,
            dev,
            k,
            op_ref(r.trace.ops[i]),
        ) && kept_from(d, r, dev, (k, op_ref(r.trace.ops[i])), (k0, op_ref(r.trace.ops[i0])))
            ==> sent_what_was_left(r.logs[dev][k], past_run(d, r).trace.ops[i0].event.m1)
}

/// **`kept_slots_truthful`.**
proof fn lemma_kept_row(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        kept_left(d, r),
    ensures
        kept_slots_truthful(d, r, ran),
{
    reveal(kept_left);
    reveal(kept_slots_truthful);
}

/// **`device_ok`.**
proof fn lemma_values_row(sem: Sem, d: Deployment, r: Run)
    requires
        units_met(sem, d, r),
    ensures
        device_ok(sem, d, r),
{
    reveal(units_met);
    reveal(kernel_units_ok);
    assert forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() && !unit_engine_built(
            d,
            r,
            k,
            u,
        ) && unit_finished(r, k, u) && unit_ops_agree(r, k, u) && invocation_shape_ok(
            d,
            r.invocations[k],
        ) implies meets_frame(
        contract_of(d, r.invocations[k].plan, u),
        sem.codecs,
        #[trigger] r.invocations[k].units[u],
    ) by {
        lemma_meets_split(contract_of(d, r.invocations[k].plan, u), sem, r.invocations[k].units[u]);
    }
}

/// **All ten rows hold together of a serial run whose ops did what their entries and contracts
/// say**, and whose kept slots went back as they had come. `ran_physical` lists nine of them;
/// `device_ok` is the tenth.
///
/// Nearly all ten rows are conditions: they speak only where the engine kept its duties, and this
/// theorem does not ask for those duties. For seven rows what they conclude stands here without the
/// condition: the ops in order and back to back, `received`, `dones_ran` with the order,
/// `device_trace_logged`, the host's order (`lemma_order_rows`) and `units_met`. For
/// `kept_slots_truthful` it does too (`kept_left`). For `device_safe` and `host_memory_truthful` it
/// does not: of a run without the duties those two hold for nothing. That a session's run keeps the
/// duties is a theorem of its own.
pub proof fn theorem_all_rows(
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        order_facts(d, r) && received(d, r) && stayed_in(d, r) && joints_home(d, r) && host_did(
            d,
            r,
            ran,
        ) && units_met(sem, d, r) && kept_left(d, r),
    ensures
        device_trace_wf_ok(d, r) && device_ran_logged_calls(d, r) && device_respects_waits(d, r)
            && completion_reports_truthful(d, r) && device_safe(d, r) && device_trace_logged(d, r)
            && host_thread_logged(d, r, ran) && host_memory_truthful(d, r, ran)
            && kept_slots_truthful(d, r, ran),
        device_ok(sem, d, r),
{
    lemma_order_rows(d, r);
    lemma_launches_row(d, r);
    lemma_safe_row(d, r);
    lemma_thread_row(d, r, ran);
    lemma_memory_row(d, r, ran);
    lemma_kept_row(d, r, ran);
    lemma_values_row(sem, d, r);
    reveal(order_facts);
}

} // verus!
