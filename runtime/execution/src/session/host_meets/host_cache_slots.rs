//! **The slot of an upload out of a host cache slot holds its bytes, in the records' memory**
//! (`lemma_host_cache_slot_holds`). `lemma_slot_holds_given` says this of every other upload, from
//! its fill. Here no unit of the record filled the slot: a copy from the GPU did, in an earlier
//! record or an earlier unit, and the upload sent what that copy left
//! (`restore_uploads_send_offloaded_bytes`, from the trusted assumption).
//!
//! The assumption speaks of the memory on the readback's own past, and a record of the memory in
//! the records' order. They agree on each byte of the slot. A byte that the readback stored is the
//! same in both. A byte that it did not store is the one that the last writer before it left
//! (`lemma_past_last`): a writer that nothing orders against the readback would race with it
//! (`contracts_apart`), so the last writer is the same in both orders. From there to the upload no
//! event of the records stores the byte (`slot_untouched`), so it stays (`lemma_byte_stays`).
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::session::restore_uploads::{
    restore_uploads_send_offloaded_bytes, lemma_restore_upload_entry,
    lemma_offload_that_filled_slot, lemma_filled_first,
};
#[cfg(verus_keep_ghost)]
use crate::session::upload_fit::is_restore_upload;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::entries::lemma_launches_on_range;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_unfinished;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_byte_in_buffer;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Events in the records' order
/// Event `e` of the records.
spec fn ev_at(r: Run, e: EventRef) -> EventExecution {
    r.invocations[e.step as int].units[e.unit as int].events[e.local as int]
}

/// Occurrence `e` is an event of the records.
spec fn in_steps(r: Run, e: EventRef) -> bool {
    e.step < r.invocations.len() && e.unit < r.invocations[e.step as int].units.len() && e.local
        < r.invocations[e.step as int].units[e.unit as int].events.len()
}

/// The two memories hold the same byte at `x`, or none.
spec fn same_there(a: Mem, b: Mem, x: Addr) -> bool {
    (a.bytes.contains_key(x) <==> b.bytes.contains_key(x)) && (a.bytes.contains_key(x)
        ==> a.bytes[x] == b.bytes[x])
}

/// `f` comes before `e`, and after `w` if there is one.
spec fn between(w: Option<EventRef>, f: EventRef, e: EventRef) -> bool {
    ref_lt(f, e) && (w matches Some(g) ==> ref_lt(g, f))
}

/// What `w` left, or the run's first memory.
spec fn left_by(r: Run, w: Option<EventRef>) -> Mem {
    match w {
        Some(g) => ev_at(r, g).m1,
        None => r.trace.mem0,
    }
}

/// The records are the submitted ones, written from the trace, and those up to `hr.k` replay their
/// ops.
spec fn replayed(d: Deployment, r: Run, hr: HostRun) -> bool {
    &&& plans_run(d, hr.records) && r.invocations == written(d, hr.records, r.trace, hr.bodies)
    &&& invocations_replay_through(d, r, hr.last_record)
}

/// The event before `e`, which is not the first one.
spec fn before(r: Run, e: EventRef) -> EventRef {
    if e.local > 0 {
        EventRef { local: (e.local - 1) as nat, ..e }
    } else if e.unit > 0 {
        let u = (e.unit - 1) as nat;
        EventRef {
            step: e.step,
            unit: u,
            local: (r.invocations[e.step as int].units[u as int].events.len() - 1) as nat,
        }
    } else {
        let k = (e.step - 1) as nat;
        let u = (r.invocations[k as int].units.len() - 1) as nat;
        EventRef {
            step: k,
            unit: u,
            local: (r.invocations[k as int].units[u as int].events.len() - 1) as nat,
        }
    }
}

/// Record `k` is a chain of units, each of them a chain of events, and it ends where the next one
/// starts.
proof fn lemma_shape_at(d: Deployment, r: Run, hr: HostRun, k: int)
    requires
        replayed(d, r, hr),
        0 <= k < r.invocations.len(),
    ensures
        invocation_shape_ok(d, r.invocations[k]),
        k + 1 < r.invocations.len() ==> invocation_exit(r.invocations[k]) == invocation_entry(
            r.invocations[k + 1],
        ),
{
    lemma_written_shape(d, hr.records, r.trace, hr.bodies);
}

/// The event before `e` ends where `e` starts.
proof fn lemma_before(d: Deployment, r: Run, hr: HostRun, e: EventRef)
    requires
        replayed(d, r, hr),
        in_steps(r, e) && (e.step > 0 || e.unit > 0 || e.local > 0),
    ensures
        in_steps(r, before(r, e)) && ref_lt(before(r, e), e),
        ev_at(r, before(r, e)).m1 == ev_at(r, e).m0,
{
    // Hidden: 106,437 with it, 134,843 without (dearest of four seeds).
    hide(replayed);
    let (k, u) = (e.step as int, e.unit as int);
    lemma_shape_at(d, r, hr, k);
    let st = r.invocations[k];
    if e.local > 0 {
        assert(event_chain_ok(st.units[u]));
        assert(st.units[u].events[e.local - 1].m1 == st.units[u].events[e.local - 1 + 1].m0);
    } else if e.unit > 0 {
        assert(event_chain_ok(st.units[u - 1]));
        assert(exit(st.units[u - 1]) == entry(st.units[u - 1 + 1]));
    } else {
        lemma_shape_at(d, r, hr, k - 1);
        let sp = r.invocations[k - 1];
        assert(event_chain_ok(sp.units[sp.units.len() - 1]));
    }
}

/// No event comes between the event before `e` and `e`.
proof fn lemma_none_between(r: Run, e: EventRef, f: EventRef)
    requires
        e.step > 0 || e.unit > 0 || e.local > 0,
        in_steps(r, f) && ref_lt(f, e),
    ensures
        f == before(r, e) || ref_lt(f, before(r, e)),
{
}

/// An event keeps a byte that none of its ops stores.
proof fn lemma_event_leaves(d: Deployment, r: Run, hr: HostRun, e: EventRef, x: Addr)
    requires
        replayed(d, r, hr),
        in_steps(r, e) && e.step <= hr.last_record,
        forall|j: int|
            0 <= j < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[j]) == e
                ==> !r.trace.ops[j].event.stores.contains(x),
    ensures
        same_there(ev_at(r, e).m0, ev_at(r, e).m1, x),
{
    if exists|c: int| 0 <= c < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[c]) == e {
        let c = choose|c: int| 0 <= c < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[c]) == e;
        assert(r.trace.ops[c].step == e.step && r.trace.ops[c].unit == e.unit
            && r.trace.ops[c].local == e.local);
        lemma_replayed(d, r, hr.last_record, c);
    } else {
        lemma_written_shape(d, hr.records, r.trace, hr.bodies);
        lemma_written_no_op(d, hr.records, r.trace, hr.bodies, e);
    }
}

/// **A byte stays from `w` to `e`** when no op of an event between them stores it.
proof fn lemma_byte_stays(
    d: Deployment,
    r: Run,
    hr: HostRun,
    w: Option<EventRef>,
    e: EventRef,
    x: Addr,
)
    requires
        replayed(d, r, hr),
        in_steps(r, e) && e.step <= hr.last_record,
        w matches Some(g) ==> in_steps(r, g) && ref_lt(g, e),
        forall|j: int|
            0 <= j < r.trace.ops.len() && between(w, op_ref(#[trigger] r.trace.ops[j]), e)
                ==> !r.trace.ops[j].event.stores.contains(x),
    ensures
        same_there(left_by(r, w), ev_at(r, e).m0, x),
    decreases e.step, e.unit, e.local,
{
    if e.step == 0 && e.unit == 0 && e.local == 0 {
        lemma_written_shape(d, hr.records, r.trace, hr.bodies);
        assert(invocation_entry(r.invocations[0]) == ev_at(r, e).m0);
    } else {
        let p = before(r, e);
        lemma_before(d, r, hr, e);
        if w != Some(p) {
            if let Some(g) = w {
                lemma_none_between(r, e, g);
            }
            assert(w matches Some(g) ==> ref_lt(g, p));
            assert forall|j: int|
                0 <= j < r.trace.ops.len() && between(
                    w,
                    op_ref(#[trigger] r.trace.ops[j]),
                    p,
                ) implies !r.trace.ops[j].event.stores.contains(x) by {
                assert(between(w, op_ref(r.trace.ops[j]), e));
            }
            lemma_byte_stays(d, r, hr, w, p, x);
            assert forall|j: int|
                0 <= j < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[j])
                    == p implies !r.trace.ops[j].event.stores.contains(x) by {
                assert(between(w, op_ref(r.trace.ops[j]), e));
            }
            lemma_event_leaves(d, r, hr, p, x);
        }
    }
}

// ---------------------------------------------------------------- One byte on an op's own past
/// The last op below `m` that comes before op `n` and stores `x`, or -1: its byte is what `n`'s
/// past has at `x`.
proof fn lemma_past_last(d: Deployment, r: Run, n: int, m: int, x: Addr) -> (w: int)
    requires
        0 <= m <= r.trace.ops.len(),
    ensures
        -1 <= w < m,
        w >= 0 ==> hb(d, run_fences(r), r.trace, w, n) && r.trace.ops[w].event.stores.contains(x)
            && same_there(past_mem_of_ops_below(d, r, n, m), r.trace.ops[w].event.m1, x),
        w < 0 ==> same_there(past_mem_of_ops_below(d, r, n, m), r.trace.mem0, x),
        forall|j: int|
            w < j < m && hb(d, run_fences(r), r.trace, j, n) ==> !(
            #[trigger] r.trace.ops[j]).event.stores.contains(x),
    decreases m,
{
    if m <= 0 {
        -1
    } else if hb(d, run_fences(r), r.trace, m - 1, n) && r.trace.ops[m - 1].event.stores.contains(
        x,
    ) {
        m - 1
    } else {
        lemma_past_last(d, r, n, m - 1, x)
    }
}

// ---------------------------------------------------------------- The two orders have one last
// writer
/// What is known of the run: the ops of the records up to `hr.k` stayed in their contracts, no two
/// calls race, and an op that is ordered before another comes before it in the trace and in the
/// records.
spec fn ordered(d: Deployment, r: Run, hr: HostRun) -> bool {
    &&& replayed(d, r, hr) && writers_ctx(d, r) && ops_ok_through(d, r, hr.last_record)
        && contracts_apart(d, r)
    &&& device_trace_linearizes_hb(d, r) && plans_forward(d) && fences_forward(r)
}

/// A host byte that an op of the records up to `hr.k` stored is one that its contract may write.
proof fn lemma_stored(d: Deployment, r: Run, hr: HostRun, j: int, x: Addr)
    requires
        ordered(d, r, hr),
        0 <= j < r.trace.ops.len() && r.trace.ops[j].step <= hr.last_record,
        r.trace.ops[j].event.stores.contains(x),
    ensures
        contract_writes(d, r, j).contains(x),
{
    reveal(ops_ok_through);
    assert(op_event_ok(d, r, j) && pre_at(d, r, j));
}

/// What a contract may write at the record's memory it may write at the trace's.
proof fn lemma_writes_there(d: Deployment, r: Run, j: int, x: Addr)
    requires
        writers_ctx(d, r),
        0 <= j < r.trace.ops.len(),
        event_write_bytes(d, r, op_ref(r.trace.ops[j])).contains(x) && is_host(d.devices, x.device),
    ensures
        contract_writes(d, r, j).contains(x),
{
    let o = r.trace.ops[j];
    let (k, q, u, l) = (o.step as int, o.plan, o.unit as int, o.local as int);
    let args = r.invocations[k].args;
    let e = contract_of(d, q, u).events[l];
    let mr = r.invocations[k].units[u].events[l].m0;
    lemma_submission_prefix_rules(d, r);
    assert(o.step < r.invocations.len() && q == r.invocations[k].plan);
    assert(op_in_plan(d, r.trace.ops[j]) && invocation_args_ok(d, r.invocations[k]));
    assert(args_ok(d, q, args) && plan_event(d, q, u, l));
    assert(event_of(d, r, op_ref(o)) == e);
    assert(views_write_bytes(mr, args, e.writes).contains(x)) by {
        reveal(event_write_bytes);
        let w = choose|w: int|
            0 <= w < e.writes.len() && #[trigger] view_write_bytes(mr, args, e.writes[w]).contains(
                x,
            );
        assert(view_write_bytes(mr, args, e.writes[w]).contains(x));
    }
    assert(host_byte_in_buffer(d, q, args, e, mr, x)) by {
        reveal(host_bytes_in_buffers);
    }
    reveal(host_byte_in_buffer);
    let b = choose|b: BufferId|
        d.plans[q as int].frame.buffers.contains_key(b) && is_host(
            d.devices,
            buffer_device(d.plans[q as int].frame, b),
        ) && event_accesses(e, b) && #[trigger] buffer_bytes(
            args,
            d.plans[q as int].frame,
            b,
        ).contains(x) && (views_write_bytes(mr, args, e.writes).contains(x) ==> event_writes_buffer(
            e,
            b,
        ));
    assert(event_writes_buffer(e, b));
    reveal(host_writes_fixed);
    assert(views_write_bytes(mr, args, e.writes) == views_write_bytes(o.event.m0, args, e.writes));
}

/// Two ops whose contracts may write one byte are ordered.
proof fn lemma_writers_ordered(d: Deployment, r: Run, i: int, j: int, x: Addr)
    requires
        contracts_apart(d, r),
        0 <= i < r.trace.ops.len() && 0 <= j < r.trace.ops.len() && i != j,
        contract_writes(d, r, i).contains(x) && contract_writes(d, r, j).contains(x),
    ensures
        hb(d, run_fences(r), r.trace, i, j) || hb(d, run_fences(r), r.trace, j, i),
{
    reveal(contracts_apart);
    if !hb(d, run_fences(r), r.trace, i, j) && !hb(d, run_fences(r), r.trace, j, i) {
        assert(ops_unordered(d, r, i, j));
        assert(contract_consults(d, r, j).contains(x));
    }
}

/// Along a path of direct edges the positions of the ops in the trace ascend.
proof fn lemma_path_rises(d: Deployment, r: Run, path: Seq<int>, k: int)
    requires
        device_trace_linearizes_hb(d, r),
        1 <= k < path.len(),
        forall|q: int| 0 <= q < path.len() ==> 0 <= #[trigger] path[q] < r.trace.ops.len(),
        forall|q: int|
            #![trigger path[q]]
            0 <= q < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[q]],
                r.trace.ops[path[q + 1]],
            ),
    ensures
        path[0] < path[k],
    decreases k,
{
    if k > 1 {
        lemma_path_rises(d, r, path, k - 1);
    }
    let (a, b) = (path[k - 1], path[k]);
    assert(path[k - 1 + 1] == b);
    assert(hb_edge(d, run_fences(r), r.trace.ops[a], r.trace.ops[b]));
    reveal(device_trace_linearizes_hb);
}

/// If one op is ordered before another, it comes first in the trace and in the records.
proof fn lemma_orders(d: Deployment, r: Run, hr: HostRun, i: int, j: int)
    requires
        ordered(d, r, hr),
        hb(d, run_fences(r), r.trace, i, j),
    ensures
        i < j && ref_lt(op_ref(r.trace.ops[i]), op_ref(r.trace.ops[j])),
{
    let path = choose|path: Seq<int>|
        #![trigger path.len(), path[0]]
        path.len() >= 2 && path[0] == i && path.last() == j && (forall|k: int|
            0 <= k < path.len() ==> 0 <= #[trigger] path[k] < r.trace.ops.len()) && (forall|k: int|
            #![trigger path[k]]
            0 <= k < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[k]],
                r.trace.ops[path[k + 1]],
            ));
    lemma_path_rises(d, r, path, path.len() - 1);
    lemma_hb_submission(d, r, i, j);
}

/// Every op that stores `x` before the readback `i0` in the records is the last such op `w` on the
/// readback's own past, or comes before `w`.
proof fn lemma_one_last(d: Deployment, r: Run, hr: HostRun, at: (int, int, int), x: Addr)
    requires
        ordered(d, r, hr),
        ({
            let (i0, w, j) = at;
            &&& 0 <= i0 < r.trace.ops.len() && r.trace.ops[i0].step <= hr.last_record
                && contract_writes(d, r, i0).contains(x)
            &&& -1 <= w < i0 && (w >= 0 ==> hb(d, run_fences(r), r.trace, w, i0)
                && r.trace.ops[w].event.stores.contains(x))
            &&& forall|c: int|
                w < c < i0 && hb(d, run_fences(r), r.trace, c, i0) ==> !(
                #[trigger] r.trace.ops[c]).event.stores.contains(x)
            &&& 0 <= j < r.trace.ops.len() && r.trace.ops[j].event.stores.contains(x) && ref_lt(
                op_ref(r.trace.ops[j]),
                op_ref(r.trace.ops[i0]),
            )
        }),
    ensures
        at.1 >= 0 && !ref_lt(op_ref(r.trace.ops[at.1]), op_ref(r.trace.ops[at.2])),
{
    let (i0, w, j) = at;
    lemma_stored(d, r, hr, j, x);
    lemma_writers_ordered(d, r, i0, j, x);
    if hb(d, run_fences(r), r.trace, i0, j) {
        lemma_orders(d, r, hr, i0, j);
    }
    lemma_orders(d, r, hr, j, i0);
    assert(j <= w);
    if j != w {
        lemma_orders(d, r, hr, w, i0);
        lemma_stored(d, r, hr, w, x);
        lemma_writers_ordered(d, r, j, w, x);
        if hb(d, run_fences(r), r.trace, w, j) {
            lemma_orders(d, r, hr, w, j);
        }
        lemma_orders(d, r, hr, j, w);
    }
}

/// For an op of the records up to `hr.k` and a byte that it stored, the op left in the trace what
/// its event left in the records.
proof fn lemma_store_replayed(d: Deployment, r: Run, hr: HostRun, w: int, x: Addr)
    requires
        ordered(d, r, hr),
        0 <= w < r.trace.ops.len() && r.trace.ops[w].step <= hr.last_record,
        r.trace.ops[w].event.stores.contains(x),
    ensures
        in_steps(r, op_ref(r.trace.ops[w])) && same_there(
            r.trace.ops[w].event.m1,
            ev_at(r, op_ref(r.trace.ops[w])).m1,
            x,
        ),
{
    lemma_submission_prefix_rules(d, r);
    lemma_replayed(d, r, hr.last_record, w);
}

/// **What a readback left on its own past is what a later event `e` starts from in the records**,
/// at a host byte that the readback's contract writes and that no op between the two stores.
proof fn lemma_left_there(d: Deployment, r: Run, hr: HostRun, i0: int, e: EventRef, x: Addr)
    requires
        ordered(d, r, hr),
        0 <= i0 < r.trace.ops.len() && ref_lt(op_ref(r.trace.ops[i0]), e),
        in_steps(r, e) && e.step <= hr.last_record,
        event_write_bytes(d, r, op_ref(r.trace.ops[i0])).contains(x) && is_host(
            d.devices,
            x.device,
        ),
        forall|j: int|
            0 <= j < r.trace.ops.len() && between(
                Some(op_ref(r.trace.ops[i0])),
                op_ref(#[trigger] r.trace.ops[j]),
                e,
            ) ==> !r.trace.ops[j].event.stores.contains(x),
    ensures
        same_there(past_run(d, r).trace.ops[i0].event.m1, ev_at(r, e).m0, x),
{
    let o = r.trace.ops[i0];
    let e0 = op_ref(o);
    assert(past_run(d, r).trace.ops[i0] == past_op(d, r, i0));
    let left = apply(past_mem(d, r, i0), o.event);
    if o.event.stores.contains(x) {
        lemma_store_replayed(d, r, hr, i0, x);
        lemma_byte_stays(d, r, hr, Some(e0), e, x);
        assert(same_there(left, o.event.m1, x));
    } else {
        let w = lemma_past_last(d, r, i0, i0, x);
        let we = if w >= 0 {
            Some(op_ref(r.trace.ops[w]))
        } else {
            None
        };
        assert(same_there(left, past_mem(d, r, i0), x));
        lemma_writes_there(d, r, i0, x);
        if w >= 0 {
            lemma_orders(d, r, hr, w, i0);
            lemma_store_replayed(d, r, hr, w, x);
        }
        assert forall|j: int|
            0 <= j < r.trace.ops.len() && between(
                we,
                op_ref(#[trigger] r.trace.ops[j]),
                e,
            ) implies !r.trace.ops[j].event.stores.contains(x) by {
            let f = op_ref(r.trace.ops[j]);
            if r.trace.ops[j].event.stores.contains(x) {
                if ref_lt(e0, f) {
                    assert(between(Some(e0), f, e));
                } else if f == e0 {
                    lemma_submission_prefix_rules(d, r);
                    assert(j == i0);
                } else {
                    lemma_one_last(d, r, hr, (i0, w, j), x);
                }
            }
        }
        lemma_byte_stays(d, r, hr, we, e, x);
    }
}

// ---------------------------------------------------------------- The upload
/// Every event of a record up to `k` has its op.
proof fn lemma_op_of(d: Deployment, r: Run, k: nat, e: EventRef) -> (i: int)
    requires
        invocations_complete(d, r, k as int),
        in_steps(r, e) && e.step <= k,
    ensures
        0 <= i < r.trace.ops.len() && op_ref(r.trace.ops[i]) == e,
{
    let (k2, u, j) = (e.step as int, e.unit as int, e.local as int);
    assert(has_op(r, k2, u, j)) by {
        reveal(invocations_complete);
    }
    reveal(has_op);
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == k2 && r.trace.ops[i].unit
            == u && r.trace.ops[i].local == j;
    assert(op_ref(r.trace.ops[i]) == e);
    i
}

/// Every part of an event of a record up to `k` is in its device's log.
proof fn lemma_part_in_log(d: Deployment, r: Run, k: nat, e: EventRef, dev: DeviceId) -> (n: int)
    requires
        invocations_complete(d, r, k as int),
        in_steps(r, e) && e.step <= k,
        parts(d, r, e).contains(dev),
    ensures
        logged(r.logs, dev, n, e),
{
    let (k2, u, j) = (e.step as int, e.unit as int, e.local as int);
    let g = EventRef { step: k2 as nat, unit: u as nat, local: j as nat };
    assert(g == e);
    reveal(invocations_complete);
    assert(parts(d, r, EventRef { step: k2 as nat, unit: u as nat, local: j as nat }).contains(
        dev,
    ));
    choose|n: int| #[trigger]
        logged(r.logs, dev, n, EventRef { step: k2 as nat, unit: u as nat, local: j as nat })
}

/// The event of an op is an event of the run, and some device takes part in it.
proof fn lemma_op_part(d: Deployment, r: Run, j: int) -> (dev: DeviceId)
    requires
        submission_prefix_rules(d, r) && events_touch_own_devices(d),
        0 <= j < r.trace.ops.len() && op_in_plan(d, r.trace.ops[j]),
    ensures
        is_event(d, r, op_ref(r.trace.ops[j])) && in_steps(r, op_ref(r.trace.ops[j])),
        parts(d, r, op_ref(r.trace.ops[j])).contains(dev),
{
    let o = r.trace.ops[j];
    lemma_ops_name_events(d, r);
    let ev = contract_of(d, o.plan, o.unit as int).events[o.local as int];
    assert(ev.launches.len() > 0) by {
        let q = o.plan as int;
        assert(contract_of(d, q as nat, o.unit as int).events[o.local as int] == ev);
    }
    assert(event_of(d, r, op_ref(o)) == ev && launched_on(ev, ev.launches[0].device));
    ev.launches[0].device
}

/// The event of an op of the records up to `k` is in some device's log.
proof fn lemma_op_in_log(d: Deployment, r: Run, k: nat, j: int) -> (at: (DeviceId, int))
    requires
        unfinished_physical(d, r, k),
        0 <= j < r.trace.ops.len() && r.trace.ops[j].step <= k,
    ensures
        logged(r.logs, at.0, at.1, op_ref(r.trace.ops[j])) && is_event(
            d,
            r,
            op_ref(r.trace.ops[j]),
        ),
{
    assert(submission_prefix_rules(d, r) && events_touch_own_devices(d) && op_in_plan(
        d,
        r.trace.ops[j],
    ) && invocations_complete(d, r, k as int)) by {
        lemma_unfinished(d, r, k);
    }
    let dev = lemma_op_part(d, r, j);
    let n = lemma_part_in_log(d, r, k, op_ref(r.trace.ops[j]), dev);
    (dev, n)
}

/// A host byte that an op of the records up to `hr.k` stored is one that its event writes, at the
/// record's memory.
proof fn lemma_stored_there(d: Deployment, r: Run, hr: HostRun, j: int, x: Addr)
    requires
        ordered(d, r, hr),
        0 <= j < r.trace.ops.len() && r.trace.ops[j].step <= hr.last_record,
        r.trace.ops[j].event.stores.contains(x) && is_host(d.devices, x.device),
    ensures
        event_write_bytes(d, r, op_ref(r.trace.ops[j])).contains(x),
{
    lemma_stored(d, r, hr, j, x);
    lemma_writes_at_record(d, r, j, x);
}

/// No op of an event between the readback `from` and the upload `up` stores a byte of the slot:
/// each such event is in a log, and no logged event wrote the slot in between (`slot_untouched`).
proof fn lemma_untouched(
    d: Deployment,
    r: Run,
    hr: HostRun,
    up: (DeviceId, int, EventRef),
    from: (int, EventRef),
    j: int,
    x: Addr,
)
    requires
        unfinished_physical(d, r, hr.last_record) && ordered(d, r, hr),
        kept_from(d, r, up.0, (up.1, up.2), from),
        up.2.step <= hr.last_record,
        host_bytes(d, r, up.2).contains(x) && is_host(d.devices, x.device),
        0 <= j < r.trace.ops.len() && between(Some(from.1), op_ref(r.trace.ops[j]), up.2),
    ensures
        !r.trace.ops[j].event.stores.contains(x),
{
    let f = op_ref(r.trace.ops[j]);
    if r.trace.ops[j].event.stores.contains(x) {
        lemma_stored_there(d, r, hr, j, x);
        let at = lemma_op_in_log(d, r, hr.last_record, j);
        assert(slot_untouched(d, r, up.0, up.2, from.1)) by {
            reveal(kept_from);
        }
        reveal(slot_untouched);
        assert(logged(r.logs, at.0, at.1, f) && is_event(d, r, f) && ref_lt(from.1, f));
        assert(!event_write_bytes(d, r, f).disjoint(host_bytes(d, r, up.2)));
        assert(ref_lt(up.2, f));
    }
}

/// **A byte of the slot is, at the upload's start in the records, what the readback `i0` left on
/// its own past.**
proof fn lemma_host_cache_slot_byte(
    d: Deployment,
    r: Run,
    hr: HostRun,
    up: (DeviceId, int, EventRef),
    from: (int, EventRef),
    i0: int,
    x: Addr,
)
    requires
        unfinished_physical(d, r, hr.last_record) && ordered(d, r, hr),
        kept_from(d, r, up.0, (up.1, up.2), from),
        in_steps(r, up.2) && up.2.step <= hr.last_record,
        ref_lt(from.1, up.2) && event_write_bytes(d, r, from.1) == host_bytes(d, r, up.2),
        host_bytes(d, r, up.2).contains(x) && is_host(d.devices, x.device),
        0 <= i0 < r.trace.ops.len() && op_ref(r.trace.ops[i0]) == from.1,
    ensures
        same_there(past_run(d, r).trace.ops[i0].event.m1, ev_at(r, up.2).m0, x),
{
    hide(ordered);
    assert forall|j: int|
        0 <= j < r.trace.ops.len() && between(
            Some(op_ref(r.trace.ops[i0])),
            op_ref(#[trigger] r.trace.ops[j]),
            up.2,
        ) implies !r.trace.ops[j].event.stores.contains(x) by {
        lemma_untouched(d, r, hr, up, from, j, x);
    }
    lemma_left_there(d, r, hr, i0, up.2, x);
}

/// The words of an upload's one call are those that its launch receives at the record's memory.
proof fn lemma_restore_upload_call(d: Deployment, r: Run, u: (DeviceId, int), e: EventRef)
    requires
        submission_prefix_rules(d, r),
        kept_upload(d, r, u.0, u.1, e),
        r.logs[u.0][u.1]->Op_sent.len() == 1,
    ensures
        r.logs[u.0][u.1] is Op,
        r.logs[u.0][u.1]->Op_sent[0].words == received(
            event_of(d, r, e).launches[0],
            r.invocations[e.step as int].args,
            ev_at(r, e).m0,
        ),
{
    let s = r.logs[u.0][u.1];
    assert(submitted_launches_ok(d, r)) by {
        reveal(submission_prefix_rules);
    }
    assert(s is Op && s->Op_at == e && r.logs.contains_key(u.0) && 0 <= u.1 < r.logs[u.0].len()
        && is_upload(d, r, e)) by {
        reveal(kept_upload);
        reveal(entry_has);
    }
    assert(calls_match_launches(d, r, e, u.0, s->Op_sent));
    let ls = event_of(d, r, e).launches;
    assert(ls.len() == 1) by {
        reveal(is_upload);
    }
    lemma_launches_on_range(ls, u.0);
    assert(sent_matches(d, r, e, 0, s->Op_sent[0])) by {
        reveal(calls_match_launches);
        assert(launches_on(ls, u.0)[0] == 0);
    }
    reveal(sent_matches);
}

/// The three words of the upload's call as the record's memory gives them (its slot, its
/// destination and its length) are those of the one copy in its entry.
proof fn lemma_restore_upload_words(
    d: Deployment,
    r: Run,
    u: (DeviceId, int),
    at: (int, int),
    nm: (Addr, Addr, Seq<u8>),
)
    requires
        submission_prefix_rules(d, r),
        0 <= at.0 && 0 <= at.1,
        kept_upload(d, r, u.0, u.1, EventRef { step: at.0 as nat, unit: at.1 as nat, local: 0 }),
        sends_the_slot(
            d,
            r,
            r.logs[u.0][u.1],
            EventRef { step: at.0 as nat, unit: at.1 as nat, local: 0 },
        ),
        r.invocations[at.0].units[at.1].args == r.invocations[at.0].args,
        upload_words(r, at.0, at.1, contract_of(d, r.invocations[at.0].plan, at.1), nm),
    ensures
        r.logs[u.0][u.1] is Op && one_copy(r.logs[u.0][u.1]->Op_sent[0], (nm.0, nm.1, nm.2.len())),
        byte_range(nm.0, nm.2.len()) == host_bytes(
            d,
            r,
            EventRef { step: at.0 as nat, unit: at.1 as nat, local: 0 },
        ),
{
    let e = EventRef { step: at.0 as nat, unit: at.1 as nat, local: 0 };
    let s = r.logs[u.0][u.1];
    reveal(sends_the_slot);
    lemma_restore_upload_call(d, r, u, e);
    let c = choose|c: (Addr, Addr, nat)| #[trigger]
        one_copy(s->Op_sent[0], c) && byte_range(c.0, c.2) == host_bytes(d, r, e) && byte_range(
            c.1,
            c.2,
        ) == event_write_bytes(d, r, e);
    let w = seq![
        SlotWord::Ptr(Some(c.0)),
        SlotWord::Ptr(Some(c.1)),
        SlotWord::Scalar(Some(c.2 as int), 8),
    ];
    assert(s->Op_sent[0].words == w);
    assert(w[0] == SlotWord::Ptr(Some(c.0)) && w[1] == SlotWord::Ptr(Some(c.1)) && w[2]
        == SlotWord::Scalar(Some(c.2 as int), 8));
    assert(c == (nm.0, nm.1, nm.2.len()));
}

/// Byte `t` of what the upload staged is the byte that was left at byte `t` of its slot.
proof fn lemma_byte_sent(s: Submission, left: Mem, b: Mem, nm: (Addr, Addr, Seq<u8>), t: int)
    requires
        s is Op && s->Op_staged == Some(b) && one_copy(s->Op_sent[0], (nm.0, nm.1, nm.2.len())),
        sent_what_was_left(s, left) && staged_holds(b, nm),
        0 <= t < nm.2.len(),
    ensures
        left.bytes.contains_key(addr_plus(nm.0, t)) && left.bytes[addr_plus(nm.0, t)] == nm.2[t],
{
    let c = (nm.0, nm.1, nm.2.len());
    assert(addr_plus(c.0, t) == addr_plus(nm.0, t) && addr_plus(c.1, t) == addr_plus(nm.1, t));
    reveal(sent_what_was_left);
    assert(one_copy(s->Op_sent[0], c) && 0 <= t < c.2);
    assert(b.bytes.contains_key(addr_plus(nm.1, t)) && b.bytes[addr_plus(nm.1, t)] == nm.2[t]);
}

/// An upload's entry is in the log of a GPU.
proof fn lemma_restore_upload_on_device(d: Deployment, r: Run, u: (DeviceId, int), e: EventRef)
    requires
        submitted_launches_ok(d, r) && kept_upload(d, r, u.0, u.1, e),
    ensures
        !is_host(d.devices, u.0),
{
    reveal(kept_upload);
    reveal(entry_has);
    assert(r.logs[u.0][u.1]->Op_at == e && parts(d, r, e).contains(u.0));
    reveal(is_upload);
    assert(launched_on(event_of(d, r, e), u.0));
}

/// What the session says of `e`, an upload out of the host cache that staged `b`. `source.0` is its
/// log entry, `source.1` the log entry and the event of the readback that filled its slot, and
/// `source.2` the op of that readback. The upload sent what the readback left.
spec fn restore_upload_source(
    d: Deployment,
    r: Run,
    e: EventRef,
    b: Option<Mem>,
    source: ((DeviceId, int), (int, EventRef), int),
) -> bool {
    let (u, from, i0) = source;
    &&& kept_upload(d, r, u.0, u.1, e) && kept_from(d, r, u.0, (u.1, e), from)
    &&& r.logs[u.0][u.1] is Op && r.logs[u.0][u.1]->Op_staged == b
    &&& ref_lt(from.1, e) && event_write_bytes(d, r, from.1) == host_bytes(d, r, e)
    &&& forall|x: Addr| #[trigger] host_bytes(d, r, e).contains(x) ==> is_host(d.devices, x.device)
    &&& 0 <= i0 < r.trace.ops.len() && op_ref(r.trace.ops[i0]) == from.1
    &&& sent_what_was_left(r.logs[u.0][u.1], past_run(d, r).trace.ops[i0].event.m1)
}

/// For an upload out of the host cache that ran: its entry, the entry of the readback that filled
/// its slot, and that readback's op.
proof fn lemma_restore_upload_source(d: Deployment, r: Run, k: nat, i: int) -> (source: (
    (DeviceId, int),
    (int, EventRef),
    int,
))
    requires
        unfinished_physical(d, r, k) && restore_uploads_send_offloaded_bytes(d, r),
        0 <= i < r.trace.ops.len() && r.trace.ops[i].step <= k && invocation_shape_ok(
            d,
            r.invocations[r.trace.ops[i].step as int],
        ),
        r.trace.ops[i].staged is Some && !op_on_host(d, r.trace.ops[i]) && is_restore_upload(
            d,
            r,
            i,
        ),
    ensures
        restore_upload_source(d, r, op_ref(r.trace.ops[i]), r.trace.ops[i].staged, source),
{
    let e = op_ref(r.trace.ops[i]);
    assert(submission_prefix_rules(d, r) && invocations_args_ok(d, r) && seal_physical(d)
        && device_ran_logged_calls(d, r) && invocations_complete(d, r, k as int)
        && completion_reports_truthful(d, r) && device_trace_linearizes_hb(d, r)) by {
        lemma_unfinished(d, r, k);
    }
    let u = lemma_restore_upload_entry(d, r, i);
    let from = lemma_offload_that_filled_slot(d, r, u.0, u.1, e);
    let i0 = lemma_op_of(d, r, k, from.1);
    assert(!is_host(d.devices, u.0) && logged(r.logs, u.0, u.1, e)) by {
        reveal(kept_upload);
        lemma_submission_prefix_rules(d, r);
        lemma_restore_upload_on_device(d, r, u, e);
    }
    lemma_filled_first(d, r, u.0, (u.1, i), (from.0, i0));
    assert(sent_what_was_left(r.logs[u.0][u.1], past_run(d, r).trace.ops[i0].event.m1)) by {
        reveal(restore_uploads_send_offloaded_bytes);
        assert(kept_from(
            d,
            r,
            u.0,
            (u.1, op_ref(r.trace.ops[i])),
            (from.0, op_ref(r.trace.ops[i0])),
        ));
    }
    (u, from, i0)
}

/// An op whose unit is not host-built runs on no host.
proof fn lemma_restore_upload_off_host(d: Deployment, r: Run, k: nat, i: int)
    requires
        unfinished_physical(d, r, k),
        0 <= i < r.trace.ops.len() && !unit_host_built(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ),
    ensures
        !op_on_host(d, r.trace.ops[i]) && r.trace.ops[i].step < r.invocations.len()
            && r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan,
{
    assert(submission_prefix_rules(d, r) && op_in_plan(d, r.trace.ops[i])) by {
        lemma_unfinished(d, r, k);
    }
    lemma_ops_name_events(d, r);
    reveal(op_on_host);
}

/// The run's facts give `ordered`.
proof fn lemma_ordered(d: Deployment, r: Run, hr: HostRun)
    requires
        unfinished_physical(d, r, hr.last_record),
        plans_run(d, hr.records) && r.invocations == written(d, hr.records, r.trace, hr.bodies),
        writers_ctx(d, r) && ops_ok_through(d, r, hr.last_record),
    ensures
        ordered(d, r, hr) && submission_prefix_rules(d, r),
{
    lemma_unfinished(d, r, hr.last_record);
    lemma_submission_prefix_rules(d, r);
}

/// Byte `t` of the slot that `nm` names holds byte `t` of `nm.2`.
// verus-lint: allow(bytes): repeats the core memory model's bytes (Mem.bytes)
#[verifier::opaque]
spec fn byte_there(m: Mem, nm: (Addr, Addr, Seq<u8>), t: int) -> bool {
    m.bytes.contains_key(addr_plus(nm.0, t)) && m.bytes[addr_plus(nm.0, t)] == nm.2[t]
}

/// `byte_there` for all bytes, written out. It is a lemma of its own so that the solver has no
/// other facts here. Each half of the conclusion is a trigger, so a caller may ask for either one.
proof fn lemma_bytes_there(m: Mem, nm: (Addr, Addr, Seq<u8>))
    requires
        forall|t: int| 0 <= t < nm.2.len() ==> #[trigger] byte_there(m, nm, t),
    ensures
        forall|t: int|
            #![trigger m.bytes.contains_key(addr_plus(nm.0, t))]
            #![trigger m.bytes[addr_plus(nm.0, t)]]
            0 <= t < nm.2.len() ==> m.bytes.contains_key(addr_plus(nm.0, t)) && m.bytes[addr_plus(
                nm.0,
                t,
            )] == nm.2[t],
{
    assert forall|t: int|
        #![trigger m.bytes.contains_key(addr_plus(nm.0, t))]
        #![trigger m.bytes[addr_plus(nm.0, t)]]
        0 <= t < nm.2.len() implies m.bytes.contains_key(addr_plus(nm.0, t)) && m.bytes[addr_plus(
        nm.0,
        t,
    )] == nm.2[t] by {
        assert(byte_there(m, nm, t));
        reveal(byte_there);
    }
}

/// Byte `t` that `e`, an upload out of the host cache, staged is in its slot at the upload's start
/// in the records: the readback left it there (`lemma_byte_sent`), and it stayed
/// (`lemma_host_cache_slot_byte`).
proof fn lemma_host_cache_slot_byte_there(
    d: Deployment,
    r: Run,
    hr: HostRun,
    e: EventRef,
    source: ((DeviceId, int), (int, EventRef), int),
    staged: (Mem, (Addr, Addr, Seq<u8>)),
    t: int,
)
    requires
        unfinished_physical(d, r, hr.last_record) && ordered(d, r, hr),
        in_steps(r, e) && e.step <= hr.last_record,
        restore_upload_source(d, r, e, Some(staged.0), source),
        one_copy(
            r.logs[source.0.0][source.0.1]->Op_sent[0],
            (staged.1.0, staged.1.1, staged.1.2.len()),
        ),
        byte_range(staged.1.0, staged.1.2.len()) == host_bytes(d, r, e),
        staged_holds(staged.0, staged.1),
        0 <= t < staged.1.2.len(),
    ensures
        byte_there(ev_at(r, e).m0, staged.1, t),
{
    let (b, nm) = staged;
    let (u, from, i0) = source;
    let left = past_run(d, r).trace.ops[i0].event.m1;
    let x = addr_plus(nm.0, t);
    assert(byte_range(nm.0, nm.2.len()).contains(x));
    assert(host_bytes(d, r, e).contains(x));
    lemma_byte_sent(r.logs[u.0][u.1], left, b, nm, t);
    lemma_host_cache_slot_byte(d, r, hr, (u.0, u.1, e), from, i0, x);
    assert(same_there(left, ev_at(r, e).m0, x));
    reveal(byte_there);
}

/// The same for all bytes.
proof fn lemma_host_cache_slot_bytes(
    d: Deployment,
    r: Run,
    hr: HostRun,
    e: EventRef,
    source: ((DeviceId, int), (int, EventRef), int),
    b: Mem,
    nm: (Addr, Addr, Seq<u8>),
)
    requires
        unfinished_physical(d, r, hr.last_record) && ordered(d, r, hr),
        in_steps(r, e) && e.step <= hr.last_record,
        restore_upload_source(d, r, e, Some(b), source),
        one_copy(r.logs[source.0.0][source.0.1]->Op_sent[0], (nm.0, nm.1, nm.2.len())),
        byte_range(nm.0, nm.2.len()) == host_bytes(d, r, e),
        staged_holds(b, nm),
    ensures
        forall|t: int| 0 <= t < nm.2.len() ==> #[trigger] byte_there(ev_at(r, e).m0, nm, t),
{
    assert forall|t: int| 0 <= t < nm.2.len() implies #[trigger] byte_there(
        ev_at(r, e).m0,
        nm,
        t,
    ) by {
        lemma_host_cache_slot_byte_there(d, r, hr, e, source, (b, nm), t);
    }
}

/// **The slot of an upload out of a host cache slot holds the bytes that its call copies**, at the
/// upload's start in the record's memory.
pub(super) proof fn lemma_host_cache_slot_holds(
    d: Deployment,
    r: Run,
    hr: HostRun,
    at: (int, int, int),
    b: Mem,
    nm: (Addr, Addr, Seq<u8>),
)
    requires
        unfinished_physical(d, r, hr.last_record) && restore_uploads_send_offloaded_bytes(d, r),
        plans_run(d, hr.records) && r.invocations == written(d, hr.records, r.trace, hr.bodies),
        writers_ctx(d, r) && ops_ok_through(d, r, hr.last_record),
        0 <= at.0 <= hr.last_record && at.0 < r.invocations.len() && 0 <= at.1
            < r.invocations[at.0].units.len(),
        invocation_shape_ok(d, r.invocations[at.0]),
        upload_ran(r, at.0, at.1, at.2, b) && is_restore_upload(d, r, at.2),
        !unit_host_built(d, r.invocations[at.0].plan, at.1),
        upload_words(r, at.0, at.1, contract_of(d, r.invocations[at.0].plan, at.1), nm)
            && staged_holds(b, nm),
    ensures
        slot_holds(r, at.0, at.1, nm),
{
    let (k2, u, i) = at;
    let e = op_ref(r.trace.ops[i]);
    lemma_ordered(d, r, hr);
    assert(e == EventRef { step: k2 as nat, unit: u as nat, local: 0 } && in_steps(r, e));
    assert(r.trace.ops[i].plan == r.invocations[k2].plan) by {
        lemma_ops_name_events(d, r);
    }
    lemma_restore_upload_off_host(d, r, hr.last_record, i);
    let source = lemma_restore_upload_source(d, r, hr.last_record, i);
    let en = source.0;
    assert(kept_upload(d, r, en.0, en.1, e) && sends_the_slot(d, r, r.logs[en.0][en.1], e)) by {
        reveal(restore_upload_source);
        reveal(kept_from);
    }
    assert(r.invocations[k2].units[u].args == r.invocations[k2].args);
    lemma_restore_upload_words(d, r, en, (k2, u), nm);
    lemma_host_cache_slot_bytes(d, r, hr, e, source, b, nm);
    lemma_bytes_there(ev_at(r, e).m0, nm);
    assert(ev_at(r, e).m0 == r.invocations[k2].units[u].events[0].m0);
}

} // verus!
