//! **What the ops ordered before an upload left in its slot**, each op read on its own past
//! (`lemma_slot_at_start`).
//!
//! `past_mem(i)` replays the stores of the ops ordered before upload `i`, in trace order. Its fill
//! is one of them (`fill_of`) and stored the whole slot, so nothing remains of what earlier ops
//! left there. An op after the fill may not write the slot: every byte that it stored in host
//! memory is in the write bytes of its occurrence (`lemma_store_at_record`), and no occurrence
//! between a fill and its upload has a byte of the slot there (`slot_order::lemma_slot_unwritten`).
//!
//! The trusted premises are read at the cut `i` alone. They ask that every op below `i` met its
//! integer facts on its own past (`entry_facts_hold_below` of `past_run` at `i`), which the
//! induction over the past run has when it asks for the upload's facts. Nothing here reads
//! `host_built_given` or the trace's own memory.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::{Touches, SlotUses};
#[cfg(verus_keep_ghost)]
use crate::session::host_physical::{host_ops_on_host, op_args, op_event, work_fits};
#[cfg(verus_keep_ghost)]
use crate::session::host_work_facts::{host_works_fit, lemma_works_in_views};
#[cfg(verus_keep_ghost)]
use crate::session::slot_order::{
    fill_of, lemma_slot_unwritten, lemma_writes_at, slot_order_ctx, upload_entry, work_left,
    work_slot,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{lemma_holds_agree, DevRange};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    HostWorkEntry, holds_at, host_entries_own, host_memory_truthful, host_thread_logged,
    host_work_did, names_honest, source_contract_unwritten, sources_apart, work_in_views,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::host_buffers_have_one_use;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::host_static::built_launch_once;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_met_below;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// **What bounds the stores of every op of the run, up to a cut**: `device_safe` for kernels and
/// copies, the staged half of `device_ran_logged_calls` for uploads, and `host_memory_truthful` for
/// host work, with the conditions of each.
#[verifier::opaque]
pub(in crate::session) open spec fn stores_ctx(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& engine_duties(d, r)
    &&& device_safe(d, r)
    &&& device_ran_logged_calls(d, r)
    &&& device_trace_ops_wf(d, r.trace)
    &&& built_launch_once(d, r)
    &&& host_buffers_have_one_use(d)
    &&& host_ops_on_host(d, r)
    &&& host_entries_own(d, r)
    &&& host_thread_logged(d, r, ran)
    &&& host_memory_truthful(d, r, ran)
    &&& host_works_fit(d, r, ran)
}

/// `stores_ctx`, from the trusted premises about what ran and their conditions.
pub(in crate::session) proof fn lemma_stores_ctx(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
)
    requires
        engine_duties(d, r) && device_safe(d, r) && device_ran_logged_calls(d, r),
        host_thread_logged(d, r, ran) && host_memory_truthful(d, r, ran) && host_works_fit(
            d,
            r,
            ran,
        ),
        host_ops_on_host(d, r) && host_entries_own(d, r),
        host_buffers_have_one_use(d) && built_launch_once(d, r) && device_trace_ops_wf(d, r.trace),
    ensures
        stores_ctx(d, r, ran),
{
    reveal(stores_ctx);
}

/// Op `j` is ordered before op `i`, and every op below `i` met its integer facts on its own past.
// verus-lint: allow(no-new-open-spec): three facts about one pair of ops, which this proof and `log_there` read together
pub open spec fn ended_below(d: Deployment, r: Run, j: int, i: int) -> bool {
    &&& 0 <= j < i < r.trace.ops.len()
    &&& hb(d, run_fences(r), r.trace, j, i)
    &&& in_order_before(d, r, i)
}

/// An event with a launch on a host makes its unit host-built.
pub(super) proof fn lemma_launched_host(d: Deployment, o: DeviceOp, dev: DeviceId)
    requires
        launched_on(contract_of(d, o.plan, o.unit as int).events[o.local as int], dev),
        o.local < contract_of(d, o.plan, o.unit as int).events.len(),
        is_host(d.devices, dev),
    ensures
        unit_host_built(d, o.plan, o.unit as int),
{
    let c = contract_of(d, o.plan, o.unit as int);
    let l = choose|l: int|
        0 <= l < c.events[o.local as int].launches.len() && (
        #[trigger] c.events[o.local as int].launches[l]).device == dev;
    assert(is_host(d.devices, c.events[o.local as int].launches[l].device));
}

/// **A kernel or a copy stores only within its write views on its own past** (`device_safe`), for a
/// byte in host memory or on a device where op `i` has a part. A collective stores only on the
/// devices that take part, none of them a host, and `device_safe` covers its part there.
pub(super) proof fn lemma_vendor_store(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    j: int,
    i: int,
    x: Addr,
)
    requires
        stores_ctx(d, r, ran),
        ended_below(d, r, j, i),
        !op_engine_built(d, r.trace.ops[j]),
        r.trace.ops[j].event.stores.contains(x),
        is_host(d.devices, x.device) || parts(d, r, op_ref(r.trace.ops[i])).contains(x.device),
    ensures
        views_write_bytes(past_mem(d, r, j), op_args(r, j), op_event(d, r, j).writes).contains(x),
{
    reveal(stores_ctx);
    let p = past_run(d, r);
    let o = r.trace.ops[j];
    let e = ev_of(d, r, j);
    lemma_ops_name_events(d, r);
    assert(op_in_plan(d, r.trace.ops[j]));
    assert(e == event_of(d, r, op_ref(o)));
    assert(e.launches.len() > 0) by {
        let q = o.plan as int;
        assert(contract_of(d, q as nat, o.unit as int).events[o.local as int].launches.len() > 0);
    }
    reveal(device_safe);
    let joint = e.launches.len() > 1;
    let dev = if joint {
        x.device
    } else {
        e.launches[0].device
    };
    if joint {
        assert(is_joint(d, r, j));
        assert(op_before(d, r, j, i));
        reveal(collective_on_participants);
        assert(parts(d, r, op_ref(o)).contains(x.device));
        if is_host(d.devices, x.device) {
            lemma_launched_host(d, o, x.device);
        }
    } else {
        assert(launched_on(e, dev));
    }
    assert(parts(d, r, op_ref(o)).contains(dev));
    assert(part_before(d, r, j, dev, i));
    let q = part_run(d, p, j, dev);
    assert(op_event_ok(d, q, j));
    assert(p.trace.ops[j] == past_op(d, r, j));
    assert(ev_of(d, p, j) == e);
    assert(q.trace.ops[j].event.stores.contains(x) && q.trace.ops[j].event.m0 == past_mem(d, r, j));
    lemma_entry_facts_hold_at(d, p, i, j);
}

/// An op of a unit that is not host-built has no launch on a host.
pub(super) proof fn lemma_off_host(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
)
    requires
        stores_ctx(d, r, ran),
        0 <= i < r.trace.ops.len(),
        !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
    ensures
        !op_on_host(d, r.trace.ops[i]),
{
    let o = r.trace.ops[i];
    assert(op_in_plan(d, r.trace.ops[i])) by {
        reveal(stores_ctx);
    }
    reveal(op_on_host);
    if op_on_host(d, o) {
        let c = contract_of(d, o.plan, o.unit as int);
        let l = choose|l: int|
            0 <= l < c.events[o.local as int].launches.len() && is_host(
                d.devices,
                (#[trigger] c.events[o.local as int].launches[l]).device,
            );
        lemma_launched_host(d, o, c.events[o.local as int].launches[l].device);
    }
}

/// **A staged upload stores only its staged bytes**, which are its occurrence's write bytes
/// (`uploads_staged`).
pub(super) proof fn lemma_staged_store(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    j: int,
    i: int,
    x: Addr,
)
    requires
        stores_ctx(d, r, ran),
        ended_below(d, r, j, i),
        r.trace.ops[j].staged is Some,
        !unit_host_built(d, r.trace.ops[j].plan, r.trace.ops[j].unit as int),
        r.trace.ops[j].event.stores.contains(x),
    ensures
        r.trace.ops[j].staged->Some_0.bytes.contains_key(x),
        event_write_bytes(d, r, op_ref(r.trace.ops[j])).contains(x),
{
    reveal(stores_ctx);
    let o = r.trace.ops[j];
    let e = ev_of(d, r, j);
    lemma_submission_prefix_rules(d, r);
    assert(op_in_plan(d, r.trace.ops[j]));
    assert(e == event_of(d, r, op_ref(o)));
    assert(e.launches.len() == 1) by {
        reveal(built_launch_once);
    }
    let dev = e.launches[0].device;
    assert(launched_on(e, dev));
    assert(parts(d, r, op_ref(o)).contains(dev));
    if is_host(d.devices, dev) {
        lemma_launched_host(d, o, dev);
    }
    lemma_off_host(d, r, ran, j);
    assert(part_before(d, r, j, dev, i));
    assert(staged_op_ok(o));
    reveal(staged_partial_ok);
    assert(o.staged->Some_0.bytes.dom().contains(x));
    let n = choose|n: int| #[trigger]
        logged(r.logs, dev, n, op_ref(r.trace.ops[j])) && entry_ran(d, r, dev, n, r.trace.ops[j]);
    reveal(entry_ran);
    reveal(uploads_staged);
    assert(r.logs[dev][n] is Op && r.logs[dev][n]->Op_at == op_ref(o) && r.logs[dev][n]->Op_staged
        == o.staged);
}

/// **What one host op ordered before the cut did**: the op of host entry `k` did its work on its
/// own past, and the work fits its event there.
proof fn lemma_host_row(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: (DeviceId, int),
    j: int,
    i: int,
)
    requires
        stores_ctx(d, r, ran),
        ended_below(d, r, j, i),
        is_host(d.devices, k.0),
        logged(r.logs, k.0, k.1, op_ref(r.trace.ops[j])),
        ran.contains_key(k),
    ensures
        host_work_did(
            ran[k],
            past_op(d, r, j),
            names_honest(ran) && source_contract_unwritten(d, r, ran[k], j) && sources_apart(ran),
        ),
        work_fits(ran[k], op_event(d, r, j), op_args(r, j), past_mem(d, r, j)),
        ints_hold(op_event(d, r, j).int_pre, past_mem(d, r, j), op_args(r, j)),
{
    reveal(stores_ctx);
    let p = past_run(d, r);
    let o = r.trace.ops[j];
    lemma_ops_name_events(d, r);
    assert(op_in_plan(d, r.trace.ops[j]));
    assert(ev_of(d, r, j) == event_of(d, r, op_ref(o)));
    assert(k == (k.0, k.1));
    assert(parts(d, r, op_ref(o)).contains(k.0)) by {
        reveal(host_entries_own);
    }
    lemma_launched_host(d, o, k.0);
    assert(ev_of(d, r, j).launches.len() == 1) by {
        reveal(built_launch_once);
    }
    assert(part_before(d, r, j, k.0, i));
    lemma_works_in_views(d, r, ran);
    assert(p.trace.ops[j] == past_op(d, r, j));
    assert(host_work_did(
        ran[k],
        p.trace.ops[j],
        names_honest(ran) && source_contract_unwritten(d, r, ran[k], j) && sources_apart(ran),
    )) by {
        reveal(host_memory_truthful);
    }
    assert(work_fits(ran[k], op_event(d, r, j), op_args(r, j), past_mem(d, r, j))) by {
        reveal(host_works_fit);
    }
    lemma_entry_facts_hold_at(d, p, i, j);
}

/// **Host work stores only within its event's write views**: a unit in its slot, which the views
/// name, and a read nowhere.
pub(super) proof fn lemma_host_store(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    j: int,
    i: int,
    x: Addr,
)
    requires
        stores_ctx(d, r, ran),
        ended_below(d, r, j, i),
        unit_host_built(d, r.trace.ops[j].plan, r.trace.ops[j].unit as int),
        r.trace.ops[j].event.stores.contains(x),
    ensures
        views_write_bytes(past_mem(d, r, j), op_args(r, j), op_event(d, r, j).writes).contains(x),
{
    let k = lemma_host_entry(d, r, ran, j);
    lemma_host_row(d, r, ran, k, j, i);
    reveal(host_work_did);
    reveal(work_fits);
    reveal(work_in_views);
    assert(past_op(d, r, j).event.stores.contains(x));
}

/// Every part of a host-built unit's op is on a host: one of them is (`host_ops_on_host`), and the
/// op has one launch.
pub(super) proof fn lemma_host_part(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    j: int,
    g: DeviceId,
)
    requires
        stores_ctx(d, r, ran),
        0 <= j < r.trace.ops.len(),
        unit_host_built(d, r.trace.ops[j].plan, r.trace.ops[j].unit as int),
        parts(d, r, op_ref(r.trace.ops[j])).contains(g),
    ensures
        is_host(d.devices, g),
{
    reveal(stores_ctx);
    reveal(host_ops_on_host);
    lemma_ops_name_events(d, r);
    assert(r.trace.ops[j] == r.trace.ops[j]);
    let h = choose|h: DeviceId|
        is_host(d.devices, h) && #[trigger] parts(d, r, op_ref(r.trace.ops[j])).contains(h);
    assert(ev_of(d, r, j) == event_of(d, r, op_ref(r.trace.ops[j])));
    assert(ev_of(d, r, j).launches.len() == 1) by {
        reveal(built_launch_once);
    }
}

/// The log entry of a host op: by `host_thread_logged`, the log of a host holds the op, and
/// `ran` has the work of that entry.
proof fn lemma_host_entry(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    j: int,
) -> (k: (DeviceId, int))
    requires
        stores_ctx(d, r, ran),
        0 <= j < r.trace.ops.len(),
        unit_host_built(d, r.trace.ops[j].plan, r.trace.ops[j].unit as int),
    ensures
        is_host(d.devices, k.0),
        logged(r.logs, k.0, k.1, op_ref(r.trace.ops[j])),
        ran.contains_key(k),
{
    reveal(stores_ctx);
    reveal(host_ops_on_host);
    reveal(host_thread_logged);
    assert(r.trace.ops[j] == r.trace.ops[j]);
    let h = choose|h: DeviceId|
        is_host(d.devices, h) && #[trigger] parts(d, r, op_ref(r.trace.ops[j])).contains(h);
    let n = choose|n: int| #[trigger]
        logged(r.logs, h, n, op_ref(r.trace.ops[j])) && ran.contains_key((h, n));
    (h, n)
}

/// **Every byte that an op ordered before the cut stored in host memory is in its occurrence's
/// write bytes.**
proof fn lemma_store_at_record(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
    j: int,
    i: int,
    x: Addr,
)
    requires
        stores_ctx(d, r, ran),
        slot_order_ctx(d, r, side.0, side.1),
        ended_below(d, r, j, i),
        r.trace.ops[j].event.stores.contains(x),
        is_host(d.devices, x.device),
    ensures
        event_write_bytes(d, r, op_ref(r.trace.ops[j])).contains(x),
{
    let o = r.trace.ops[j];
    if !unit_host_built(d, o.plan, o.unit as int) && o.staged is Some {
        lemma_staged_store(d, r, ran, j, i, x);
    } else {
        if unit_host_built(d, o.plan, o.unit as int) {
            lemma_host_store(d, r, ran, j, i, x);
        } else {
            lemma_vendor_store(d, r, ran, j, i, x);
        }
        reveal(slot_order_ctx);
        lemma_writes_at(d, r, j, past_mem(d, r, j), x);
    }
}

/// **The replay keeps a byte**: op `f` stored it, and no replayed op after `f` stored there, so op
/// `i` finds it as `f` left it.
pub(super) proof fn lemma_byte_replayed(d: Deployment, r: Run, f: int, i: int, k: int, x: Addr)
    requires
        0 <= f < k <= i,
        hb(d, run_fences(r), r.trace, f, i),
        r.trace.ops[f].event.stores.contains(x),
        forall|j: int|
            f < j < i && hb(d, run_fences(r), r.trace, j, i) ==> !(
            #[trigger] r.trace.ops[j]).event.stores.contains(x),
    ensures
        past_mem_of_ops_below(d, r, i, k).bytes.contains_key(x)
            == r.trace.ops[f].event.m1.bytes.contains_key(x),
        past_mem_of_ops_below(d, r, i, k).bytes.contains_key(x) ==> past_mem_of_ops_below(
            d,
            r,
            i,
            k,
        ).bytes[x] == r.trace.ops[f].event.m1.bytes[x],
    decreases k,
{
    let j = k - 1;
    if j != f {
        lemma_byte_replayed(d, r, f, i, j, x);
        assert(hb(d, run_fences(r), r.trace, j, i) ==> !r.trace.ops[j].event.stores.contains(x));
    }
}

/// The part of an op on a GPU had finished when an op of a later entry on the same stream started
/// (`device_respects_waits`). `n` are the numbers of the two entries in `g`'s log, and `ops` their
/// ops.
proof fn lemma_stream_ended(
    d: Deployment,
    r: Run,
    side: (Touches, SlotUses),
    ops: (int, int),
    g: DeviceId,
    n: (int, int),
)
    requires
        slot_order_ctx(d, r, side.0, side.1),
        0 <= ops.0 < r.trace.ops.len(),
        0 <= ops.1 < r.trace.ops.len(),
        !is_host(d.devices, g),
        n.0 < n.1,
        logged(r.logs, g, n.0, op_ref(r.trace.ops[ops.0])),
        logged(r.logs, g, n.1, op_ref(r.trace.ops[ops.1])),
        entry_stream(r.logs[g][n.0]) == entry_stream(r.logs[g][n.1]),
    ensures
        !r.trace.ops[ops.0].unfinished.contains(g),
{
    let (a, b) = ((op_ref(r.trace.ops[ops.0]), g), (op_ref(r.trace.ops[ops.1]), g));
    assert(device_order_wait(r.logs, a, b)) by {
        reveal(stream_wait);
        assert(logged(r.logs, a.1, n.0, a.0) && logged(r.logs, b.1, n.1, b.0));
    }
    assert(device_respects_waits(d, r) && submission_prefix_rules(d, r) && invocations_args_ok(d, r)
        && seal_physical(d)) by {
        reveal(slot_order_ctx);
    }
}

/// If an op has one launch, on `g`, and its part there had finished, the op is finished: only a
/// part on `g` could be unfinished (`unfinished_in_parts`).
proof fn lemma_one_part_done(d: Deployment, r: Run, w: int, g: DeviceId)
    requires
        unfinished_in_parts(d, r),
        0 <= w < r.trace.ops.len(),
        event_of(d, r, op_ref(r.trace.ops[w])).launches.len() == 1,
        parts(d, r, op_ref(r.trace.ops[w])).contains(g),
        !r.trace.ops[w].unfinished.contains(g),
    ensures
        finished(r.trace.ops[w]),
{
    reveal(unfinished_in_parts);
    let o = r.trace.ops[w];
    assert(o.unfinished.subset_of(parts(d, r, op_ref(r.trace.ops[w]))));
    assert forall|y: DeviceId| !#[trigger] o.unfinished.contains(y) by {
        if o.unfinished.contains(y) {
            assert(parts(d, r, op_ref(o)).contains(y));
        }
    }
    assert(o.unfinished =~= ISet::<DeviceId>::empty());
}

/// The one launch of a staged op is on the GPU where it has a part, so the op is not host work.
proof fn lemma_staged_on(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    w: int,
    g: DeviceId,
)
    requires
        stores_ctx(d, r, ran),
        0 <= w < r.trace.ops.len(),
        r.trace.ops[w].staged is Some,
        !is_host(d.devices, g),
        parts(d, r, op_ref(r.trace.ops[w])).contains(g),
    ensures
        event_of(d, r, op_ref(r.trace.ops[w])).launches.len() == 1,
        ev_of(d, r, w) == event_of(d, r, op_ref(r.trace.ops[w])),
        !op_on_host(d, r.trace.ops[w]),
{
    assert(submission_prefix_rules(d, r) && built_launch_once(d, r)) by {
        reveal(stores_ctx);
    }
    lemma_ops_name_events(d, r);
    assert(ev_of(d, r, w) == event_of(d, r, op_ref(r.trace.ops[w])));
    assert(ev_of(d, r, w).launches.len() == 1) by {
        reveal(built_launch_once);
    }
    reveal(op_on_host);
    assert(ev_of(d, r, w).launches[0].device == g);
}

/// **An upload has left its staged bytes when the op of a later entry on the same stream starts.**
/// `g` is the GPU, and `n` are the numbers of the two entries in its log.
pub(super) proof fn lemma_upload_left(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
    ops: (int, int),
    g: DeviceId,
    n: (int, int),
)
    requires
        stores_ctx(d, r, ran),
        slot_order_ctx(d, r, side.0, side.1),
        unfinished_in_parts(d, r),
        ended_below(d, r, ops.0, ops.1),
        r.trace.ops[ops.0].staged is Some,
        !is_host(d.devices, g),
        n.0 < n.1,
        logged(r.logs, g, n.0, op_ref(r.trace.ops[ops.0])),
        logged(r.logs, g, n.1, op_ref(r.trace.ops[ops.1])),
        entry_stream(r.logs[g][n.0]) == entry_stream(r.logs[g][n.1]),
        parts(d, r, op_ref(r.trace.ops[ops.0])).contains(g),
    ensures
        finished(r.trace.ops[ops.0]),
        staged_ok(r.trace.ops[ops.0]),
{
    let (w, i) = ops;
    lemma_stream_ended(d, r, side, ops, g, n);
    lemma_staged_on(d, r, ran, w, g);
    lemma_one_part_done(d, r, w, g);
    assert(engine_duties(d, r) && device_ran_logged_calls(d, r)) by {
        reveal(stores_ctx);
    }
    assert(part_before(d, r, w, g, i));
}

/// **The slot holds its fill's bytes when the upload starts on its own past**: the fill, ordered
/// before the upload, left them (trusted assumption `run-host-truthful`), and no op ordered between
/// them wrote the slot.
pub(super) proof fn lemma_slot_at_start(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
    fk: (int, int, (DeviceId, int)),
    u: (DeviceId, int),
)
    requires
        stores_ctx(d, r, ran),
        slot_order_ctx(d, r, side.0, side.1),
        fill_of(d, r, ran, fk.0, fk.1, fk.2),
        upload_entry(r, fk.0, u),
        in_order_before(d, r, fk.0),
    ensures
        holds_at(past_mem(d, r, fk.0), work_slot(ran[fk.2]), work_left(ran[fk.2])),
{
    let (i, f, k) = fk;
    let slot = work_slot(ran[k]);
    assert(ended_below(d, r, f, i) && is_host(d.devices, k.0) && logged(
        r.logs,
        k.0,
        k.1,
        op_ref(r.trace.ops[f]),
    ) && ran.contains_key(k) && ran[k] is Unit && finished(r.trace.ops[f]) && slot.addrs()
        == host_bytes(d, r, op_ref(r.trace.ops[i]))) by {
        reveal(fill_of);
    }
    lemma_host_row(d, r, ran, k, f, i);
    assert(r.trace.ops[f].event.stores == slot.addrs() && holds_at(
        past_op(d, r, f).event.m1,
        slot,
        work_left(ran[k]),
    )) by {
        reveal(host_work_did);
    }
    assert forall|j: int| f < j < i && hb(d, run_fences(r), r.trace, j, i) implies (
    #[trigger] r.trace.ops[j]).event.stores.disjoint(slot.addrs()) by {
        lemma_store_misses(d, r, ran, side, (i, f, j), (k, u));
    }
    let left = past_op(d, r, f).event.m1;
    assert forall|x: Addr| #[trigger] slot.addrs().contains(x) implies (left.bytes.contains_key(x)
        <==> past_mem(d, r, i).bytes.contains_key(x)) && (left.bytes.contains_key(x)
        ==> left.bytes[x] == past_mem(d, r, i).bytes[x]) by {
        lemma_byte_replayed(d, r, f, i, i, x);
    }
    lemma_holds_agree(left, past_mem(d, r, i), slot, work_left(ran[k]));
}

/// One op between the fill and its upload, ordered before the upload, stored no byte of the slot.
proof fn lemma_store_misses(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
    at: (int, int, int),
    ents: ((DeviceId, int), (DeviceId, int)),
)
    requires
        stores_ctx(d, r, ran),
        slot_order_ctx(d, r, side.0, side.1),
        fill_of(d, r, ran, at.0, at.1, ents.0),
        upload_entry(r, at.0, ents.1),
        r.trace.ops[at.1].event.stores == work_slot(ran[ents.0]).addrs(),
        ended_below(d, r, at.1, at.0),
        ended_below(d, r, at.2, at.0),
        at.1 < at.2,
    ensures
        r.trace.ops[at.2].event.stores.disjoint(work_slot(ran[ents.0]).addrs()),
{
    let (i, f, j) = at;
    let slot = work_slot(ran[ents.0]).addrs();
    if !r.trace.ops[j].event.stores.disjoint(slot) {
        let x = choose|x: Addr| r.trace.ops[j].event.stores.contains(x) && slot.contains(x);
        assert(is_host(d.devices, x.device)) by {
            reveal(fill_of);
            reveal(host_bytes);
            assert(host_bytes(d, r, op_ref(r.trace.ops[i])).contains(x));
        }
        lemma_store_at_record(d, r, ran, side, j, i, x);
        lemma_store_at_record(d, r, ran, side, f, i, x);
        lemma_slot_unwritten(d, r, ran, side, at, ents, x);
    }
}

/// Every op of a happens-before path comes after its first in the trace.
proof fn lemma_path_after(d: Deployment, r: Run, path: Seq<int>, k: int)
    requires
        device_trace_linearizes_hb(d, r),
        0 < k < path.len(),
        forall|t: int| 0 <= t < path.len() ==> 0 <= #[trigger] path[t] < r.trace.ops.len(),
        forall|t: int|
            #![trigger path[t]]
            0 <= t < path.len() - 1 ==> hb_edge(
                d,
                run_fences(r),
                r.trace.ops[path[t]],
                r.trace.ops[path[t + 1]],
            ),
    ensures
        path[0] < path[k],
    decreases k,
{
    assert(hb_edge(d, run_fences(r), r.trace.ops[path[k - 1]], r.trace.ops[path[k - 1 + 1]]));
    assert(0 <= path[k - 1] < r.trace.ops.len() && 0 <= path[k] < r.trace.ops.len());
    if k > 1 {
        lemma_path_after(d, r, path, k - 1);
    }
}

/// An op that is ordered before op `n` also comes before it in the trace, so if the integer facts
/// are met up to `n`, they are met up to that op.
pub(super) proof fn lemma_pre_below(
    d: Deployment,
    r: Run,
    side: (Touches, SlotUses),
    i: int,
    n: int,
)
    requires
        slot_order_ctx(d, r, side.0, side.1),
        device_ran_logged_calls(d, r),
        0 <= i < r.trace.ops.len(),
        n == r.trace.ops.len() || hb(d, run_fences(r), r.trace, i, n),
        in_order_before(d, r, n),
    ensures
        in_order_before(d, r, i),
{
    if n != r.trace.ops.len() {
        assert(device_trace_linearizes_hb(d, r)) by {
            reveal(slot_order_ctx);
            lemma_device_trace_linearizes_hb(d, r);
        }
        let t = r.trace;
        let path = choose|path: Seq<int>|
            #![trigger path.len(), path[0]]
            path.len() >= 2 && path[0] == i && path.last() == n && (forall|k: int|
                0 <= k < path.len() ==> 0 <= #[trigger] path[k] < t.ops.len()) && (forall|k: int|
                #![trigger path[k]]
                0 <= k < path.len() - 1 ==> hb_edge(
                    d,
                    run_fences(r),
                    t.ops[path[k]],
                    t.ops[path[k + 1]],
                ));
        lemma_path_after(d, r, path, path.len() - 1);
        assert(path[path.len() - 1] == path.last());
    }
    lemma_met_below(d, r, n, i);
}

} // verus!
