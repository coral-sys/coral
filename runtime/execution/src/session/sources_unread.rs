//! **No op reads what the host was given for a later record** (`lemma_inputs_unread`). The bytes
//! that a record gets from the host (an inbox block, a weight's file) are in the trace's first
//! memory before the record arrives. So a fact about them is honest only if no op of an earlier
//! record can see them. Two facts say this of every run that physical safety covers.
//!
//! `sources_read_by_own`: an op that loads a byte of a host unit's source is host work whose own
//! entry has that byte in its source. So no op of a record loads a byte that only a later record's
//! host work names. Two records may have one address for their blocks. Then the earlier one read
//! what it was itself given, since both were given the same byte there (`names_honest`).
//!
//! `upload_slots_apart`: the call of a finished upload copies from a slot that holds no byte of any
//! unit's source. An upload loads nothing in the trace (the staged bytes stand for its slot), so
//! the first fact alone would say nothing of the pointer it reads.
//!
//! The first fact holds for each kind of op:
//!
//! Host work has its entry (`host_ops_named`) and loads only its own source, or the slot that it
//! reads (`host_works_did`), and no slot overlaps a source (`sources_apart`).
//!
//! A staged upload loads nothing (`staged_op_ok`), and every upload is staged (`uploads_staged`).
//!
//! A kernel or a collective loads bytes of the devices of its launches
//! (`lemma_contract_bytes_on_devices`, `collective_on_participants`).
//!
//! A readback has a host as its peer, but it reads the GPU: its two ends are on its two devices,
//! and it writes on the host.
//!
//! No host code fills the slot of an upload out of a host cache slot. An event of an earlier
//! occurrence filled it (`lemma_offload_that_filled_slot`), and no event writes a byte of a source
//! (`sources_kept`).
//!
//! The second fact is about finished uploads only, as `uploads_filled` is. The first fact covers an
//! unfinished upload: it loads nothing.
#[cfg(verus_keep_ghost)]
use crate::session::host_built::{copies_checked, lemma_checked_copies};
#[cfg(verus_keep_ghost)]
use crate::session::host_physical::{
    host_ops_named, host_ops_on_host, lemma_host_ops_named, lemma_named_entry, op_args, op_event,
    work_fits,
};
#[cfg(verus_keep_ghost)]
use crate::session::host_rows::lemma_host_ops_on_host;
#[cfg(verus_keep_ghost)]
use crate::session::restore_uploads::{lemma_restore_upload_entry, lemma_offload_that_filled_slot};
#[cfg(verus_keep_ghost)]
use crate::session::host_sources::{all_sources_in, unit_sources_in};
#[cfg(verus_keep_ghost)]
use crate::session::host_work_facts::{
    host_works_fit, lemma_kept_sources, host_work_physical_facts, sources_kept,
};
#[cfg(verus_keep_ghost)]
use crate::session::opened::first_entry_stored;
#[cfg(verus_keep_ghost)]
use crate::session::producer::{
    lemma_restore_upload_calls, lemma_runs_physical, open_physical, plans_accepted, ran_physical,
};
#[cfg(verus_keep_ghost)]
use crate::session::rules::uploads_staged::restore_upload_entries;
#[cfg(verus_keep_ghost)]
use crate::session::session_run::{lemma_session_runs, session_runs, SessionParts};
#[cfg(verus_keep_ghost)]
use crate::session::slot_order::{fill_of, upload_entry, work_left, work_slot};
#[cfg(verus_keep_ghost)]
use crate::session::upload_checks::copy_entry;
#[cfg(verus_keep_ghost)]
use crate::session::upload_fit::{is_restore_upload, upload_copies, uploads_filled};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::{copies_ok, peer_writes::lemma_peer_ends};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, DevRange, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::host_works_did;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    host_work_did, in_slot, names_honest, source_byte, sources_apart, HostWorkEntry,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::past_run::lemma_unordered_ops_apart_before;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What is said
/// The entry of host op `i` has byte `a` in the source of its unit.
#[verifier::opaque]
pub closed spec fn own_source(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    a: Addr,
) -> bool {
    exists|h: DeviceId, n: int|
        is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, op_ref(r.trace.ops[i]))
            && ran.contains_key((h, n)) && source_byte(ran[(h, n)], a) is Some
}

/// An op that loads a byte in the source of some host op has that byte in its own source.
#[verifier::opaque]
pub closed spec fn sources_read_by_own(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|i: int, i2: int, a: Addr|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] own_source(
            d,
            r,
            ran,
            i2,
            a,
        ) && #[trigger] r.trace.ops[i].event.loads.contains(a) ==> own_source(d, r, ran, i, a)
}

/// No byte of `slot` is in the source of any host work in `ran`.
#[verifier::opaque]
pub closed spec fn slot_unnamed(ran: IMap<(DeviceId, int), HostWorkEntry>, slot: DevRange) -> bool {
    forall|k: (DeviceId, int), a: Addr|
        ran.contains_key(k) && #[trigger] source_byte(ran[k], a) is Some
            ==> !#[trigger] slot.addrs().contains(a)
}

/// Every finished upload that a device ran is one logged copy call, from a slot that overlaps no
/// unit's source.
#[verifier::opaque]
pub closed spec fn upload_slots_apart(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].staged is Some && finished(r.trace.ops[i])
            && !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int) ==> exists|
            u: (DeviceId, int),
            code: Seq<u8>,
            slot: DevRange,
            dst: DevRange,
            bytes: Seq<u8>,
        |
            upload_entry(r, i, u) && #[trigger] copy_entry(r.logs[u.0][u.1], code, slot, dst, bytes)
                && slot_unnamed(ran, slot)
}

/// **No op reads what the host was given for a later record.**
#[verifier::opaque]
pub closed spec fn inputs_unread(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    sources_read_by_own(d, r, ran) && upload_slots_apart(d, r, ran)
}

/// **No op of an earlier record loads a byte that only host work of a later record names**: `a` is
/// in the source of host op `i2`, whose record is later than op `i`'s, and the entry of op `i` does
/// not name it.
pub proof fn lemma_later_unread(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    i2: int,
    a: Addr,
)
    requires
        inputs_unread(d, r, ran),
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len(),
        r.trace.ops[i].step < r.trace.ops[i2].step,
        own_source(d, r, ran, i2, a),
        !own_source(d, r, ran, i, a),
    ensures
        !r.trace.ops[i].event.loads.contains(a),
{
    reveal(inputs_unread);
    reveal(sources_read_by_own);
}

// ---------------------------------------------------------------- Host work
/// What the proof reads of a run: what its host work did, that its devices kept to their contracts,
/// and the names of the sources.
#[verifier::opaque]
pub closed spec fn unread_ctx(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    &&& engine_duties(d, r) && contracts_apart(d, past_run(d, r)) && device_safe(d, r)
        && device_ran_logged_calls(d, r) && device_trace_ops_wf(d, r.trace)
    &&& entry_facts_hold_below(d, past_run(d, r), r.trace.ops.len() as int)
    &&& host_ops_named(d, r, ran) && host_works_did(d, r, ran) && host_works_fit(d, r, ran)
        && host_ops_on_host(d, r)
    &&& names_honest(ran) && sources_apart(ran)
    &&& forall|k: int|
        0 <= k < r.invocations.len() ==> invocation_shape_ok(d, #[trigger] r.invocations[k])
}

/// An op with a part on a host loads no byte of a source other than its own.
proof fn lemma_host_loads(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    h: DeviceId,
    k: (DeviceId, int),
    a: Addr,
)
    requires
        unread_ctx(d, r, ran),
        0 <= i < r.trace.ops.len(),
        is_host(d.devices, h) && parts(d, r, op_ref(r.trace.ops[i])).contains(h),
        ran.contains_key(k) && source_byte(ran[k], a) is Some,
        r.trace.ops[i].event.loads.contains(a),
    ensures
        own_source(d, r, ran, i, a),
{
    reveal(unread_ctx);
    let p = past_run(d, r);
    let n = lemma_named_entry(d, r, ran, h, i);
    let w = ran[(h, n)];
    assert(host_work_did(w, r.trace.ops[i], true)) by {
        reveal(host_works_did);
    }
    reveal(host_work_did);
    match w {
        HostWorkEntry::Unit { src, from, .. } => {
            assert(from.len() == src.len) by {
                reveal(names_honest);
            }
            assert(source_byte(w, a) is Some);
            reveal(own_source);
        },
        HostWorkEntry::Read { .. } => {
            assert(in_slot(w, a));
            reveal(sources_apart);
            assert(false);
        },
        HostWorkEntry::Saw => {
            // A `Saw` fits no event, so no op is logged at one.
            lemma_entry_facts_hold_at(d, p, r.trace.ops.len() as int, i);
            assert(work_fits(w, op_event(d, r, i), op_args(r, i), p.trace.ops[i].event.m0)) by {
                reveal(host_works_fit);
            }
            reveal(work_fits);
            assert(false);
        },
    }
}

// ---------------------------------------------------------------- Device work
/// An op with no part on a host is an event of the run, its unit was not built by the host, and its
/// launches are on devices that are not hosts.
proof fn lemma_device_op(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>, i: int)
    requires
        unread_ctx(d, r, ran),
        0 <= i < r.trace.ops.len(),
        forall|h: DeviceId|
            is_host(d.devices, h) ==> !#[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(h),
    ensures
        op_in_plan(d, r.trace.ops[i]),
        is_event(d, r, op_ref(r.trace.ops[i])),
        event_of(d, r, op_ref(r.trace.ops[i])) == ev_of(d, r, i),
        ev_of(d, r, i).launches.len() > 0 && parts(d, r, op_ref(r.trace.ops[i])).contains(
            ev_of(d, r, i).launches[0].device,
        ),
        !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int),
        !op_on_host(d, r.trace.ops[i]),
        event_on_devices(d.plans[r.trace.ops[i].plan as int].frame, ev_of(d, r, i)),
        args_ok(d, r.trace.ops[i].plan, op_args(r, i)),
{
    reveal(unread_ctx);
    let o = r.trace.ops[i];
    lemma_ops_name_events(d, r);
    assert(op_in_plan(d, o));
    assert(invocation_shape_ok(d, r.invocations[o.step as int]));
    let e = ev_of(d, r, i);
    assert(e.launches.len() > 0 && event_on_devices(d.plans[o.plan as int].frame, e)) by {
        let q = o.plan as int;
        assert(contract_of(d, q as nat, o.unit as int).events[o.local as int] == e);
    }
    assert(launched_on(e, e.launches[0].device));
    assert(!unit_host_built(d, o.plan, o.unit as int)) by {
        reveal(host_ops_on_host);
    }
    assert(!op_on_host(d, o)) by {
        reveal(op_on_host);
        assert forall|l: int| 0 <= l < e.launches.len() implies !is_host(
            d.devices,
            (#[trigger] e.launches[l]).device,
        ) by {
            assert(launched_on(e, e.launches[l].device));
            assert(parts(d, r, op_ref(o)).contains(e.launches[l].device));
        }
    }
    assert(invocation_args_ok(d, r.invocations[o.step as int]));
}

/// A copy that is not an upload reads no byte of a host, though a host is its peer. It writes on
/// the host, so the end that it reads is on the launch's own device.
proof fn lemma_readback_loads(dd: DeploymentData, r: Run, i: int, m: Mem, a: Addr)
    requires
        copies_ok(dd),
        0 <= i < r.trace.ops.len() && op_in_plan(dd.den(), r.trace.ops[i]),
        event_of(dd.den(), r, op_ref(r.trace.ops[i])) == ev_of(dd.den(), r, i),
        r.trace.ops[i].plan == r.invocations[r.trace.ops[i].step as int].plan,
        ev_of(dd.den(), r, i).launches.len() == 1 && peer_is_host(
            dd.den(),
            ev_of(dd.den(), r, i).launches[0],
        ),
        !is_host(dd.den().devices, ev_of(dd.den(), r, i).launches[0].device),
        !is_upload(dd.den(), r, op_ref(r.trace.ops[i])),
        event_on_devices(dd.den().plans[r.trace.ops[i].plan as int].frame, ev_of(dd.den(), r, i)),
        args_ok(dd.den(), r.trace.ops[i].plan, op_args(r, i)),
        views_footprint(m, op_args(r, i), ev_of(dd.den(), r, i).reads).contains(a),
    ensures
        !is_host(dd.den().devices, a.device),
{
    let d = dd.den();
    let o = r.trace.ops[i];
    let (q, u) = (o.plan as int, o.unit as int);
    let e = ev_of(d, r, i);
    let l = e.launches[0];
    lemma_plan_den(dd.plans@[q]);
    assert(d.plans[q] == dd.plans@[q].den());
    assert(d.plans[q].units[u] == dd.plans@[q].units@[u].den());
    lemma_unit_contract(dd, q, u);
    let k = dd.contracts@[dd.plans@[q].units@[u].contract.0 as int];
    lemma_contract_den(k);
    lemma_event_den(k.events@[o.local as int]);
    lemma_launch_den(k.events@[o.local as int].launches@[0]);
    let f = d.plans[q].frame;
    let (from, to) = lemma_peer_ends(dd, q, u, o.local as int, 0);
    if buffer_device(f, to) == l.device {
        assert(is_upload(d, r, op_ref(o))) by {
            reveal(is_upload);
            assert(cells_in(e.writes[0].write_units, to));
        }
    }
    assert(buffer_device(f, from) == l.device);
    // The same event without its peer and with its reads alone: every byte that it names is on the
    // launch's device.
    let e1 = AtomicEvent {
        launches: seq![Launch { peer: None, ..l }],
        preds: Seq::empty(),
        reads: e.reads,
        writes: Seq::empty(),
        int_pre: Seq::empty(),
        int_post: Seq::empty(),
    };
    assert(launched_on(e1, l.device)) by {
        assert(e1.launches[0].device == l.device);
    }
    assert(event_on_devices(f, e1)) by {
        assert forall|b: BufferId| #[trigger] event_touches(e1, b) implies f.buffers.contains_key(b)
            && may_touch(e1, buffer_device(f, b)) by {
            let v = choose|v: int|
                0 <= v < e1.reads.len() && view_touches(#[trigger] e1.reads[v], b);
            assert(view_touches(e.reads[v], b) && event_touches(e, b));
            assert(b == from);
        }
    }
    lemma_contract_bytes_on_devices(d, q as nat, op_args(r, i), e1, m, a);
    let x = choose|x: int|
        0 <= x < e1.launches.len() && (#[trigger] e1.launches[x]).device == a.device;
}

/// An op that a device ran with no bytes staged is not an upload, because the bytes of every upload
/// are staged.
proof fn lemma_unstaged_no_upload(d: Deployment, r: Run, i: int, dev: DeviceId)
    requires
        engine_duties(d, r) && device_ran_logged_calls(d, r),
        0 <= i < r.trace.ops.len() && r.trace.ops[i].staged is None,
        is_event(d, r, op_ref(r.trace.ops[i])),
        parts(d, r, op_ref(r.trace.ops[i])).contains(dev) && !is_host(d.devices, dev),
    ensures
        !is_upload(d, r, op_ref(r.trace.ops[i])),
{
    let o = r.trace.ops[i];
    let n = choose|n: int| #[trigger]
        logged(r.logs, dev, n, op_ref(o)) && entry_ran(d, r, dev, n, o);
    lemma_submission_prefix_rules(d, r);
    assert(entry_has(r.logs[dev][n], op_ref(o)) && entry_ran(d, r, dev, n, o));
    reveal(entry_has);
    reveal(entry_ran);
    reveal(uploads_staged);
}

/// An op with no part on a host loads no byte of a host.
proof fn lemma_device_loads(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    a: Addr,
)
    requires
        unread_ctx(d, r, ran),
        copies_checked(d),
        0 <= i < r.trace.ops.len(),
        forall|h: DeviceId|
            is_host(d.devices, h) ==> !#[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(h),
        r.trace.ops[i].event.loads.contains(a),
    ensures
        !is_host(d.devices, a.device),
{
    lemma_device_op(d, r, ran, i);
    reveal(unread_ctx);
    let (o, e, p, len) = (r.trace.ops[i], ev_of(d, r, i), past_run(d, r), r.trace.ops.len() as int);
    let dev = e.launches[0].device;
    assert(part_before(d, r, i, dev, len));
    lemma_unordered_ops_apart_before(d, p);
    if o.staged is Some {
        assert(staged_op_ok(o));
        reveal(staged_partial_ok);
        assert(false);
    }
    assert(!op_engine_built(d, o));
    reveal(device_safe);
    if e.launches.len() > 1 {
        assert(is_joint(d, r, i));
        assert(op_before(d, r, i, len));
        reveal(collective_on_participants);
        assert(parts(d, r, op_ref(o)).contains(a.device));
    } else {
        let q = part_run(d, p, i, dev);
        assert(op_event_ok(d, q, i));
        assert(p.trace.ops[i] == past_op(d, r, i) && ev_of(d, p, i) == e);
        let m = past_mem(d, r, i);
        assert(q.trace.ops[i].event.loads.contains(a) && q.trace.ops[i].event.m0 == m);
        lemma_entry_facts_hold_at(d, p, len, i);
        assert(views_footprint(m, op_args(r, i), e.reads).contains(a));
        lemma_contract_bytes_on_devices(d, o.plan, op_args(r, i), e, m, a);
        if is_host(d.devices, a.device) {
            assert(!launched_on(e, a.device)) by {
                assert(!parts(d, r, op_ref(o)).contains(a.device));
            }
            assert(e.launches[0].peer == Some(a.device));
            lemma_unstaged_no_upload(d, r, i, dev);
            lemma_ops_name_events(d, r);
            let dd = lemma_checked_copies(d);
            lemma_readback_loads(dd, r, i, m, a);
        }
    }
}

// ---------------------------------------------------------------- The two facts
/// The bytes of a host op's source are on a host, so an op that loads one runs on a host too, and
/// has it in its own source.
proof fn lemma_read_by_own(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        unread_ctx(d, r, ran),
        copies_checked(d),
        sources_kept(d, r, ran),
    ensures
        sources_read_by_own(d, r, ran),
{
    reveal(sources_read_by_own);
    let src = lemma_kept_sources(d, r, ran);
    assert forall|i: int, i2: int, a: Addr|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && #[trigger] own_source(
            d,
            r,
            ran,
            i2,
            a,
        ) && #[trigger] r.trace.ops[i].event.loads.contains(a) implies own_source(
        d,
        r,
        ran,
        i,
        a,
    ) by {
        reveal(own_source);
        let (h2, n2) = choose|h: DeviceId, n: int|
            is_host(d.devices, h) && #[trigger] logged(r.logs, h, n, op_ref(r.trace.ops[i2]))
                && ran.contains_key((h, n)) && source_byte(ran[(h, n)], a) is Some;
        assert(is_host(d.devices, a.device)) by {
            reveal(unit_sources_in);
        }
        if exists|h: DeviceId|
            is_host(d.devices, h) && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(h) {
            let h = choose|h: DeviceId|
                is_host(d.devices, h) && #[trigger] parts(d, r, op_ref(r.trace.ops[i])).contains(h);
            lemma_host_loads(d, r, ran, i, h, (h2, n2), a);
        } else {
            lemma_device_loads(d, r, ran, i, a);
        }
    }
}

/// **An upload out of a host cache slot copies from a slot that overlaps no source**: the event
/// that filled the slot writes exactly its bytes, and no event writes a byte of a source.
proof fn lemma_restore_upload_slot_apart(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
) -> (c: ((DeviceId, int), (Seq<u8>, DevRange, DevRange, Seq<u8>)))
    requires
        unread_ctx(d, r, ran),
        sources_kept(d, r, ran) && restore_upload_entries(d, r),
        0 <= i < r.trace.ops.len() && r.trace.ops[i].staged is Some && !unit_host_built(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ),
        is_restore_upload(d, r, i),
    ensures
        upload_entry(r, i, c.0) && copy_entry(r.logs[c.0.0][c.0.1], c.1.0, c.1.1, c.1.2, c.1.3)
            && slot_unnamed(ran, c.1.1),
{
    let o = r.trace.ops[i];
    let e = op_ref(o);
    reveal(unread_ctx);
    lemma_ops_name_events(d, r);
    assert(op_in_plan(d, r.trace.ops[i]) && invocation_shape_ok(d, r.invocations[o.step as int]));
    assert(!op_on_host(d, o)) by {
        reveal(op_on_host);
    }
    let u = lemma_restore_upload_entry(d, r, i);
    let from = lemma_offload_that_filled_slot(d, r, u.0, u.1, e);
    let (code, slot, dst, bytes) = {
        reveal(restore_upload_entries);
        choose|code: Seq<u8>, slot: DevRange, dst: DevRange, bytes: Seq<u8>| #[trigger]
            copy_entry(r.logs[u.0][u.1], code, slot, dst, bytes) && slot.addrs() == host_bytes(
                d,
                r,
                e,
            )
    };
    let src = lemma_kept_sources(d, r, ran);
    assert(slot_unnamed(ran, slot)) by {
        reveal(slot_unnamed);
        reveal(all_sources_in);
        assert forall|k: (DeviceId, int), a: Addr|
            ran.contains_key(k) && #[trigger] source_byte(
                ran[k],
                a,
            ) is Some implies !#[trigger] slot.addrs().contains(a) by {
            if slot.addrs().contains(a) {
                lemma_event_misses_sources(d, r, src, from.1, a);
            }
        }
    }
    (u, (code, slot, dst, bytes))
}

/// No event writes a byte of a source.
proof fn lemma_event_misses_sources(d: Deployment, r: Run, src: ISet<Addr>, e: EventRef, a: Addr)
    requires
        writes_miss_any(d, r, src),
        is_event(d, r, e) && src.contains(a),
    ensures
        !event_write_bytes(d, r, e).contains(a),
{
    let (k, u, j) = (e.step as int, e.unit as int, e.local as int);
    let (m, args, ws) = (
        r.invocations[k].units[u].events[j].m0,
        r.invocations[k].args,
        contract_of(d, r.invocations[k].plan, u).events[j].writes,
    );
    assert(plan_event(d, r.invocations[k].plan, u, j));
    assert(views_write_bytes(m, args, ws).disjoint(src)) by {
        reveal(writes_miss_any);
    }
    if event_write_bytes(d, r, e).contains(a) {
        reveal(event_write_bytes);
        let w = choose|w: int|
            0 <= w < ws.len() && #[trigger] view_write_bytes(m, args, ws[w]).contains(a);
        assert(views_write_bytes(m, args, ws).contains(a));
    }
}

/// A finished upload copies from the slot of its fill, and no slot of host work overlaps a source.
/// An upload out of a host cache slot also copies from a slot that overlaps no source.
proof fn lemma_slots_apart(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        unread_ctx(d, r, ran),
        sources_kept(d, r, ran) && restore_upload_entries(d, r),
        uploads_filled(d, r, ran),
        sources_apart(ran),
    ensures
        upload_slots_apart(d, r, ran),
{
    reveal(upload_slots_apart);
    reveal(uploads_filled);
    assert forall|i: int|
        #![trigger r.trace.ops[i]]
        0 <= i < r.trace.ops.len() && r.trace.ops[i].staged is Some && finished(r.trace.ops[i])
            && !unit_host_built(d, r.trace.ops[i].plan, r.trace.ops[i].unit as int) implies exists|
        u: (DeviceId, int),
        code: Seq<u8>,
        slot: DevRange,
        dst: DevRange,
        bytes: Seq<u8>,
    |
        upload_entry(r, i, u) && #[trigger] copy_entry(r.logs[u.0][u.1], code, slot, dst, bytes)
            && slot_unnamed(ran, slot) by {
        if is_restore_upload(d, r, i) {
            let (u, c) = lemma_restore_upload_slot_apart(d, r, ran, i);
            assert(upload_entry(r, i, u) && copy_entry(r.logs[u.0][u.1], c.0, c.1, c.2, c.3)
                && slot_unnamed(ran, c.1));
        } else {
            let (f, k, u, c) = choose|
                f: int,
                k: (DeviceId, int),
                u: (DeviceId, int),
                c: (Seq<u8>, DevRange, DevRange),
            | #[trigger]
                fill_of(d, r, ran, i, f, k) && upload_entry(r, i, u) && #[trigger] upload_copies(
                    r,
                    ran,
                    k,
                    u,
                    c,
                );
            reveal(fill_of);
            let slot = c.1;
            assert(slot_unnamed(ran, slot)) by {
                reveal(slot_unnamed);
                reveal(sources_apart);
                assert forall|k2: (DeviceId, int), a: Addr|
                    ran.contains_key(k2) && #[trigger] source_byte(
                        ran[k2],
                        a,
                    ) is Some implies !#[trigger] slot.addrs().contains(a) by {
                    assert(!in_slot(ran[k], a));
                }
            }
            assert(copy_entry(r.logs[u.0][u.1], c.0, slot, c.2, work_left(ran[k])));
        }
    }
}

/// `inputs_unread`, from the premises of physical safety and what follows from them.
proof fn lemma_unread_from(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        unread_ctx(d, r, ran),
        copies_checked(d),
        sources_kept(d, r, ran) && restore_upload_entries(d, r),
        uploads_filled(d, r, ran),
    ensures
        inputs_unread(d, r, ran),
{
    lemma_read_by_own(d, r, ran);
    assert(sources_apart(ran)) by {
        reveal(unread_ctx);
    }
    lemma_slots_apart(d, r, ran);
    reveal(inputs_unread);
}

/// **No op reads what the host was given for a later record, in the session's run**, under the
/// premises of physical safety alone (`lemma_runs_physical`).
pub(crate) proof fn lemma_inputs_unread<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    pe: SemanticsEnv,
    d: Deployment,
    r: Run,
    k: nat,
)
    requires
        plans_accepted(h.opened.1.raw, pe),
        k < r.invocations.len(),
        first_entry_stored(d, r),
        session_runs(h, pe, d, r),
        ran_physical(h, d, r),
        open_physical(h, d, r, k),
    ensures
        inputs_unread(d, r, h.sides.ran()),
{
    let ran = h.sides.ran();
    lemma_runs_physical(h, pe, d, r, k);
    assert(restore_upload_entries(d, r)) by {
        reveal(open_physical);
        lemma_restore_upload_calls(h, pe, d, r, k);
    }
    lemma_session_runs(h, pe, d, r);
    reveal(plans_accepted);
    reveal(ran_physical);
    reveal(open_physical);
    reveal(host_work_physical_facts);
    assert(unread_ctx(d, r, ran)) by {
        lemma_device_trace_ops_wf(d, r);
        assert(ops_name_events(r)) by {
            reveal(submission_prefix_rules);
        }
        lemma_host_ops_on_host(d, r);
        lemma_host_ops_named(d, r, ran);
        reveal(unread_ctx);
    }
    lemma_unread_from(d, r, ran);
}

} // verus!
