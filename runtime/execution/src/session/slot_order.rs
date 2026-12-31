//! **No op between a fill and its upload writes the slot** (`lemma_slot_unwritten`).
//!
//! A staged upload copies the bytes that its fill left in a host slot. Every op `j` between the
//! fill `f` and the upload `i` in the trace may store only where its write views reach in the
//! memory that it starts from. If they reached a byte of the slot, the event of `j` would write a
//! host buffer (`host_bytes_in_buffers`). Its write bytes would then be the same at its record's
//! memory (`host_writes_fixed`, `lemma_writes_at`), and the runner's cover would make it a writer
//! of the upload's range (`slot_cover`). There are three cases.
//!
//! A writer of a later occurrence than the upload was submitted holding the upload's `Done`
//! (`slots_kept`), so it runs after the upload.
//!
//! A writer of the upload's own record is the fill: two writers of one host byte in a plan are one
//! event (`host_buffer_one_writer`), and one record runs each event once.
//!
//! A writer of an earlier record is on the same log as the fill (`one_entry`), before the fill's
//! entry (`logs_ordered`), so it ran before the fill (`host_order_ok`).
//!
//! Every fact holds while a record is in flight: none asks a record to be complete.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::buffers::{last_use, last_uses_of, Touches, SlotUses};
#[cfg(verus_keep_ghost)]
use crate::session::rules::slots_kept::{one_entry, slot_cover, staged_reads};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::uses::one_writer::host_buffer_one_writer;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::writes_fixed::host_writes_fixed;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::HostWorkEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{host_byte_in_buffer, host_bytes_in_buffers};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

/// The slot that the work of a host entry wrote. For a read, the slot that it read. A `Saw` has
/// none.
// verus-lint: allow(no-new-open-spec): a field of the work, named so the facts below can say it
pub open spec fn work_slot(w: HostWorkEntry) -> MemRange {
    match w {
        HostWorkEntry::Unit { dst, .. } => dst,
        HostWorkEntry::Read { src, .. } => src,
        HostWorkEntry::Saw => arbitrary(),
    }
}

/// The bytes that the work of a host entry left in its slot. For a read, the bytes that it
/// returned. For a `Saw`, none.
// verus-lint: allow(no-new-open-spec): a field of the work, named so the facts below can say it
// verus-lint: allow(bytes): the bytes a host unit left in its slot, as `HostWorkEntry` keeps them
pub open spec fn work_left(w: HostWorkEntry) -> Seq<u8> {
    match w {
        HostWorkEntry::Unit { after, .. } => after,
        HostWorkEntry::Read { bytes, .. } => bytes,
        HostWorkEntry::Saw => Seq::empty(),
    }
}

/// Trace op `i` met its integer precondition in the memory that it started from.
// verus-lint: allow(no-new-open-spec): the antecedent of `op_event_ok`, named for the ops below an upload
pub open spec fn pre_at(d: Deployment, r: Run, i: int) -> bool {
    ints_hold(
        contract_of(
            d,
            r.trace.ops[i].plan,
            r.trace.ops[i].unit as int,
        ).events[r.trace.ops[i].local as int].int_pre,
        r.trace.ops[i].event.m0,
        r.invocations[r.trace.ops[i].step as int].args,
    )
}

/// Entry `u` (entry `u.1` in the log of device `u.0`) holds the occurrence of trace op `i` and
/// stages bytes.
// verus-lint: allow(no-new-open-spec): the upload's entry, named so the facts below can say it
pub open spec fn upload_entry(r: Run, i: int, u: (DeviceId, int)) -> bool {
    logged(r.logs, u.0, u.1, op_ref(r.trace.ops[i])) && staged_at(r, u.0, u.1)
}

/// Trace op `f`, whose host entry is `k` (entry `k.1` in the log of host `k.0`), is the fill
/// of staged upload `i`: a finished host unit of the same record, whose slot is the upload's host
/// bytes. It is ordered before the upload, whose entry waits on its `Done`. Only because of that
/// order is what the fill left in the memory that the upload starts from on its own past.
#[verifier::opaque]
pub open spec fn fill_of(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    i: int,
    f: int,
    k: (DeviceId, int),
) -> bool {
    &&& 0 <= f < i < r.trace.ops.len()
    &&& hb(d, run_fences(r), r.trace, f, i)
    &&& r.trace.ops[f].step == r.trace.ops[i].step
    &&& is_host(d.devices, k.0)
    &&& logged(r.logs, k.0, k.1, op_ref(r.trace.ops[f]))
    &&& ran.contains_key(k)
    &&& ran[k] is Unit
    &&& finished(r.trace.ops[f])
    &&& work_slot(ran[k]).addrs() == host_bytes(d, r, op_ref(r.trace.ops[i]))
}

/// The facts that the proof about the slots reads, besides the submission rules: the trusted
/// premises about the devices, the static facts about host buffers, and the runner's touches `t`
/// with its uses `uses`.
#[verifier::opaque]
pub open spec fn slot_order_ctx(d: Deployment, r: Run, t: Touches, uses: SlotUses) -> bool {
    &&& submission_prefix_rules(d, r)
    &&& invocations_args_ok(d, r)
    &&& seal_physical(d)
    &&& completion_reports_truthful(d, r)
    &&& device_respects_waits(d, r)
    &&& device_trace_logged(d, r)
    &&& device_trace_ops_wf(d, r.trace)
    &&& host_bytes_in_buffers(d)
    &&& host_writes_fixed(d)
    &&& slot_cover(d, r, t)
    &&& staged_reads(d, r, t)
    &&& one_entry(r.logs, t, uses)
    &&& host_buffer_one_writer(d)
}

/// **If the write views of an op name a host byte at some memory `m`, the byte is in the write
/// bytes of its occurrence** (those at its record's memory). The byte lies in a host buffer that
/// the event writes, and the writers of such a buffer write the same bytes at every memory.
pub proof fn lemma_writes_at(d: Deployment, r: Run, j: int, m: Mem, x: Addr)
    requires
        host_writes_fixed(d),
        host_bytes_in_buffers(d),
        device_trace_ops_wf(d, r.trace),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        0 <= j < r.trace.ops.len(),
        views_write_bytes(
            m,
            r.invocations[r.trace.ops[j].step as int].args,
            contract_of(
                d,
                r.trace.ops[j].plan,
                r.trace.ops[j].unit as int,
            ).events[r.trace.ops[j].local as int].writes,
        ).contains(x),
        is_host(d.devices, x.device),
    ensures
        event_write_bytes(d, r, op_ref(r.trace.ops[j])).contains(x),
{
    let o = r.trace.ops[j];
    let k = o.step as int;
    let q = o.plan;
    let u = o.unit as int;
    let l = o.local as int;
    let args = r.invocations[k].args;
    let e = contract_of(d, q, u).events[l];
    let mr = r.invocations[k].units[u].events[l].m0;
    lemma_submission_prefix_rules(d, r);
    reveal(ops_name_events);
    assert(o.step < r.invocations.len() && q == r.invocations[k].plan);
    assert(op_in_plan(d, r.trace.ops[j]));
    assert(invocation_args_ok(d, r.invocations[k]));
    assert(args_ok(d, q, args));
    assert(plan_event(d, q, u, l));
    assert(views_write_bytes(m, args, e.writes).contains(x));
    reveal(host_bytes_in_buffers);
    assert(host_byte_in_buffer(d, q, args, e, m, x));
    reveal(host_byte_in_buffer);
    let f = d.plans[q as int].frame;
    let b = choose|b: BufferId|
        f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(e, b)
            && #[trigger] buffer_bytes(args, f, b).contains(x) && (views_write_bytes(
            m,
            args,
            e.writes,
        ).contains(x) ==> event_writes_buffer(e, b));
    assert(event_writes_buffer(e, b));
    reveal(host_writes_fixed);
    assert(views_write_bytes(m, args, e.writes) == views_write_bytes(mr, args, e.writes));
    assert(views_write_bytes(mr, args, e.writes).contains(x));
    let w = choose|w: int|
        0 <= w < e.writes.len() && #[trigger] view_write_bytes(mr, args, e.writes[w]).contains(x);
    assert(event_of(d, r, op_ref(o)) == e);
    reveal(event_write_bytes);
    assert(view_write_bytes(mr, args, event_of(d, r, op_ref(o)).writes[w]).contains(x));
}

/// `lemma_writes_at` for the memory that the op started from.
pub proof fn lemma_writes_at_record(d: Deployment, r: Run, j: int, x: Addr)
    requires
        host_writes_fixed(d),
        host_bytes_in_buffers(d),
        device_trace_ops_wf(d, r.trace),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        0 <= j < r.trace.ops.len(),
        contract_writes(d, r, j).contains(x),
        is_host(d.devices, x.device),
    ensures
        event_write_bytes(d, r, op_ref(r.trace.ops[j])).contains(x),
{
    lemma_writes_at(d, r, j, r.trace.ops[j].event.m0, x);
}

/// One entry holds occurrences of one record only (`submitted_launches_ok`): an `Op` holds one
/// occurrence, and the launches of a replay are all of the record of its first launch.
proof fn lemma_one_record(d: Deployment, r: Run, dev: DeviceId, n: int, e1: EventRef, e2: EventRef)
    requires
        submission_prefix_rules(d, r),
        logged(r.logs, dev, n, e1),
        logged(r.logs, dev, n, e2),
    ensures
        e1.step == e2.step,
{
    lemma_submission_prefix_rules(d, r);
    reveal(entry_has);
    match r.logs[dev][n] {
        Submission::Op { at, .. } => {},
        Submission::Replay { launches: at, .. } => {
            let j1 = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e1;
            let j2 = choose|j: int| 0 <= j < at.len() && (#[trigger] at[j]).0 == e2;
            assert(at[j1].0.step == at[0].0.step && at[j2].0.step == at[0].0.step);
        },
        Submission::Saw { .. } => {},
    }
}

/// Trace op `j`'s occurrence is in some log (`device_trace_logged`).
proof fn lemma_op_logged(d: Deployment, r: Run, j: int) -> (xn: (DeviceId, int))
    requires
        device_trace_logged(d, r),
        0 <= j < r.trace.ops.len(),
    ensures
        logged(r.logs, xn.0, xn.1, op_ref(r.trace.ops[j])),
{
    reveal(device_trace_logged);
    assert(op_logged(r, j));
    reveal(op_logged);
    let (x, n) = choose|x: DeviceId, n: int| #[trigger]
        logged(r.logs, x, n, op_ref(r.trace.ops[j]));
    (x, n)
}

/// The upload's touch is a read of a range that contains its host bytes, and the device of its log
/// is its only participant.
proof fn lemma_upload_touch(d: Deployment, r: Run, t: Touches, u: (DeviceId, int), ei: EventRef)
    requires
        slot_cover(d, r, t),
        staged_reads(d, r, t),
        logged(r.logs, u.0, u.1, ei),
        staged_at(r, u.0, u.1),
    ensures
        t(ei) is Some,
        !t(ei)->Some_0.writes,
        host_bytes(d, r, ei).subset_of(t(ei)->Some_0.range),
        is_event(d, r, ei),
        event_of(d, r, ei).launches.len() > 0,
        forall|y: DeviceId| #[trigger] parts(d, r, ei).contains(y) ==> y == u.0,
{
    reveal(staged_reads);
    reveal(slot_cover);
    assert(logged(r.logs, u.0, u.1, ei));
}

/// If the write bytes of a logged occurrence overlap a touched range at `x`, the occurrence writes
/// that range (`slot_cover`).
proof fn lemma_range_writer(
    d: Deployment,
    r: Run,
    t: Touches,
    w: (DeviceId, int, EventRef),
    e: EventRef,
    x: Addr,
)
    requires
        slot_cover(d, r, t),
        logged(r.logs, w.0, w.1, w.2),
        t(e) is Some,
        t(e)->Some_0.range.contains(x),
        event_write_bytes(d, r, w.2).contains(x),
    ensures
        t(w.2) is Some,
        t(w.2)->Some_0.writes,
        t(w.2)->Some_0.range == t(e)->Some_0.range,
{
    reveal(slot_cover);
    assert(!event_write_bytes(d, r, w.2).disjoint(t(e)->Some_0.range));
    assert(logged(r.logs, w.0, w.1, w.2) && t(e) is Some);
}

/// **A writer of a later occurrence than the upload runs after it.** It was submitted holding the
/// `Done` of the upload, or of a later entry on the same stream (`slots_kept`), and the device of
/// the upload's log is its only participant.
proof fn lemma_later_writer(
    d: Deployment,
    r: Run,
    u: (DeviceId, int),
    w: (DeviceId, int),
    ops: (int, int),
    x: Addr,
)
    requires
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        seal_physical(d),
        completion_reports_truthful(d, r),
        device_respects_waits(d, r),
        0 <= ops.0 < r.trace.ops.len(),
        0 <= ops.1 < r.trace.ops.len(),
        logged(r.logs, u.0, u.1, op_ref(r.trace.ops[ops.0])),
        staged_at(r, u.0, u.1),
        logged(r.logs, w.0, w.1, op_ref(r.trace.ops[ops.1])),
        ref_lt(op_ref(r.trace.ops[ops.0]), op_ref(r.trace.ops[ops.1])),
        event_write_bytes(d, r, op_ref(r.trace.ops[ops.1])).contains(x),
        host_bytes(d, r, op_ref(r.trace.ops[ops.0])).contains(x),
        is_event(d, r, op_ref(r.trace.ops[ops.0])),
        event_of(d, r, op_ref(r.trace.ops[ops.0])).launches.len() > 0,
        forall|y: DeviceId| #[trigger]
            parts(d, r, op_ref(r.trace.ops[ops.0])).contains(y) ==> y == u.0,
    ensures
        ops.0 < ops.1,
{
    let ei = op_ref(r.trace.ops[ops.0]);
    let ej = op_ref(r.trace.ops[ops.1]);
    lemma_submission_prefix_rules(d, r);
    reveal(slots_kept);
    assert(!event_write_bytes(d, r, ej).disjoint(host_bytes(d, r, ei)));
    assert(logged(r.logs, u.0, u.1, ei) && logged(r.logs, w.0, w.1, ej));
    assert(knew_or_later(d, r, w.0, w.1, ei, u.0));
    lemma_knew_or_later_finished(d, r, (w.0, w.1, w.1), ei, u.0, ops);
}

/// **A writer of an earlier record than the fill ran before it.** Both write one range, so both are
/// on the log of that range's writes (`one_entry`). The earlier record's entry comes first there
/// (`logs_ordered`), and a host log runs in order (`host_order_ok`).
proof fn lemma_earlier_writer(
    d: Deployment,
    r: Run,
    side: (Touches, SlotUses),
    k: (DeviceId, int),
    w: (DeviceId, int),
    ops: (int, int),
)
    requires
        submission_prefix_rules(d, r),
        one_entry(r.logs, side.0, side.1),
        is_host(d.devices, k.0),
        0 <= ops.0 < r.trace.ops.len(),
        0 <= ops.1 < r.trace.ops.len(),
        logged(r.logs, k.0, k.1, op_ref(r.trace.ops[ops.0])),
        logged(r.logs, w.0, w.1, op_ref(r.trace.ops[ops.1])),
        (side.0)(op_ref(r.trace.ops[ops.0])) is Some,
        (side.0)(op_ref(r.trace.ops[ops.1])) is Some,
        (side.0)(op_ref(r.trace.ops[ops.0]))->Some_0.writes,
        (side.0)(op_ref(r.trace.ops[ops.1]))->Some_0.writes,
        (side.0)(op_ref(r.trace.ops[ops.0]))->Some_0.range == (side.0)(
            op_ref(r.trace.ops[ops.1]),
        )->Some_0.range,
        r.trace.ops[ops.1].step < r.trace.ops[ops.0].step,
    ensures
        ops.1 < ops.0,
{
    let t = side.0;
    let uses = side.1;
    let ef = op_ref(r.trace.ops[ops.0]);
    let ej = op_ref(r.trace.ops[ops.1]);
    reveal(one_entry);
    assert(logged(r.logs, w.0, w.1, ej) && t(ej) is Some);
    assert(logged(r.logs, k.0, k.1, ef) && t(ef) is Some);
    assert(w.0 == k.0);
    if w.1 == k.1 {
        lemma_one_record(d, r, k.0, k.1, ej, ef);
    }
    lemma_submission_prefix_rules(d, r);
    if w.1 > k.1 {
        reveal(logs_ordered);
        assert(logged(r.logs, k.0, k.1, ef) && logged(r.logs, k.0, w.1, ej));
        assert(ref_lt(ef, ej));
    }
    reveal(host_order_ok);
    assert(logged(r.logs, k.0, w.1, ej) && logged(r.logs, k.0, k.1, ef));
}

/// The host buffer that the occurrence of op `a` writes at byte `x`, where `x` is one of its write
/// bytes at its record's memory.
proof fn lemma_write_buffer(d: Deployment, r: Run, a: int, x: Addr) -> (b: BufferId)
    requires
        host_bytes_in_buffers(d),
        device_trace_ops_wf(d, r.trace),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        0 <= a < r.trace.ops.len(),
        event_write_bytes(d, r, op_ref(r.trace.ops[a])).contains(x),
        is_host(d.devices, x.device),
    ensures
        r.trace.ops[a].step < r.invocations.len(),
        r.trace.ops[a].plan == r.invocations[r.trace.ops[a].step as int].plan,
        r.trace.ops[a].plan < d.plans.len(),
        plan_event(d, r.trace.ops[a].plan, r.trace.ops[a].unit as int, r.trace.ops[a].local as int),
        args_ok(d, r.trace.ops[a].plan, r.invocations[r.trace.ops[a].step as int].args),
        is_host(d.devices, buffer_device(d.plans[r.trace.ops[a].plan as int].frame, b)),
        event_writes_buffer(
            contract_of(
                d,
                r.trace.ops[a].plan,
                r.trace.ops[a].unit as int,
            ).events[r.trace.ops[a].local as int],
            b,
        ),
        buffer_bytes(
            r.invocations[r.trace.ops[a].step as int].args,
            d.plans[r.trace.ops[a].plan as int].frame,
            b,
        ).contains(x),
{
    let o = r.trace.ops[a];
    let k = o.step as int;
    let q = o.plan;
    let u = o.unit as int;
    let l = o.local as int;
    let args = r.invocations[k].args;
    let e = contract_of(d, q, u).events[l];
    let mr = r.invocations[k].units[u].events[l].m0;
    lemma_submission_prefix_rules(d, r);
    reveal(ops_name_events);
    assert(o.step < r.invocations.len() && q == r.invocations[k].plan);
    assert(op_in_plan(d, r.trace.ops[a]));
    assert(invocation_args_ok(d, r.invocations[k]));
    assert(event_of(d, r, op_ref(o)) == e);
    reveal(event_write_bytes);
    let w = choose|w: int|
        0 <= w < e.writes.len() && #[trigger] view_write_bytes(mr, args, e.writes[w]).contains(x);
    assert(views_write_bytes(mr, args, e.writes).contains(x));
    reveal(host_bytes_in_buffers);
    assert(host_byte_in_buffer(d, q, args, e, mr, x));
    reveal(host_byte_in_buffer);
    let f = d.plans[q as int].frame;
    let b = choose|b: BufferId|
        f.buffers.contains_key(b) && is_host(d.devices, buffer_device(f, b)) && event_accesses(e, b)
            && #[trigger] buffer_bytes(args, f, b).contains(x) && (views_write_bytes(
            mr,
            args,
            e.writes,
        ).contains(x) ==> event_writes_buffer(e, b));
    b
}

/// **If two ops of one record have occurrences that write the same host byte, they have the same
/// occurrence** (`host_buffer_one_writer`).
pub proof fn lemma_one_writer(d: Deployment, r: Run, a: int, c: int, x: Addr)
    requires
        host_bytes_in_buffers(d),
        host_buffer_one_writer(d),
        device_trace_ops_wf(d, r.trace),
        submission_prefix_rules(d, r),
        invocations_args_ok(d, r),
        0 <= a < r.trace.ops.len(),
        0 <= c < r.trace.ops.len(),
        r.trace.ops[a].step == r.trace.ops[c].step,
        event_write_bytes(d, r, op_ref(r.trace.ops[a])).contains(x),
        event_write_bytes(d, r, op_ref(r.trace.ops[c])).contains(x),
        is_host(d.devices, x.device),
    ensures
        op_ref(r.trace.ops[a]) == op_ref(r.trace.ops[c]),
{
    let b1 = lemma_write_buffer(d, r, a, x);
    let b2 = lemma_write_buffer(d, r, c, x);
    let q = r.trace.ops[a].plan;
    let args = r.invocations[r.trace.ops[a].step as int].args;
    let e1 = (r.trace.ops[a].unit as int, r.trace.ops[a].local as int);
    let e2 = (r.trace.ops[c].unit as int, r.trace.ops[c].local as int);
    reveal(host_buffer_one_writer);
    assert(event_writes_buffer(contract_of(d, q, e1.0).events[e1.1], b1));
    assert(event_writes_buffer(contract_of(d, q, e2.0).events[e2.1], b2));
    assert(buffer_bytes(args, d.plans[q as int].frame, b1).contains(x));
    assert(buffer_bytes(args, d.plans[q as int].frame, b2).contains(x));
    assert(e1 == e2);
}

/// Two ops of the trace name different occurrences (`ops_name_events`).
proof fn lemma_refs_differ(d: Deployment, r: Run, a: int, b: int)
    requires
        submission_prefix_rules(d, r),
        0 <= a < b < r.trace.ops.len(),
    ensures
        op_ref(r.trace.ops[a]) != op_ref(r.trace.ops[b]),
{
    lemma_submission_prefix_rules(d, r);
    reveal(ops_name_events);
    assert(r.trace.ops[a].step != r.trace.ops[b].step || r.trace.ops[a].unit != r.trace.ops[b].unit
        || r.trace.ops[a].local != r.trace.ops[b].local);
}

/// **No op between a fill and its upload may write the slot**: a byte of the slot that the fill's
/// occurrence writes is in the write bytes of no occurrence in between. `at` is `(i, f, j)`: the
/// upload, its fill, and an op in between. `ents` is `(k, u)`: the fill's host entry and the
/// upload's entry. `side` is the runner's touches and uses. Write bytes are those at the record's
/// memory, so this reads no memory of the trace.
pub proof fn lemma_slot_unwritten(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    side: (Touches, SlotUses),
    at: (int, int, int),
    ents: ((DeviceId, int), (DeviceId, int)),
    x: Addr,
)
    requires
        slot_order_ctx(d, r, side.0, side.1),
        fill_of(d, r, ran, at.0, at.1, ents.0),
        upload_entry(r, at.0, ents.1),
        at.1 < at.2 < at.0,
        work_slot(ran[ents.0]).addrs().contains(x),
        event_write_bytes(d, r, op_ref(r.trace.ops[at.1])).contains(x),
    ensures
        !event_write_bytes(d, r, op_ref(r.trace.ops[at.2])).contains(x),
{
    let t = side.0;
    let (i, f, j) = at;
    let (k, u) = ents;
    let (ei, ef, ej) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[f]), op_ref(r.trace.ops[j]));
    reveal(fill_of);
    if event_write_bytes(d, r, ej).contains(x) {
        assert(host_bytes(d, r, ei).contains(x));
        reveal(host_bytes);
        assert(is_host(d.devices, x.device));
        reveal(slot_order_ctx);
        lemma_upload_touch(d, r, t, u, ei);
        let xn = lemma_op_logged(d, r, j);
        lemma_range_writer(d, r, t, (xn.0, xn.1, ej), ei, x);
        if ref_lt(ei, ej) {
            lemma_later_writer(d, r, u, xn, (i, j), x);
        } else if ei == ej {
            lemma_refs_differ(d, r, j, i);
        } else {
            lemma_range_writer(d, r, t, (k.0, k.1, ef), ei, x);
            if ej.step == ei.step {
                lemma_one_writer(d, r, f, j, x);
                lemma_refs_differ(d, r, f, j);
            } else {
                lemma_earlier_writer(d, r, side, k, xn, (f, j));
            }
        }
    }
}

} // verus!
