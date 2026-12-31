//! **The host read an emission's bytes, after they were stored** (`lemma_emission_read`): the
//! core's `emission_read`, for an emission of a finished record. Its parts:
//! - the read is a finished op of its record, on its host (`invocations_complete`), and it loaded
//!   all of the slot it was given (assumption `run-host-truthful`), so every byte the exit fact's
//!   view reads;
//! - it started from the bytes the record ends with: it loaded what its record event holds
//!   (`lemma_finished_loads`), and no unit from the read on stores there (`lemma_read_to_exit`);
//! - an op of the record that stores into those bytes happens before the read: the two conflict, so
//!   they are ordered (`lemma_finished_ordered`), and the storing unit is an earlier one
//!   (`lemma_store_before_read`).
//!
//! A later record's readback that fills the slot again changes nothing here, since it is another
//! record's op.
//!
//! Two facts are needed of each slot that the host read. `read_ran`: the read's log entry read this
//! slot (`lemma_read_listed` gives it from `reads_ran`, which the session keeps beside its list of
//! host reads). And the slot holds every byte that the view reads at the record's arguments: the
//! readback's copy names exactly the slot, and the view is the one that it writes
//! (`lemma_slot_covers`).
//!
//! The host reads the whole slot, which is the block that the read's contract names, however few of
//! the plan's rows are in use. So a listed read stays inside its event (`lemma_listed_read_fits`),
//! as `host_physical.rs` requires of all host work.
#[cfg(verus_keep_ghost)]
use {
    crate::session::control::built::{built, built_item, copy_right},
    crate::session::control::planned::{exits_of, lemma_planned_at, runs_subs, works_planned},
    crate::session::host_physical::work_fits,
    crate::session::opened_plans::OpenedPlans,
    coral_runtime_runner::host_units::PlanRead,
    coral_runtime_runner::runner::entries::lemma_launches_on_range,
    coral_runtime_runner::runner::event_work::copy_at,
    coral_runtime_runner::runner::plan_events::{PlanOwner, event_data, lemma_event_parts},
    coral_runtime_runner::runner::plan_meet::{event_at, lemma_writes_read_at},
    coral_runtime_runner::runner::record::edges_logged::read_case,
    coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission},
    coral_runtime_runner::runner::record::last_use::{lemma_read_place, slot_uses_knew_earlier},
    coral_runtime_runner::runner::record::listed::{
        lemma_read_listed_terms, lemma_reads_named_at, listed, reads_named,
    },
    coral_runtime_runner::runner::record::reads_planned::{
        lemma_read_planned_terms, lemma_reads_planned_at, unit_reads_copied_block, reads_planned,
    },
    coral_runtime_runner::runner::record::works_given::lemma_copy_words,
    coral_runtime_runner::runner::record::{lemma_item_parts, owner_id},
    coral_runtime_runner::runner::sides::Sides,
    coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit},
    coral_plan_verifier::accesses_in_frame::contracts_safe,
    coral_plan_devices::copy::copies_ok,
    coral_plan_devices::copy::meets::named::lemma_unit_writes_named,
    coral_plan_devices::copy::peer_writes::{lemma_peer_one_event, lemma_peer_one_write},
    coral_plan_ir::data::{DeploymentData, PlanData, ViewData},
    coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract},
    coral_plan_ir::facts::{lemma_event_den, lemma_launch_den},
    coral_plan_devices::host_reads::{
        copies_block, host_read_unit, last_writer, plain_block, view_word_free,
    },
    coral_plan_devices::host_static::uses::one_writer::host_buffer_one_writer,
    coral_plan_verifier::output_fact::{lemma_read_to_exit, lemma_store_before_read},
    coral_plan_verifier::read_back::{readback_covers, lemma_slot_has_view, lemma_slot_is_block},
    coral_runtime_plugin::plugin::backend::{
        Backend, DevRange, HostKernel, InvocationFrame, copy_sent, frame_args, packs,
    },
    coral_runtime_plugin::plugin::host::host_works_did,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::{*, View},
    coral_spec::execution::run::unfinished_run::*,
    coral_spec::execution::run::host_static::{host_byte_in_buffer, host_bytes_in_buffers},
    coral_spec::execution::run::written::SubmittedInvocation,
    coral_spec::execution::run::*,
    vstd::view::View as _,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    ptr_word, HostWorkEntry, host_entries_own, host_work_did, work_in_views,
};
#[cfg(verus_keep_ghost)]
use {coral_theorems::execution::run::unfinished_run::*, coral_theorems::execution::run::*};
use vstd::prelude::*;

pub mod paired;

verus! {

/// Entry `at.1` of host `at.0` is the read `e` of slot `src`, which lies on that host.
// verus-lint: allow(no-new-open-spec): what the session's list says of one host read
#[verifier::opaque]
pub open spec fn read_ran_at(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    e: EventRef,
    src: DevRange,
    at: (DeviceId, int),
) -> bool {
    &&& is_host(d.devices, at.0) && src.device() == at.0
    &&& logged(r.logs, at.0, at.1, e) && r.logs[at.0][at.1] is Op && ran.contains_key(at)
    &&& ran[at] is Read && ran[at]->Read_src == src@
}

/// **Some host's log has the read `e` of slot `src`.** It comes from the session's list of
/// host reads.
#[verifier::opaque]
pub open spec fn read_ran(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    e: EventRef,
    src: DevRange,
) -> bool {
    exists|at: (DeviceId, int)| #[trigger] read_ran_at(d, r, ran, e, src, at)
}

/// The op of a listed read of a finished record has finished, and loaded every byte of its slot.
pub proof fn lemma_read_op(
    d: Deployment,
    r: Run,
    k: nat,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    e: EventRef,
    src: DevRange,
) -> (i: int)
    requires
        unfinished_physical(d, r, k),
        host_works_did(d, r, ran),
        host_entries_own(d, r),
        e.step <= k,
        read_ran(d, r, ran, e, src),
    ensures
        0 <= i < r.trace.ops.len(),
        op_ref(r.trace.ops[i]) == e,
        finished(r.trace.ops[i]),
        r.trace.ops[i].event.loads == src.addrs(),
        r.trace.ops[i].event.stores == ISet::<Addr>::empty(),
        parts(d, r, e).contains(src.device()),
{
    reveal(read_ran);
    let at = choose|at: (DeviceId, int)| #[trigger] read_ran_at(d, r, ran, e, src, at);
    reveal(read_ran_at);
    lemma_unfinished(d, r, k);
    assert(is_event(d, r, e) && parts(d, r, e).contains(at.0)) by {
        reveal(host_entries_own);
    }
    reveal(invocations_complete);
    assert(has_op(r, e.step as int, e.unit as int, e.local as int));
    reveal(has_op);
    let i = choose|i: int|
        0 <= i < r.trace.ops.len() && #[trigger] r.trace.ops[i].step == e.step
            && r.trace.ops[i].unit == e.unit && r.trace.ops[i].local == e.local;
    assert(op_ref(r.trace.ops[i]) == e);
    assert(exists|named: bool| #[trigger] host_work_did(ran[at], r.trace.ops[i], named)) by {
        reveal(host_works_did);
        assert(logged(r.logs, at.0, at.1, op_ref(r.trace.ops[i])) && ran.contains_key(
            (at.0, at.1),
        ));
    }
    reveal(host_work_did);
    i
}

/// **The host read emission `e`'s bytes after they were stored.** `read` is the host of the plan's
/// read unit and the view of the exit fact (`output_fact_ok` gives both facts about them), and
/// `src` is the slot that the read was given.
pub proof fn lemma_emission_read(
    d: Deployment,
    r: Run,
    k: nat,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    e: Emission,
    read: (DeviceId, View),
    src: DevRange,
)
    requires
        unfinished_physical(d, r, k),
        contracts_safe(d),
        host_works_did(d, r, ran),
        host_entries_own(d, r),
        e.invocation <= k,
        e.read.step == e.invocation && e.read.local == 0,
        host_read_unit(
            d,
            r.invocations[e.invocation as int].plan,
            e.read.unit as int,
            read.0,
            read.1,
        ),
        view_word_free(read.1),
        read_ran(d, r, ran, e.read, src),
        view_footprint(
            invocation_exit(r.invocations[e.invocation as int]),
            r.invocations[e.invocation as int].args,
            read.1,
        ).subset_of(src.addrs()),
    ensures
        emission_read(d, r, e, read.1),
{
    let (h, view) = read;
    let st = r.invocations[e.invocation as int];
    let u = e.read.unit as int;
    let bytes = view_footprint(invocation_exit(st), st.args, view);
    lemma_unfinished(d, r, k);
    lemma_finished_invocations(d, r, k);
    assert(invocation_physical(d, st));
    reveal(invocation_physical);
    let i = lemma_read_op(d, r, k, ran, e.read, src);
    let o = r.trace.ops[i];
    assert(event_of(d, r, e.read).launches.len() == 1 && event_of(d, r, e.read).launches[0].device
        == h && is_host(d.devices, h)) by {
        reveal(host_read_unit);
    }
    assert(src.device() == h);
    lemma_finished_loads(d, r, k, i);
    lemma_read_to_exit(d, st, u, h, view, invocation_exit(st));
    assert(agree_on(o.event.m0, invocation_exit(st), bytes)) by {
        assert(entry(st.units[u]) == st.units[u].events[0].m0);
        assert forall|x: Addr| #[trigger] bytes.contains(x) implies o.event.loads.contains(x) by {}
    }
    assert forall|i2: int|
        0 <= i2 < r.trace.ops.len() && (#[trigger] r.trace.ops[i2]).step == e.invocation as int
            && !r.trace.ops[i2].event.stores.disjoint(bytes) implies hb(
        d,
        run_fences(r),
        r.trace,
        i2,
        i,
    ) by {
        let x = choose|x: Addr| r.trace.ops[i2].event.stores.contains(x) && bytes.contains(x);
        lemma_store_first(d, r, k, (i2, i), (h, view), x);
    }
}

/// An op of the record that stores a byte that the view reads happens before the read. `ops` is
/// that op and the read's.
proof fn lemma_store_first(
    d: Deployment,
    r: Run,
    k: nat,
    ops: (int, int),
    read: (DeviceId, View),
    x: Addr,
)
    requires
        unfinished_physical(d, r, k),
        contracts_safe(d),
        0 <= ops.0 < r.trace.ops.len(),
        0 <= ops.1 < r.trace.ops.len(),
        r.trace.ops[ops.0].step == r.trace.ops[ops.1].step,
        r.trace.ops[ops.1].step <= k,
        host_read_unit(
            d,
            r.invocations[r.trace.ops[ops.1].step as int].plan,
            r.trace.ops[ops.1].unit as int,
            read.0,
            read.1,
        ),
        view_word_free(read.1),
        r.trace.ops[ops.1].event.stores == ISet::<Addr>::empty(),
        r.trace.ops[ops.1].event.loads.contains(x),
        r.trace.ops[ops.0].event.stores.contains(x),
        view_footprint(
            invocation_exit(r.invocations[r.trace.ops[ops.1].step as int]),
            r.invocations[r.trace.ops[ops.1].step as int].args,
            read.1,
        ).contains(x),
    ensures
        hb(d, run_fences(r), r.trace, ops.0, ops.1),
{
    let (a, b) = ops;
    let o = r.trace.ops[a];
    let st = r.invocations[o.step as int];
    lemma_unfinished(d, r, k);
    lemma_finished_invocations(d, r, k);
    assert(invocation_physical(d, st));
    reveal(invocation_physical);
    assert(o.unit < st.units.len() && o.local < st.units[o.unit as int].events.len()) by {
        lemma_submission_prefix_rules(d, r);
        reveal(ops_name_events);
        assert(op_in_plan(d, o));
    }
    lemma_finished_loads(d, r, k, a);
    lemma_store_before_read(
        d,
        st,
        r.trace.ops[b].unit as int,
        read.0,
        read.1,
        invocation_exit(st),
        (o.unit as int, o.local as int, x),
    );
    if a < b {
        lemma_finished_ordered(d, r, k, a, b);
    } else {
        assert(b < a);
        lemma_finished_ordered(d, r, k, b, a);
        lemma_hb_submission(d, r, b, a);
    }
}

// ---------------------------------------------------------------- The slot holds what the view
// reads
/// **A readback's slot holds every byte that the exit fact's view reads**, whatever the arguments:
/// the record's item for the readback copies onto `to.1` (`copy_at`, from `work_right`), that range
/// is the one that the plan's copy names, and the copy covers the view (`readback_covers`, checked
/// at verified startup). `u` is the plan, the readback and its device.
pub proof fn lemma_slot_covers(
    dd: DeploymentData,
    u: (int, int, u64),
    frame: InvocationFrame,
    to: (DevRange, DevRange),
    v: View,
    m: Mem,
)
    requires
        copies_ok(dd),
        input_bounds_ok(dd),
        0 <= u.0 < dd.plans@.len(),
        0 <= u.1 < dd.plans@[u.0].units@.len(),
        args_ok(dd.den(), u.0 as nat, frame_args(frame)),
        readback_covers(dd.den(), u.0 as nat, u.1, v),
        view_word_free(v),
        copy_at(event_data(dd, u.0, u.1, 0), frame, u.2, to.0, to.1),
    ensures
        view_footprint(m, frame_args(frame), v).subset_of(to.1.addrs()),
{
    let args = frame_args(frame);
    let e = event_data(dd, u.0, u.1, 0);
    let k = contract_of(dd.den(), u.0 as nat, u.1);
    let c = dd.plans@[u.0].units@[u.1].contract.0 as int;
    let kd = dd.contracts@[c];
    lemma_event_parts(dd, u.0, u.1, 0, PlanOwner::Host(0));
    lemma_bounds_unit(dd, u.0, u.1);
    assert(k == kd.den()) by {
        reveal(PlanData::den);
    }
    lemma_contract_den(kd);
    assert(k.events.len() == 1 && k.events[0].launches.len() == 1) by {
        reveal(readback_covers);
    }
    lemma_event_den(e);
    lemma_copy_words(e, frame, u.2, to, m);
    lemma_slot_has_view(dd, (u.0, u.1), v, args, m, (to.1.addr(), to.1.len() as int));
}

// ---------------------------------------------------------------- The host reads no more than its
// event says
/// Unit `at.0` of plan `p.0`, whose reads of exit facts are `p.1`, reads on some host the
/// block that event `at.1` (a unit and an event) copies to the host: the runner's third case
/// (`read_case`).
#[verifier::opaque]
pub open spec fn reads_copied_block(
    dd: DeploymentData,
    p: (int, Seq<PlanRead>),
    at: (int, (int, int)),
) -> bool {
    exists|h: u64| #[trigger] read_case(dd, p.0, p.1, at.1, (at.0, 0), h)
}

/// The event that copies what the unit reads (`reads_copied_block`) and the one whose write is the
/// block (`copies_block`) are one copy, since both write the block's buffer and a host byte has one
/// writer. `x` is a byte that the first writes.
proof fn lemma_own_readback(
    dd: DeploymentData,
    p: (int, Seq<PlanRead>),
    at: (int, (int, int)),
    hv: (DeviceId, View),
    args: Args,
    m: Mem,
    x: Addr,
)
    requires
        copies_ok(dd),
        input_bounds_ok(dd),
        host_bytes_in_buffers(dd.den()),
        host_buffer_one_writer(dd.den()),
        0 <= p.0 < dd.plans@.len(),
        plan_event(dd.den(), p.0 as nat, at.1.0, at.1.1),
        args_ok(dd.den(), p.0 as nat, args),
        host_read_unit(dd.den(), p.0 as nat, at.0, hv.0, hv.1),
        reads_copied_block(dd, p, at),
        is_host(dd.den().devices, x.device),
        views_write_bytes(
            m,
            args,
            contract_of(dd.den(), p.0 as nat, at.1.0).events[at.1.1].writes,
        ).contains(x),
    ensures
        at.1.1 == 0,
        copies_block(
            dd.den(),
            p.0 as nat,
            at.1.0,
            at.0,
            contract_of(dd.den(), p.0 as nat, at.0).events[0].reads[0],
        ),
{
    let q = p.0;
    let d = dd.den();
    let (u, (w1, j1)) = at;
    let r = contract_of(d, q as nat, u).events[0].reads[0];
    let b = r.cells[0].buffer;
    reveal(host_read_unit);
    assert(r.cells.len() == 1) by {
        reveal(plain_block);
    }
    let w = choose|w: int| #[trigger] copies_block(d, q as nat, w, u, r);
    let e = contract_of(d, q as nat, w).events[0];
    assert(0 <= w < u && contract_of(d, q as nat, w).events.len() == 1 && e.writes.len() == 1
        && e.writes[0].write_units == r.cells) by {
        reveal(copies_block);
        reveal(last_writer);
    }
    assert(event_writes_buffer(e, b)) by {
        reveal(event_writes_buffer);
        assert(e.writes[0].write_units[0].buffer == b);
        assert(cells_in(e.writes[0].write_units, b));
    }
    lemma_copied_block_buffer(dd, p, at);
    lemma_written_byte(d, q as nat, at.1, b, args, m, x);
    assert(contract_of(d, q as nat, w).events[0] == e && plan_event(d, q as nat, w, 0));
    lemma_same_writer(d, q as nat, ((w, 0), (w1, j1)), b, args, x);
}

/// Event `at` of plan `q` writes one block of buffer `b`: a host byte that it writes lies in that
/// buffer, which is on a host.
proof fn lemma_written_byte(
    d: Deployment,
    q: nat,
    at: (int, int),
    b: BufferId,
    args: Args,
    m: Mem,
    x: Addr,
)
    requires
        host_bytes_in_buffers(d),
        q < d.plans.len(),
        plan_event(d, q, at.0, at.1),
        args_ok(d, q, args),
        is_host(d.devices, x.device),
        ({
            let ws = contract_of(d, q, at.0).events[at.1].writes;
            ws.len() == 1 && ws[0].write_units.len() == 1 && ws[0].write_units[0].buffer == b
                && views_write_bytes(m, args, ws).contains(x)
        }),
    ensures
        event_writes_buffer(contract_of(d, q, at.0).events[at.1], b),
        is_host(d.devices, buffer_device(d.plans[q as int].frame, b)),
        buffer_bytes(args, d.plans[q as int].frame, b).contains(x),
{
    lemma_host_byte(d, q, at, args, m, x);
    lemma_buffer_named(d, q, contract_of(d, q, at.0).events[at.1], b, args, m, x);
}

/// A host byte that event `at` writes lies in one of the event's host buffers
/// (`host_bytes_in_buffers`, for one event and one byte).
proof fn lemma_host_byte(d: Deployment, q: nat, at: (int, int), args: Args, m: Mem, x: Addr)
    requires
        host_bytes_in_buffers(d),
        q < d.plans.len(),
        plan_event(d, q, at.0, at.1),
        args_ok(d, q, args),
        is_host(d.devices, x.device),
        views_write_bytes(m, args, contract_of(d, q, at.0).events[at.1].writes).contains(x),
    ensures
        host_byte_in_buffer(d, q, args, contract_of(d, q, at.0).events[at.1], m, x),
{
    hide(args_ok);
    hide(views_footprint);
    hide(views_write_bytes);
    hide(views_index_words);
    hide(asserts_footprint);
    reveal(host_bytes_in_buffers);
}

/// An event whose one write is one block of buffer `b` writes no other buffer.
proof fn lemma_one_buffer(e: AtomicEvent, b: BufferId, c: BufferId)
    requires
        event_writes_buffer(e, c),
        e.writes.len() == 1 && e.writes[0].write_units.len() == 1
            && e.writes[0].write_units[0].buffer == b,
    ensures
        c == b,
{
    reveal(event_writes_buffer);
}

/// A host byte that an event with one write, one block of buffer `b`, writes lies in that buffer,
/// which is on a host.
proof fn lemma_buffer_named(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    b: BufferId,
    args: Args,
    m: Mem,
    x: Addr,
)
    requires
        host_byte_in_buffer(d, q, args, e, m, x),
        views_write_bytes(m, args, e.writes).contains(x),
        e.writes.len() == 1 && e.writes[0].write_units.len() == 1
            && e.writes[0].write_units[0].buffer == b,
    ensures
        event_writes_buffer(e, b),
        is_host(d.devices, buffer_device(d.plans[q as int].frame, b)),
        buffer_bytes(args, d.plans[q as int].frame, b).contains(x),
{
    let f = d.plans[q as int].frame;
    reveal(host_byte_in_buffer);
    let c = choose|c: BufferId|
        f.buffers.contains_key(c) && is_host(d.devices, buffer_device(f, c)) && event_accesses(e, c)
            && #[trigger] buffer_bytes(args, f, c).contains(x) && (views_write_bytes(
            m,
            args,
            e.writes,
        ).contains(x) ==> event_writes_buffer(e, c));
    lemma_one_buffer(e, b, c);
}

/// Two events of a plan that write one host buffer are one event (`host_buffer_one_writer`). `x` is
/// a byte of the buffer.
proof fn lemma_same_writer(
    d: Deployment,
    q: nat,
    es: ((int, int), (int, int)),
    b: BufferId,
    args: Args,
    x: Addr,
)
    requires
        host_buffer_one_writer(d),
        q < d.plans.len(),
        plan_event(d, q, es.0.0, es.0.1),
        plan_event(d, q, es.1.0, es.1.1),
        args_ok(d, q, args),
        is_host(d.devices, buffer_device(d.plans[q as int].frame, b)),
        event_writes_buffer(contract_of(d, q, es.0.0).events[es.0.1], b),
        event_writes_buffer(contract_of(d, q, es.1.0).events[es.1.1], b),
        buffer_bytes(args, d.plans[q as int].frame, b).contains(x),
    ensures
        es.0 == es.1,
{
    reveal(host_buffer_one_writer);
    let (e1, e2) = es;
    assert(event_writes_buffer(contract_of(d, q, e1.0).events[e1.1], b));
    assert(event_writes_buffer(contract_of(d, q, e2.0).events[e2.1], b));
}

/// A unit of the plan is one of the plan's data, with the contract that the data name.
proof fn lemma_unit_data(dd: DeploymentData, q: int, u: int)
    requires
        input_bounds_ok(dd),
        0 <= q < dd.plans@.len(),
        0 <= u < dd.den().plans[q].units.len(),
    ensures
        u < dd.plans@[q].units@.len(),
        dd.plans@[q].units@[u].contract.0 < dd.contracts@.len(),
        contract_of(dd.den(), q as nat, u)
            == dd.contracts@[dd.plans@[q].units@[u].contract.0 as int].den(),
{
    lemma_plan_den(dd.plans@[q]);
    lemma_bounds_unit(dd, q, u);
    lemma_unit_contract(dd, q, u);
}

/// The event that copies the block to the host is one copy, which writes one block of one buffer:
/// the one that the read reads.
proof fn lemma_copied_block_buffer(
    dd: DeploymentData,
    p: (int, Seq<PlanRead>),
    at: (int, (int, int)),
)
    requires
        copies_ok(dd),
        input_bounds_ok(dd),
        0 <= p.0 < dd.plans@.len(),
        plan_event(dd.den(), p.0 as nat, at.1.0, at.1.1),
        0 <= at.0 < dd.den().plans[p.0].units.len(),
        reads_copied_block(dd, p, at),
        contract_of(dd.den(), p.0 as nat, at.0).events.len() == 1,
        contract_of(dd.den(), p.0 as nat, at.0).events[0].reads.len() == 1,
        contract_of(dd.den(), p.0 as nat, at.0).events[0].reads[0].cells.len() == 1,
    ensures
        ({
            let (k1, r) = (
                contract_of(dd.den(), p.0 as nat, at.1.0),
                contract_of(dd.den(), p.0 as nat, at.0).events[0].reads[0],
            );
            &&& at.1.1 == 0 && k1.events.len() == 1 && k1.events[0].launches.len() == 1
                && k1.events[0].launches[0].peer is Some
            &&& k1.events[0].writes.len() == 1 && k1.events[0].writes[0].write_units.len() == 1
            &&& k1.events[0].writes[0].write_units[0].buffer == r.cells[0].buffer
        }),
{
    let q = p.0;
    let (u, (w1, j1)) = at;
    lemma_unit_data(dd, q, u);
    lemma_unit_data(dd, q, w1);
    let (c, c1) = (
        dd.plans@[q].units@[u].contract.0 as int,
        dd.plans@[q].units@[w1].contract.0 as int,
    );
    let (k, k1) = (dd.contracts@[c], dd.contracts@[c1]);
    lemma_contract_den(k);
    lemma_contract_den(k1);
    reveal(reads_copied_block);
    let h = choose|h: u64| #[trigger] read_case(dd, q, p.1, (w1, j1), (u, 0), h);
    let (ea, ec) = (k1.events@[j1], k.events@[0]);
    assert(ea == event_at(dd, q, w1, j1) && ec == event_at(dd, q, u, 0));
    lemma_peer_one_event(dd, c1, j1, 0);
    lemma_peer_one_write(dd, q, w1);
    lemma_event_den(ea);
    lemma_event_den(ec);
    lemma_launch_den(ea.launches@[0]);
    let ((i, n), (i2, n2)) = lemma_writes_read_at(ea, ec);
    assert(i == 0 && n == 0 && i2 == 0);
    assert(ec.den().reads[0] == ec.reads@[0].den());
    assert(ec.reads@[0].den().cells.len() == ec.reads@[0].cells@.len()
        && ec.reads@[0].den().cells[n2] == ec.reads@[0].cells@[n2].den()) by {
        reveal(ViewData::den);
    }
}

/// The one launch of a copy receives the addresses of the two ranges and their common length.
proof fn lemma_right_words<B: Backend>(
    ls: Seq<Launch>,
    dev: DeviceId,
    args: Args,
    to: (DevRange, DevRange),
    m: Mem,
)
    requires
        copy_right::<B>(ls, dev, args, to.0, to.1),
        ls.len() == 1,
    ensures
        ({
            let words = received(ls[0], args, m);
            &&& words[0] == SlotWord::Ptr(Some(to.0.addr())) && words[1] == SlotWord::Ptr(
                Some(to.1.addr()),
            )
            &&& words[2] == SlotWord::Scalar(Some(to.1.len() as int), 8)
        }),
{
    let ss = seq![copy_sent(B::copy_code(), seq![(to.0, to.1)])];
    assert(packs(ls, dev, args, m, ss));
    reveal(packs);
    lemma_launches_on_range(ls, dev);
    assert(launches_on(ls, dev)[0] == 0);
    assert(ss[0].words == received(ls[0], args, m));
    reveal(copy_sent);
    let rs = seq![(to.0, to.1)];
    assert(rs[0] == (to.0, to.1) && 0int / 3 == 0 && 1int / 3 == 0 && 2int / 3 == 0 && 1int % 3 == 1
        && 2int % 3 == 2);
    assert(ss[0].words[0] == ptr_word(to.0.addr()) && ss[0].words[1] == ptr_word(to.1.addr()));
}

/// **The host reads exactly what its event says**, at every memory. `at` is the read unit with the
/// event that copies its block to the host (`reads_copied_block`), whose call copied `to.0` onto
/// `to.1`, the slot that the host read (`copy_right`, from the record's work list). So the read
/// fits its event (`work_fits`), whatever bytes it got.
pub proof fn lemma_read_fits<B: Backend>(
    dd: DeploymentData,
    p: (int, Seq<PlanRead>),
    at: (int, (int, int)),
    hv: (DeviceId, View),
    args: Args,
    dev: DeviceId,
    to: (DevRange, DevRange),
)
    requires
        copies_ok(dd),
        input_bounds_ok(dd),
        host_bytes_in_buffers(dd.den()),
        host_buffer_one_writer(dd.den()),
        0 <= p.0 < dd.plans@.len(),
        plan_event(dd.den(), p.0 as nat, at.1.0, at.1.1),
        args_ok(dd.den(), p.0 as nat, args),
        host_read_unit(dd.den(), p.0 as nat, at.0, hv.0, hv.1),
        reads_copied_block(dd, p, at),
        copy_right::<B>(
            contract_of(dd.den(), p.0 as nat, at.1.0).events[at.1.1].launches,
            dev,
            args,
            to.0,
            to.1,
        ),
        is_host(dd.den().devices, to.1.device()),
    ensures
        forall|m: Mem|
            to.1.addrs().subset_of(
                #[trigger] views_footprint(
                    m,
                    args,
                    contract_of(dd.den(), p.0 as nat, at.0).events[0].reads,
                ),
            ),
        forall|m: Mem, bytes: Seq<u8>| #[trigger]
            work_fits(
                HostWorkEntry::Read { src: to.1@, bytes },
                contract_of(dd.den(), p.0 as nat, at.0).events[0],
                args,
                m,
            ),
{
    let q = p.0;
    let d = dd.den();
    let (u, (w, j)) = at;
    let e = contract_of(d, q as nat, u).events[0];
    let r = e.reads[0];
    let e1 = contract_of(d, q as nat, w).events[j];
    let slot = to.1;
    reveal(host_read_unit);
    assert(r.cells.len() == 1) by {
        reveal(plain_block);
    }
    lemma_copied_block_buffer(dd, p, at);
    assert forall|m: Mem| slot.addrs().subset_of(#[trigger] views_footprint(m, args, e.reads)) by {
        lemma_right_words::<B>(e1.launches, dev, args, to, m);
        lemma_plan_den(dd.plans@[q]);
        let named = (slot.addr(), slot.len() as int);
        assert forall|x: Addr| slot.addrs().contains(x) implies #[trigger] views_footprint(
            m,
            args,
            e.reads,
        ).contains(x) by {
            lemma_unit_writes_named(dd, (q, w), args, m, named);
            assert(views_write_bytes(m, args, e1.writes).contains(x));
            lemma_own_readback(dd, p, at, hv, args, m, x);
            lemma_slot_is_block(dd, (q, w, u), r, args, m, named);
            assert(view_footprint(m, args, e.reads[0]).contains(x));
        }
    }
    assert forall|m: Mem, bytes: Seq<u8>| #[trigger]
        work_fits(HostWorkEntry::Read { src: slot@, bytes }, e, args, m) by {
        reveal(work_fits);
        reveal(work_in_views);
        assert(slot.addrs().subset_of(views_footprint(m, args, e.reads)));
    }
}

/// What the list says of host read `q`, in terms of the plan: the host and a view that its unit
/// reads (`hv`), and the call of the readback that it names, on its device, from `to.0` onto the
/// read's slot.
proof fn lemma_listed_call<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    q: int,
) -> (c: ((DeviceId, View), DeviceId, DevRange))
    requires
        listed(host, s, l, d),
        works_planned(d, s, host, o, (l.0, l.2)),
        runs_subs(r, l.2),
        reads_ran(s, l.1),
        0 <= q < l.1.len(),
    ensures
        ({
            let (x, rb) = (l.1[q], l.1[q].rb.0);
            let (st, p) = (r.invocations[x.at.step as int], l.2[x.at.step as int].plan);
            &&& x.at.step < r.invocations.len() && x.at.local == 0 && st.plan == p && p
                < d.plans.len() && args_ok(d, p, st.args)
            &&& host_read_unit(d, p, x.at.unit as int, c.0.0, c.0.1) && is_host(
                d.devices,
                x.src.device(),
            )
            &&& plan_event(d, p, rb.unit as int, rb.local as int)
            &&& copy_right::<B>(
                contract_of(d, p, rb.unit as int).events[rb.local as int].launches,
                c.1,
                st.args,
                c.2,
                x.src,
            )
        }),
{
    let x = l.1[q];
    let k = x.at.step as int;
    assert(reads_named(s, l.0, l.1) && reads_planned(d, s, l.2, l.1)) by {
        reveal(listed);
    }
    lemma_reads_named_at(s, l.0, l.1, q);
    let (n, i) = lemma_read_listed_terms(s, l.0, x);
    lemma_planned_at(d, r, s, host, o, l, n);
    assert(n == k);
    lemma_reads_planned_at(d, s, l.2, l.1, q);
    lemma_read_planned_terms(d, s, l.2, x);
    let h = s.hosts()[x.j as int].host();
    let p = l.2[k].plan;
    reveal(unit_reads_copied_block);
    let v = choose|v: View| #[trigger] host_read_unit(d, p, x.at.unit as int, h, v);
    assert(k < r.invocations.len()) by {
        reveal(runs_subs);
    }
    assert(host_read_unit(d, p, x.at.unit as int, h, v));
    assert(is_host(d.devices, h)) by {
        reveal(host_read_unit);
    }
    assert(x.src.device() == h) by {
        reveal(reads_ran);
        reveal(listed_read);
        assert(listed_read(s, l.1[q]));
    }
    let w = l.0[n].ws[i];
    assert(built_item::<B, K>(d, r, s, host, k as nat, l.0[n].ws, i) && args_ok(
        d,
        p,
        r.invocations[k].args,
    )) by {
        reveal(built);
    }
    reveal(built_item);
    lemma_item_parts(s, k as nat, w);
    ((h, v), owner_id(s, w.owner), w.work->Read_src)
}

/// **A listed host read fits its event** (the read case of `work_fits`), at every memory and
/// whatever bytes it got. The session's clause `works_fit` requires this of a read. `l` has the
/// session's records, its host reads and the submitted records, and `q` is the read.
///
/// The read is its plan's and names its readback (`listed`), and the record's work list is its
/// plan's (`works_planned`). The readback that it names is the one that copies its block to the
/// host (`reads_copied_block`): `lemma_read_paired` shows this for the pair that verified startup
/// found, and the session reads each outbox with its pair. The read's slot lies on the read's host
/// (`listed_read`, from `reads_ran`).
pub proof fn lemma_listed_read_fits<'a, B: Backend, K: HostKernel<B>>(
    dd: DeploymentData,
    r: Run,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    q: int,
)
    requires
        copies_ok(dd),
        input_bounds_ok(dd),
        host_bytes_in_buffers(dd.den()),
        host_buffer_one_writer(dd.den()),
        listed(host, s, l, dd.den()),
        works_planned(dd.den(), s, host, o, (l.0, l.2)),
        runs_subs(r, l.2),
        reads_ran(s, l.1),
        0 <= q < l.1.len(),
        ({
            let (x, p) = (l.1[q], l.2[l.1[q].at.step as int].plan as int);
            reads_copied_block(
                dd,
                (p, exits_of(o)(p)),
                (x.at.unit as int, (x.rb.0.unit as int, x.rb.0.local as int)),
            )
        }),
    ensures
        ({
            let x = l.1[q];
            &&& x.at.step < r.invocations.len() && x.at.local == 0
            &&& forall|m: Mem, bytes: Seq<u8>| #[trigger]
                work_fits(
                    HostWorkEntry::Read { src: x.src@, bytes },
                    event_of(dd.den(), r, x.at),
                    r.invocations[x.at.step as int].args,
                    m,
                )
        }),
{
    let d = dd.den();
    let x = l.1[q];
    let (st, p) = (r.invocations[x.at.step as int], l.2[x.at.step as int].plan);
    let (hv, dev, from) = lemma_listed_call::<B, K>(d, r, s, host, o, l, q);
    assert(d.plans.len() == dd.plans@.len());
    let at = (x.at.unit as int, (x.rb.0.unit as int, x.rb.0.local as int));
    lemma_read_fits::<B>(
        dd,
        (p as int, exits_of(o)(p as int)),
        at,
        hv,
        st.args,
        dev,
        (from, x.src),
    );
    let e = contract_of(d, p, x.at.unit as int).events[0];
    assert(event_of(d, r, x.at) == e);
    assert forall|m: Mem, bytes: Seq<u8>| #[trigger]
        work_fits(HostWorkEntry::Read { src: x.src@, bytes }, event_of(d, r, x.at), st.args, m) by {
        assert(work_fits(HostWorkEntry::Read { src: x.src@, bytes }, e, st.args, m));
    }
}

/// **The slot that a listed host read reads is the block that the plan's readback wrote**, at every
/// memory: exactly the bytes of the read's block, all inside the one buffer that the readback
/// writes. The block may be shorter than the buffer. The lemma requires what
/// `lemma_listed_read_fits` does, and also that the slot is not empty.
pub proof fn lemma_listed_read_source<'a, B: Backend, K: HostKernel<B>>(
    dd: DeploymentData,
    r: Run,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    q: int,
)
    requires
        copies_ok(dd),
        input_bounds_ok(dd),
        host_bytes_in_buffers(dd.den()),
        host_buffer_one_writer(dd.den()),
        listed(host, s, l, dd.den()),
        works_planned(dd.den(), s, host, o, (l.0, l.2)),
        runs_subs(r, l.2),
        reads_ran(s, l.1),
        0 <= q < l.1.len(),
        ({
            let (x, p) = (l.1[q], l.2[l.1[q].at.step as int].plan as int);
            reads_copied_block(
                dd,
                (p, exits_of(o)(p)),
                (x.at.unit as int, (x.rb.0.unit as int, x.rb.0.local as int)),
            )
        }),
        l.1[q].src.len() > 0,
    ensures
        ({
            let (x, st) = (l.1[q], r.invocations[l.1[q].at.step as int]);
            let b = event_of(dd.den(), r, x.at).reads[0];
            &&& forall|m: Mem| x.src.addrs() == #[trigger] view_footprint(m, st.args, b)
            &&& x.src.addrs().subset_of(
                buffer_bytes(st.args, dd.den().plans[st.plan as int].frame, b.cells[0].buffer),
            )
        }),
{
    let d = dd.den();
    let x = l.1[q];
    let (st, p) = (r.invocations[x.at.step as int], l.2[x.at.step as int].plan);
    let (hv, dev, from) = lemma_listed_call::<B, K>(d, r, s, host, o, l, q);
    assert(d.plans.len() == dd.plans@.len());
    let at = (x.at.unit as int, (x.rb.0.unit as int, x.rb.0.local as int));
    assert(event_of(d, r, x.at) == contract_of(d, p, x.at.unit as int).events[0]);
    lemma_read_source::<B>(
        dd,
        (p as int, exits_of(o)(p as int)),
        at,
        hv,
        st.args,
        dev,
        (from, x.src),
    );
}

/// The same for one plan and one frame. `lemma_read_fits` explains the names.
proof fn lemma_read_source<B: Backend>(
    dd: DeploymentData,
    p: (int, Seq<PlanRead>),
    at: (int, (int, int)),
    hv: (DeviceId, View),
    args: Args,
    dev: DeviceId,
    to: (DevRange, DevRange),
)
    requires
        copies_ok(dd),
        input_bounds_ok(dd),
        host_bytes_in_buffers(dd.den()),
        host_buffer_one_writer(dd.den()),
        0 <= p.0 < dd.plans@.len(),
        plan_event(dd.den(), p.0 as nat, at.1.0, at.1.1),
        args_ok(dd.den(), p.0 as nat, args),
        host_read_unit(dd.den(), p.0 as nat, at.0, hv.0, hv.1),
        reads_copied_block(dd, p, at),
        copy_right::<B>(
            contract_of(dd.den(), p.0 as nat, at.1.0).events[at.1.1].launches,
            dev,
            args,
            to.0,
            to.1,
        ),
        is_host(dd.den().devices, to.1.device()),
        to.1.len() > 0,
    ensures
        ({
            let b = contract_of(dd.den(), p.0 as nat, at.0).events[0].reads[0];
            &&& forall|m: Mem| to.1.addrs() == #[trigger] view_footprint(m, args, b)
            &&& to.1.addrs().subset_of(
                buffer_bytes(args, dd.den().plans[p.0].frame, b.cells[0].buffer),
            )
        }),
{
    let q = p.0;
    let d = dd.den();
    let (u, (w, j)) = at;
    let r = contract_of(d, q as nat, u).events[0].reads[0];
    let e1 = contract_of(d, q as nat, w).events[j];
    let slot = to.1;
    assert(r.cells.len() == 1 && contract_of(d, q as nat, u).events.len() == 1 && contract_of(
        d,
        q as nat,
        u,
    ).events[0].reads.len() == 1 && 0 <= u < d.plans[q].units.len()) by {
        reveal(host_read_unit);
        reveal(plain_block);
    }
    lemma_copied_block_buffer(dd, p, at);
    lemma_plan_den(dd.plans@[q]);
    let named = (slot.addr(), slot.len() as int);
    assert(slot.addrs().contains(slot.addr()));
    assert forall|m: Mem| slot.addrs() == #[trigger] view_footprint(m, args, r) by {
        lemma_right_words::<B>(e1.launches, dev, args, to, m);
        lemma_unit_writes_named(dd, (q, w), args, m, named);
        lemma_own_readback(dd, p, at, hv, args, m, slot.addr());
        assert(plain_block(r)) by {
            reveal(host_read_unit);
        }
        lemma_slot_is_block(dd, (q, w, u), r, args, m, named);
    }
    let m = arbitrary::<Mem>();
    lemma_right_words::<B>(e1.launches, dev, args, to, m);
    lemma_unit_writes_named(dd, (q, w), args, m, named);
    assert forall|x: Addr| #[trigger] slot.addrs().contains(x) implies buffer_bytes(
        args,
        d.plans[q].frame,
        r.cells[0].buffer,
    ).contains(x) by {
        lemma_written_byte(d, q as nat, at.1, r.cells[0].buffer, args, m, x);
    }
}

/// Control: a read whose event names only the words in use does not fit it, if the slot has a byte
/// beyond them.
proof fn lemma_live_words_alone(
    e: AtomicEvent,
    a: Args,
    m: Mem,
    src: DevRange,
    bytes: Seq<u8>,
    x: Addr,
)
    requires
        ints_hold(e.int_pre, m, a),
        src.addrs().contains(x),
        !views_footprint(m, a, e.reads).contains(x),
    ensures
        !work_fits(HostWorkEntry::Read { src: src@, bytes }, e, a, m),
{
    reveal(work_fits);
    reveal(work_in_views);
}

// ---------------------------------------------------------------- What the session keeps of its
// host reads
/// The host of read `x` logged it at the entry that `x` names, and the work there is a read
/// of `x.src`, which lies on that host.
#[verifier::opaque]
pub open spec fn listed_read<B: Backend>(s: Sides<B>, x: LoggedHostRead) -> bool {
    let h = s.hosts()[x.j as int];
    &&& x.j < s.hosts().len() && x.n < h.log().len() && x.n < h.ran().len()
    &&& h.log()[x.n as int] is Op && h.log()[x.n as int]->Op_at == x.at
    &&& h.ran()[x.n as int] is Read && h.ran()[x.n as int]->Read_src == x.src@ && x.src.device()
        == h.host()
}

/// **Every host read of the session's list read the slot that it names.** The device path keeps
/// this fact beside its list. A read adds one (`lemma_reads_ran_push`), and every other call only
/// extends the logs and the work of the hosts (`lemma_reads_ran_grew`).
#[verifier::opaque]
pub open spec fn reads_ran<B: Backend>(s: Sides<B>, reads: Seq<LoggedHostRead>) -> bool {
    forall|q: int| 0 <= q < reads.len() ==> #[trigger] listed_read(s, reads[q])
}

/// Host `j` of `s1` is that of `s0`, with a log and work that extend the earlier ones.
// verus-lint: allow(no-new-open-spec): two prefixes, which each call's ensures says as they stand
pub open spec fn row_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>, j: int) -> bool {
    &&& s1.hosts()[j].host() == s0.hosts()[j].host()
    &&& s0.hosts()[j].log().is_prefix_of(s1.hosts()[j].log()) && s0.hosts()[j].ran().is_prefix_of(
        s1.hosts()[j].ran(),
    )
}

/// `reads_ran` holds of a session that has read nothing.
pub proof fn lemma_reads_ran_empty<B: Backend>(s: Sides<B>)
    ensures
        reads_ran(s, Seq::empty()),
{
    reveal(reads_ran);
}

/// `reads_ran` still holds when the logs and the work of the hosts grow.
pub proof fn lemma_reads_ran_grew<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    reads: Seq<LoggedHostRead>,
)
    requires
        reads_ran(s0, reads),
        s1.hosts().len() == s0.hosts().len(),
        forall|j: int| 0 <= j < s0.hosts().len() ==> #[trigger] row_grew(s0, s1, j),
    ensures
        reads_ran(s1, reads),
{
    reveal(reads_ran);
    assert forall|q: int| 0 <= q < reads.len() implies #[trigger] listed_read(s1, reads[q]) by {
        assert(listed_read(s0, reads[q]));
        reveal(listed_read);
        assert(row_grew(s0, s1, reads[q].j as int));
    }
}

/// `reads_ran` still holds after one more host read `x`, from what `Sides::host_read` ensures of
/// the host, whose log and work each gained one entry.
pub proof fn lemma_reads_ran_push<B: Backend>(
    s0: Sides<B>,
    s1: Sides<B>,
    reads: Seq<LoggedHostRead>,
    x: LoggedHostRead,
    bytes: Seq<u8>,
)
    requires
        s0.inv(),
        reads_ran(s0, reads),
        s1.hosts().len() == s0.hosts().len(),
        x.j < s0.hosts().len(),
        x.n == s0.hosts()[x.j as int].log().len(),
        x.src.device() == s0.hosts()[x.j as int].host(),
        forall|j: int|
            0 <= j < s0.hosts().len() && j != x.j ==> #[trigger] s1.hosts()[j] == s0.hosts()[j],
        s1.hosts()[x.j as int].host() == s0.hosts()[x.j as int].host(),
        s1.hosts()[x.j as int].log() == s0.hosts()[x.j as int].log().push(
            s1.hosts()[x.j as int].log().last(),
        ),
        s1.hosts()[x.j as int].log().last() is Op && s1.hosts()[x.j as int].log().last()->Op_at
            == x.at,
        s1.hosts()[x.j as int].ran() == s0.hosts()[x.j as int].ran().push(
            HostWorkEntry::Read { src: x.src@, bytes },
        ),
    ensures
        reads_ran(s1, reads.push(x)),
{
    let k = x.j as int;
    s0.lemma_owner_ran_len(k);
    assert forall|j: int| 0 <= j < s0.hosts().len() implies #[trigger] row_grew(s0, s1, j) by {
        if j != k {
            assert(s1.hosts()[j] == s0.hosts()[j]);
        }
    }
    lemma_reads_ran_grew(s0, s1, reads);
    assert(listed_read(s1, x)) by {
        reveal(listed_read);
    }
    reveal(reads_ran);
    assert forall|q: int| 0 <= q < reads.push(x).len() implies #[trigger] listed_read(
        s1,
        reads.push(x)[q],
    ) by {
        if q < reads.len() {
            assert(listed_read(s1, reads[q]));
        }
    }
}

/// **A listed read gives `read_ran`**, over the run's logs and the work that the session's hosts
/// keep.
pub proof fn lemma_read_listed<B: Backend>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    reads: Seq<LoggedHostRead>,
    q: int,
)
    requires
        s.inv(),
        s.logs_are(r.logs),
        reads_ran(s, reads),
        0 <= q < reads.len(),
        is_host(d.devices, reads[q].src.device()),
    ensures
        read_ran(d, r, s.ran(), reads[q].at, reads[q].src),
{
    let x = reads[q];
    let j = x.j as int;
    let at = (x.src.device(), x.n as int);
    assert(listed_read(s, x)) by {
        reveal(reads_ran);
    }
    reveal(listed_read);
    s.lemma_ran_at(j, x.n as int);
    assert(r.logs.contains_key(at.0) && r.logs[at.0] == s.hosts()[j].log()) by {
        reveal(Sides::logs_are);
        assert(s.hosts()[j].host() == at.0);
    }
    assert(logged(r.logs, at.0, at.1, x.at)) by {
        reveal(entry_has);
    }
    assert(read_ran_at(d, r, s.ran(), x.at, x.src, at)) by {
        reveal(read_ran_at);
    }
    reveal(read_ran);
}

/// Control: if the host read another slot at that entry, `listed_read` is false, so the list
/// does not vouch for the read.
proof fn lemma_other_slot<B: Backend>(
    s: Sides<B>,
    x: LoggedHostRead,
    other: DevRange,
    bytes: Seq<u8>,
)
    requires
        x.j < s.hosts().len(),
        x.n < s.hosts()[x.j as int].ran().len(),
        s.hosts()[x.j as int].ran()[x.n as int] == (HostWorkEntry::Read { src: other@, bytes }),
        other != x.src,
    ensures
        !listed_read(s, x),
{
    reveal(listed_read);
    if other@ == x.src@ {
        other.lemma_view_ext(x.src);
    }
}

} // verus!
