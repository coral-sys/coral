//! **Every listed record's work list is that of its plan** (`works_planned`): the one fact about
//! the plans that the session keeps beside its list (`listed`), for the rules that read the logs
//! through it.
//!
//! `record_planned` says this of one record. Each item is an event of the plan at the record's
//! arguments (`built`), in every run that has this record. Every event of the plan has an item on
//! each of its devices, except the host reads of exit facts, which are made after the record
//! (`covers_parts`; the session lists them separately, as `LoggedHostRead`), and no item is such a
//! read. An item that is not a launch runs only on its own device (`item_single`). An item is an
//! upload or a readback exactly if its event is one copy between a GPU and a host (`item_copies`).
//! A host item runs the unit that the opened plan lists for it (`unit_named`).
//!
//! These facts are about the work list, not about what was submitted, and they mention no log, no
//! memory and no run. So they hold for a record in flight and for one that failed half way just as
//! for a finished one, and a host read, a `Saw` or any other call leaves them unchanged.
//!
//! The builder's facts give them for one record (`lemma_record_planned`). `lemma_planned_none`
//! starts the list (a new session), and `lemma_planned_kept` extends it (a call that kept the
//! devices and listed one more record, or none). `lemma_planned_at` gives the facts of one record
//! in the session's run; each lemma after it derives the premise of one reader.
#[cfg(verus_keep_ghost)]
use super::built::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::{HostWork, PlanRead};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::event_work::{work_right, SessionInput};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::run_order::plan_before;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::{
    event_at, lemma_host_only_all, lemma_host_only_first, read_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_events::listed::{
    fed_by_host, lemma_fed_touches, lemma_listed_event, lemma_listed_no_read, lemma_listed_work,
    lemma_unfed_alone, lemma_upload_fed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_events::{
    event_data, events_match, lemma_event_parts, pairs_ok, owner_device_id, Doing as PlanDoing,
    PlanEvent,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::plan_meet::reads::{lemma_read_alone, reads_have_own_hosts};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::edges::items_no_read;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::one_owner::{
    dones_single, item_single, lemma_item_single, one_owner, read_single, works_single,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::{
    lemma_read_planned_terms, lemma_reads_planned_at, reads_planned,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::{
    lemma_listed_number, lemma_listed_owners_same,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::{
    covers_parts, exit_reads_on_hosts, lemma_covers_kept, records_cover, ExitReads,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    lemma_item_parts, occurrence, owner_id, same_owners, Doing, EventWork,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::{lemma_one_queue_each, one_queue_each};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use crate::session::control::record_works::{extra_right, item_right, slot_right, works_right};
#[cfg(verus_keep_ghost)]
use crate::session::opened_ok::{lemma_opened_orders, opened_ok, OpenCtx};
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::OpenedPlans;
#[cfg(verus_keep_ghost)]
use super::built::to_host;
#[cfg(verus_keep_ghost)]
use crate::session::rules::records_logged::{lemma_built_covers, rows_in_table};
#[cfg(verus_keep_ghost)]
use crate::session::rules::uploads_staged::{
    copies_match_events, copy_matches_event, no_kept_source, writes_range,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{DeploymentData, LaunchData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{frame_args, Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, buffer_device, contract_of, event_touches, is_host, launched_on, writes_apart,
    Deployment, PlanInvocation,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::{
    copies_fit, copies_only, driver_copy, host_buffer_users, host_buffer_written,
    host_buffers_have_one_use, host_run, kept_source, names_host_buffer, ReadbackBuffer,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{BufferId, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::{BodyValues, SubmittedInvocation, plans_run, written};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{event_of, event_writes_buffer, is_upload, parts, peer_is_host, Run};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// Record `k` of run `r` runs the plan of `x` at its arguments.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn runs_as(r: Run, k: nat, x: SubmittedInvocation) -> bool {
    k < r.invocations.len() && r.invocations[k as int].plan == x.plan
        && r.invocations[k as int].args == x.args
}

/// A host item `w` of a record of plan `p` runs the unit that the opened plan lists for the plan's
/// unit, by its index in the session's list `us`. The list of some host has it. That no
/// other host lists a different unit is `host_units_unmixed`, which a reader of the unit
/// requires itself.
#[verifier::opaque]
pub open spec fn unit_named<U>(o: OpenedPlans<U>, us: Seq<U>, p: nat, w: EventWork) -> bool {
    w.work matches Doing::Host { unit, .. } ==> unit < us.len() && exists|n: int|
        0 <= n < o.spec_plans()[p as int].spec_host_units().len()
            && #[trigger] o.spec_plans()[p as int].spec_host_units()[n].has(
            w.unit as int,
            HostWork::Kernel(us[unit as int]),
        )
}

/// Item `w` of plan `p` is an upload or a readback exactly if its event is one copy that a GPU
/// launches with a host at the other end. `built_item` says which of the two it is (`is_upload`).
/// The slot of an `Upload` is filled by host code of the same record, so it is no kept source. A
/// copy out of a host cache slot (`RestoreCopy`) is an upload too, and its slot was filled by an
/// earlier record.
#[verifier::opaque]
pub open spec fn item_copies(d: Deployment, p: nat, w: EventWork) -> bool {
    let ls = contract_of(d, p, w.unit as int).events[w.local as int].launches;
    &&& (w.work is Upload || w.work is RestoreCopy || to_host(w.work)) == (ls.len() == 1
        && !is_host(d.devices, ls[0].device) && peer_is_host(d, ls[0]))
    &&& w.work is Upload ==> no_kept_source(d, p, w.unit as int, w.local as int)
    &&& w.work is RestoreCopy ==> !no_kept_source(d, p, w.unit as int, w.local as int)
}

/// Only a plan that copies has items on kept slots, and it has no others: its readbacks stay in a
/// slot (`Keep`), and its uploads read one (`RestoreCopy`), so its record uses only the copies'
/// queue. In every other plan a readback is for the host to read.
// verus-lint: allow(no-new-open-spec): opaque: two lines over the plan's kind, which the path unfolds
#[verifier::opaque]
pub open spec fn kept_by_kind<U>(o: OpenedPlans<U>, p: nat, w: EventWork) -> bool {
    let copies = o.spec_plans()[p as int].spec_plan_invocation_kind() is Copies;
    (w.work is Keep || w.work is RestoreCopy) == copies
}

/// Item `w` names the events that plan `p` puts before its own: what its graph has to keep.
// verus-lint: allow(no-new-open-spec): one equation, which a proof about the graphs reads as is
pub open spec fn item_after(d: Deployment, p: nat, w: EventWork) -> bool {
    w.after@ == plan_before(d, p, w.unit as int, w.local as int)
}

/// The units that read an exit fact, by plan, as verified startup found them. They have no item.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn exits_of<U>(o: OpenedPlans<U>) -> ExitReads {
    |p: int| o.spec_plans()[p].spec_plan_host_reads()
}

/// **Work list `ws` of record `k` is that of the plan of `x`** at its arguments (see the module's
/// documentation).
#[verifier::opaque]
pub open spec fn record_planned<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    k: nat,
    x: SubmittedInvocation,
    ws: Seq<EventWork>,
) -> bool {
    &&& forall|r: Run| #[trigger] runs_as(r, k, x) ==> built::<B, K>(d, r, s, host, k, ws)
    &&& covers_parts(d, s, x.plan, exits_of(o)(x.plan as int), ws)
    &&& forall|i: int|
        0 <= i < ws.len() ==> item_single(d, x.plan, #[trigger] ws[i], owner_id(s, ws[i].owner))
            && unit_named(o, host.1, x.plan, ws[i]) && !read_of(
            exits_of(o)(x.plan as int),
            ws[i].unit as int,
        ) && item_copies(d, x.plan, ws[i]) && kept_by_kind(o, x.plan, ws[i]) && item_after(
            d,
            x.plan,
            ws[i],
        )
}

/// **Every listed record's work list is that of its plan**: the session keeps this beside `listed`,
/// for the same records and submissions.
#[verifier::opaque]
pub open spec fn works_planned<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
) -> bool {
    forall|q: int|
        0 <= q < l.0.len() ==> record_planned(
            d,
            s,
            host,
            o,
            (#[trigger] l.0[q]).k,
            l.1[q],
            l.0[q].ws,
        )
}

/// Some run has `x` as its record `k`. So what `record_planned` says of every such run is not
/// vacuous.
pub proof fn lemma_some_run(k: nat, x: SubmittedInvocation) -> (r: Run)
    ensures
        runs_as(r, k, x),
{
    let st = PlanInvocation { plan: x.plan, args: x.args, ..arbitrary() };
    Run { invocations: Seq::new(k + 1, |i: int| st), ..arbitrary() }
}

/// Control of `record_planned`: a list made from another plan than the one that the record names is
/// refused. If a launch item has other launches than the event at its index in the record's own
/// plan, the list is not that plan's.
proof fn lemma_other_plan<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    rec: (nat, SubmittedInvocation, Seq<EventWork>),
    i: int,
)
    requires
        0 <= i < rec.2.len(),
        rec.2[i].work matches Doing::Launch(ls) && ls@.map_values(|l: LaunchData| l.den())
            != contract_of(
            d,
            rec.1.plan,
            rec.2[i].unit as int,
        ).events[rec.2[i].local as int].launches,
    ensures
        !record_planned(d, s, host, o, rec.0, rec.1, rec.2),
{
    let (k, x, ws) = rec;
    if record_planned(d, s, host, o, k, x, ws) {
        let r = lemma_some_run(k, x);
        reveal(record_planned);
        assert(built::<B, K>(d, r, s, host, k, ws));
        assert(built_item::<B, K>(d, r, s, host, k, ws, i)) by {
            reveal(built);
        }
        reveal(built_item);
        lemma_item_parts(s, k, ws[i]);
        assert(event_of(d, r, occurrence(k, ws[i])) == contract_of(
            d,
            x.plan,
            ws[i].unit as int,
        ).events[ws[i].local as int]);
    }
}

/// Control of `record_planned`: a list with an item of a unit that reads an exit fact is refused.
/// The host makes that read after the record, so the item would read it a second time.
proof fn lemma_read_item_refused<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    rec: (nat, SubmittedInvocation, Seq<EventWork>),
    i: int,
)
    requires
        0 <= i < rec.2.len(),
        read_of(exits_of(o)(rec.1.plan as int), rec.2[i].unit as int),
    ensures
        !record_planned(d, s, host, o, rec.0, rec.1, rec.2),
{
    reveal(record_planned);
    if record_planned(d, s, host, o, rec.0, rec.1, rec.2) {
        assert(item_copies(d, rec.1.plan, rec.2[i]));
    }
}

/// Control of `item_copies`: a copy from a GPU to a host that is listed as a launch is refused.
proof fn lemma_copy_as_launch_refused(d: Deployment, p: nat, w: EventWork)
    requires
        w.work is Launch,
        ({
            let ls = contract_of(d, p, w.unit as int).events[w.local as int].launches;
            ls.len() == 1 && !is_host(d.devices, ls[0].device) && peer_is_host(d, ls[0])
        }),
    ensures
        !item_copies(d, p, w),
{
    reveal(item_copies);
}

/// Control of `kept_by_kind`: a list with a copy into a kept slot, of a plan that does not copy, is
/// refused. The host would wait for a read that never comes.
proof fn lemma_keep_in_a_step_refused<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    rec: (nat, SubmittedInvocation, Seq<EventWork>),
    i: int,
)
    requires
        0 <= i < rec.2.len(),
        rec.2[i].work is Keep,
        !(o.spec_plans()[rec.1.plan as int].spec_plan_invocation_kind() is Copies),
    ensures
        !record_planned(d, s, host, o, rec.0, rec.1, rec.2),
{
    reveal(record_planned);
    reveal(kept_by_kind);
    if record_planned(d, s, host, o, rec.0, rec.1, rec.2) {
        assert(kept_by_kind(o, rec.1.plan, rec.2[i]));
    }
}

/// Control of `item_copies`: a `RestoreCopy` out of a slot that is no kept source is refused. Host
/// code of the same record fills such a slot.
proof fn lemma_back_from_a_staging_slot_refused(d: Deployment, p: nat, w: EventWork)
    requires
        w.work is RestoreCopy,
        no_kept_source(d, p, w.unit as int, w.local as int),
    ensures
        !item_copies(d, p, w),
{
    reveal(item_copies);
}

// ---------------------------------------------------------------- Who gives it
/// The work list has an upload or a readback for exactly the copies between a GPU and a host.
proof fn lemma_item_copies<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    ws: Seq<EventWork>,
    i: int,
    e: SessionInput,
)
    requires
        built_from(c, ws),
        0 <= i < ws.len() == c.parts.events.events@.len(),
        work_right(
            *c.parts.deployment,
            c.parts.plan as int,
            c.parts.events.events@,
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            ws[i],
        ),
        host_buffers_have_one_use(c.d()),
        ws[i].work is RestoreCopy ==> c.exit_reads.len() == 0,
    ensures
        item_copies(c.d(), c.parts.plan as nat, ws[i]),
{
    let (dd, q, pe) = (*c.parts.deployment, c.parts.plan as int, c.parts.events.events@);
    let p = pe[i];
    let ed = event_data(dd, q, p.unit as int, p.local as int);
    reveal(built_from);
    lemma_listed_event(dd, q, c.exit_reads, pe, i);
    lemma_listed_work(dd, q, c.exit_reads, pe, i);
    lemma_event_den(ed);
    lemma_event_parts(dd, q, p.unit as int, p.local as int, p.owner);
    if ed.launches@.len() == 1 {
        let l = ed.launches@[0];
        lemma_launch_den(l);
        assert(ed.den().launches[0] == l.den());
        assert(l.device == owner_device_id(p.owner)) by {
            if p.doing is Launch {
                assert(p.doing->lo == 0);
            }
        }
        if let Some(h) = l.peer {
            assert(h < dd.devices@.len() ==> c.d().devices[h as int]
                == dd.devices@[h as int].den());
        }
    }
    reveal(work_right);
    reveal(item_copies);
    if ws[i].work is Upload {
        let n = lemma_upload_fed(dd, q, c.exit_reads, pe, i);
        lemma_fed_not_kept(
            c.d(),
            q as nat,
            (p.unit as int, p.local as int),
            (pe[n].unit as int, pe[n].local as int),
        );
    }
    if ws[i].work is RestoreCopy {
        lemma_unfilled_upload_reads_kept(dd, q, c.exit_reads, pe, i);
    }
}

/// **An upload that no host unit feeds reads a kept source**: its plan has no host code, so nothing
/// in the plan fills the slot.
proof fn lemma_unfilled_upload_reads_kept(
    d: DeploymentData,
    q: int,
    xs: Seq<PlanRead>,
    pe: Seq<PlanEvent>,
    i: int,
)
    requires
        input_bounds_ok(d) && copies_ok(d) && host_buffers_have_one_use(d.den()),
        0 <= q < d.plans@.len(),
        events_match(d, q, xs, pe) && pairs_ok(pe) && xs.len() == 0,
        0 <= i < pe.len(),
        pe[i].doing matches PlanDoing::Upload { from, .. } && from is Nothing,
        driver_copy(
            d.den(),
            contract_of(d.den(), q as nat, pe[i].unit as int).events[pe[i].local as int],
        ),
    ensures
        !no_kept_source(d.den(), q as nat, pe[i].unit as int, pe[i].local as int),
{
    let (dd, u, j) = (d.den(), pe[i].unit as int, pe[i].local as int);
    let b = lemma_unfed_alone(d, q, xs, pe, i);
    assert(dd.plans.len() == d.plans@.len()) by {
        reveal(DeploymentData::den);
    }
    assert(host_buffer_users(dd, q as nat, b)) by {
        reveal(host_buffers_have_one_use);
    }
    assert(names_host_buffer(dd, q as nat, u, j, b)) by {
        reveal(names_host_buffer);
    }
    if host_buffer_written(dd, q as nat, b, true) {
        reveal(host_buffer_written);
        let (u2, j2) = choose|u2: int, j2: int| #[trigger]
            names_host_buffer(dd, q as nat, u2, j2, b) && event_writes_buffer(
                contract_of(dd, q as nat, u2).events[j2],
                b,
            ) && host_run(dd, contract_of(dd, q as nat, u2).events[j2]);
        reveal(names_host_buffer);
        assert(false);
    }
    reveal(host_buffer_users);
    reveal(no_kept_source);
}

/// A buffer that a host unit of the plan touches is no kept source, since only driver copies name
/// those.
proof fn lemma_fed_not_kept(d: Deployment, q: nat, at: (int, int), by: (int, int))
    requires
        q < d.plans.len() && fed_by_host(d, q, at, by),
    ensures
        no_kept_source(d, q, at.0, at.1),
{
    reveal(no_kept_source);
    reveal(fed_by_host);
    assert forall|b: BufferId| #[trigger] kept_source(d, q, b) implies !event_touches(
        contract_of(d, q, at.0).events[at.1],
        b,
    ) by {
        reveal(kept_source);
        reveal(copies_fit);
        reveal(copies_only);
        reveal(names_host_buffer);
        let s = choose|s: ReadbackBuffer| #[trigger] copies_fit(d, q, b, s);
        assert(copies_only(d, q, b, s.dev, false));
        let (u, j) = choose|u: int, j: int| #[trigger] names_host_buffer(d, q, u, j, b);
        assert(names_host_buffer(d, q, u, j, b));
        assert(d.plans[q as int].frame.buffers.contains_key(b) && is_host(
            d.devices,
            buffer_device(d.plans[q as int].frame, b),
        ));
        if event_touches(contract_of(d, q, at.0).events[at.1], b) {
            lemma_fed_touches(d, q, at, by, b);
            assert(names_host_buffer(d, q, by.0, by.1, b));
        }
    }
}

/// **The builder's list is that of its plan.** `c` is what the record was made from, with the units
/// of host `n` and the exit reads of the opened plan. `x` is the record as it is submitted.
/// The caller gives that its arguments fit the frame (`args_ok`) and that its writes do not overlap
/// (`writes_apart`).
pub(crate) proof fn lemma_record_planned<B: Backend, K: HostKernel<B>>(
    c: BuiltFrom<B, K>,
    o: OpenedPlans<K::Unit>,
    n: int,
    x: SubmittedInvocation,
    ws: Seq<EventWork>,
)
    requires
        built_from(c, ws),
        args_ok(c.d(), c.parts.plan as nat, frame_args(c.frame_and_log_owners.0)),
        writes_apart(c.d(), c.parts.plan as nat, frame_args(c.frame_and_log_owners.0)),
        x.plan == c.parts.plan && x.args == frame_args(c.frame_and_log_owners.0),
        c.exit_reads == o.spec_plans()[c.parts.plan as int].spec_plan_host_reads(),
        0 <= n < o.spec_plans()[c.parts.plan as int].spec_host_units().len(),
        c.plan_host_units == o.spec_plans()[c.parts.plan as int].spec_host_units()[n],
        forall|i: int| 0 <= i < ws.len() ==> kept_by_kind(o, c.parts.plan as nat, #[trigger] ws[i]),
        // The plan verifier's rule on who uses a host buffer, and that the plan of a copy has no
        // host read.
        host_buffers_have_one_use(c.d()) && (
        o.spec_plans()[c.parts.plan as int].spec_plan_invocation_kind() is Copies
            ==> c.exit_reads.len() == 0),
    ensures
        record_planned(c.d(), c.sides, c.host(), o, c.invocation, x, ws),
{
    lemma_built(c, ws);
    reveal(built_from);
    assert forall|r: Run| #[trigger] runs_as(r, c.invocation, x) implies built::<B, K>(
        c.d(),
        r,
        c.sides,
        c.host(),
        c.invocation,
        ws,
    ) by {
        lemma_built_run(c.d(), (c.r, r), c.sides, c.host(), c.invocation, ws);
    }
    reveal(sides_listed);
    assert(rows_in_table(c.d(), c.sides)) by {
        reveal(rows_in_table);
    }
    lemma_built_covers(
        c.host(),
        c.plan_host_units,
        c.parts,
        c.frame_and_log_owners,
        ws,
        c.sides,
        c.exit_reads,
    );
    assert forall|i: int| 0 <= i < ws.len() implies item_single(
        c.d(),
        x.plan,
        #[trigger] ws[i],
        owner_id(c.sides, ws[i].owner),
    ) && unit_named(o, c.host_units, x.plan, ws[i]) && !read_of(
        exits_of(o)(x.plan as int),
        ws[i].unit as int,
    ) && item_copies(c.d(), x.plan, ws[i]) && kept_by_kind(o, x.plan, ws[i]) && item_after(
        c.d(),
        x.plan,
        ws[i],
    ) by {
        reveal(works_right);
        assert(item_right::<B, K>(
            c.host(),
            c.plan_host_units,
            c.parts,
            i,
            c.frame_and_log_owners,
            ws,
        ));
        reveal(item_right);
        let e = choose|e: SessionInput| #[trigger]
            work_right(
                *c.parts.deployment,
                c.parts.plan as int,
                c.parts.events.events@,
                i,
                (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
                ws[i],
            ) && extra_right::<B, K>(
                c.host(),
                c.plan_host_units,
                c.parts,
                i,
                c.frame_and_log_owners.0,
                e,
            ) && slot_right(c.parts, i, ws, e);
        lemma_item_single(
            *c.parts.deployment,
            c.parts.plan as int,
            (c.exit_reads, c.parts.events.events@),
            i,
            (c.frame_and_log_owners.0, c.frame_and_log_owners.1, e),
            c.sides,
            ws[i],
        );
        lemma_listed_no_read(
            *c.parts.deployment,
            c.parts.plan as int,
            c.exit_reads,
            c.parts.events.events@,
            i,
        );
        assert(ws[i].work is RestoreCopy ==> c.exit_reads.len() == 0) by {
            reveal(kept_by_kind);
        }
        lemma_item_copies(c, ws, i, e);
        reveal(work_right);
        reveal(extra_right);
        reveal(unit_named);
    }
    reveal(record_planned);
}

// ---------------------------------------------------------------- The list's steps
/// A new session lists nothing.
pub(crate) proof fn lemma_planned_none<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
)
    ensures
        works_planned(
            d,
            s,
            host,
            o,
            (Seq::<InvocationSubmission<'a>>::empty(), Seq::<SubmittedInvocation>::empty()),
        ),
{
    reveal(works_planned);
}

/// Item `i` is still right if its device has the same id.
proof fn lemma_item_rows<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    r: Run,
    s: (Sides<B>, Sides<B>),
    host: (K, Seq<K::Unit>),
    k: nat,
    ws: Seq<EventWork>,
    i: int,
)
    requires
        built_item::<B, K>(d, r, s.0, host, k, ws, i),
        owner_id(s.1, ws[i].owner) == owner_id(s.0, ws[i].owner),
    ensures
        built_item::<B, K>(d, r, s.1, host, k, ws, i),
{
    reveal(built_item);
}

/// If the devices are the same, the list is still the plan's in run `r`.
proof fn lemma_built_rows<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    r: Run,
    s: (Sides<B>, Sides<B>),
    host: (K, Seq<K::Unit>),
    k: nat,
    ws: Seq<EventWork>,
)
    requires
        built::<B, K>(d, r, s.0, host, k, ws),
        s.1.devices().len() == s.0.devices().len() && s.1.hosts().len() == s.0.hosts().len(),
        forall|x: int|
            0 <= x < s.0.devices().len() ==> (#[trigger] s.1.devices()[x]).view().device
                == s.0.devices()[x].view().device,
        forall|x: int|
            0 <= x < s.0.hosts().len() ==> (#[trigger] s.1.hosts()[x]).host()
                == s.0.hosts()[x].host(),
        forall|i: int|
            0 <= i < ws.len() ==> owner_id(s.1, (#[trigger] ws[i]).owner) == owner_id(
                s.0,
                ws[i].owner,
            ),
    ensures
        built::<B, K>(d, r, s.1, host, k, ws),
{
    reveal(built);
    assert forall|i: int| 0 <= i < ws.len() implies #[trigger] built_item::<B, K>(
        d,
        r,
        s.1,
        host,
        k,
        ws,
        i,
    ) by {
        assert(built_item::<B, K>(d, r, s.0, host, k, ws, i));
        assert(owner_id(s.1, ws[i].owner) == owner_id(s.0, ws[i].owner));
        lemma_item_rows(d, r, s, host, k, ws, i);
    }
}

/// Record `m` may join the list: its work list is that of its plan.
pub(crate) open spec fn may_join<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    m: (InvocationSubmission<'a>, SubmittedInvocation),
) -> bool {
    let ok = record_planned(d, s, host, o, m.0.k, m.1, m.0.ws);
    ok
}

/// **One step of the list**: a call kept the devices, and the list is `l0` with `more`, one record
/// or none; `l` is the session's list after the call. A record joins with its whole work list,
/// whether its submission returned Ok or failed after part of it was submitted. A host read, a
/// `Saw`, an observe and a release list no record.
pub(crate) proof fn lemma_planned_kept<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l0: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
    more: Option<(InvocationSubmission<'a>, SubmittedInvocation)>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
)
    requires
        works_planned(d, s.0, host, o, l0),
        l0.0.len() == l0.1.len(),
        same_owners(s.0, s.1),
        listed(host, s.1, l, d),
        match more {
            Some(m) => l.0 == l0.0.push(m.0) && l.2 == l0.1.push(m.1) && may_join(
                d,
                s.0,
                host,
                o,
                m,
            ),
            None => l.0 == l0.0 && l.2 == l0.1,
        },
    ensures
        works_planned(d, s.1, host, o, (l.0, l.2)),
{
    lemma_listed_owners_same(host, s, l, d);
    let (recs, subs) = (l.0, l.2);
    assert forall|q: int| 0 <= q < recs.len() implies record_planned(
        d,
        s.1,
        host,
        o,
        (#[trigger] recs[q]).k,
        subs[q],
        recs[q].ws,
    ) by {
        let (k, x, ws) = (recs[q].k, subs[q], recs[q].ws);
        assert(record_planned(d, s.0, host, o, k, x, ws)) by {
            reveal(works_planned);
            if q < l0.0.len() {
                assert(recs[q] == l0.0[q] && subs[q] == l0.1[q]);
            }
        }
        reveal(record_planned);
        assert forall|i: int| 0 <= i < ws.len() implies owner_id(s.1, (#[trigger] ws[i]).owner)
            == owner_id(s.0, ws[i].owner) by {
            assert(ws[i] == l.0[q].ws[i]);
        }
        assert forall|r: Run| #[trigger] runs_as(r, k, x) implies built::<B, K>(
            d,
            r,
            s.1,
            host,
            k,
            ws,
        ) by {
            lemma_built_rows(d, r, s, host, k, ws);
        }
        lemma_covers_same(d, s, x.plan, exits_of(o)(x.plan as int), recs[q]);
    }
    reveal(works_planned);
}

/// If the devices are the same, record `rec` still covers its plan.
proof fn lemma_covers_same<'a, B: Backend>(
    d: Deployment,
    s: (Sides<B>, Sides<B>),
    p: nat,
    xs: Seq<PlanRead>,
    rec: InvocationSubmission<'a>,
)
    requires
        same_owners(s.0, s.1),
        covers_parts(d, s.0, p, xs, rec.ws),
    ensures
        covers_parts(d, s.1, p, xs, rec.ws),
{
    reveal(records_cover);
    let sub = SubmittedInvocation {
        steps: Seq::empty(),
        plan: p,
        args: arbitrary(),
        names: arbitrary(),
    };
    let f: ExitReads = |q: int| xs;
    let none = (Seq::<InvocationSubmission<'a>>::empty(), Seq::<SubmittedInvocation>::empty());
    lemma_covers_kept(d, s, f, none, Some((rec, sub)));
    let (recs, subs) = (none.0.push(rec), none.1.push(sub));
    assert(records_cover(d, s.1, f, recs, subs));
    assert(recs[0] == rec && subs[0] == sub);
}

// ---------------------------------------------------------------- What each reader takes from it
/// The records of run `r` have the plans and arguments of the submitted ones. This says nothing
/// about the steps' units. So the run that the session keeps satisfies it, and so does that run
/// with the units and the trace of the actual execution.
#[verifier::opaque]
pub open spec fn runs_subs(r: Run, subs: Seq<SubmittedInvocation>) -> bool {
    subs.len() == r.invocations.len() && forall|q: int|
        0 <= q < subs.len() ==> r.invocations[q].plan == (#[trigger] subs[q]).plan
            && r.invocations[q].args == subs[q].args
}

/// The plan invocations written from the submissions have their plans and arguments.
pub(crate) proof fn lemma_runs_subs(
    d: Deployment,
    r: Run,
    subs: Seq<SubmittedInvocation>,
    bodies: BodyValues,
)
    requires
        plans_run(d, subs),
        r.invocations == written(d, subs, r.trace, bodies),
    ensures
        runs_subs(r, subs),
{
    lemma_written_shape(d, subs, r.trace, bodies);
    reveal(runs_subs);
    assert forall|q: int| 0 <= q < subs.len() implies r.invocations[q].plan == (
    #[trigger] subs[q]).plan && r.invocations[q].args == subs[q].args by {
        assert(written(d, subs, r.trace, bodies)[q].plan == subs[q].plan);
    }
}

/// **Record `q` of the list, in the session's run**: it is that of its plan, item by item
/// (`built`), and a host item runs the unit that the opened plan lists.
pub proof fn lemma_planned_at<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    q: int,
)
    requires
        works_planned(d, s, host, o, (l.0, l.2)),
        listed(host, s, l, d),
        runs_subs(r, l.2),
        0 <= q < l.0.len(),
    ensures
        l.0[q].k == q && r.invocations[q].args == frame_args(l.0[q].frame) && r.invocations[q].plan
            == l.2[q].plan,
        built::<B, K>(d, r, s, host, q as nat, l.0[q].ws),
        forall|i: int|
            0 <= i < l.0[q].ws.len() ==> unit_named(
                o,
                host.1,
                l.2[q].plan,
                #[trigger] l.0[q].ws[i],
            ),
{
    lemma_listed_number(host, s, l, d);
    assert(l.0[q].k == q);
    assert(record_planned(d, s, host, o, q as nat, l.2[q], l.0[q].ws)) by {
        reveal(works_planned);
        let p = (l.0, l.2);
        assert(record_planned(d, s, host, o, p.0[q].k, p.1[q], p.0[q].ws));
    }
    assert(r.invocations[q].plan == l.2[q].plan && r.invocations[q].args == l.2[q].args && q
        < r.invocations.len()) by {
        reveal(runs_subs);
    }
    reveal(record_planned);
    assert(runs_as(r, q as nat, l.2[q]));
}

/// **The premise of `waits_backed_by_tokens`** (`dones_single`): every item and every host read
/// whose `Done` a later call may hold runs on one device.
pub(crate) proof fn lemma_planned_dones<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
)
    requires
        works_planned(d, s, host, o, (l.0, l.2)),
        listed(host, s, l, d),
    ensures
        dones_single(d, s, l),
{
    lemma_planned_single(d, s, host, o, (l.0, l.2));
    assert(reads_planned(d, s, l.2, l.1)) by {
        reveal(listed);
    }
    assert forall|q: int| 0 <= q < l.1.len() implies read_single(d, s, #[trigger] l.1[q], l.2) by {
        lemma_reads_planned_at(d, s, l.2, l.1, q);
        lemma_read_planned_terms(d, s, l.2, l.1[q]);
        reveal(one_owner);
    }
    reveal(dones_single);
}

/// **The premise on uploads** (`copies_match_events`): only an `Upload` or a `RestoreCopy` item is
/// an upload of the plan. Each writes exactly its destination, and an `Upload` reads no kept
/// source.
pub proof fn lemma_planned_copies<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
)
    requires
        works_planned(d, s, host, o, (l.0, l.2)),
        listed(host, s, l, d),
        runs_subs(r, l.2),
    ensures
        copies_match_events(d, r, l.0),
{
    reveal(copies_match_events);
    assert forall|q: int, i: int|
        0 <= q < l.0.len() && 0 <= i < l.0[q].ws.len() implies copy_matches_event(
        d,
        r,
        l.0[q].k,
        #[trigger] l.0[q].ws[i],
    ) by {
        lemma_planned_at(d, r, s, host, o, l, q);
        let (k, ws) = (l.0[q].k, l.0[q].ws);
        assert(built_item::<B, K>(d, r, s, host, k, ws, i)) by {
            reveal(built);
        }
        reveal(built_item);
        reveal(copy_matches_event);
        lemma_item_parts(s, k, ws[i]);
        reveal(writes_range);
        if ws[i].work is Upload || ws[i].work is Keep || ws[i].work is RestoreCopy {
            assert(item_copies(d, l.2[q].plan, ws[i])) by {
                reveal(works_planned);
                let p = (l.0, l.2);
                assert(record_planned(d, s, host, o, p.0[q].k, p.1[q], p.0[q].ws));
                reveal(record_planned);
            }
            reveal(item_copies);
        }
    }
}

/// **Each listed record covers its plan** (`records_cover`): every part of every event of the plan
/// has an item on its device, except the host reads of exit facts.
pub proof fn lemma_planned_cover<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
)
    requires
        works_planned(d, s, host, o, l),
    ensures
        records_cover(d, s, exits_of(o), l.0, l.1),
{
    reveal(works_planned);
    reveal(record_planned);
    reveal(records_cover);
    assert forall|q: int| 0 <= q < l.0.len() implies covers_parts(
        d,
        s,
        l.1[q].plan,
        exits_of(o)(l.1[q].plan as int),
        (#[trigger] l.0[q]).ws,
    ) by {
        assert(record_planned(d, s, host, o, l.0[q].k, l.1[q], l.0[q].ws));
    }
}

/// **No item is of a unit that reads an exit fact** (`items_no_read`).
pub proof fn lemma_planned_no_read<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
)
    requires
        works_planned(d, s, host, o, l),
    ensures
        items_no_read(l.0, l.1, exits_of(o)),
{
    reveal(works_planned);
    reveal(items_no_read);
    assert forall|q: int, i: int| 0 <= q < l.0.len() && 0 <= i < l.0[q].ws.len() implies !read_of(
        exits_of(o)(l.1[q].plan as int),
        (#[trigger] l.0[q].ws[i]).unit as int,
    ) by {
        assert(record_planned(d, s, host, o, l.0[q].k, l.1[q], l.0[q].ws));
        reveal(record_planned);
    }
}

/// **Reads of exit facts are on hosts** (`exit_reads_on_hosts`): a unit that the opened plan
/// lists as such a read launches only there, since verified startup checked that it has one event,
/// all of it on one host (`reads_have_own_hosts`). `input_bounds_ok` comes from the plan verifier.
pub proof fn lemma_exits_on_hosts<B: Backend, K: HostKernel<B>>(
    o: OpenedPlans<K::Unit>,
    c: OpenCtx,
    k: K,
)
    requires
        opened_ok::<B, K>(o, c, k),
        input_bounds_ok(c.raw),
    ensures
        exit_reads_on_hosts(c.deployment, exits_of(o)),
{
    let xs = exits_of(o);
    lemma_opened_orders::<B, K>(o, c, k, xs);
    assert(c.raw.den() == c.deployment) by {
        reveal(opened_ok);
    }
    reveal(exit_reads_on_hosts);
    assert forall|p: nat, u: int, j: int, x: DeviceId|
        p < c.deployment.plans.len() && 0 <= u < c.deployment.plans[p as int].units.len() && 0 <= j
            < contract_of(c.deployment, p, u).events.len() && #[trigger] launched_on(
            contract_of(c.deployment, p, u).events[j],
            x,
        ) && read_of(xs(p as int), u) implies is_host(c.deployment.devices, x) by {
        let q = p as int;
        assert(reads_have_own_hosts(c.raw, q, xs(q)));
        let h = lemma_read_alone(c.raw, q, xs(q), u);
        lemma_plan_den(c.raw.plans@[q]);
        lemma_bounds_unit(c.raw, q, u);
        lemma_unit_contract(c.raw, q, u);
        let kd = c.raw.contracts@[c.raw.plans@[q].units@[u].contract.0 as int];
        lemma_contract_den(kd);
        assert(j == 0);
        let e = event_at(c.raw, q, u, 0);
        assert(contract_of(c.deployment, p, u).events[j] == e.den());
        lemma_event_den(e);
        let l = choose|l: int|
            0 <= l < e.den().launches.len() && (#[trigger] e.den().launches[l]).device == x;
        lemma_launch_den(e.launches@[l]);
        lemma_host_only_all(c.raw, e, h, l);
        lemma_host_only_first(c.raw, e, h);
        assert(x == DeviceId(h as nat));
        assert(c.deployment.devices[h as int] == c.raw.devices@[h as int].den());
    }
}

/// **The part of `dones_single` about records** (`works_single`): an item that is not a launch runs
/// only on its own device.
pub proof fn lemma_planned_single<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
)
    requires
        works_planned(d, s, host, o, l),
    ensures
        works_single(d, s, l.0, l.1),
{
    reveal(works_planned);
    reveal(works_single);
    assert forall|q: int, i: int|
        0 <= q < l.0.len() && 0 <= i < l.0[q].ws.len() implies item_single(
        d,
        l.1[q].plan,
        #[trigger] l.0[q].ws[i],
        owner_id(s, l.0[q].ws[i].owner),
    ) by {
        assert(record_planned(d, s, host, o, l.0[q].k, l.1[q], l.0[q].ws));
        reveal(record_planned);
    }
}

// ---------------------------------------------------------------- From its lines, at one run
/// `built` reads only the plan and the arguments of record `k` from a run. If these are the same, a
/// list that is right in one run is right in the other.
proof fn lemma_built_any<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    r: (Run, Run),
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    k: nat,
    x: SubmittedInvocation,
    ws: Seq<EventWork>,
)
    requires
        runs_as(r.0, k, x) && runs_as(r.1, k, x),
        built::<B, K>(d, r.0, s, host, k, ws),
    ensures
        built::<B, K>(d, r.1, s, host, k, ws),
{
    reveal(built);
    assert forall|i: int| 0 <= i < ws.len() implies #[trigger] built_item(
        d,
        r.1,
        s,
        host,
        k,
        ws,
        i,
    ) by {
        assert(built_item(d, r.0, s, host, k, ws, i));
        lemma_item_parts(s, k, ws[i]);
        let at = occurrence(k, ws[i]);
        assert(event_of(d, r.1, at) == event_of(d, r.0, at));
        assert(parts(d, r.1, at) =~= parts(d, r.0, at));
        assert(is_upload(d, r.1, at) == is_upload(d, r.0, at)) by {
            reveal(is_upload);
        }
        reveal(built_item);
    }
}

/// **`unit_named` from its definition**, for a proof in another crate.
pub proof fn lemma_unit_named_of<U>(o: OpenedPlans<U>, us: Seq<U>, p: nat, w: EventWork)
    requires
        w.work matches Doing::Host { unit, .. } ==> unit < us.len() && exists|n: int|
            0 <= n < o.spec_plans()[p as int].spec_host_units().len()
                && #[trigger] o.spec_plans()[p as int].spec_host_units()[n].has(
                w.unit as int,
                HostWork::Kernel(us[unit as int]),
            ),
    ensures
        unit_named(o, us, p, w),
{
    reveal(unit_named);
}

/// **`record_planned` from its clauses**, for a proof in another crate. `rec`: the record's number,
/// and the record. One run `r` that has it is enough for the first clause.
pub proof fn lemma_record_planned_of<B: Backend, K: HostKernel<B>>(
    d: Deployment,
    r: Run,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    rec: (nat, SubmittedInvocation),
    ws: Seq<EventWork>,
)
    requires
        rec.0 < r.invocations.len() && r.invocations[rec.0 as int].plan == rec.1.plan
            && r.invocations[rec.0 as int].args == rec.1.args,
        built::<B, K>(d, r, s, host, rec.0, ws),
        covers_parts(
            d,
            s,
            rec.1.plan,
            o.spec_plans()[rec.1.plan as int].spec_plan_host_reads(),
            ws,
        ),
        forall|i: int|
            0 <= i < ws.len() ==> item_single(
                d,
                rec.1.plan,
                #[trigger] ws[i],
                owner_id(s, ws[i].owner),
            ),
        forall|i: int| 0 <= i < ws.len() ==> unit_named(o, host.1, rec.1.plan, #[trigger] ws[i]),
        forall|i: int|
            0 <= i < ws.len() ==> !read_of(
                o.spec_plans()[rec.1.plan as int].spec_plan_host_reads(),
                (#[trigger] ws[i]).unit as int,
            ),
        // An item is an upload or a readback exactly if its event is one copy between a GPU and a
        // host.
        forall|i: int|
            0 <= i < ws.len() ==> {
                let ls = contract_of(
                    d,
                    rec.1.plan,
                    (#[trigger] ws[i]).unit as int,
                ).events[ws[i].local as int].launches;
                (ws[i].work is Upload || ws[i].work is RestoreCopy || to_host(ws[i].work)) == (
                ls.len() == 1 && !is_host(d.devices, ls[0].device) && peer_is_host(d, ls[0]))
            },
        forall|i: int|
            0 <= i < ws.len() ==> {
                let copies =
                    o.spec_plans()[rec.1.plan as int].spec_plan_invocation_kind() is Copies;
                ((#[trigger] ws[i]).work is Keep || ws[i].work is RestoreCopy) == copies
            },
        forall|i: int|
            0 <= i < ws.len() && (#[trigger] ws[i]).work is Upload ==> no_kept_source(
                d,
                rec.1.plan,
                ws[i].unit as int,
                ws[i].local as int,
            ),
        forall|i: int|
            0 <= i < ws.len() && (#[trigger] ws[i]).work is RestoreCopy ==> !no_kept_source(
                d,
                rec.1.plan,
                ws[i].unit as int,
                ws[i].local as int,
            ),
        forall|i: int| 0 <= i < ws.len() ==> item_after(d, rec.1.plan, #[trigger] ws[i]),
    ensures
        record_planned::<B, K>(d, s, host, o, rec.0, rec.1, ws),
{
    let (k, x) = rec;
    reveal(record_planned);
    assert forall|r2: Run| #[trigger] runs_as(r2, k, x) implies built::<B, K>(
        d,
        r2,
        s,
        host,
        k,
        ws,
    ) by {
        lemma_built_any::<B, K>(d, (r, r2), s, host, k, x, ws);
    }
    assert forall|i: int| 0 <= i < ws.len() implies item_copies(d, x.plan, #[trigger] ws[i])
        && kept_by_kind(o, x.plan, ws[i]) by {
        reveal(item_copies);
        reveal(kept_by_kind);
    }
}

/// **`works_planned` from its definition**, for a proof in another crate: record by record.
pub proof fn lemma_works_planned_of<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
)
    requires
        forall|q: int|
            0 <= q < l.0.len() ==> record_planned::<B, K>(
                d,
                s,
                host,
                o,
                (#[trigger] l.0[q]).k,
                l.1[q],
                l.0[q].ws,
            ),
    ensures
        works_planned::<B, K>(d, s, host, o, l),
{
    reveal(works_planned);
}

/// **Only a record of copies has a copy into or out of a host cache slot**: its plan was opened as
/// one (`InvocationKind::Copies`), so no host code runs in it and the host reads nothing after it.
pub proof fn lemma_planned_alone<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
    q: int,
    i: int,
)
    requires
        works_planned(d, s, host, o, l),
        0 <= q < l.0.len() && 0 <= i < l.0[q].ws.len(),
        l.0[q].ws[i].work is Keep || l.0[q].ws[i].work is RestoreCopy,
    ensures
        o.spec_plans()[l.1[q].plan as int].spec_plan_invocation_kind() is Copies,
{
    reveal(works_planned);
    assert(record_planned(d, s, host, o, l.0[q].k, l.1[q], l.0[q].ws));
    reveal(record_planned);
    reveal(kept_by_kind);
    assert(kept_by_kind(o, l.1[q].plan, l.0[q].ws[i]));
}

/// **A record uses one queue of each GPU**, by the kind of its plan: either all its items on GPUs
/// are copies of host cache slots, or none is.
pub proof fn lemma_planned_one_queue<'a, B: Backend, K: HostKernel<B>>(
    d: Deployment,
    s: Sides<B>,
    host: (K, Seq<K::Unit>),
    o: OpenedPlans<K::Unit>,
    l: (Seq<InvocationSubmission<'a>>, Seq<SubmittedInvocation>),
    q: int,
)
    requires
        works_planned(d, s, host, o, l),
        0 <= q < l.0.len(),
    ensures
        one_queue_each(l.0[q].ws),
{
    let (ws, copies) = (
        l.0[q].ws,
        o.spec_plans()[l.1[q].plan as int].spec_plan_invocation_kind() is Copies,
    );
    reveal(works_planned);
    assert(record_planned(d, s, host, o, l.0[q].k, l.1[q], ws));
    assert forall|i: int| 0 <= i < ws.len() && (#[trigger] ws[i]).owner is Device implies (
    ws[i].work is Keep || ws[i].work is RestoreCopy) == copies by {
        reveal(record_planned);
        reveal(kept_by_kind);
        assert(kept_by_kind(o, l.1[q].plan, ws[i]));
    }
    lemma_one_queue_each(ws, copies);
}

} // verus!
