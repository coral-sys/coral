//! **`groups::lists_right` holds again after `send_record`** (`send::send_preserves_lists`): on Ok,
//! after a submission that failed part way, and after a refusal before the runner.
//!
//! A record that reached the runner joins the list, however much of it was submitted (`lemma_out`).
//! Only one that was submitted whole counts in `next`. Each clause follows from:
//!
//! `listed`: what the runner says about the record (`placed_said`), and that the evidence it held
//! already belongs to the list.
//!
//! `works_planned` and `args_fit`: the work list is the plan's at the final frame (`works_give`),
//! which includes that the arguments fit.
//!
//! `plans_run`: the plan checks at startup, `readout_facts` in `opened_ok`.
//!
//! `load_plan_only_loads`: what may be asked (`ask_right`).
//!
//! `host_reads_right`: the work list again (`works_give`: as many readbacks as host reads), and
//! that no device and no host read changes.
//!
//! This file also proves that the final frame of every record fits its plan (`lemma_frames_fit`),
//! which the work list requires: a slot is one whole home, in place of its buffer's home, and no
//! other buffer of the plan is there.
//!
//! A refused record is on no list, and the logs and the devices are unchanged (`lemma_refused`).
#[cfg(verus_keep_ghost)]
use {
    crate::session::control::built::{built, built_item},
    crate::session::control::planned::{
        lemma_planned_kept, lemma_some_run, record_planned, works_planned,
    },
    crate::session::homes::opened::{framed, SessionAllocations},
    crate::session::homes::slots::{
        alone_first, lemma_slots_home, lemma_with_slots_len, with_slots,
    },
    crate::session::homes::{
        buffer_placed, allocation_fits_range, allocation_ranges_disjoint, allocation_ranges_ok,
        lemma_placed_args, params_fit, placed, ranges_apart, AllocationRangeKind, AllocationRange,
    },
    crate::session::opened_ok::opened_ok,
    crate::session::opened_plans::OpenedPlans,
    crate::session::path::ends_kept::lemma_lent,
    crate::session::path::groups::*,
    crate::session::path::outs::is_copy,
    crate::session::path::send::{
        ask_right, frame_fits, frame_gives, frames_fit, send_preserves_lists, placed_said, refused,
        runner_said, sent_one, slots_give, slots_split, sub_of, submitted_record_applied,
        whole_said, works_give, GhostInvocationRequest, RunnerCall, SubmittedInvocationStep,
    },
    crate::session::path::view::{is_load_record, PathLists, PathView},
    coral_runtime_runner::runner::record::between::{
        evidence_listed, grew, lemma_grew_facts, lemma_grew_quiet, lemma_held_listed_from,
        lemma_list_takes, lemma_listed_quiet, lemma_no_log_moved, lemma_runs_on, seen_listed,
        stage_listed, box_listed, all_host_cache_evidence_listed, kept_rest::lemma_kept_part,
    },
    coral_runtime_runner::runner::record::record_start,
    crate::session::path::host_cache_slots::host_cache_slots_valid,
    coral_runtime_runner::runner::plan_meet,
    coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission},
    coral_runtime_runner::runner::record::listed::{listed, owners::lemma_listed_number},
    coral_runtime_runner::runner::record::reads_planned::{
        lemma_read_planned_terms, lemma_reads_planned_at, reads_planned,
    },
    coral_runtime_runner::runner::record::{same_owners, EventWork, TransferSlots},
    coral_runtime_runner::runner::sides::Sides,
    coral_plan_verifier::accesses_in_frame::contracts_safe,
    coral_plan_analysis::contract_check::contract_safe,
    coral_plan_ir::data::{DeploymentData, FrameData},
    coral_plan_devices::devices::lemma_plan_den,
    coral_plan_ir::place::buffer_wf,
    coral_plan_verifier::storage_core::lemma_unit_writes_apart,
    coral_plan_verifier::verify::readout_facts,
    coral_runtime_plugin::plugin::backend::{
        frame_args, same_handle, Backend, HostKernel, InvocationFrame,
    },
    coral_runtime_plugin::plugin::host_sources::{HostAddresses, LiveHostSlice},
    coral_spec::execution::plan_verifier::{
        args_ok, buffer_bytes, contract_of, writes_apart, Deployment,
    },
    coral_spec::execution::memory::{Addr, Args, BufferId, ParamId},
    coral_spec::execution::run::written::{plans_run, SubmittedInvocation},
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One record more on each list
/// A plan that has a unit runs something, and so does each of its contracts: the plan checks at
/// startup.
proof fn lemma_plan_runs(
    raw: DeploymentData,
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    x: SubmittedInvocation,
)
    requires
        plans_run(d, l),
        raw.den() == d && readout_facts(raw),
        x.plan < d.plans.len() && d.plans[x.plan as int].units.len() >= 1,
    ensures
        plans_run(d, l.push(x)),
{
    reveal(plans_run);
    let l1 = l.push(x);
    assert forall|k: int| 0 <= k < l1.len() implies (#[trigger] l1[k]).plan < d.plans.len()
        && d.plans[l1[k].plan as int].units.len() >= 1 by {
        if k < l.len() {
            assert(l1[k] == l[k]);
        }
    }
    assert forall|k: int, u: int|
        0 <= k < l1.len() && 0 <= u < d.plans[l1[k].plan as int].units.len() implies (
    #[trigger] contract_of(d, l1[k].plan, u)).events.len() >= 1 by {
        assert(l1[k].plan < d.plans.len());
        reveal(contracts_safe);
        reveal(contract_safe);
        assert(contract_safe(d, l1[k].plan, u as nat));
    }
}

/// The record's work list is its plan's, so its arguments fit the plan, and the plan has a unit.
proof fn lemma_planned_fits<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    x: SubmittedInvocation,
    ws: Seq<EventWork>,
)
    requires
        record_planned(d, p.sides, p.host, p.opened.0, p.next, x, ws),
        ws.len() > 0,
    ensures
        args_ok(d, x.plan, x.args) && writes_apart(d, x.plan, x.args),
        x.plan < d.plans.len() && d.plans[x.plan as int].units.len() >= 1,
{
    let r = lemma_some_run(p.next, x);
    assert(built::<B, K>(d, r, p.sides, p.host, p.next, ws)) by {
        reveal(record_planned);
    }
    reveal(built);
    assert(built_item::<B, K>(d, r, p.sides, p.host, p.next, ws, 0));
    reveal(built_item);
}

/// `args_fit` for the list with one record more.
proof fn lemma_fit_more(d: Deployment, l: Seq<SubmittedInvocation>, x: SubmittedInvocation)
    requires
        args_fit(d, l),
        args_ok(d, x.plan, x.args) && writes_apart(d, x.plan, x.args),
    ensures
        args_fit(d, l.push(x)),
{
    reveal(args_fit);
    let l1 = l.push(x);
    assert forall|k: int| 0 <= k < l1.len() implies args_ok(d, (#[trigger] l1[k]).plan, l1[k].args)
        && writes_apart(d, l1[k].plan, l1[k].args) by {
        if k < l.len() {
            assert(l1[k] == l[k]);
        }
    }
}

/// `load_plan_only_loads` for the list with one record more, if that record runs the load plan
/// exactly if its number is a load's.
proof fn lemma_loads_more(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    x: SubmittedInvocation,
    load: int,
)
    requires
        load_plan_only_loads(d, l, load),
        x.plan == load <==> is_load_record(d, l.len() as int),
    ensures
        load_plan_only_loads(d, l.push(x), load),
{
    reveal(load_plan_only_loads);
    let l1 = l.push(x);
    assert forall|k: int| 0 <= k < l1.len() implies ((#[trigger] l1[k]).plan == load
        <==> is_load_record(d, k)) by {
        if k < l.len() {
            assert(l1[k] == l[k]);
        }
    }
}

/// `host_reads_right` holds for the path's own lists, and each host read is of a record on the
/// list.
proof fn lemma_reads_now<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        host_reads_right(p.opened.0, p.sides, p.lists),
        forall|q: int|
            0 <= q < p.lists.1.len() ==> (#[trigger] p.lists.1[q]).at.step < p.lists.2.len(),
{
    lemma_state(p, d);
    assert(host_reads_right(p.opened.0, p.sides, p.lists)) by {
        reveal(path_state);
        reveal(lists_right);
    }
    assert(reads_planned(d, p.sides, p.lists.2, p.lists.1)) by {
        reveal(listed);
    }
    assert forall|q: int| 0 <= q < p.lists.1.len() implies (#[trigger] p.lists.1[q]).at.step
        < p.lists.2.len() by {
        lemma_reads_planned_at(d, p.sides, p.lists.2, p.lists.1, q);
        lemma_read_planned_terms(d, p.sides, p.lists.2, p.lists.1[q]);
    }
}

/// Each GPU keeps its home host.
proof fn lemma_home_rows<B: Backend>(s0: Sides<B>, s1: Sides<B>)
    requires
        grew(s0, s1),
    ensures
        s1.devices().len() == s0.devices().len(),
        forall|d: int|
            0 <= d < s1.devices().len() ==> (#[trigger] s1.devices()[d]).view().host
                == s0.devices()[d].view().host,
{
    lemma_grew_facts(s0, s1);
    reveal(same_handle);
    assert forall|d: int| 0 <= d < s1.devices().len() implies (
    #[trigger] s1.devices()[d]).view().host == s0.devices()[d].view().host by {
        assert(same_handle(s0.devices()[d].view(), s1.devices()[d].view()));
    }
}

/// `host_reads_right` after a record joins, with as many readbacks as its plan has host reads.
proof fn lemma_reads_record<B: Backend, U>(
    o: OpenedPlans<U>,
    s: (Sides<B>, Sides<B>),
    l: PathLists,
    x: InvocationSubmission<'static>,
    sub: SubmittedInvocation,
)
    requires
        host_reads_right(o, s.0, l) && grew(s.0, s.1),
        l.0.len() == l.2.len(),
        forall|q: int| 0 <= q < l.1.len() ==> (#[trigger] l.1[q]).at.step < l.2.len(),
        read_lands(o, sub.plan as int, x.ws),
    ensures
        host_reads_right(o, s.1, (l.0.push(x), l.1, l.2.push(sub))),
{
    lemma_home_rows(s.0, s.1);
    reveal(host_reads_right);
    let (r1, s1) = (l.0.push(x), l.2.push(sub));
    assert forall|q: int| 0 <= q < r1.len() implies read_lands(
        o,
        s1[q].plan as int,
        (#[trigger] r1[q]).ws,
    ) by {
        if q < l.0.len() {
            assert(r1[q] == l.0[q] && s1[q] == l.2[q]);
        }
    }
    assert forall|q: int| 0 <= q < l.1.len() implies plan_meet::read_of(
        o.spec_plans()[s1[(#[trigger] l.1[q]).at.step as int].plan as int].spec_plan_host_reads(),
        l.1[q].at.unit as int,
    ) by {
        assert(s1[l.1[q].at.step as int] == l.2[l.1[q].at.step as int]);
    }
}

/// `host_reads_right` if no record joins. A host read `x` may join, by a unit that verified startup
/// listed.
proof fn lemma_reads_stay<B: Backend, U>(
    o: OpenedPlans<U>,
    s: (Sides<B>, Sides<B>),
    l: PathLists,
    x: Option<LoggedHostRead>,
)
    requires
        host_reads_right(o, s.0, l) && grew(s.0, s.1),
        x matches Some(y) ==> plan_meet::read_of(
            o.spec_plans()[l.2[y.at.step as int].plan as int].spec_plan_host_reads(),
            y.at.unit as int,
        ),
    ensures
        host_reads_right(o, s.1, (l.0, reads_with(l.1, x), l.2)),
{
    lemma_home_rows(s.0, s.1);
    reveal(host_reads_right);
    let r1 = reads_with(l.1, x);
    assert forall|q: int| 0 <= q < r1.len() implies plan_meet::read_of(
        o.spec_plans()[l.2[(#[trigger] r1[q]).at.step as int].plan as int].spec_plan_host_reads(),
        r1[q].at.unit as int,
    ) by {
        if q < l.1.len() {
            assert(r1[q] == l.1[q]);
        }
    }
}

/// The host reads with one more, if there is one.
// verus-lint: allow(no-new-open-spec): one push, which the wait and the read compare with their list
pub(super) open spec fn reads_with(l: Seq<LoggedHostRead>, x: Option<LoggedHostRead>) -> Seq<
    LoggedHostRead,
> {
    match x {
        Some(y) => l.push(y),
        None => l,
    }
}

// ---------------------------------------------------------------- What the record held is of the
// list
/// Entry `j` of `c` is in `a`, whose entries are those of `b` and `c` together.
proof fn lemma_part_of<A>(a: Seq<A>, b: Seq<A>, c: Seq<A>, j: int) -> (i: int)
    requires
        a.to_multiset() == b.to_multiset().add(c.to_multiset()),
        0 <= j < c.len(),
    ensures
        0 <= i < a.len() && a[i] == c[j],
{
    broadcast use vstd::seq_lib::group_to_multiset_ensures;

    assert(c.contains(c[j]));
    assert(c.to_multiset().count(c[j]) > 0);
    assert(a.to_multiset().count(c[j]) > 0);
    assert(a.contains(c[j]));
    choose|i: int| 0 <= i < a.len() && a[i] == c[j]
}

/// The evidence of the slots taken for a record belongs to the list, as it did while they were
/// free.
proof fn lemma_took_listed<'a, B: Backend>(
    s: Sides<B>,
    free: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
    took: Seq<TransferSlots<B>>,
    recs: Seq<InvocationSubmission<'a>>,
    reads: Seq<LoggedHostRead>,
)
    requires
        evidence_listed(s, free.0, recs, reads) && all_host_cache_evidence_listed(
            s,
            free.0,
            recs,
            reads,
        ),
        took.len() == free.0.len(),
        forall|i: int|
            0 <= i < free.0.len() ==> slots_split(#[trigger] free.0[i], free.1[i], took[i]),
    ensures
        evidence_listed(s, took, recs, reads) && all_host_cache_evidence_listed(
            s,
            took,
            recs,
            reads,
        ),
{
    reveal(evidence_listed);
    let (f0, f1) = free;
    assert forall|d: int, j: int|
        0 <= d < took.len() && 0 <= j < took[d].kept@.len() implies f0[d].kept@.contains(
        #[trigger] took[d].kept@[j],
    ) by {
        assert(slots_split(f0[d], f1[d], took[d]));
        let _ = lemma_part_of(f0[d].kept@, f1[d].kept@, took[d].kept@, j);
    }
    lemma_kept_part(s, (recs, reads), (f0, took), record_start(0));
    assert forall|d: int, j: int|
        0 <= d < took.len() && 0 <= j < took[d].stage@.len() implies #[trigger] stage_listed(
        s,
        took[d].stage@[j],
        recs,
        reads,
    ) by {
        assert(slots_split(f0[d], f1[d], took[d]));
        let i = lemma_part_of(f0[d].stage@, f1[d].stage@, took[d].stage@, j);
        assert(stage_listed(s, f0[d].stage@[i], recs, reads));
    }
    assert forall|d: int, j: int|
        0 <= d < took.len() && 0 <= j < took[d].reads@.len() implies #[trigger] box_listed(
        s,
        took[d].reads@[j],
        recs,
        reads,
    ) by {
        assert(slots_split(f0[d], f1[d], took[d]));
        let i = lemma_part_of(f0[d].reads@, f1[d].reads@, took[d].reads@, j);
        assert(box_listed(s, f0[d].reads@[i], recs, reads));
    }
}

/// **The record joins the list**, however much of it was submitted. If the call did not fail, the
/// record was submitted whole.
proof fn lemma_joins<B: Backend, K: HostKernel<B>>(
    h: RunnerCall<B, K>,
    l: PathLists,
    d: Deployment,
    x: SubmittedInvocation,
)
    requires
        listed(h.host, h.sides.0, l, d),
        runner_said(h),
        h.record.k == l.0.len(),
        l.0.len() > 0 ==> sent_whole(l.0, l.0.len() - 1),
        evidence_listed(h.sides.0, h.slots.0, l.0, l.1) && seen_listed(
            h.sides.0,
            h.seen.0,
            l.0,
            l.1,
        ) && all_host_cache_evidence_listed(h.sides.0, h.slots.0, l.0, l.1),
        x.args == frame_args(h.record.frame) && x.plan < d.plans.len(),
    ensures
        listed(h.host, h.sides.1, (l.0.push(h.record), l.1, l.2.push(x)), d),
        same_owners(h.sides.0, h.sides.1),
        h.tickets is Some ==> sent_whole(l.0.push(h.record), l.0.len() as int),
{
    reveal(runner_said);
    reveal(placed_said);
    lemma_held_listed_from(
        h.host,
        h.sides,
        l,
        d,
        (h.record, h.placed_count),
        (h.slots.0, h.seen.0),
    );
    lemma_list_takes(h.host, h.sides, l, d, (h.record, x), h.placed_count);
    if h.tickets is Some {
        reveal(whole_said);
        assert(l.0.push(h.record).last() == h.record);
    }
}

// ---------------------------------------------------------------- The two cases
/// The parts of `submitted_record_applied` that the lists need.
proof fn lemma_out_parts<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d),
        submitted_record_applied(p0, p1, d, w),
    ensures
        runner_said(w.runner_call) && w.runner_call.sides == (p0.sides, p1.sides)
            && w.runner_call.host == p0.host && w.runner_call.record.k == p0.next,
        grew(p0.sides, p1.sides) && p0.sides.live() && p1.sides.live() == (
        w.runner_call.tickets is Some),
        read_lands(p0.opened.0, w.request.plan, w.runner_call.record.ws) && 0 <= w.request.plan,
        w.runner_call.record.ws.len() > 0 && record_planned(
            d,
            p0.sides,
            p0.host,
            p0.opened.0,
            p0.next,
            sub_of(w.request, w.runner_call.record.frame),
            w.runner_call.record.ws,
        ),
        sub_of(w.request, w.runner_call.record.frame).plan == p0.opened.1.load_plan
            <==> is_load_record(d, p0.next as int),
        evidence_listed(p0.sides, w.runner_call.slots.0, p0.lists.0, p0.lists.1) && seen_listed(
            p0.sides,
            w.runner_call.seen.0,
            p0.lists.0,
            p0.lists.1,
        ),
        all_host_cache_evidence_listed(p0.sides, w.runner_call.slots.0, p0.lists.0, p0.lists.1),
        p1.host == p0.host && p1.opened == p0.opened,
        p1.lists == (
            p0.lists.0.push(w.runner_call.record),
            p0.lists.1,
            p0.lists.2.push(sub_of(w.request, w.runner_call.record.frame)),
        ),
        p1.next == p0.next + if w.runner_call.tickets is Some {
            1nat
        } else {
            0nat
        },
{
    reveal(submitted_record_applied);
    let raw = p0.opened.1.raw;
    assert(p0.sides.live() && 0 <= w.request.plan && (w.request.plan == p0.opened.1.load_plan
        <==> is_load_record(d, p0.next as int))) by {
        reveal(ask_right);
    }
    assert(grew(p0.sides, p1.sides) && p1.sides.live() == (w.runner_call.tickets is Some)
        && w.runner_call.record.ws.len() > 0) by {
        reveal(runner_said);
        reveal(placed_said);
    }
    assert(record_planned(
        d,
        p0.sides,
        p0.host,
        p0.opened.0,
        p0.next,
        sub_of(w.request, w.runner_call.record.frame),
        w.runner_call.record.ws,
    ) && read_lands(p0.opened.0, w.request.plan, w.runner_call.record.ws)) by {
        reveal(works_give);
    }
    lemma_lent(p0, d, is_copy(p0, w.request.plan), w.runner_call.seen.0);
    assert(evidence_listed(p0.sides, p0.free, p0.lists.0, p0.lists.1)) by {
        reveal(path_state);
        lemma_next_may_go(
            (raw, p0.opened.1.load_plan, p0.shapes()),
            p0.sides,
            p0.lists,
            p0.free,
            (p0.in_flight, p0.busy, p0.landed),
            (p0.depth, p0.next),
            p0.homes.at_open(),
        );
    }
    assert(all_host_cache_evidence_listed(p0.sides, p0.free, p0.lists.0, p0.lists.1)) by {
        reveal(path_state);
        reveal(slots_right);
        reveal(host_cache_slots_valid);
    }
    assert(evidence_listed(p0.sides, w.runner_call.slots.0, p0.lists.0, p0.lists.1)
        && all_host_cache_evidence_listed(p0.sides, w.runner_call.slots.0, p0.lists.0, p0.lists.1))
        by {
        reveal(slots_give);
        lemma_took_listed(
            p0.sides,
            (p0.free, w.free),
            w.runner_call.slots.0,
            p0.lists.0,
            p0.lists.1,
        );
    }
}

/// **`lists_right` after a record that reached the runner**, on Ok and on Err.
proof fn lemma_out<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d),
        submitted_record_applied(p0, p1, d, w),
    ensures
        lists_right(d, p1.host, p1.opened, p1.sides, p1.lists, p1.next),
{
    lemma_state(p0, d);
    lemma_out_parts(p0, p1, d, w);
    let (l, x, sub) = (
        p0.lists,
        w.runner_call.record,
        sub_of(w.request, w.runner_call.record.frame),
    );
    lemma_listed_number(p0.host, p0.sides, l, d);
    lemma_planned_fits(p0, d, sub, x.ws);
    if l.0.len() > 0 {
        assert(sent_whole(l.0, p0.next - 1));
    }
    lemma_joins(w.runner_call, l, d, sub);
    lemma_planned_kept(
        d,
        (p0.sides, p1.sides),
        p0.host,
        p0.opened.0,
        (l.0, l.2),
        Some((x, sub)),
        p1.lists,
    );
    assert(p0.opened.1.raw.den() == d && readout_facts(p0.opened.1.raw)) by {
        reveal(opened_ok);
    }
    lemma_plan_runs(p0.opened.1.raw, d, l.2, sub);
    lemma_fit_more(d, l.2, sub);
    lemma_loads_more(d, l.2, sub, p0.opened.1.load_plan);
    lemma_reads_now(p0, d);
    lemma_reads_record(p0.opened.0, (p0.sides, p1.sides), l, x, sub);
    assert forall|q: int| 0 <= q < p1.next implies #[trigger] sent_whole(p1.lists.0, q) by {
        if q < p0.next {
            assert(sent_whole(l.0, q));
            assert(p1.lists.0[q] == l.0[q]);
        }
    }
    reveal(lists_right);
}

/// **A call that submits no record keeps `lists_right`**: a refusal, a wait, a host read. The logs
/// may have grown by what `p1.lists` says (`listed`, which each call proves). `x` is the host read
/// that is new on the list, by a unit that verified startup listed as one. The records and `next`
/// are unchanged.
pub(super) proof fn lemma_lists_stay<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    x: Option<LoggedHostRead>,
)
    requires
        path_state(p0, d),
        grew(p0.sides, p1.sides) && (p1.sides.live() ==> p0.sides.live()),
        p1.host == p0.host && p1.opened == p0.opened && p1.next == p0.next,
        p1.lists == (p0.lists.0, reads_with(p0.lists.1, x), p0.lists.2),
        x matches Some(y) ==> plan_meet::read_of(
            p0.opened.0.spec_plans()[p0.lists.2[y.at.step as int].plan as int].spec_plan_host_reads(),
            y.at.unit as int,
        ),
        listed(p1.host, p1.sides, p1.lists, d),
    ensures
        lists_right(d, p1.host, p1.opened, p1.sides, p1.lists, p1.next),
{
    lemma_state(p0, d);
    lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    lemma_grew_facts(p0.sides, p1.sides);
    lemma_planned_kept(
        d,
        (p0.sides, p1.sides),
        p0.host,
        p0.opened.0,
        (p0.lists.0, p0.lists.2),
        None,
        p1.lists,
    );
    lemma_reads_now(p0, d);
    lemma_reads_stay(p0.opened.0, (p0.sides, p1.sides), p0.lists, x);
    reveal(lists_right);
}

/// **`lists_right` after a record that was refused before the runner**: the lists and the logs are
/// unchanged.
proof fn lemma_refused<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d),
        refused(p0, p1),
    ensures
        lists_right(d, p1.host, p1.opened, p1.sides, p1.lists, p1.next),
{
    lemma_state(p0, d);
    reveal(refused);
    let (s0, s1, l) = (p0.sides, p1.sides, p0.lists);
    lemma_runs_on(s0, d);
    assert(same_handle(s0.devices()[0].view(), s1.devices()[0].view())) by {
        reveal(same_handle);
    }
    lemma_grew_quiet(s0, s1, 0);
    lemma_no_log_moved(s0, s1, 0);
    lemma_listed_quiet(p0.host, s0, s1, l, d);
    lemma_lists_stay(p0, p1, d, None);
}

/// After `send_record` too, each record of the list has its units and events. The groups that read
/// the path's run need this.
pub(super) proof fn lemma_plans_sent<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: Option<SubmittedInvocationStep<B, K>>,
)
    requires
        path_state(p0, d),
        sent_one(p0, p1, d, w),
    ensures
        plans_run(d, p1.lists.2),
{
    lemma_lists_sent::<B, K>();
    reveal(send_preserves_lists);
    reveal(lists_right);
}

/// **`lists_right` holds after `send_record`.**
pub(super) proof fn lemma_lists_sent<B: Backend, K: HostKernel<B>>()
    ensures
        send_preserves_lists::<B, K>(),
{
    reveal(send_preserves_lists);
    assert forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) implies lists_right(
        d,
        p1.host,
        p1.opened,
        p1.sides,
        p1.lists,
        p1.next,
    ) by {
        reveal(sent_one);
        match w {
            Some(w) => lemma_out(p0, p1, d, w),
            None => lemma_refused(p0, p1, d),
        }
    }
}

// ---------------------------------------------------------------- The arguments of a record with
// its slots
/// The home of a buffer with a slot is that slot.
proof fn lemma_home_slot(
    f: FrameData,
    hs: Seq<AllocationRange>,
    of: Seq<usize>,
    at: Seq<(int, AllocationRange)>,
    j: int,
)
    requires
        allocation_ranges_ok(f, hs, of),
        0 <= j < at.len(),
        forall|i: int| 0 <= i < at.len() ==> alone_first(f, #[trigger] at[i].0),
        forall|i: int, k: int| 0 <= i < k < at.len() ==> #[trigger] at[i].0 != #[trigger] at[k].0,
    ensures
        with_slots(f, hs, of, at)[of[f.buffers@[at[j].0].alloc as int] as int] == at[j].1,
    decreases at.len(),
{
    let (rest, n) = (at.drop_last(), at.len() - 1);
    assert forall|i: int| 0 <= i < rest.len() implies alone_first(f, #[trigger] rest[i].0) by {
        assert(rest[i] == at[i]);
    }
    assert(alone_first(f, at[j].0) && alone_first(f, at[n].0));
    assert(buffer_wf(f, at[j].0)) by {
        reveal(alone_first);
    }
    lemma_with_slots_len(f, hs, of, rest);
    lemma_own_home(f, hs, of, at[n].0, at[j].0);
    if j < n {
        assert forall|i: int, k: int| 0 <= i < k < rest.len() implies #[trigger] rest[i].0
            != #[trigger] rest[k].0 by {
            assert(rest[i] == at[i] && rest[k] == at[k]);
        }
        lemma_home_slot(f, hs, of, rest, j);
        assert(rest[j] == at[j]);
        assert(at[j].0 != at[n].0);
    }
}

/// Buffer `b` has no slot, so its home is the session's.
proof fn lemma_home_left(
    f: FrameData,
    hs: Seq<AllocationRange>,
    of: Seq<usize>,
    at: Seq<(int, AllocationRange)>,
    b: int,
)
    requires
        allocation_ranges_ok(f, hs, of),
        0 <= b < f.buffers@.len() && f.buffers@[b].alloc < f.allocs@.len(),
        forall|i: int| 0 <= i < at.len() ==> alone_first(f, #[trigger] at[i].0) && at[i].0 != b,
    ensures
        with_slots(f, hs, of, at)[of[f.buffers@[b].alloc as int] as int]
            == hs[of[f.buffers@[b].alloc as int] as int],
    decreases at.len(),
{
    if at.len() > 0 {
        let (rest, n) = (at.drop_last(), at.len() - 1);
        assert forall|i: int| 0 <= i < rest.len() implies alone_first(f, #[trigger] rest[i].0)
            && rest[i].0 != b by {
            assert(rest[i] == at[i]);
        }
        assert(alone_first(f, at[n].0) && at[n].0 != b);
        lemma_with_slots_len(f, hs, of, rest);
        lemma_home_left(f, hs, of, rest, b);
        lemma_own_home(f, hs, of, at[n].0, b);
    }
}

/// A buffer alone in its allocation shares its home with no other buffer.
proof fn lemma_own_home(f: FrameData, hs: Seq<AllocationRange>, of: Seq<usize>, b: int, c: int)
    requires
        allocation_ranges_ok(f, hs, of),
        alone_first(f, b),
        0 <= c < f.buffers@.len() && f.buffers@[c].alloc < f.allocs@.len(),
    ensures
        0 <= b < f.buffers@.len() && f.buffers@[b].alloc < f.allocs@.len(),
        of[f.buffers@[b].alloc as int] < hs.len() && of[f.buffers@[c].alloc as int] < hs.len(),
        b != c ==> of[f.buffers@[b].alloc as int] != of[f.buffers@[c].alloc as int],
{
    reveal(allocation_ranges_ok);
    reveal(alone_first);
    let (x, y) = (f.buffers@[b].alloc as int, f.buffers@[c].alloc as int);
    assert(allocation_fits_range(f, hs, of, x) && allocation_fits_range(f, hs, of, y));
    if b != c {
        assert(x != y);
        if x < y {
            assert(of[x] != of[y]);
        } else {
            assert(of[y] != of[x]);
        }
    }
}

/// **Two buffers of different allocations have homes that share no byte**, with the slots in place.
proof fn lemma_allocation_ranges_disjoint(
    f: FrameData,
    hs: Seq<AllocationRange>,
    of: Seq<usize>,
    at: Seq<(int, AllocationRange)>,
    b: int,
    c: int,
)
    requires
        allocation_ranges_ok(f, hs, of) && ranges_apart(hs),
        slots_apart_here(f, hs, of, at),
        forall|i: int| 0 <= i < at.len() ==> alone_first(f, #[trigger] at[i].0),
        forall|i: int, k: int| 0 <= i < k < at.len() ==> #[trigger] at[i].0 != #[trigger] at[k].0,
        0 <= b < f.buffers@.len() && 0 <= c < f.buffers@.len(),
        f.buffers@[b].alloc < f.allocs@.len() && f.buffers@[c].alloc < f.allocs@.len(),
        f.buffers@[b].alloc != f.buffers@[c].alloc,
    ensures
        allocation_ranges_disjoint(
            with_slots(f, hs, of, at)[of[f.buffers@[b].alloc as int] as int],
            with_slots(f, hs, of, at)[of[f.buffers@[c].alloc as int] as int],
        ),
{
    reveal(slots_apart_here);
    let (x, y) = (of[f.buffers@[b].alloc as int] as int, of[f.buffers@[c].alloc as int] as int);
    if exists|i: int| 0 <= i < at.len() && #[trigger] at[i].0 == b {
        let i = choose|i: int| 0 <= i < at.len() && #[trigger] at[i].0 == b;
        lemma_home_slot(f, hs, of, at, i);
        if exists|k: int| 0 <= k < at.len() && #[trigger] at[k].0 == c {
            let k = choose|k: int| 0 <= k < at.len() && #[trigger] at[k].0 == c;
            lemma_home_slot(f, hs, of, at, k);
            if i < k {
                assert(allocation_ranges_disjoint(at[i].1, at[k].1));
            } else {
                assert(allocation_ranges_disjoint(at[k].1, at[i].1));
            }
        } else {
            lemma_home_left(f, hs, of, at, c);
            assert(allocation_ranges_disjoint(hs[y], at[i].1));
        }
    } else {
        lemma_home_left(f, hs, of, at, b);
        if exists|k: int| 0 <= k < at.len() && #[trigger] at[k].0 == c {
            let k = choose|k: int| 0 <= k < at.len() && #[trigger] at[k].0 == c;
            lemma_home_slot(f, hs, of, at, k);
            assert(allocation_ranges_disjoint(hs[x], at[k].1));
        } else {
            lemma_home_left(f, hs, of, at, c);
            reveal(allocation_ranges_ok);
            assert(allocation_fits_range(f, hs, of, f.buffers@[b].alloc as int)
                && allocation_fits_range(f, hs, of, f.buffers@[c].alloc as int));
            reveal(ranges_apart);
            if f.buffers@[b].alloc < f.buffers@[c].alloc {
                assert(of[f.buffers@[b].alloc as int] != of[f.buffers@[c].alloc as int]);
            } else {
                assert(of[f.buffers@[c].alloc as int] != of[f.buffers@[b].alloc as int]);
            }
            if x < y {
                assert(allocation_ranges_disjoint(hs[x], hs[y]));
            } else {
                assert(allocation_ranges_disjoint(hs[y], hs[x]));
            }
        }
    }
}

/// Two buffers of `f` in different allocations are in homes of `ws` that share no byte.
#[verifier::opaque]
spec fn own_apart(f: FrameData, ws: Seq<AllocationRange>, of: Seq<usize>) -> bool {
    forall|b: int, c: int|
        #![trigger f.buffers@[b], f.buffers@[c]]
        0 <= b < f.buffers@.len() && 0 <= c < f.buffers@.len() && f.buffers@[b].alloc
            != f.buffers@[c].alloc ==> allocation_ranges_disjoint(
            ws[of[f.buffers@[b].alloc as int] as int],
            ws[of[f.buffers@[c].alloc as int] as int],
        )
}

/// `lemma_allocation_ranges_disjoint` for every two buffers.
proof fn lemma_own_apart(
    f: FrameData,
    hs: Seq<AllocationRange>,
    of: Seq<usize>,
    args: Args,
    at: Seq<(int, AllocationRange)>,
)
    requires
        allocation_ranges_ok(f, hs, of) && ranges_apart(hs) && placed(f, hs, of, args),
        slots_apart_here(f, hs, of, at),
        forall|i: int| 0 <= i < at.len() ==> alone_first(f, #[trigger] at[i].0),
        forall|i: int, k: int| 0 <= i < k < at.len() ==> #[trigger] at[i].0 != #[trigger] at[k].0,
    ensures
        own_apart(f, with_slots(f, hs, of, at), of),
{
    reveal(own_apart);
    assert forall|b: int| 0 <= b < f.buffers@.len() implies (#[trigger] f.buffers@[b]).alloc
        < f.allocs@.len() by {
        reveal(placed);
        assert(buffer_placed(f, hs, of, args, b));
        reveal(buffer_placed);
    }
    let ws = with_slots(f, hs, of, at);
    assert forall|b: int, c: int|
        #![trigger f.buffers@[b], f.buffers@[c]]
        0 <= b < f.buffers@.len() && 0 <= c < f.buffers@.len() && f.buffers@[b].alloc
            != f.buffers@[c].alloc implies allocation_ranges_disjoint(
        ws[of[f.buffers@[b].alloc as int] as int],
        ws[of[f.buffers@[c].alloc as int] as int],
    ) by {
        lemma_allocation_ranges_disjoint(f, hs, of, at, b, c);
    }
}

/// The homes of the plan's own allocations, by allocation: `ws[of[a]]`, and an empty one for an
/// allocation without a buffer.
spec fn own_allocation_ranges(f: FrameData, ws: Seq<AllocationRange>, of: Seq<usize>) -> Seq<
    AllocationRange,
> {
    Seq::new(
        f.allocs@.len(),
        |a: int|
            if exists|b: int| 0 <= b < f.buffers@.len() && (#[trigger] f.buffers@[b]).alloc == a {
                ws[of[a] as int]
            } else {
                AllocationRange {
                    device: f.allocs@[a].device,
                    first: 0,
                    size: 0,
                    kind: AllocationRangeKind::Memory,
                }
            },
    )
}

/// These homes share no byte.
proof fn lemma_own_ranges(f: FrameData, ws: Seq<AllocationRange>, of: Seq<usize>)
    requires
        allocation_ranges_ok(f, ws, of) && own_apart(f, ws, of),
    ensures
        ranges_apart(own_allocation_ranges(f, ws, of)),
{
    let own = own_allocation_ranges(f, ws, of);
    reveal(ranges_apart);
    assert forall|i: int| 0 <= i < own.len() implies (#[trigger] own[i]).first + own[i].size
        <= u64::MAX by {
        reveal(allocation_ranges_ok);
        assert(allocation_fits_range(f, ws, of, i));
    }
    assert forall|i: int, j: int| 0 <= i < j < own.len() implies allocation_ranges_disjoint(
        #[trigger] own[i],
        #[trigger] own[j],
    ) by {
        if (exists|b: int| 0 <= b < f.buffers@.len() && (#[trigger] f.buffers@[b]).alloc == i) && (
        exists|c: int| 0 <= c < f.buffers@.len() && (#[trigger] f.buffers@[c]).alloc == j) {
            let b = choose|b: int|
                0 <= b < f.buffers@.len() && (#[trigger] f.buffers@[b]).alloc == i;
            let c = choose|c: int|
                0 <= c < f.buffers@.len() && (#[trigger] f.buffers@[c]).alloc == j;
            reveal(own_apart);
            assert(f.buffers@[b].alloc != f.buffers@[c].alloc);
        }
    }
}

/// **The arguments fit the plan's frame**: they lie at homes, and those of the plan's own
/// allocations share no byte. This is not so for the session's whole list with the slots in place,
/// which has a slot twice: as itself and in place of its buffer's home.
proof fn lemma_own_args(
    d: Deployment,
    q: nat,
    f: FrameData,
    ws: Seq<AllocationRange>,
    of: Seq<usize>,
    args: Args,
)
    requires
        q < d.plans.len() && d.plans[q as int].frame == f.den(),
        allocation_ranges_ok(f, ws, of) && placed(f, ws, of, args) && own_apart(f, ws, of),
    ensures
        args_ok(d, q, args),
{
    let own = own_allocation_ranges(f, ws, of);
    let id = Seq::new(f.allocs@.len(), |a: int| a as usize);
    assert(f.allocs@.len() == f.allocs.len());
    assert(allocation_ranges_ok(f, own, id)) by {
        reveal(allocation_ranges_ok);
        assert forall|a: int| 0 <= a < id.len() implies #[trigger] allocation_fits_range(
            f,
            own,
            id,
            a,
        ) by {
            assert(allocation_fits_range(f, ws, of, a));
        }
    }
    lemma_own_ranges(f, ws, of);
    assert(placed(f, own, id, args)) by {
        reveal(placed);
        assert forall|b: int| 0 <= b < f.buffers@.len() implies #[trigger] buffer_placed(
            f,
            own,
            id,
            args,
            b,
        ) by {
            assert(buffer_placed(f, ws, of, args, b));
            reveal(buffer_placed);
            let a = f.buffers@[b].alloc as int;
            assert(own[a] == ws[of[a] as int]);
        }
    }
    lemma_placed_args(d, q, f, own, id, args);
}

/// The slots `at` of a record share no byte, and none shares one with the home of a buffer without
/// a slot. These are two clauses of `slots_give`.
#[verifier::opaque]
spec fn slots_apart_here(
    f: FrameData,
    hs: Seq<AllocationRange>,
    of: Seq<usize>,
    at: Seq<(int, AllocationRange)>,
) -> bool {
    &&& forall|i: int, j: int|
        0 <= i < j < at.len() ==> allocation_ranges_disjoint(#[trigger] at[i].1, #[trigger] at[j].1)
    &&& forall|j: int, b: int|
        0 <= j < at.len() && 0 <= b < f.buffers@.len() && (forall|i: int|
            0 <= i < at.len() ==> (#[trigger] at[i]).0 != b) ==> allocation_ranges_disjoint(
            hs[#[trigger] of[f.buffers@[b].alloc as int] as int],
            (#[trigger] at[j]).1,
        )
}

/// What the frame and the slots say about the homes: with the slots in place they fit the plan, the
/// final arguments lie at them, and those of the plan's own allocations share no byte.
proof fn lemma_frame_parts<B: Backend>(
    raw: DeploymentData,
    plan: int,
    homes: SessionAllocations,
    devs: Seq<B>,
    s: ((Seq<TransferSlots<B>>, Seq<TransferSlots<B>>), Seq<TransferSlots<B>>),
    frames: (InvocationFrame, InvocationFrame),
    at: Seq<(int, AllocationRange)>,
)
    requires
        0 <= plan < raw.plans@.len(),
        homes.fits(raw),
        placed(raw.plans@[plan].frame, homes.homes(), homes.of_plan(plan), frame_args(frames.0)),
        slots_give((raw, plan), devs, homes, s.0, s.1, frames, at),
    ensures
        ({
            let (f, hs, of) = (raw.plans@[plan].frame, homes.homes(), homes.of_plan(plan));
            let ws = with_slots(f, hs, of, at);
            &&& allocation_ranges_ok(f, ws, of) && placed(f, ws, of, frame_args(frames.1))
                && own_apart(f, ws, of)
        }),
{
    let f = raw.plans@[plan].frame;
    let (hs, of, args) = (homes.homes(), homes.of_plan(plan), frame_args(frames.0));
    homes.lemma_fits(raw, plan);
    reveal(slots_give);
    assert(slots_apart_here(f, hs, of, at)) by {
        reveal(slots_apart_here);
    }
    lemma_slots_home(f, hs, of, args, at);
    lemma_own_apart(f, hs, of, args, at);
}

/// **The arguments with which a record is submitted fit its plan**, including the slots
/// (`send::frames_fit`). The work list requires this before it is made.
pub(super) proof fn lemma_frames_fit<B: Backend, K: HostKernel<B>>()
    ensures
        frames_fit::<B, K>(),
{
    reveal(frames_fit);
    assert forall|
        p: PathView<B, K>,
        d: Deployment,
        a: GhostInvocationRequest,
        h: (SessionAllocations, HostAddresses),
        frames: (InvocationFrame, InvocationFrame),
        named: Seq<(u64, LiveHostSlice)>,
        slots: (Seq<TransferSlots<B>>, Seq<TransferSlots<B>>),
        at: Seq<(int, AllocationRange)>,
    | #[trigger]
        path_state(p, d) && 0 <= a.plan < p.opened.1.raw.plans@.len() && h.0.fits(p.opened.1.raw)
            && #[trigger] frame_gives(p.opened.1.raw, a, (p.homes, p.names), h, frames.0, named)
            && #[trigger] slots_give(
            (p.opened.1.raw, a.plan),
            p.sides.devices(),
            h.0,
            (p.free, slots.0),
            slots.1,
            frames,
            at,
        ) implies frame_fits(d, a.plan, frames.1) by {
        let raw = p.opened.1.raw;
        lemma_state(p, d);
        assert(raw.den() == d && readout_facts(raw)) by {
            reveal(opened_ok);
        }
        assert(placed(
            raw.plans@[a.plan].frame,
            h.0.homes(),
            h.0.of_plan(a.plan),
            frame_args(frames.0),
        )) by {
            reveal(frame_gives);
            reveal(framed);
        }
        lemma_frame_parts(
            raw,
            a.plan,
            h.0,
            p.sides.devices(),
            ((p.free, slots.0), slots.1),
            frames,
            at,
        );
        let (q, f, of, args) = (
            a.plan as nat,
            raw.plans@[a.plan].frame,
            h.0.of_plan(a.plan),
            frame_args(frames.1),
        );
        assert(q < d.plans.len() && d.plans[q as int].frame == f.den()) by {
            reveal(DeploymentData::den);
            lemma_plan_den(raw.plans@[a.plan]);
        }
        lemma_own_args(d, q, f, with_slots(f, h.0.homes(), of, at), of, args);
        lemma_unit_writes_apart(d, q, args);
        assert forall|x: ParamId| #[trigger]
            args.ints.contains_key(x) implies d.plans[a.plan].frame.params.contains_key(x) by {
            reveal(placed);
            reveal(params_fit);
            reveal(FrameData::den);
        }
        reveal(frame_fits);
    }
}

// ---------------------------------------------------------------- Controls: what the statement
// refuses
/// A record that was submitted only in part and still counts in `next` is refused.
proof fn lemma_half_counted_refused<B: Backend, K: HostKernel<B>>(d: Deployment, p: PathView<B, K>)
    requires
        p.lists.0.len() > 0 && p.next == p.lists.0.len(),
        p.lists.0.last().placed.len() < p.lists.0.last().ws.len(),
    ensures
        !lists_right(d, p.host, p.opened, p.sides, p.lists, p.next),
{
    reveal(lists_right);
    if lists_right(d, p.host, p.opened, p.sides, p.lists, p.next) {
        assert(sent_whole(p.lists.0, p.next - 1));
    }
}

/// A record with two buffers of different allocations over one byte, such as two slots at one
/// place, is refused.
proof fn lemma_shared_byte_refused(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    k: int,
    b: (BufferId, BufferId),
    a: Addr,
)
    requires
        0 <= k < l.len(),
        ({
            let f = d.plans[l[k].plan as int].frame;
            &&& f.buffers.contains_key(b.0) && f.buffers.contains_key(b.1) && f.buffers[b.0].alloc
                != f.buffers[b.1].alloc
            &&& buffer_bytes(l[k].args, f, b.0).contains(a) && buffer_bytes(
                l[k].args,
                f,
                b.1,
            ).contains(a)
        }),
    ensures
        !args_fit(d, l),
{
    reveal(args_fit);
    if args_fit(d, l) {
        assert(args_ok(d, l[k].plan, l[k].args));
    }
}

} // verus!
