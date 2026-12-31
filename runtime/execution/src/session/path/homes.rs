//! **`groups::record_ranges_right` holds again after `send_record`**
//! (`send::send_preserves_ranges`): after Ok, after a submission that failed part way, and after a
//! refusal before the runner. A wait or a read changes nothing that it reads (`lemma_homes_same`).
//!
//! No record changes the homes at startup, the homes of the plans' allocations, the pools or the
//! stores; names are only added. A record that reached the runner adds one entry to the places: the
//! session's homes with the record's slots put in (`record_ranges_ran`).
//!
//! `records_placed` holds since the frame was made from the session's homes, and a slot stands in
//! for the home of its buffer (`lemma_slots_home`). `ranges_from_open` holds since a home is the
//! one made at startup or a name, and a slot is a whole entry made at startup.
//! `names_unique_to_records` holds since the names of the record's own plan were made after those
//! of every record before it, and a slot lies below every name. `marked_ranges` holds since each
//! inbox and weight has a name, and no slot stands in for one (`slots_off_sources`).
#[cfg(verus_keep_ghost)]
use {
    crate::session::args_given::{
        home_at, range_from_open, ranges_from_open, in_host_list, lemma_device_home_made,
        lemma_home_since, lemma_slots_from_open, slots_from_list,
    },
    crate::session::homes::opened::{
        SessionAllocations, framed, host_row, names_grew, sources_named,
    },
    crate::session::homes::slots::{alone_first, args_with_slots, lemma_slots_home, slot_holds},
    crate::session::homes::{
        AllocationRange, allocation_fits_range, allocation_ranges_ok, is_source, placed,
    },
    crate::session::host_writes::placed::marks::{
        lemma_marked_grow, lemma_record_marked, slots_off_sources,
    },
    crate::session::host_writes::placed::{marked_ranges, record_marked},
    crate::session::host_writes::{SessionPlaces, records_placed},
    crate::session::inbox_log::{
        NameLog, lemma_names_grow, lemma_names_of_one_record, lemma_names_unused, lemma_slots_put,
        names_kept, slots_put,
    },
    crate::session::inbox_names::{allocation_ranges_below, named_between, names_log_ok},
    crate::session::kept_args::memory_of,
    crate::session::opened_ok::opened_ok,
    crate::session::path::groups::*,
    crate::session::path::lists::lemma_plans_sent,
    crate::session::path::send::{
        SubmittedInvocationStep, ask_right, frame_gives, record_ranges_ran, send_preserves_ranges,
        names_give, names_moved, placed_too, refused, sent_one, slots_give, sub_of,
        submitted_record_applied,
    },
    crate::session::path::view::PathView,
    crate::session::rules::host_homes::{names_of_one_record, own_names_apart},
    crate::session::session_run::lemma_records_are,
    coral_runtime_runner::runner::record::listed::owners::lemma_listed_number,
    coral_runtime_session_tables::ids::StoreShape,
    coral_plan_ir::data::DeploymentData,
    coral_plan_dataflow::kept_cache_writes::PagedCacheLayout,
    coral_runtime_plugin::plugin::backend::{Backend, HostKernel, frame_args},
    coral_runtime_plugin::plugin::host_sources::HostAddresses,
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::memory::Args,
    coral_spec::execution::run::written::{BodyValues, SubmittedInvocation, plans_run},
    coral_spec::execution::run::{Run, DeviceTrace},
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::lemma_written_shape;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One record more in a run
/// The run made from a list of records has a step for each record, with its plan and arguments.
pub(super) proof fn lemma_steps(d: Deployment, l: Seq<SubmittedInvocation>)
    requires
        plans_run(d, l),
    ensures
        run_with_records(d, l).invocations.len() == l.len(),
        forall|k: int|
            0 <= k < l.len() ==> (#[trigger] run_with_records(d, l).invocations[k]).plan
                == l[k].plan && run_with_records(d, l).invocations[k].args == l[k].args,
{
    lemma_written_shape(d, l, arbitrary::<DeviceTrace>(), arbitrary::<BodyValues>());
}

/// Run `after` with the places `q1` is `before` with `q0` and one record more. The earlier records
/// are unchanged.
#[verifier::opaque]
spec fn one_more(r0: Run, r1: Run, q0: SessionPlaces, q1: SessionPlaces) -> bool {
    &&& r1.invocations.len() == r0.invocations.len() + 1
    &&& q1.frames == q0.frames && q1.allocation_homes == q0.allocation_homes && q1.start == q0.start
    &&& forall|k: int|
        #![trigger r1.invocations[k]]
        #![trigger (q1.invocation_homes)(k)]
        0 <= k < r0.invocations.len() ==> r1.invocations[k].plan == r0.invocations[k].plan
            && r1.invocations[k].args == r0.invocations[k].args && (q1.invocation_homes)(k) == (
        q0.invocation_homes)(k)
}

/// Adding record `x` with the homes `hs` to the list gives `one_more`.
proof fn lemma_one_more(
    d: Deployment,
    l: Seq<SubmittedInvocation>,
    x: SubmittedInvocation,
    q: SessionPlaces,
    hs: Seq<AllocationRange>,
)
    requires
        plans_run(d, l),
        plans_run(d, l.push(x)),
    ensures
        ({
            let (r1, q1, n) = (
                run_with_records(d, l.push(x)),
                placed_too(q, l.len() as int, hs),
                l.len() as int,
            );
            &&& run_with_records(d, l).invocations.len() == n && one_more(
                run_with_records(d, l),
                r1,
                q,
                q1,
            )
            &&& r1.invocations[n].plan == x.plan && r1.invocations[n].args == x.args && (
            q1.invocation_homes)(n) == hs
        }),
{
    lemma_steps(d, l);
    lemma_steps(d, l.push(x));
    reveal(one_more);
    let l1 = l.push(x);
    assert(l1[l.len() as int] == x);
    assert forall|k: int| 0 <= k < l.len() implies l1[k] == l[k] by {}
}

/// `records_placed` for one record more, whose arguments lie over its homes.
proof fn lemma_placed_more(d: Deployment, r0: Run, r1: Run, q0: SessionPlaces, q1: SessionPlaces)
    requires
        records_placed(d, r0, q0),
        one_more(r0, r1, q0, q1),
        ({
            let n = r0.invocations.len() as int;
            let q = r1.invocations[n].plan as int;
            &&& q < q0.frames.len() && q0.frames[q].den() == d.plans[q].frame
            &&& placed(
                q0.frames[q],
                (q1.invocation_homes)(n),
                (q0.allocation_homes)(q),
                r1.invocations[n].args,
            ) && allocation_ranges_ok(
                q0.frames[q],
                (q1.invocation_homes)(n),
                (q0.allocation_homes)(q),
            )
        }),
    ensures
        records_placed(d, r1, q1),
{
    reveal(records_placed);
    reveal(one_more);
    assert forall|k: int| #![trigger r1.invocations[k]] 0 <= k < r1.invocations.len() implies {
        let q = r1.invocations[k].plan as int;
        &&& q < q1.frames.len() && q1.frames[q].den() == d.plans[q].frame
        &&& placed(
            q1.frames[q],
            (q1.invocation_homes)(k),
            (q1.allocation_homes)(q),
            r1.invocations[k].args,
        ) && allocation_ranges_ok(q1.frames[q], (q1.invocation_homes)(k), (q1.allocation_homes)(q))
    } by {
        if k < r0.invocations.len() {
            assert(r1.invocations[k].plan == r0.invocations[k].plan);
        }
    }
}

/// The homes `hs` of one record come from those at startup: what `ranges_from_open` says of one
/// record.
#[verifier::opaque]
spec fn all_from_open(
    raw: DeploymentData,
    made: Seq<AllocationRange>,
    hs: Seq<AllocationRange>,
    start: int,
) -> bool {
    hs.len() == made.len() && forall|i: int|
        0 <= i < made.len() ==> #[trigger] range_from_open(raw, made, made[i], hs[i], start)
}

/// `ranges_from_open` for one record more.
proof fn lemma_from_open_more(
    raw: DeploymentData,
    r0: Run,
    r1: Run,
    q0: SessionPlaces,
    q1: SessionPlaces,
    made: Seq<AllocationRange>,
)
    requires
        ranges_from_open(raw, r0, q0, made),
        one_more(r0, r1, q0, q1),
        all_from_open(raw, made, (q1.invocation_homes)(r0.invocations.len() as int), q0.start),
    ensures
        ranges_from_open(raw, r1, q1, made),
{
    reveal(ranges_from_open);
    reveal(one_more);
    reveal(all_from_open);
    assert forall|k: int|
        #![trigger (q1.invocation_homes)(k)]
        0 <= k < r1.invocations.len() implies (q1.invocation_homes)(k).len() == made.len()
        && forall|i: int|
        0 <= i < made.len() ==> #[trigger] range_from_open(
            raw,
            made,
            made[i],
            (q1.invocation_homes)(k)[i],
            q1.start,
        ) by {
        if k < r0.invocations.len() {
            assert((q1.invocation_homes)(k) == (q0.invocation_homes)(k));
        }
    }
}

/// `names_unique_to_records` for one record more. `made`: the record's homes before its slots were
/// put in. `log`: the names before the record's frame was made, and after it. The names of the
/// record's own plan are among the added ones.
proof fn lemma_apiece_more(
    r: (Run, Run),
    q: (SessionPlaces, SessionPlaces),
    log: (Seq<AllocationRange>, Seq<AllocationRange>),
    made: Seq<AllocationRange>,
    next: int,
)
    requires
        names_unique_to_records(r.0, q.0, log.0),
        one_more(r.0, r.1, q.0, q.1),
        log.0.is_prefix_of(log.1),
        names_log_ok(made, log.1, q.0.start, next),
        ({
            let at = (q.0.allocation_homes)(
                r.1.invocations[r.0.invocations.len() as int].plan as int,
            );
            &&& named_between(log.1, log.0.len() as int, log.1.len() as int, made, at, q.0.start)
            &&& forall|a: int| 0 <= a < at.len() ==> (#[trigger] at[a]) < made.len()
        }),
        slots_put(made, (q.1.invocation_homes)(r.0.invocations.len() as int), q.0.start),
    ensures
        names_unique_to_records(r.1, q.1, log.1),
{
    reveal(names_unique_to_records);
    reveal(one_more);
    let marks = choose|marks: Seq<int>| #[trigger]
        names_kept(r.0, q.0, NameLog { names: log.0, marks });
    let l = NameLog { names: log.0, marks };
    lemma_names_grow(r.0, q.0, l, r.1, q.1, log.1, made);
    assert(names_kept(r.1, q.1, NameLog { names: log.1, marks: marks.push(log.1.len() as int) }));
}

// ---------------------------------------------------------------- The homes of one record
/// What the steps before the runner say about the slots `at` of a record of plan `q`, over the
/// homes `h`. `args` are the frame's arguments before the slots are put in.
#[verifier::opaque]
spec fn taken_slots_valid(
    raw: DeploymentData,
    q: int,
    h: SessionAllocations,
    args: Args,
    at: Seq<(int, AllocationRange)>,
) -> bool {
    let f = raw.plans@[q].frame;
    &&& slots_from_list(raw, at, h.at_open()) && slots_off_sources(f, h.at_open(), h.of_plan(q), at)
    &&& forall|j: int| 0 <= j < at.len() ==> alone_first(f, #[trigger] at[j].0)
    &&& forall|i: int, j: int| 0 <= i < j < at.len() ==> #[trigger] at[i].0 != #[trigger] at[j].0
    &&& forall|j: int|
        0 <= j < at.len() ==> #[trigger] slot_holds(
            f,
            h.homes(),
            h.of_plan(q),
            args,
            at[j].0,
            at[j].1,
        )
}

/// The record's homes fit its plan, and its arguments with the slots' addresses lie over them.
proof fn lemma_ran_placed(
    raw: DeploymentData,
    q: int,
    h: SessionAllocations,
    args: Args,
    at: Seq<(int, AllocationRange)>,
)
    requires
        h.fits(raw),
        0 <= q < raw.plans@.len(),
        placed(raw.plans@[q].frame, h.homes(), h.of_plan(q), args),
        taken_slots_valid(raw, q, h, args, at),
    ensures
        allocation_ranges_ok(raw.plans@[q].frame, record_ranges_ran(raw, h, q, at), h.of_plan(q)),
        placed(
            raw.plans@[q].frame,
            record_ranges_ran(raw, h, q, at),
            h.of_plan(q),
            args_with_slots(args, at),
        ),
{
    h.lemma_fits(raw, q);
    reveal(taken_slots_valid);
    lemma_slots_home(raw.plans@[q].frame, h.homes(), h.of_plan(q), args, at);
}

/// Each of the record's homes is the one at startup, a name, or a slot, which is a whole entry made
/// at startup.
proof fn lemma_ran_from_open(
    raw: DeploymentData,
    q: int,
    h: SessionAllocations,
    args: Args,
    at: Seq<(int, AllocationRange)>,
)
    requires
        h.fits(raw),
        0 <= q < raw.plans@.len(),
        taken_slots_valid(raw, q, h, args, at),
    ensures
        all_from_open(raw, h.at_open(), record_ranges_ran(raw, h, q, at), h.first_name()),
{
    h.lemma_fits(raw, q);
    reveal(taken_slots_valid);
    lemma_home_since(raw, h.at_open(), h.homes(), h.first_name());
    lemma_slots_from_open(
        raw,
        h.at_open(),
        h.homes(),
        h.first_name(),
        raw.plans@[q].frame,
        h.of_plan(q),
        at,
    );
    reveal(all_from_open);
}

/// The slots do not replace the record's names, since each slot lies below every name.
proof fn lemma_ran_put(
    raw: DeploymentData,
    q: int,
    h: SessionAllocations,
    args: Args,
    at: Seq<(int, AllocationRange)>,
)
    requires
        h.fits(raw),
        0 <= q < raw.plans@.len(),
        taken_slots_valid(raw, q, h, args, at),
    ensures
        slots_put(h.homes(), record_ranges_ran(raw, h, q, at), h.first_name()),
        forall|a: int|
            0 <= a < h.of_plan(q).len() ==> (#[trigger] h.of_plan(q)[a]) < h.homes().len(),
{
    h.lemma_fits(raw, q);
    h.lemma_log(raw);
    reveal(taken_slots_valid);
    let (f, made, start) = (raw.plans@[q].frame, h.at_open(), h.first_name());
    assert forall|j: int| 0 <= j < at.len() implies (#[trigger] at[j]).1.first < start by {
        reveal(slots_from_list);
        reveal(in_host_list);
        reveal(allocation_ranges_below);
        let l = choose|l: int|
            0 <= l < made.len() && (#[trigger] at[j]).1 == #[trigger] made[l] && host_row(
                raw,
                made[l].device,
            );
        assert(made[l].first + made[l].size <= start - 1);
    }
    lemma_slots_put(f, h.homes(), h.of_plan(q), at, start);
    assert forall|a: int| 0 <= a < h.of_plan(q).len() implies (#[trigger] h.of_plan(q)[a])
        < h.homes().len() by {
        reveal(allocation_ranges_ok);
        assert(allocation_fits_range(f, h.homes(), h.of_plan(q), a));
    }
}

/// Each inbox and weight that the record's plan uses has a name.
proof fn lemma_ran_marked(
    raw: DeploymentData,
    q: int,
    h: SessionAllocations,
    args: Args,
    at: Seq<(int, AllocationRange)>,
    p: SessionPlaces,
)
    requires
        h.fits(raw),
        0 <= q < raw.plans@.len(),
        sources_named(h.homes(), h.of_plan(q), h.first_name()),
        taken_slots_valid(raw, q, h, args, at),
        p.start == h.first_name(),
    ensures
        record_marked(h.at_open(), p.start, record_ranges_ran(raw, h, q, at), h.of_plan(q)),
{
    h.lemma_fits(raw, q);
    reveal(taken_slots_valid);
    lemma_record_marked(raw, raw.plans@[q].frame, p, h.at_open(), h.homes(), h.of_plan(q), at);
}

// ---------------------------------------------------------------- The two cases
/// **Added names without a record**: every clause still holds. That is the state after a refusal
/// before the runner, and the first half of a record. `of`: the deployment, its plan data and its
/// load plan.
proof fn lemma_names_came(
    of: (Deployment, DeploymentData, int),
    h: ((SessionAllocations, HostAddresses), (SessionAllocations, HostAddresses)),
    q: SessionPlaces,
    records: Seq<SubmittedInvocation>,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
)
    requires
        record_ranges_right(of.0, of.1, of.2, h.0.0, q, records, pools),
        names_moved(of.1, h.0, h.1),
    ensures
        record_ranges_right(of.0, of.1, of.2, h.1.0, q, records, pools),
        h.1.0.at_open() == h.0.0.at_open() && h.1.0.first_name() == h.0.0.first_name(),
{
    let (d, raw, load) = of;
    reveal(names_moved);
    if h.1 != h.0 {
        let ld = choose|ld: bool| #[trigger] names_give(raw, ld, h.0, h.1);
        reveal(names_give);
        reveal(names_grew);
        reveal(record_ranges_right);
        h.1.0.lemma_log(raw);
        let (r, log) = (run_with_records(d, records), h.0.0.log());
        assert(names_unique_to_records(r, q, h.1.0.log())) by {
            reveal(names_unique_to_records);
            let marks = choose|marks: Seq<int>| #[trigger]
                names_kept(r, q, NameLog { names: log, marks });
            lemma_names_unused(r, q, NameLog { names: log, marks }, h.1.0.log());
            assert(names_kept(r, q, NameLog { names: h.1.0.log(), marks }));
        }
    }
}

/// The places have the frame of plan `n` and the homes of its allocations.
proof fn lemma_plan_places(raw: DeploymentData, q: SessionPlaces, h: SessionAllocations, n: int)
    requires
        h.fits(raw),
        memory_of(raw, q, h.allocation_ranges_of_plans()),
        0 <= n < raw.plans@.len(),
    ensures
        q.frames.len() == raw.plans@.len() && q.frames[n] == raw.plans@[n].frame,
        (q.allocation_homes)(n) == h.of_plan(n),
{
    h.lemma_fits(raw, n);
    reveal(memory_of);
    assert(q.frames[n] == raw.plans@[n].frame);
    assert((q.allocation_homes)(n) == h.allocation_ranges_of_plans()@[n]);
}

/// **One record more**, of plan `x.plan`. `rec`: its arguments before the slots, its slots, and the
/// log before its frame.
proof fn lemma_record_more(
    of: (Deployment, DeploymentData, int),
    h: SessionAllocations,
    q: SessionPlaces,
    l: Seq<SubmittedInvocation>,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
    x: SubmittedInvocation,
    rec: (Args, Seq<(int, AllocationRange)>, Seq<AllocationRange>),
)
    requires
        record_ranges_right(of.0, of.1, of.2, h, q, l, pools),
        of.1.den() == of.0,
        plans_run(of.0, l) && plans_run(of.0, l.push(x)),
        x.plan < of.1.plans@.len() && x.args == args_with_slots(rec.0, rec.1),
        placed(of.1.plans@[x.plan as int].frame, h.homes(), h.of_plan(x.plan as int), rec.0),
        sources_named(h.homes(), h.of_plan(x.plan as int), h.first_name()),
        taken_slots_valid(of.1, x.plan as int, h, rec.0, rec.1),
        names_unique_to_records(run_with_records(of.0, l), q, rec.2) && rec.2.is_prefix_of(h.log()),
        named_between(
            h.log(),
            rec.2.len() as int,
            h.log().len() as int,
            h.homes(),
            h.of_plan(x.plan as int),
            h.first_name(),
        ),
    ensures
        record_ranges_right(
            of.0,
            of.1,
            of.2,
            h,
            placed_too(q, l.len() as int, record_ranges_ran(of.1, h, x.plan as int, rec.1)),
            l.push(x),
            pools,
        ),
{
    let (d, raw, load) = of;
    let (n, made, (args, at, log)) = (x.plan as int, h.at_open(), rec);
    let hs = record_ranges_ran(raw, h, n, at);
    let q1 = placed_too(q, l.len() as int, hs);
    let (r0, r1) = (run_with_records(d, l), run_with_records(d, l.push(x)));
    reveal(record_ranges_right);
    lemma_one_more(d, l, x, q, hs);
    h.lemma_fits(raw, n);
    lemma_plan_places(raw, q, h, n);
    assert(q.frames[n].den() == d.plans[n].frame) by {
        reveal(DeploymentData::den);
        reveal(coral_plan_ir::data::PlanData::den);
    }
    lemma_ran_placed(raw, n, h, args, at);
    lemma_placed_more(d, r0, r1, q, q1);
    lemma_ran_from_open(raw, n, h, args, at);
    lemma_from_open_more(raw, r0, r1, q, q1, made);
    lemma_ran_put(raw, n, h, args, at);
    lemma_apiece_more((r0, r1), (q, q1), (log, h.log()), h.homes(), h.next_name());
    lemma_ran_marked(raw, n, h, args, at, q);
    assert(marked_ranges(r1, q1, made)) by {
        reveal(one_more);
        lemma_marked_grow(r0, q, r1, q1, made);
    }
    assert(memory_of(raw, q1, h.allocation_ranges_of_plans())) by {
        reveal(memory_of);
    }
}

/// What `submitted_record_applied` says about the fields that `record_ranges_right` reads.
proof fn lemma_out_parts<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
    ensures
        ({
            let (raw, n, x) = (
                p0.opened.1.raw,
                w.request.plan,
                sub_of(w.request, w.runner_call.record.frame),
            );
            let args = frame_args(w.framed.0);
            &&& p0.sides.live() && 0 <= n < raw.plans@.len() && x.plan == n && x.args
                == args_with_slots(args, w.slot_homes)
            &&& names_moved(raw, (p0.homes, p0.names), (p1.homes, p1.names))
            &&& placed(raw.plans@[n].frame, p1.homes.homes(), p1.homes.of_plan(n), args)
            &&& sources_named(p1.homes.homes(), p1.homes.of_plan(n), p1.homes.first_name())
            &&& taken_slots_valid(raw, n, p1.homes, args, w.slot_homes)
            &&& p0.homes.log().is_prefix_of(p1.homes.log())
            &&& named_between(
                p1.homes.log(),
                p0.homes.log().len() as int,
                p1.homes.log().len() as int,
                p1.homes.homes(),
                p1.homes.of_plan(n),
                p1.homes.first_name(),
            )
            &&& p1.placed == placed_too(
                p0.placed,
                p0.next as int,
                record_ranges_ran(raw, p1.homes, n, w.slot_homes),
            )
            &&& p1.lists.2 == p0.lists.2.push(x) && p1.opened == p0.opened && p1.pools == p0.pools
                && p1.stores == p0.stores
        }),
{
    reveal(submitted_record_applied);
    assert(p0.sides.live() && 0 <= w.request.plan < p0.opened.1.raw.plans@.len()) by {
        reveal(ask_right);
    }
    reveal(names_moved);
    reveal(names_give);
    reveal(names_grew);
    reveal(frame_gives);
    reveal(framed);
    reveal(slots_give);
    reveal(taken_slots_valid);
}

/// **`record_ranges_right` after a record that reached the runner**, after Ok and after Err: what
/// it ran with does not depend on how much of it was submitted.
proof fn lemma_out<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d),
        submitted_record_applied(p0, p1, d, w),
        plans_run(d, p1.lists.2),
    ensures
        record_ranges_right(
            d,
            p1.opened.1.raw,
            p1.opened.1.load_plan,
            p1.homes,
            p1.placed,
            p1.lists.2,
            (p1.pools, p1.stores),
        ),
{
    let (raw, load, l, pools) = (
        p0.opened.1.raw,
        p0.opened.1.load_plan,
        p0.lists.2,
        (p0.pools, p0.stores),
    );
    lemma_state(p0, d);
    lemma_out_parts(p0, p1, d, w);
    lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    assert(record_ranges_right(d, raw, load, p0.homes, p0.placed, l, pools)) by {
        reveal(path_state);
    }
    assert(names_unique_to_records(run_with_records(d, l), p0.placed, p0.homes.log())) by {
        reveal(record_ranges_right);
    }
    assert(raw.den() == d) by {
        reveal(opened_ok);
    }
    lemma_names_came(
        (d, raw, load),
        ((p0.homes, p0.names), (p1.homes, p1.names)),
        p0.placed,
        l,
        pools,
    );
    lemma_record_more(
        (d, raw, load),
        p1.homes,
        p0.placed,
        l,
        pools,
        sub_of(w.request, w.runner_call.record.frame),
        (frame_args(w.framed.0), w.slot_homes, p0.homes.log()),
    );
}

/// **`record_ranges_right` after a record that was refused before the runner**: names may have been
/// added, and no record has them.
proof fn lemma_refused<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d),
        refused(p0, p1),
    ensures
        record_ranges_right(
            d,
            p1.opened.1.raw,
            p1.opened.1.load_plan,
            p1.homes,
            p1.placed,
            p1.lists.2,
            (p1.pools, p1.stores),
        ),
{
    reveal(refused);
    reveal(path_state);
    lemma_names_came(
        (d, p0.opened.1.raw, p0.opened.1.load_plan),
        ((p0.homes, p0.names), (p1.homes, p1.names)),
        p0.placed,
        p0.lists.2,
        (p0.pools, p0.stores),
    );
}

/// **`record_ranges_right` holds after `send_record`.**
pub(super) proof fn lemma_send_preserves_ranges<B: Backend, K: HostKernel<B>>()
    ensures
        send_preserves_ranges::<B, K>(),
{
    reveal(send_preserves_ranges);
    assert forall|
        p0: PathView<B, K>,
        p1: PathView<B, K>,
        d: Deployment,
        w: Option<SubmittedInvocationStep<B, K>>,
    |
        path_state(p0, d) && #[trigger] sent_one(p0, p1, d, w) implies record_ranges_right(
        d,
        p1.opened.1.raw,
        p1.opened.1.load_plan,
        p1.homes,
        p1.placed,
        p1.lists.2,
        (p1.pools, p1.stores),
    ) by {
        lemma_plans_sent(p0, p1, d, w);
        reveal(sent_one);
        match w {
            Some(w) => lemma_out(p0, p1, d, w),
            None => lemma_refused(p0, p1, d),
        }
    }
}

/// **A call that submits nothing and names nothing keeps `record_ranges_right`**: `wait_oldest` and
/// `read_outbox`.
pub(super) proof fn lemma_homes_same<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d),
        p1.opened == p0.opened && p1.homes == p0.homes && p1.placed == p0.placed && p1.lists.2
            == p0.lists.2,
        p1.pools == p0.pools && p1.stores == p0.stores,
    ensures
        record_ranges_right(
            d,
            p1.opened.1.raw,
            p1.opened.1.load_plan,
            p1.homes,
            p1.placed,
            p1.lists.2,
            (p1.pools, p1.stores),
        ),
{
    reveal(path_state);
}

/// **No two records of the path share a name**, in any run of it.
pub proof fn lemma_records_names_apart<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
)
    requires
        path_state(p, d),
        is_run_of_path(p, d, r),
    ensures
        names_of_one_record(r, p.placed),
{
    let (l, q) = (p.lists.2, p.placed);
    let r0 = run_with_records(d, l);
    lemma_state(p, d);
    lemma_steps(d, l);
    assert(names_of_one_record(r0, q)) by {
        reveal(path_state);
        reveal(record_ranges_right);
        reveal(names_unique_to_records);
        let marks = choose|marks: Seq<int>| #[trigger]
            names_kept(r0, q, NameLog { names: p.homes.log(), marks });
        lemma_names_of_one_record(d, r0, q, NameLog { names: p.homes.log(), marks });
    }
    reveal(is_run_of_path);
    lemma_records_are(l, r);
    reveal(names_of_one_record);
    assert forall|k: int, k2: int, a: int, a2: int|
        #![trigger home_at(q, k, r.invocations[k].plan as int, a), home_at(q, k2, r.invocations[k2].plan as int, a2)]
        0 <= k < r.invocations.len() && 0 <= k2 < r.invocations.len() && k != k2 && 0 <= a
            < q.frames[r.invocations[k].plan as int].allocs@.len() && 0 <= a2
            < q.frames[r.invocations[k2].plan as int].allocs@.len() && q.start <= home_at(
            q,
            k,
            r.invocations[k].plan as int,
            a,
        ).first && q.start <= home_at(
            q,
            k2,
            r.invocations[k2].plan as int,
            a2,
        ).first implies own_names_apart(
        home_at(q, k, r.invocations[k].plan as int, a),
        home_at(q, k2, r.invocations[k2].plan as int, a2),
    ) by {
        assert(l[k].plan == r.invocations[k].plan && l[k2].plan == r.invocations[k2].plan);
        assert(r0.invocations[k].plan == l[k].plan && r0.invocations[k2].plan == l[k2].plan);
    }
}

// ---------------------------------------------------------------- Controls: what the statement
// refuses
/// Control: a record is refused if a slot stands in for one of its inboxes or weights, so that this
/// has no name of its own.
proof fn lemma_slot_for_source_refused(
    of: (Deployment, DeploymentData, int),
    h: SessionAllocations,
    q: SessionPlaces,
    l: Seq<SubmittedInvocation>,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
    k: int,
    a: int,
)
    requires
        plans_run(of.0, l),
        0 <= k < l.len() && 0 <= a < (q.allocation_homes)(l[k].plan as int).len(),
        (q.allocation_homes)(l[k].plan as int)[a] < h.at_open().len() && is_source(
            h.at_open()[(q.allocation_homes)(l[k].plan as int)[a] as int],
        ),
        home_at(q, k, l[k].plan as int, a).first < q.start,
    ensures
        !record_ranges_right(of.0, of.1, of.2, h, q, l, pools),
{
    let (d, raw, load) = of;
    reveal(record_ranges_right);
    lemma_steps(d, l);
    if record_ranges_right(d, raw, load, h, q, l, pools) {
        reveal(marked_ranges);
        reveal(record_marked);
        let at = (q.allocation_homes)(run_with_records(d, l).invocations[k].plan as int);
        assert(record_marked(h.at_open(), q.start, (q.invocation_homes)(k), at));
        assert(at[a] < h.at_open().len());
    }
}

/// Control: a record is refused if it ran with a GPU buffer's home anywhere but where it was made
/// at startup.
proof fn lemma_moved_home_refused(
    of: (Deployment, DeploymentData, int),
    h: SessionAllocations,
    q: SessionPlaces,
    l: Seq<SubmittedInvocation>,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
    k: int,
    i: int,
)
    requires
        plans_run(of.0, l),
        0 <= k < l.len() && 0 <= i < (q.invocation_homes)(k).len() && i < h.at_open().len(),
        !host_row(of.1, (q.invocation_homes)(k)[i].device) && (q.invocation_homes)(k)[i]
            != h.at_open()[i],
    ensures
        !record_ranges_right(of.0, of.1, of.2, h, q, l, pools),
{
    let (d, raw, load) = of;
    reveal(record_ranges_right);
    lemma_steps(d, l);
    if record_ranges_right(d, raw, load, h, q, l, pools) {
        lemma_device_home_made(raw, run_with_records(d, l), q, h.at_open(), k, i);
    }
}

/// Control: two records are refused if their plans use one name, as if the second had been given no
/// name of its own.
proof fn lemma_name_twice_refused(
    of: (Deployment, DeploymentData, int),
    h: SessionAllocations,
    q: SessionPlaces,
    l: Seq<SubmittedInvocation>,
    pools: (Seq<(PagedCacheLayout, int)>, (Seq<StoreShape>, Seq<int>)),
    k: (int, int),
    a: (int, int),
)
    requires
        plans_run(of.0, l),
        0 <= k.0 < l.len() && 0 <= k.1 < l.len() && k.0 != k.1,
        0 <= a.0 < q.frames[l[k.0].plan as int].allocs@.len() && 0 <= a.1
            < q.frames[l[k.1].plan as int].allocs@.len(),
        home_at(q, k.0, l[k.0].plan as int, a.0) == home_at(q, k.1, l[k.1].plan as int, a.1),
        q.start <= home_at(q, k.0, l[k.0].plan as int, a.0).first && home_at(
            q,
            k.0,
            l[k.0].plan as int,
            a.0,
        ).size > 0,
    ensures
        !record_ranges_right(of.0, of.1, of.2, h, q, l, pools),
{
    let (d, raw, load) = of;
    lemma_steps(d, l);
    if record_ranges_right(d, raw, load, h, q, l, pools) {
        let r = run_with_records(d, l);
        reveal(record_ranges_right);
        reveal(names_unique_to_records);
        let marks = choose|marks: Seq<int>| #[trigger]
            names_kept(r, q, NameLog { names: h.log(), marks });
        lemma_names_of_one_record(d, r, q, NameLog { names: h.log(), marks });
        reveal(names_of_one_record);
        assert(own_names_apart(
            home_at(q, k.0, r.invocations[k.0].plan as int, a.0),
            home_at(q, k.1, r.invocations[k.1].plan as int, a.1),
        ));
    }
}

} // verus!
