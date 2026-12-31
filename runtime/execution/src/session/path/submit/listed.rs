//! **What the records of one submission add to the path**, record by record: to the lists
//! (`submission_listed_below`, which also holds after a record that failed halfway) and, while the
//! path is live, to the submissions in flight (`submission_in_flight_below`).
#[cfg(verus_keep_ghost)]
use {
    super::counts::*,
    super::{bytes_given, has_buffer, run_parts, StepSubmissionInvocations},
    crate::session::control::inbox_given::{
        block_cut, gives_block, gives_part, inbox_given, lemma_block_given, part_taken,
    },
    crate::session::control::record_works::first_given,
    crate::session::homes::fixed::bases_in_order,
    crate::session::homes::opened::{framed, given_named, names_grew, AllocationSourceBytes},
    crate::session::homes::slots::args_with_slots,
    crate::session::homes::AllocationRange,
    crate::session::path::calls::{no_step_record_keys, path_later, record_given},
    crate::session::path::each_table::{lemma_tables_same, lemma_tables_trans, tables_later},
    crate::session::opened_ok::lemma_copies_plan,
    crate::session::path::groups::*,
    crate::session::path::outs::{before_it, is_copy, steps_in_flight},
    crate::session::path::send::*,
    crate::session::path::slots::counts::lemma_moved,
    crate::session::path::view::PathView,
    coral_runtime_table_checks::staged_facts::device_table::TableRun,
    coral_runtime_table_checks::staged_facts::record_check::{
        parts_apart, parts_cover, parts_inside, InboxPart,
    },
    coral_runtime_table_checks::staged_facts::table_open::{run_ints, UpdatePlan},
    coral_runtime_runner::runner::record::between::{
        handles_match_deployment, runs_on, grew, lemma_record_tickets, lemma_grew_facts,
        lemma_grew_quiet, lemma_grew_trans, lemma_is_readback_ticket, lemma_runs_on,
        lemma_ticket_here, lemma_units_ran, listed_events,
    },
    coral_runtime_runner::runner::record::kept::InvocationSubmission,
    coral_runtime_runner::runner::record::occurrence,
    coral_runtime_runner::runner::sides::Sides,
    coral_plan_analysis::args::ints_den,
    coral_runtime_plugin::plugin::backend::{
        frame_args, same_handle, Backend, DevRange, HostKernel,
    },
    coral_runtime_plugin::plugin::host_sources::LiveHostSlice,
    coral_spec::execution::plan_verifier::Deployment,
    coral_spec::execution::memory::Args,
    coral_spec::execution::run::SessionId,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What a submission asks of each
// record
/// `a` asks for run `i` by the update plan `u`: at the run's own rows, with the run's bytes in the
/// inbox of each copy.
#[verifier::opaque]
pub open(in crate::session::path) spec fn asks_run(
    u: UpdatePlan,
    g: StepSubmissionInvocations,
    i: int,
    a: GhostInvocationRequest,
) -> bool {
    let run = g.runs[i];
    &&& run.spec_row_count() == u.rows && run.spec_bytes().len() <= usize::MAX
    &&& a.plan == u.plan && a.ints == run_ints(u, g.width_at(i), run.spec_first_row()) && a.steps
        == no_step_record_keys() && !a.is_load && a.starts_submission == (i == 0)
    &&& a.block == (run_parts(u, run), run.spec_bytes()) && bytes_given(
        a.given,
        u,
        run.spec_bytes(),
        u.copies@.len() as int,
    )
}

/// `a` asks for the token record.
#[verifier::opaque]
pub open(in crate::session::path) spec fn requests_token_record(
    g: StepSubmissionInvocations,
    a: GhostInvocationRequest,
) -> bool {
    &&& a.plan == g.plan && a.ints == g.ints && a.steps == g.steps && !a.is_load
        && a.starts_submission == (g.runs.len() == 0) && a.block == g.block
    &&& block_cut(a.given, g.block.0, g.block.1) && parts_apart(g.block.0) && parts_inside(
        g.block.0,
        g.block.1.len() as int,
    )
}

/// `a` asks for record `i` of the submission, a run or the token record. `update`: the update plans
/// of the run's table.
#[verifier::opaque]
pub open(in crate::session::path) spec fn asks(
    update: Seq<UpdatePlan>,
    g: StepSubmissionInvocations,
    i: int,
    a: GhostInvocationRequest,
) -> bool {
    if i < g.runs.len() {
        exists|x: int| 0 <= x < update.len() && asks_run(#[trigger] update[x], g, i, a)
    } else {
        requests_token_record(g, a)
    }
}

/// Parts that cover a block lie inside it.
pub(in crate::session::path) proof fn lemma_cover_inside(parts: Seq<InboxPart>, n: int)
    requires
        parts_cover(parts, n),
    ensures
        parts_inside(parts, n),
{
    reveal(parts_cover);
    reveal(parts_inside);
    assert forall|i: int| 0 <= i < parts.len() implies (#[trigger] parts[i]).start <= parts[i].end
        <= n by {
        lemma_ends_grow(parts, i, parts.len() - 1);
    }
}

/// A later part does not end before an earlier one.
proof fn lemma_ends_grow(parts: Seq<InboxPart>, i: int, j: int)
    requires
        parts_cover(parts, parts.last().end as int),
        0 <= i <= j < parts.len(),
    ensures
        parts[i].end <= parts[j].end,
    decreases j - i,
{
    reveal(parts_cover);
    if i < j {
        lemma_ends_grow(parts, i, j - 1);
        assert(parts[j - 1].end == parts[j].start && parts[j].start <= parts[j].end);
    }
}

// ---------------------------------------------------------------- One record, in terms of the
// calls
/// `path_later` after one call of `send_record`.
pub(in crate::session::path) proof fn lemma_sent_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: Option<SubmittedInvocationStep<B, K>>,
)
    requires
        path_state(p0, d),
        sent_one(p0, p1, d, w),
    ensures
        path_later(p0, p1),
{
    reveal(sent_one);
    match w {
        Some(y) => lemma_path_later_after_submitted_record(p0, p1, d, y),
        None => lemma_refused_later(p0, p1, d),
    }
}

/// `path_later` after a record that reached the runner.
proof fn lemma_path_later_after_submitted_record<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        path_state(p0, d),
        submitted_record_applied(p0, p1, d, w),
    ensures
        path_later(p0, p1),
{
    let l = p0.lists;
    lemma_state(p0, d);
    lemma_ran_grew(p0, p1, d, w);
    assert(names_moved(p0.opened.1.raw, (p0.homes, p0.names), (p1.homes, p1.names))) by {
        reveal(submitted_record_applied);
        reveal(names_moved);
    }
    lemma_moved_names(p0, p1, d);
    assert(grew(p0.sides, p1.sides) && p0.sides.live()) by {
        reveal(submitted_record_applied);
        reveal(runner_said);
        reveal(ask_right);
    }
    lemma_grew_facts(p0.sides, p1.sides);
    assert(sent_same(p0, p1) && p1.lists == (
        l.0.push(w.runner_call.record),
        l.1,
        l.2.push(sub_of(w.request, w.runner_call.record.frame)),
    ) && p0.next <= p1.next && p1.placed == placed_too(
        p0.placed,
        p0.next as int,
        record_ranges_ran(p0.opened.1.raw, p1.homes, w.request.plan, w.slot_homes),
    )) by {
        reveal(submitted_record_applied);
    }
    assert(l.0.is_prefix_of(p1.lists.0) && l.2.is_prefix_of(p1.lists.2));
    assert(p1.finished_at_submission == p0.finished_at_submission.push(p0.finished_records)) by {
        reveal(submitted_record_applied);
    }
    crate::session::path::ends::lemma_handed_one(p0.finished_at_submission, p0.finished_records);
    lemma_tables_same(p0.tables);
    reveal(path_later);
}

/// `path_later` after a record that was refused before the runner.
proof fn lemma_refused_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d),
        refused(p0, p1),
    ensures
        path_later(p0, p1),
{
    lemma_state(p0, d);
    reveal(refused);
    lemma_moved_names(p0, p1, d);
    lemma_quiet_grew(p0.sides, p1.sides, d);
    crate::session::path::ends::lemma_handed_one(p0.finished_at_submission, p0.finished_records);
    lemma_tables_same(p0.tables);
    reveal(path_later);
}

/// What each host ran only grows with a record, even one that failed halfway.
proof fn lemma_ran_grew<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p0, p1, d, w),
    ensures
        forall|j: int|
            0 <= j < p0.sides.hosts().len() ==> (#[trigger] p0.sides.hosts()[j]).ran().is_prefix_of(
                p1.sides.hosts()[j].ran(),
            ),
{
    reveal(submitted_record_applied);
    reveal(runner_said);
    reveal(placed_said);
    lemma_units_ran::<B, K>(
        w.runner_call.host,
        w.runner_call.sides,
        w.runner_call.record,
        w.runner_call.placed_count,
    );
}

/// What giving names leaves unchanged in the homes and the names, and that their logs only grow.
proof fn lemma_moved_names<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
)
    requires
        path_state(p0, d),
        names_moved(p0.opened.1.raw, (p0.homes, p0.names), (p1.homes, p1.names)),
    ensures
        p1.homes.at_open() == p0.homes.at_open() && p1.homes.allocation_ranges_of_plans()
            == p0.homes.allocation_ranges_of_plans(),
        p0.homes.log().is_prefix_of(p1.homes.log()) && p0.names.names().is_prefix_of(
            p1.names.names(),
        ),
        p0.names.loaded() ==> p1.names.loaded(),
        p1.names.start() == p0.names.start(),
{
    assert(p0.homes.follows(p0.names)) by {
        reveal(path_state);
        reveal(names_right);
    }
    p0.homes.lemma_follows(p0.names);
    reveal(names_moved);
    reveal(names_give);
    reveal(names_grew);
    if p1.homes.follows(p1.names) {
        p1.homes.lemma_follows(p1.names);
    }
}

/// `grew` holds for sides whose handles and hosts are unchanged, even if the session ended.
proof fn lemma_quiet_grew<B: Backend>(s0: Sides<B>, s1: Sides<B>, d: Deployment)
    requires
        runs_on(s0, d) && handles_match_deployment(s0.devices()),
        s0.inv() && s1.inv() && s1.devices() == s0.devices() && s1.hosts() == s0.hosts(),
        s1.arena() == s0.arena() && s1.sid() == s0.sid(),
    ensures
        grew(s0, s1),
{
    lemma_runs_on(s0, d);
    reveal(same_handle);
    lemma_grew_quiet(s0, s1, 0);
}

/// `path_later` is transitive.
pub(in crate::session::path) proof fn lemma_later_more<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    p2: PathView<B, K>,
)
    requires
        path_later(p0, p1) && path_later(p1, p2),
    ensures
        path_later(p0, p2),
{
    reveal(path_later);
    crate::session::path::ends::lemma_handed_trans(
        p0.finished_at_submission,
        p1.finished_at_submission,
        p2.finished_at_submission,
        (p0.finished_records, p1.finished_records),
    );
    lemma_tables_trans(p0.tables, p1.tables, p2.tables);
    lemma_grew_trans(p0.sides, p1.sides, p2.sides);
    lemma_grew_facts(p0.sides, p1.sides);
    assert forall|j: int| 0 <= j < p0.sides.hosts().len() implies (
    #[trigger] p0.sides.hosts()[j]).ran().is_prefix_of(p2.sides.hosts()[j].ran()) by {
        assert(p1.sides.hosts()[j].ran().is_prefix_of(p2.sides.hosts()[j].ran()));
    }
    assert forall|k: int| 0 <= k < p0.lists.0.len() implies #[trigger] (p2.placed.invocation_homes)(
        k,
    ) == (p0.placed.invocation_homes)(k) by {
        assert((p1.placed.invocation_homes)(k) == (p0.placed.invocation_homes)(k));
    }
}

/// The frame of a submitted record: its integers are those asked for, and it has one base for each
/// buffer of the plan. Its host units read the block if the bytes given contain it.
pub(in crate::session::path) proof fn lemma_submitted_frame_as_asked<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
) -> (h: (Seq<AllocationRange>, Seq<usize>, (SessionId, Seq<(DevRange, Seq<u8>)>)))
    requires
        submitted_record_applied(p0, p1, d, w),
    ensures
        frame_args(w.runner_call.record.frame).ints == ints_den(w.request.ints),
        bases_in_order(p0.opened.1.raw.plans@[w.request.plan].frame, w.runner_call.record.frame),
        given_named(
            p0.opened.1.raw.plans@[w.request.plan].frame,
            h.0,
            h.1,
            h.2,
            w.request.given,
            w.framed.1,
        ),
        gives_block(w.framed.1, w.request.block.0, w.request.block.1) ==> inbox_given(
            w.runner_call.record.frame,
            w.runner_call.record.ws,
            w.request.block.0,
            w.request.block.1,
        ),
{
    reveal(submitted_record_applied);
    let raw = p0.opened.1.raw;
    assert(frame_args(w.framed.0).ints == ints_den(w.request.ints)) by {
        reveal(frame_gives);
        reveal(framed);
    }
    assert(frame_args(w.runner_call.record.frame) == args_with_slots(
        frame_args(w.framed.0),
        w.slot_homes,
    ) && bases_in_order(raw.plans@[w.request.plan].frame, w.runner_call.record.frame)) by {
        reveal(slots_give);
    }
    lemma_slots_ints(frame_args(w.framed.0), w.slot_homes);
    reveal(works_give);
    reveal(frame_gives);
    (p1.homes.homes(), p1.homes.of_plan(w.request.plan), (p0.names.sid(), p1.names.names()))
}

/// Putting slots into the arguments changes no integer.
proof fn lemma_slots_ints(args: Args, at: Seq<(int, AllocationRange)>)
    ensures
        args_with_slots(args, at).ints == args.ints,
    decreases at.len(),
{
    if at.len() > 0 {
        lemma_slots_ints(args, at.drop_last());
    }
}

// ---------------------------------------------------------------- A run
/// **The bytes given for a run are its block**, for every copy, even if two copies share an inbox.
proof fn lemma_run_block(
    given: Seq<(u64, AllocationSourceBytes)>,
    named: Seq<(u64, LiveHostSlice)>,
    u: UpdatePlan,
    run: TableRun,
)
    requires
        bytes_given(given, u, run.spec_bytes(), u.copies@.len() as int),
        run.spec_bytes().len() <= usize::MAX,
        named.len() == given.len(),
        forall|n: int|
            0 <= n < named.len() ==> (#[trigger] named[n]).0 == given[n].0 && named[n].1@
                == given[n].1@,
    ensures
        gives_block(named, run_parts(u, run), run.spec_bytes()),
{
    let (parts, block) = (run_parts(u, run), run.spec_bytes());
    reveal(gives_block);
    reveal(bytes_given);
    reveal(has_buffer);
    assert forall|c: int| 0 <= c < parts.len() implies gives_part(
        named,
        #[trigger] parts[c],
        block,
    ) by {
        reveal(gives_part);
        let b = u.copies@[c].inbox.0;
        let n = choose|n: int| 0 <= n < given.len() && (#[trigger] given[n]).0 == b;
        assert(named[n].0 == b && named[n].1@ == block);
        assert(first_given(named, b, n)) by {
            reveal(first_given);
            assert forall|j: int| 0 <= j < n implies (#[trigger] named[j]).0 != b by {
                assert(given[j].0 != given[n].0);
            }
        }
        assert(block.subrange(0, block.len() as int) =~= block);
        assert(parts[c].buffer.0 == b);
    }
}

/// **Run `i` was sent as asked by the record that `w.a` asked for** (`run_sent_by_plan`).
proof fn lemma_run_submitted_as_asked<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
    u: UpdatePlan,
    g: StepSubmissionInvocations,
    i: int,
)
    requires
        submitted_record_applied(p0, p1, d, w),
        asks_run(u, g, i, w.request),
    ensures
        run_sent_by_plan(u, g.width_at(i), g.runs[i], w.runner_call.record, w.request.plan as nat),
{
    let (run, x) = (g.runs[i], w.runner_call.record);
    let h = lemma_submitted_frame_as_asked(p0, p1, d, w);
    reveal(asks_run);
    assert(w.framed.1.len() == w.request.given.len() && forall|n: int|
        0 <= n < w.framed.1.len() ==> (#[trigger] w.framed.1[n]).0 == w.request.given[n].0
            && w.framed.1[n].1@ == w.request.given[n].1@) by {
        reveal(given_named);
    }
    lemma_run_block(w.request.given, w.framed.1, u, run);
    reveal(run_sent_by_plan);
    assert forall|c: int| 0 <= c < u.copies@.len() implies bytes_taken(
        x.frame,
        x.ws,
        (#[trigger] u.copies@[c]).inbox,
        run.spec_bytes(),
    ) by {
        let p = run_parts(u, run)[c];
        assert(part_taken(x.frame, x.ws, p, run.spec_bytes())) by {
            reveal(inbox_given);
        }
        reveal(bytes_taken);
        assert(p.buffer == u.copies@[c].inbox && p.start == 0 && p.end == run.spec_bytes().len());
    }
}

// ---------------------------------------------------------------- The lists
/// Record `i` of the submission is a run of a table. One of the table's own update plans sent the
/// run's bytes, as far as the record got, and the record runs no step.
#[verifier::opaque]
pub open(in crate::session::path) spec fn run_listed<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    g: StepSubmissionInvocations,
    i: int,
) -> bool {
    let (x, s) = (p.lists.0[g.first_record + i], p.lists.2[g.first_record + i]);
    &&& run_sent(p0.update@[g.table_at(i)], g.width_at(i), g.runs[i], x, s.plan)
    &&& s.steps == no_step_record_keys().steps && s.names == no_step_record_keys().names
    &&& s.plan < p0.opened.0.spec_plans().len()
        && p0.opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind() is Update
}

/// **The first `m` records of the submission are on the list**, the last one possibly sent only in
/// part, and nothing else that a caller reads has changed. This holds after an error too.
#[verifier::opaque]
pub open(in crate::session::path) spec fn submission_listed_below<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    g: StepSubmissionInvocations,
    m: int,
) -> bool {
    let u = g.runs.len();
    &&& path_later(p0, p) && 0 <= m <= u + 1 && p0.lists.0.len() == g.first_record
        && p0.lists.2.len() == g.first_record
    &&& p.lists.0.len() == g.first_record + m && p.lists.2.len() == g.first_record + m
    &&& p.lists.1 == p0.lists.1 && p.landed == p0.landed && p.finished_records
        == p0.finished_records && p.tables == p0.tables
    &&& forall|i: int| 0 <= i < m && i < u ==> #[trigger] run_listed(p0, p, g, i)
    &&& m == u + 1 ==> g.first_record + u < u64::MAX && record_given(
        p,
        g.first_record + u,
        g.plan,
        g.ints,
        g.steps,
        g.block,
    )
}

/// `submission_listed_below` before the first record.
pub(in crate::session::path) proof fn lemma_listed_none<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    g: StepSubmissionInvocations,
)
    requires
        path_state(p, d) && g.first_record == p.lists.0.len(),
    ensures
        submission_listed_below(p, p, g, 0),
        p.lists.2.len() == p.lists.0.len(),
{
    lemma_state(p, d);
    coral_runtime_runner::runner::record::listed::owners::lemma_listed_number(
        p.host,
        p.sides,
        p.lists,
        d,
    );
    crate::session::path::calls::lemma_later_same(p);
    reveal(submission_listed_below);
}

/// A run that update plan `n` sent was sent by one of the update plans.
proof fn lemma_sent_by(
    update: Seq<UpdatePlan>,
    n: int,
    run: (int, TableRun),
    x: InvocationSubmission,
    plan: nat,
)
    requires
        0 <= n < update.len() && run_sent_by_plan(update[n], run.0, run.1, x, plan),
    ensures
        run_sent(update, run.0, run.1, x, plan),
{
    reveal(run_sent);
}

/// What record `i` adds to the lists: a run, sent by an update plan of its table, or the token
/// record as it was given.
proof fn lemma_new_listed<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    q: PathView<B, K>,
    d: Deployment,
    g: StepSubmissionInvocations,
    i: int,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submission_listed_below(p0, p, g, i) && path_state(p, d) && p.next == g.first_record + i,
        submitted_record_applied(p, q, d, w),
        asks(p0.update@[g.table_at(i)], g, i, w.request) && 0 <= i <= g.runs.len() && lists_fit(g)
            && g.shapes == p0.shapes(),
    ensures
        q.lists == (
            p.lists.0.push(w.runner_call.record),
            p.lists.1,
            p.lists.2.push(sub_of(w.request, w.runner_call.record.frame)),
        ),
        i < g.runs.len() ==> run_listed(p0, q, g, i),
        i == g.runs.len() ==> g.first_record + i < u64::MAX && record_given(
            q,
            g.first_record + i,
            g.plan,
            g.ints,
            g.steps,
            g.block,
        ),
{
    lemma_state(p, d);
    let (x, s) = (w.runner_call.record, sub_of(w.request, w.runner_call.record.frame));
    assert(q.lists == (p.lists.0.push(x), p.lists.1, p.lists.2.push(s)) && x.k == p.next && p.next
        < u64::MAX && p.lists.0.len() == g.first_record + i && p.lists.2.len() == g.first_record + i
        && 0 <= w.request.plan < p.opened.1.raw.plans@.len() && p.update == p0.update && p.opened
        == p0.opened && q.opened == p.opened) by {
        reveal(submitted_record_applied);
        reveal(ask_right);
        reveal(submission_listed_below);
        reveal(path_later);
    }
    assert(q.lists.0[g.first_record + i] == x && q.lists.2[g.first_record + i] == s);
    reveal(asks);
    if i < g.runs.len() {
        let t = g.table_at(i);
        let us = p0.update@[t];
        let n = choose|n: int| 0 <= n < us.len() && asks_run(#[trigger] us[n], g, i, w.request);
        let u = us[n];
        lemma_run_here(g, i);
        assert(0 <= t < p.tables.len()) by {
            assert(p0.shapes().len() == p0.tables.len());
            reveal(submission_listed_below);
            reveal(path_later);
            reveal(tables_later);
        }
        lemma_state_table(p, d, t);
        lemma_run_submitted_as_asked(p, q, d, w, u, g, i);
        reveal(asks_run);
        reveal(run_listed);
        assert(p0.opened.0.spec_plans().len() == p0.opened.1.raw.plans@.len()) by {
            reveal(crate::session::opened_ok::opened_ok);
        }
        assert(p.update@[t][n] == u && s.plan == u.plan && s.steps == no_step_record_keys().steps
            && s.names == no_step_record_keys().names);
        assert(p.opened.0.spec_plans()[p.update@[t][n].plan as int].spec_plan_invocation_kind() is Update)
            by {
            reveal(update_plans_have_kind);
        }
        lemma_sent_by(us, n, (g.width_at(i), g.runs[i]), x, s.plan);
    } else {
        let h = lemma_submitted_frame_as_asked(p, q, d, w);
        reveal(requests_token_record);
        lemma_block_given(
            p.opened.1.raw.plans@[w.request.plan].frame,
            h,
            w.request.given,
            w.framed.1,
            g.block.0,
            g.block.1,
        );
        reveal(record_given);
    }
}

/// **One more record of the submission**, after `Ok` and after `Err`: it is on the list if it
/// reached the runner.
pub(in crate::session::path) proof fn lemma_listed_more<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    q: PathView<B, K>,
    d: Deployment,
    g: StepSubmissionInvocations,
    i: int,
    w: Option<SubmittedInvocationStep<B, K>>,
)
    requires
        submission_listed_below(p0, p, g, i) && path_state(p, d) && path_state(q, d) && p.next
            == g.first_record + i,
        sent_one(p, q, d, w),
        w matches Some(y) ==> asks(p0.update@[g.table_at(i)], g, i, y.request),
        0 <= i <= g.runs.len() && lists_fit(g) && g.shapes == p0.shapes(),
    ensures
        submission_listed_below(
            p0,
            q,
            g,
            if w is Some {
                i + 1
            } else {
                i
            },
        ),
{
    lemma_sent_later(p, q, d, w);
    assert(path_later(p0, p)) by {
        reveal(submission_listed_below);
    }
    lemma_later_more(p0, p, q);
    reveal(sent_one);
    match w {
        Some(y) => {
            lemma_new_listed(p0, p, q, d, g, i, y);
            assert(q.landed == p.landed && q.finished_records == p.finished_records && q.tables
                == p.tables) by {
                reveal(submitted_record_applied);
            }
            assert forall|j: int| 0 <= j < i + 1 && j < g.runs.len() implies #[trigger] run_listed(
                p0,
                q,
                g,
                j,
            ) by {
                if j < i {
                    assert(run_listed(p0, p, g, j) && p.lists.0.len() == g.first_record + i
                        && p.lists.2.len() == g.first_record + i && 0 <= g.first_record) by {
                        reveal(submission_listed_below);
                    }
                    reveal(run_listed);
                }
            }
            reveal(submission_listed_below);
        },
        None => {
            reveal(refused);
            assert forall|j: int| 0 <= j < i && j < g.runs.len() implies #[trigger] run_listed(
                p0,
                q,
                g,
                j,
            ) by {
                assert(run_listed(p0, p, g, j)) by {
                    reveal(submission_listed_below);
                }
                reveal(run_listed);
            }
            reveal(submission_listed_below);
        },
    }
}

// ---------------------------------------------------------------- What is on its way
/// **The first `i` records were submitted whole and the path is live.** They are one submission,
/// the last one in flight. Until the token record is submitted, their tickets hold no more slots
/// than those runs take.
#[verifier::opaque]
pub open(in crate::session::path) spec fn submission_in_flight_below<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    g: StepSubmissionInvocations,
    i: int,
) -> bool {
    let u = g.runs.len();
    &&& p0.sides.live() && p.sides.live() && p0.next == g.first_record && 1 <= g.first_record
        && p.next == g.first_record + i && 0 <= i <= u + 1
    &&& if i == 0 {
        p.in_flight == p0.in_flight
    } else {
        &&& p.in_flight.len() == p0.in_flight.len() + 1 && p.in_flight.drop_last() == p0.in_flight
            && p.in_flight.last().last == g.first_record + i - 1
        &&& i <= u ==> tickets_within_run_slots(
            p.sides.devices().len() as int,
            p.in_flight.last().tickets_by_record@,
            g,
            i,
        )
    }
}

/// The ticket of every readback of a record is on one of the GPUs.
proof fn lemma_tickets_on<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    q: PathView<B, K>,
    d: Deployment,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submitted_record_applied(p, q, d, w),
        w.runner_call.tickets is Some,
    ensures
        q.sides.devices().len() == p.sides.devices().len(),
        forall|j: int|
            0 <= j < w.runner_call.tickets->Some_0.1.reads@.len() ==> (
            #[trigger] w.runner_call.tickets->Some_0.1.reads@[j]).0 < p.sides.devices().len(),
{
    let (f, x) = (w.runner_call.tickets->Some_0.1, w.runner_call.record);
    reveal(submitted_record_applied);
    reveal(runner_said);
    reveal(whole_said);
    lemma_grew_facts(p.sides, q.sides);
    lemma_record_tickets(q.sides, x.k, x.ws, f);
    assert forall|j: int| 0 <= j < f.reads@.len() implies (#[trigger] f.reads@[j]).0
        < p.sides.devices().len() by {
        let i = listed_events(x.ws, true, x.ws.len() as int)[j] as int;
        lemma_is_readback_ticket(
            q.sides,
            f.reads@[j],
            occurrence(x.k, x.ws[i]),
            x.ws[i].work->Read_dst,
        );
        lemma_ticket_here(q.sides, f.reads@[j], occurrence(x.k, x.ws[i]), true);
    }
}

/// **`submission_in_flight_below` with one more record in flight.**
pub(in crate::session::path) proof fn lemma_submission_in_flight_extended<
    B: Backend,
    K: HostKernel<B>,
>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    q: PathView<B, K>,
    d: Deployment,
    g: StepSubmissionInvocations,
    i: int,
    w: SubmittedInvocationStep<B, K>,
)
    requires
        submission_in_flight_below(p0, p, g, i) && 0 <= i <= g.runs.len(),
        submitted_record_applied(p, q, d, w) && q.sides.live() && q.next == p.next + 1,
        asks(p0.update@[g.table_at(i)], g, i, w.request),
        lists_fit(g) && plans_light(p.opened.1.raw, p0.update, g.shapes),
    ensures
        submission_in_flight_below(p0, q, g, i + 1),
{
    let (k, u) = (p.next, g.runs.len());
    reveal(submission_in_flight_below);
    assert(w.runner_call.tickets is Some && in_flight_extended(
        p.in_flight,
        q.in_flight,
        w.request.starts_submission,
        k,
        w.runner_call.tickets->Some_0.1,
    )) by {
        reveal(submitted_record_applied);
        reveal(runner_said);
    }
    let f = w.runner_call.tickets->Some_0.1;
    assert(w.request.starts_submission == (i == 0)) by {
        reveal(asks);
        reveal(asks_run);
        reveal(requests_token_record);
    }
    reveal(in_flight_extended);
    let fs = joins_flying(p.in_flight, w.request.starts_submission);
    assert(q.in_flight.last().tickets_by_record@ =~= fs.push(f));
    assert(q.in_flight.drop_last() == p0.in_flight);
    if i < u {
        reveal(asks);
        let us = p0.update@[g.table_at(i)];
        let n = choose|n: int| 0 <= n < us.len() && asks_run(#[trigger] us[n], g, i, w.request);
        let v = us[n];
        lemma_run_here(g, i);
        assert(update_within_run_slots(p.opened.1.raw, v, g.width_at(i))) by {
            reveal(plans_light);
            assert(v == p0.update@[g.table_at(i)][n]);
        }
        lemma_tickets_on(p, q, d, w);
        lemma_moved(p, q, d, w);
        assert(w.request.plan == v.plan && g.runs[i].spec_row_count() == v.rows) by {
            reveal(asks_run);
        }
        if i == 0 {
            lemma_light_start::<B>(p.sides.devices().len() as int, g);
        }
        lemma_light_more(p.opened.1.raw, v, p.sides.devices(), fs, f, g, i);
    }
}

/// **`send_record` may be called for record `i`.**
pub(in crate::session::path) proof fn lemma_ask_next<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p: PathView<B, K>,
    d: Deployment,
    g: StepSubmissionInvocations,
    i: int,
    a: GhostInvocationRequest,
)
    requires
        submission_in_flight_below(p0, p, g, i) && 0 <= i <= g.runs.len(),
        path_state(p, d) && path_later(p0, p),
        // A copy is a submission of its own, beside any number of steps in flight.
        if is_copy(p0, g.plan) {
            g.runs.len() == 0
        } else {
            steps_in_flight(p0.in_flight) < p0.depth
        },
        asks(p0.update@[g.table_at(i)], g, i, a),
        0 <= g.plan < p.opened.1.raw.plans@.len() && g.plan != p.opened.1.load_plan,
        lists_fit(g) && g.shapes == p.shapes() && plans_light(p.opened.1.raw, p0.update, g.shapes),
    ensures
        ask_right(p, d, a),
{
    let (raw, load, u) = (p.opened.1.raw, p.opened.1.load_plan, g.runs.len());
    let of = (raw, load, p.shapes());
    lemma_state(p, d);
    assert(p.update == p0.update && p.depth == p0.depth) by {
        reveal(path_later);
    }
    assert(p.opened == p0.opened) by {
        reveal(path_later);
    }
    assert(before_it(p.in_flight, i == 0) == p0.in_flight) by {
        reveal(submission_in_flight_below);
    }
    assert(p.sides.live() && p.next >= 1 && (i == 0 ==> p.in_flight == p0.in_flight) && (i > 0
        ==> p.in_flight.len() > 0 && tickets_within_run_slots(
        p.sides.devices().len() as int,
        p.in_flight.last().tickets_by_record@,
        g,
        i,
    ))) by {
        reveal(submission_in_flight_below);
    }
    if i == 0 {
        lemma_light_start::<B>(p.sides.devices().len() as int, g);
    }
    if i > 0 {
        reveal(tickets_within_run_slots);
    }
    reveal(asks);
    if i < u {
        let t = g.table_at(i);
        let us = p0.update@[t];
        let n = choose|n: int| 0 <= n < us.len() && asks_run(#[trigger] us[n], g, i, a);
        let v = us[n];
        lemma_run_here(g, i);
        assert(p.shapes().len() == p.tables.len());
        assert(update_within_run_slots(p.opened.1.raw, v, g.width_at(i))) by {
            reveal(plans_light);
            assert(v == p0.update@[t][n]);
        }
        assert(a.plan == v.plan && g.runs[i].spec_row_count() == v.rows && !a.is_load
            && a.starts_submission == (i == 0)) by {
            reveal(asks_run);
        }
        lemma_update_plan(p, d, t, n);
        lemma_room_run(of, p.sides.devices(), p.in_flight, v, g, i);
        reveal(ask_right);
    } else {
        assert(a.plan == g.plan && !a.is_load && a.starts_submission == (u == 0)) by {
            reveal(requests_token_record);
        }
        if !is_copy(p, g.plan) {
            lemma_copies_plan::<B, K>(p.opened.0, p.opened.1, p.host.0, g.plan);
            lemma_room_token(of, p.sides.devices(), p.in_flight, g);
        }
        reveal(ask_right);
    }
}

/// An update plan is one of the plans, and neither the load plan nor a plan that copies, since it
/// was opened as another kind.
proof fn lemma_update_plan<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    t: int,
    n: int,
)
    requires
        path_state(p, d),
        0 <= t < p.tables.len() && 0 <= n < p.update@[t].len(),
    ensures
        p.update@[t][n].plan < p.opened.1.raw.plans@.len() && p.update@[t][n].plan
            != p.opened.1.load_plan,
        !is_copy(p, p.update@[t][n].plan as int),
{
    lemma_state(p, d);
    lemma_state_table(p, d, t);
    let (raw, load, us) = (p.opened.1.raw, p.opened.1.load_plan, p.update@[t]);
    assert(us[n].plan < raw.plans@.len()) by {
        reveal(coral_runtime_table_checks::staged_facts::table_open::table_opened);
        reveal(coral_runtime_table_checks::staged_facts::table_open::updates_opened);
        reveal(coral_runtime_table_checks::staged_facts::table_open::update_opened);
    }
    let q = us[n].plan as int;
    assert(p.opened.0.spec_plans()[q].spec_plan_invocation_kind() is Update) by {
        reveal(update_plans_have_kind);
    }
    reveal(crate::session::opened_ok::opened_ok);
    reveal(crate::session::opened_ok::keys_opened);
    reveal(crate::session::opened_plans::kinds_opened);
}

} // verus!
