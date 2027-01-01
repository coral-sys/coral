//! **The channel of a block table on a GPU** (`lemma_runs_channel`): what the walk over the GPU's
//! log rests on (`runs_logged`), and the walk itself. `submitted` shows `runs_logged` from a
//! submission of the session. The parent module says what the runs' patches leave
//! (`lemma_runs_content`).
//!
//! Each run of a table was sent by a record of an update plan, whose upload on this GPU staged it
//! at its place: that entry sends the run's patch (`lemma_item_is_run`). Every other entry after
//! the first patch leaves the table as it is (`lemma_entry_rests`). The reasons: a token record's
//! plan writes no table, this GPU has one upload of each update record, and an upload of another
//! table writes that table's own buffer (`lemma_other_upload`).
//!
//! Nothing here asks that a record ended: it is read off the log, the lists and the plans.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::super::clauses::*;
use super::super::super::steps::run::*;
use super::super::super::steps::submit::*;
use super::super::super::*;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::staged_copy::{moves, staged_copy};
#[cfg(verus_keep_ghost)]
use super::super::launches::from_host;
#[cfg(verus_keep_ghost)]
use super::super::slot_fills::lemma_same_range;
#[cfg(verus_keep_ghost)]
use super::super::uploads_sent::{
    entry_sent, inbox_has, lemma_run_placed, lemma_update_plan, lemma_upload_sent, lemma_raw_plans,
    run_on_list, upload_of,
};
use super::TableRuns;
#[cfg(verus_keep_ghost)]
use super::{
    copies_ask_none, lemma_run_bytes, lemma_runs_content, lemma_upload_off_host, patches_of,
    runs_ordered, table_read, updates_chained, writes_off_host,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::channel::{
    channel, content, lemma_rest, lemma_send, lemma_start, sent, Patch, StagedRegion,
};
#[cfg(verus_keep_ghost)]
use super::super::table_plans::{
    lemma_copy_of, lemma_no_update_leaves, lemma_other_leaves, lemma_plans_apart,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{
    built, built_item, copy_right, has_item, writes_all,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{
    lemma_planned_alone, lemma_planned_at, runs_subs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::kept::{entry_word_buffer, kept_allocation_ranges_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::kept_args::{
    lemma_entry_word_kept, lemma_entry_word_read, lemma_read_buffer, memory_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{
    kinds_opened_to, lemma_kinds_lines, names_recorded,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::items::record_kind;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_later_parts, lemma_note_run, lemma_notes_below, lemma_notes_kept, lemma_part_given,
    lemma_run_opened, lemma_submit_listed, lemma_unit_left, lemma_update_next, lemma_words_sent,
    taken_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{build_gives, path_later};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::kept_args::lemma_entry_word_alone;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::all_runs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::{
    ahead, lemma_ahead_ends, lemma_run_from, lemma_table_later, lemma_two_copies,
    lemma_update_given, updates_given,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{
    lemma_path, lemma_run_inside, lemma_state, lemma_state_table, path_holds, path_state,
    runs_given, table_kept,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::opened_ok;
use coral_collections::ragged::Ragged;
use coral_runtime_execution::session::path::view::{PathTables, PathView};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::lemma_steps_shape;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::table_sent::{lemma_run_call, lemma_run_range};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::weights_sourced::loads_first;
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::last_stager::{leaves, lemma_part_there, lemma_stored_by, stages};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::{entry_stores, log_left};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::record_pos::record_pos;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::block_table::words_below;
use coral_runtime_table_checks::staged_facts::device_table::{TableRun, TableUpdate};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::{
    buffer_holds_words, holds_words, run_right, update_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::exit_lens::device_of;
use coral_runtime_table_checks::staged_facts::record_group::{
    CheckedStepInvocations, CheckedStep, StepTableUpdate,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::{step_checked, table_checked};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::const_len::{const_len, lemma_const_bytes};
use coral_plan_verifier::staged_copy::StagedCopy;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::{
    contract_at, run_copy, from_peer, rows_of, run_ints, table_opened, update_opened,
    updates_opened, uploads_listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_words::is_table;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::logs::{
    lemma_logs_ordered, lemma_sides_in_order, logs_in_order,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{
    entries_placed, lemma_logged_entry, lemma_logged_replay, lemma_submission_logged,
    submissions_logged,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    all_but_last_placed, lemma_listed_entries, lemma_listed_logged, lemma_log_of_owners, listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::replayed::{lemma_replay_lists, lemma_replay_lists_on};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::{
    order::two_queues::off_step_stream, record::on_queue::lemma_off_step_stream_item,
};
use coral_runtime_runner::runner::record::{Doing, LogOwner};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    captures_of, entry_matches_event, events_in_order, lemma_item_parts, log_of, occurrence,
    owner_id, owner_in, run_of_record,
};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::plan::lemma_copy_planned;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::peer_writes::lemma_peer_one_event;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::{copies_ok, lemma_copy_one_launch, lemma_upload_den, upload_in};
use coral_plan_ir::data::{DeploymentData, FrameData, PlanData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::host_static::entry_words_off_host;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::{kept_stated, same_buffer};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::only_upload::never_written;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use coral_runtime_runner::runner::sides::Sides;
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{frame_args, staged_mem};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::copy_peers_host;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::staged_tables::only_upload_writes;
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_strictly_positive;
use vstd::prelude::*;

pub(super) mod submitted;
pub(super) mod gpu_logged;

verus! {

// ---------------------------------------------------------------- What a listed record and its
// plan give
/// The table's buffer, as the core numbers it.
spec fn id_of(b: BufferIx) -> BufferId {
    BufferId(b.0 as nat)
}

/// A listed record is one of the run, with its plan's shape, and its arguments fit the plan.
proof fn lemma_record_args<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_holds(p, d, r) && 0 <= q < p.lists.0.len(),
    ensures
        q < r.invocations.len() && r.invocations[q].plan < d.plans.len() && invocation_shape_ok(
            d,
            r.invocations[q],
        ) && args_ok(d, r.invocations[q].plan, r.invocations[q].args),
        forall|u: int|
            0 <= u < r.invocations[q].units.len() ==> (
            #[trigger] r.invocations[q].units[u]).events.len() == contract_of(
                d,
                r.invocations[q].plan,
                u,
            ).events.len(),
        p.lists.2[q].plan == r.invocations[q].plan && built::<B, K>(
            d,
            r,
            p.sides,
            p.host,
            q as nat,
            p.lists.0[q].ws,
        ) && p.lists.0[q].k == q,
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    lemma_steps_shape(d, r);
    assert(runs_subs(r, p.lists.2)) by {
        reveal(runs_subs);
    }
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, p.lists, q);
    reveal(built);
}

/// The lists and the run have the same records, and every record but the last placed all its
/// events.
proof fn lemma_lists_len<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_holds(p, d, r),
    ensures
        p.lists.0.len() == p.lists.2.len() && p.lists.0.len() == r.invocations.len(),
        forall|q: int|
            0 <= q && q + 1 < p.lists.0.len() ==> (#[trigger] p.lists.0[q]).placed.len()
                == p.lists.0[q].ws.len(),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    reveal(listed);
    reveal(all_but_last_placed);
}

/// What verified startup found of the path's table `ti`, apart from the other clauses of its state.
proof fn lemma_table_state<B: Backend, K: HostKernel<B>>(ti: int, p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d) && 0 <= ti < p.tables.len(),
    ensures
        table_opened(
            p.opened.1.raw,
            p.update@[ti],
            p.opened.1.load_plan as usize,
            Some(p.tables[ti].shape),
        ),
{
    lemma_state_table(p, d, ti);
}

/// **What verified startup found of copy `on.1` of update plan `on.0`.**
proof fn lemma_plan_copy<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    on: (int, int),
)
    requires
        path_state(p, d) && p.opened.1.raw.den() == d && 0 <= ti < p.tables.len(),
        0 <= on.0 < p.update@[ti].len() && 0 <= on.1 < p.update@[ti][on.0].copies@.len(),
    ensures
        ({
            let (raw, u, size) = (p.opened.1.raw, p.update@[ti][on.0], p.tables[ti].shape);
            let (c, f, v) = (u.copies@[on.1], raw.plans@[u.plan as int].frame, u.plan as int);
            let k = contract_at(raw, v, c.upload as int);
            &&& update_opened(raw, u, size.0, size.1) && uploads_listed(raw, v, u.copies@) && u.plan
                < raw.plans@.len()
            &&& 0 < size.1 * u.rows && c.upload < raw.plans@[v].units@.len()
            &&& upload_in(raw.devices@, f, k) && k.events@.len() == 1
                && k.events@[0].launches@.len() == 1
            &&& only_upload_writes(d, u.plan as nat, c.upload as int, 0, id_of(c.dst))
            &&& const_len(f, c.slot.0 as int, 4 * (size.1 * u.rows)) && const_len(
                f,
                c.dst.0 as int,
                4 * (size.1 * size.0),
            )
        }),
{
    let (raw, u, size) = (p.opened.1.raw, p.update@[ti][on.0], p.tables[ti].shape);
    lemma_table_state(ti, p, d);
    assert(update_opened(raw, p.update@[ti][on.0], size.0, size.1)) by {
        reveal(table_opened);
        reveal(updates_opened);
    }
    assert(0 < size.1 && 0 < u.rows && u.plan < raw.plans@.len() && uploads_listed(
        raw,
        u.plan as int,
        u.copies@,
    ) && run_copy(
        raw,
        u.plan as int,
        u.copies@[on.1],
        u.first,
        4 * (size.1 * u.rows),
        4 * (size.1 * size.0),
    )) by {
        reveal(update_opened);
    }
    lemma_mul_strictly_positive(size.1, u.rows as int);
    reveal(run_copy);
    reveal(staged_copy);
    reveal(moves);
}

/// The position of GPU `g` among the devices, whose log is that GPU's.
proof fn lemma_gpu_row<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    g: DeviceId,
) -> (j: usize)
    requires
        path_holds(p, d, r) && r.logs.contains_key(g) && !is_host(d.devices, g),
    ensures
        j < p.sides.devices().len() && p.sides.devices()[j as int].view().device == g,
        owner_in(p.sides, LogOwner::Device(j)) && log_of(p.sides, LogOwner::Device(j)) == r.logs[g]
            && owner_id(p.sides, LogOwner::Device(j)) == g,
{
    let s = p.sides;
    lemma_path(p, d, r);
    assert(s.inv() && forall|j: int|
        0 <= j < s.hosts().len() ==> is_host(d.devices, (#[trigger] s.hosts()[j]).host())) by {
        lemma_state(p, d);
    }
    reveal(Sides::logs_are);
    lemma_log_of_owners(s);
    s.lemma_owners_fit();
    let i = choose|i: int|
        0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == g;
    assert(owner_in(s, LogOwner::Device(i as usize)));
    i as usize
}

// ---------------------------------------------------------------- The entries of a GPU's log
/// Entry `ent` of the log of GPU `g` is the own entry of list item `qi`.
#[verifier::opaque]
spec fn own_entry<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    g: DeviceId,
    qi: (int, int),
    ent: Submission,
) -> bool {
    let x = p.lists.0[qi.0];
    &&& ent is Op && 0 <= qi.1 < x.placed.len()
    &&& exists|held: (Seq<ISet<Know>>, Seq<ISet<Know>>)| #[trigger]
        entry_matches_event(
            p.host,
            (qi.0 as nat, x.frame, x.ws),
            qi.1,
            (p.sides.sid(), g, p.sides.uses_copy_stream()),
            ent,
            held,
            x.left,
        )
}

/// **Each occurrence on a GPU's log is an item of a listed record**, for that GPU's log. An `Op` is
/// the item's own entry; a replay holds launches.
proof fn lemma_logged_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    e: EventRef,
) -> (qi: (int, int))
    requires
        path_holds(p, d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len() && !is_host(d.devices, at.0),
        entry_has(r.logs[at.0][at.1], e),
    ensures
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].ws.len(),
        ({
            let (w, ent) = (p.lists.0[qi.0].ws[qi.1], r.logs[at.0][at.1]);
            &&& e.step == qi.0 && e.unit == w.unit && e.local == w.local && e == occurrence(
                qi.0 as nat,
                w,
            ) && owner_id(p.sides, w.owner) == at.0
            &&& (ent is Op && own_entry(p, at.0, qi, ent)) || (ent is Replay && w.work is Launch)
        }),
{
    let (s, l, n) = (p.sides, p.lists, at.1);
    let j = lemma_gpu_row(p, d, r, at.0);
    let owner = LogOwner::Device(j);
    lemma_path(p, d, r);
    assert(entries_placed(p.host, s, l.0, l.1) && forall|q: int|
        0 <= q < l.0.len() ==> (#[trigger] l.0[q]).k == q && events_in_order(l.0[q].k, l.0[q].ws))
        by {
        lemma_state(p, d);
        lemma_listed_number(p.host, s, l, d);
        lemma_listed_entries(p.host, s, l, d);
    }
    let ent = r.logs[at.0][n];
    if ent is Replay {
        let (q, i) = lemma_logged_replay(p.host, s, l.0, l.1, owner, n);
        let rec = (l.0[q].k, l.0[q].frame, l.0[q].ws);
        let (first, run) = lemma_replay_lists(
            rec,
            i,
            at.0,
            ent,
            captures_of(s, owner),
            l.0[q].held,
        );
        let j2 = choose|j2: int|
            0 <= j2 < ent->Replay_launches.len() && (#[trigger] ent->Replay_launches[j2]).0 == e;
        assert(0 <= j2 < ent->Replay_launches.len() && ent->Replay_launches[j2].0 == e) by {
            reveal(entry_has);
        }
        let x = lemma_replay_lists_on(rec, first, run, at.0, ent, j2);
        lemma_item_parts(s, rec.0, rec.2[x]);
        assert(0 <= x < rec.2.len() && rec.2[x].owner == rec.2[i].owner && rec.2[x].work is Launch)
            by {
            reveal(run_of_record);
            assert(run[x - first] == run[x - first] && run[i - first] == run[i - first]);
            let (a, b) = (run[x - first].ix, run[i - first].ix);
            assert(rec.2[first + (x - first)].owner == rec.2[first].owner);
            assert(rec.2[first + (i - first)].owner == rec.2[first].owner);
        }
        (q, x)
    } else {
        lemma_logged_entry(p.host, s, l.0, l.1, owner, n);
        assert(ent is Op) by {
            reveal(entry_has);
        }
        let (q, i) = choose|q: int, i: int|
            #![trigger l.0[q].placed[i]]
            0 <= q < l.0.len() && 0 <= i < l.0[q].placed.len() && i < l.0[q].held.len() && i
                < l.0[q].ws.len() && l.0[q].placed[i] == (owner, n as nat) && l.0[q].ws[i].owner
                == owner && entry_matches_event(
                p.host,
                (l.0[q].k, l.0[q].frame, l.0[q].ws),
                i,
                (s.sid(), owner_id(s, owner), s.uses_copy_stream()),
                ent,
                l.0[q].held[i],
                l.0[q].left,
            );
        lemma_item_parts(s, l.0[q].k, l.0[q].ws[i]);
        assert(e == occurrence(l.0[q].k, l.0[q].ws[i])) by {
            reveal(entry_matches_event);
            reveal(entry_has);
        }
        reveal(own_entry);
        (q, i)
    }
}

/// **What an item's own entry staged**, at the item's destination: for an upload what its fill
/// left, for a copy out of a host cache slot what the slot had. Another item staged nothing.
proof fn lemma_own_staged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    g: DeviceId,
    qi: (int, int),
    ent: Submission,
)
    requires
        own_entry(p, g, qi, ent),
    ensures
        ({
            let (x, w) = (p.lists.0[qi.0], p.lists.0[qi.0].ws[qi.1]);
            &&& ent is Op && 0 <= qi.1 < x.placed.len()
            &&& ent->Op_staged is Some ==> from_host(w.work)
                || w.work is Host
            // An upload of the record's own block is on the steps' queue.
            &&& w.work is Upload ==> !off_step_stream(ent)
            &&& w.work matches Doing::RestoreCopy { dst, .. } ==> ent->Op_staged == Some(
                staged_mem(dst, x.left.get(qi.1)),
            )
            &&& w.work matches Doing::Upload { dst, fill } ==> {
                &&& fill < x.ws.len() && x.ws[fill as int].work is Host && x.left.get(
                    fill as int,
                ).len() == dst.len()
                &&& ent->Op_staged == Some(staged_mem(dst, x.left.get(fill as int)))
            }
        }),
{
    reveal(own_entry);
    let x = p.lists.0[qi.0];
    let held = choose|held: (Seq<ISet<Know>>, Seq<ISet<Know>>)| #[trigger]
        entry_matches_event(
            p.host,
            (qi.0 as nat, x.frame, x.ws),
            qi.1,
            (p.sides.sid(), g, p.sides.uses_copy_stream()),
            ent,
            held,
            x.left,
        );
    assert(entry_matches_event(
        p.host,
        (qi.0 as nat, x.frame, x.ws),
        qi.1,
        (p.sides.sid(), g, p.sides.uses_copy_stream()),
        ent,
        held,
        x.left,
    ));
    reveal(entry_matches_event);
    lemma_off_step_stream_item(p.sides.uses_copy_stream(), x.ws[qi.1].work, ent);
}

/// The event of an item is one of the plan and has a part on the item's device. It is an upload
/// exactly if the item copies from the host, and such a copy writes its destination.
proof fn lemma_item_event<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
)
    requires
        path_holds(p, d, r),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].ws.len(),
    ensures
        ({
            let (w, st) = (p.lists.0[qi.0].ws[qi.1], r.invocations[qi.0]);
            let e = occurrence(qi.0 as nat, w);
            &&& e.step == qi.0 && e.unit == w.unit && e.local == w.local
            &&& plan_event(d, st.plan, w.unit as int, w.local as int) && parts(d, r, e).contains(
                owner_id(p.sides, w.owner),
            )
            &&& is_upload(d, r, e) == from_host(w.work)
            &&& w.work matches Doing::RestoreCopy { dst, .. } ==> writes_all(
                event_of(d, r, e),
                st.args,
                dst,
            )
            &&& w.work matches Doing::Upload { dst, fill } ==> writes_all(
                event_of(d, r, e),
                st.args,
                dst,
            ) && copy_right::<B>(
                event_of(d, r, e).launches,
                owner_id(p.sides, w.owner),
                st.args,
                p.lists.0[qi.0].ws[fill as int].work->Host_dst,
                dst,
            )
        }),
{
    let (q, i) = qi;
    let w = p.lists.0[q].ws[i];
    lemma_record_args(p, d, r, q);
    lemma_item_parts(p.sides, q as nat, w);
    assert(built_item::<B, K>(d, r, p.sides, p.host, q as nat, p.lists.0[q].ws, i)) by {
        reveal(built);
    }
    reveal(built_item);
}

/// **A byte that an entry of a GPU's log staged is one that its event writes**, at any memory, and
/// the event is an upload.
proof fn lemma_staged_writes<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    x: Addr,
)
    requires
        path_holds(p, d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len() && !is_host(d.devices, at.0),
        stages(r.logs[at.0][at.1], x),
    ensures
        ({
            let e = r.logs[at.0][at.1]->Op_at;
            &&& is_upload(d, r, e)
            &&& forall|m: Mem| #[trigger]
                views_write_bytes(
                    m,
                    r.invocations[e.step as int].args,
                    event_of(d, r, e).writes,
                ).contains(x)
        }),
{
    let ent = r.logs[at.0][at.1];
    let e = ent->Op_at;
    assert(entry_has(ent, e)) by {
        reveal(entry_has);
    }
    let qi = lemma_logged_item(p, d, r, at, e);
    lemma_own_staged(p, at.0, qi, ent);
    lemma_item_event(p, d, r, qi);
    let w = p.lists.0[qi.0].ws[qi.1];
    assert(!(w.work is Host)) by {
        if w.work is Host {
            lemma_host_row(p, d, r, qi);
        }
    }
    let dst = if w.work is Upload {
        w.work->Upload_dst
    } else {
        w.work->RestoreCopy_dst
    };
    assert(dst.addrs().contains(x));
    assert forall|m: Mem| #[trigger]
        views_write_bytes(m, r.invocations[e.step as int].args, event_of(d, r, e).writes).contains(
            x,
        ) by {
        assert(views_write_bytes(m, r.invocations[qi.0].args, event_of(d, r, e).writes)
            == dst.addrs());
    }
}

/// The item of a host unit that has its entry is in a host's log.
proof fn lemma_host_row<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
)
    requires
        path_holds(p, d, r),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].placed.len() && qi.1
            < p.lists.0[qi.0].ws.len(),
        p.lists.0[qi.0].ws[qi.1].work is Host,
    ensures
        is_host(d.devices, owner_id(p.sides, p.lists.0[qi.0].ws[qi.1].owner)),
{
    let (s, x) = (p.sides, p.lists.0[qi.0]);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_unit_left(s, p.lists.0, p.lists.1, qi.0, qi.1);
    lemma_listed_logged(p.host, s, p.lists, d);
    lemma_submission_logged(s, p.lists.0, qi.0, qi.1);
    lemma_log_of_owners(s);
    s.lemma_owners_fit();
    let j = x.placed[qi.1].0->Host_0;
    assert(owner_in(s, LogOwner::Host(j)) && owner_id(s, LogOwner::Host(j))
        == s.hosts()[j as int].host());
}

// ---------------------------------------------------------------- The updates' runs in the GPU's
// log
/// Record `q` sent run `run` whole, by one of table `ti`'s update plans. `on`: the plan and the
/// run. `words`: the table's words after the update.
spec fn sent_by<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    r: Run,
    q: int,
    on: (int, TableRun),
    words: Seq<u32>,
) -> bool {
    let (rec, u, size, run) = (p.lists.0[q], p.update@[ti][on.0], p.tables[ti].shape, on.1);
    &&& 0 <= on.0 < p.update@[ti].len() && r.invocations[q].plan == u.plan && run.spec_row_count()
        == u.rows && rec.placed.len() == rec.ws.len()
    &&& 0 <= run.spec_first_row() && run.spec_first_row() + run.spec_row_count() <= size.0
        && run.spec_bytes().len() == 4 * (size.1 * run.spec_row_count())
    &&& run_right(run, size.1, words) && words_below(words, p.tables[ti].page_count)
    &&& frame_args(rec.frame).ints == ints_den(run_ints(u, size.1, run.spec_first_row()))
    &&& forall|n: int| 0 <= n < u.copies@.len() ==> inbox_has(rec, #[trigger] u.copies@[n], run)
}

/// One block table's log on a GPU: the table's number, its buffer and the runs that were sent to
/// it.
ghost struct OneLog {
    table_index: int,
    buffer: BufferIx,
    log: TableRuns,
}

/// Run `o` was sent by update plan `on.0`, whose copy `on.1` is for the table's buffer. Its upload
/// is the occurrence that `up` names.
spec fn run_by<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    lg: OneLog,
    o: (int, int),
    on: (int, int),
) -> bool {
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let u = p.update@[ti][on.0];
    &&& sent_by(ti, p, r, t.rec(o), (on.0, t.us[o.0].sent[o.1]), t.us[o.0].after) && 0 <= on.1
        < u.copies@.len() && u.copies@[on.1].dst == b
    &&& (t.up)(o) == EventRef {
        step: t.rec(o) as nat,
        unit: u.copies@[on.1].upload as nat,
        local: 0,
    }
}

/// The plan of record `q` sends runs of table `ti`. An update plan of another table does not.
spec fn sends_runs<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    r: Run,
    q: int,
) -> bool {
    exists|z: int|
        0 <= z < p.update@[ti].len() && (#[trigger] p.update@[ti][z]).plan == r.invocations[q].plan
}

/// Record `q` runs an update plan, of whichever table.
// verus-lint: allow(no-new-open-spec): one kind test, which the walks and the landings read
pub(in crate::execution_state) open spec fn is_update<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    q: int,
) -> bool {
    p.opened.0.spec_plans()[r.invocations[q].plan as int].spec_plan_invocation_kind() is Update
}

/// Record `q` sends a run of table `w.0`, from row `w.2` on, by the table's update plan `w.1`.
spec fn updates_by<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    q: int,
    w: (int, int, int),
) -> bool {
    let (u, size) = (p.update@[w.0][w.1], p.tables[w.0].shape);
    &&& 0 <= w.0 < p.tables.len() && 0 <= w.1 < p.update@[w.0].len() && r.invocations[q].plan
        == u.plan
    &&& r.invocations[q].args.ints == ints_den(run_ints(u, size.1, w.2)) && 0 <= w.2 && w.2 + u.rows
        <= size.0
}

/// Every copy to a GPU of the plan of record `q` asks nothing of the memory before it.
spec fn copies_free(d: Deployment, r: Run, q: int) -> bool {
    forall|u: int|
        0 <= u < d.plans[r.invocations[q].plan as int].units.len() ==> {
            let e = (#[trigger] contract_of(d, r.invocations[q].plan, u)).events[0];
            contract_of(d, r.invocations[q].plan, u).events.len() > 0 && e.launches.len() > 0
                && e.launches[0].peer is Some && writes_off_host(d, r.invocations[q].plan, e)
                ==> e.int_pre.len() == 0
        }
}

/// **What the walk over the log of `at.0` up to entry `at.1` rests on.** `b` is the table there, at
/// one place in every record. Each run of the updates `t` was sent whole by its own record, and
/// each record of an update plan of this table sent one of them. The last token record stands at
/// `at.1` (`record_pos`): the entries before it are of records up to it, those from it on of
/// records from it on.
#[verifier::opaque]
spec fn runs_logged<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    b: BufferIx,
    t: TableRuns,
) -> bool {
    let (k, raw) = (t.ks.last(), p.opened.1.raw);
    &&& path_holds(p, d, r) && logs_in_order(r) && raw.den() == d && input_bounds_ok(raw)
        && copies_ok(raw)
    &&& events_touch_own_devices(d) && copy_peers_host(d)
    &&& r.logs.contains_key(at.0) && 0 <= at.1 <= r.logs[at.0].len() && !is_host(d.devices, at.0)
    &&& 0 <= k < p.lists.0.len() && record_pos(r, at.0, at.1, k as nat)
    &&& is_table(rows_of(p.update@[ti], Some(p.tables[ti].shape)), b) && 0 <= ti < p.tables.len()
    &&& t.width == p.tables[ti].shape.1 && t.len == t.width * p.tables[ti].shape.0 && t.base.device
        == at.0
    &&& t.us.len() > 0 && t.ks.len() == t.us.len() && t.fs.len() == t.us.len() && updates_chained(
        t.us,
        t.width,
        t.len,
    )
    &&& forall|h: int, l: int| 0 <= h < l < t.us.len() ==> #[trigger] t.ks[h] < #[trigger] t.fs[l]
    &&& forall|h: int|
        0 <= h < t.us.len() ==> 0 < #[trigger] t.fs[h] && t.fs[h] + t.us[h].sent.len() <= t.ks[h]
            <= k
    &&& forall|o: (int, int)| #[trigger]
        t.has(o) ==> exists|x: int, n: int| #[trigger]
            run_by(p, r, OneLog { table_index: ti, buffer: b, log: t }, o, (x, n))
    &&& forall|q: int|
        0 < q <= k && #[trigger] sends_runs(ti, p, r, q) ==> exists|o: (int, int)| #[trigger]
            t.has(o) && t.rec(o) == q
    &&& forall|q: int|
        0 < q <= k ==> {
            &&& (#[trigger] r.invocations[q]).args.base.contains_key(id_of(b))
                && r.invocations[q].args.base[id_of(b)] == t.base
            &&& buffer_bytes(
                r.invocations[q].args,
                d.plans[r.invocations[q].plan as int].frame,
                id_of(b),
            ) == byte_range(t.base, (4 * t.len) as nat)
            &&& !is_update(p, r, q) ==> copies_free(d, r, q)
            &&& is_update(p, r, q) ==> exists|w: (int, int, int)| #[trigger] updates_by(p, r, q, w)
        }
    &&& kept_stated(raw) && entry_words_off_host(d) && table_read(raw, b)
}

/// **An `Op` entry is where its record stands**: the log lists occurrences in order, and the entry
/// holds its own occurrence alone.
pub(super) proof fn lemma_op_stands(r: Run, at: (DeviceId, int))
    requires
        logs_in_order(r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len() && r.logs[at.0][at.1] is Op,
    ensures
        record_pos(r, at.0, at.1, r.logs[at.0][at.1]->Op_at.step),
{
    let w = r.logs[at.0][at.1]->Op_at;
    lemma_logs_ordered(r);
    assert(entry_has(r.logs[at.0][at.1], w)) by {
        reveal(entry_has);
    }
    assert forall|t: int, f: EventRef|
        0 <= t < r.logs[at.0].len() && #[trigger] entry_has(r.logs[at.0][t], f) implies (t < at.1
        ==> f.step <= w.step) && (at.1 <= t ==> f.step >= w.step) by {
        if t == at.1 {
            reveal(entry_has);
        } else {
            assert(logged(r.logs, at.0, t, f) && logged(r.logs, at.0, at.1, w));
            reveal(logs_ordered);
        }
    }
    reveal(record_pos);
}

/// The part of `runs_logged` that quantifies over no record.
proof fn lemma_ground<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    b: BufferIx,
    t: TableRuns,
)
    requires
        runs_logged(ti, p, d, r, at, b, t),
    ensures
        path_holds(p, d, r) && path_state(p, d) && logs_in_order(r) && p.opened.1.raw.den() == d
            && input_bounds_ok(p.opened.1.raw) && copies_ok(p.opened.1.raw),
        events_touch_own_devices(d) && copy_peers_host(d),
        r.logs.contains_key(at.0) && 0 <= at.1 <= r.logs[at.0].len() && !is_host(d.devices, at.0),
        0 <= t.ks.last() < p.lists.0.len(),
        is_table(rows_of(p.update@[ti], Some(p.tables[ti].shape)), b) && 0 <= ti < p.tables.len(),
        t.width == p.tables[ti].shape.1 && t.len == t.width * p.tables[ti].shape.0 && t.base.device
            == at.0,
        t.us.len() > 0 && t.ks.len() == t.us.len() && t.fs.len() == t.us.len(),
{
    reveal(runs_logged);
    lemma_path(p, d, r);
}

/// The last token record stands at the walk's end (`record_pos`).
proof fn lemma_stands<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    b: BufferIx,
    t: TableRuns,
)
    requires
        runs_logged(ti, p, d, r, at, b, t),
    ensures
        record_pos(r, at.0, at.1, t.ks.last() as nat),
{
    reveal(runs_logged);
}

/// Every record `q` up to the last token record has the table at the same place.
proof fn lemma_place_in<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    q: int,
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log) && 0 < q <= lg.log.ks.last(),
    ensures
        r.invocations[q].args.base.contains_key(id_of(lg.buffer))
            && r.invocations[q].args.base[id_of(lg.buffer)] == lg.log.base,
        buffer_bytes(
            r.invocations[q].args,
            d.plans[r.invocations[q].plan as int].frame,
            id_of(lg.buffer),
        ) == byte_range(lg.log.base, (4 * lg.log.len) as nat),
        !is_update(p, r, q) ==> copies_free(d, r, q),
        is_update(p, r, q) ==> exists|w: (int, int, int)| #[trigger] updates_by(p, r, q, w),
        sends_runs(lg.table_index, p, r, q) ==> exists|o: (int, int)| #[trigger]
            lg.log.has(o) && lg.log.rec(o) == q,
{
    reveal(runs_logged);
    assert(r.invocations[q].args.base.contains_key(id_of(lg.buffer)));
}

/// The last token record is on the list, and every record before it was sent whole.
proof fn lemma_last_listed<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    b: BufferIx,
    t: TableRuns,
)
    requires
        runs_logged(ti, p, d, r, at, b, t),
    ensures
        t.ks.last() < p.lists.0.len() && p.lists.0.len() == r.invocations.len() && p.lists.0.len()
            == p.lists.2.len(),
        forall|q: int|
            0 <= q < t.ks.last() ==> (#[trigger] p.lists.0[q]).placed.len()
                == p.lists.0[q].ws.len(),
{
    lemma_ground(ti, p, d, r, at, b, t);
    lemma_lists_len(p, d, r);
}

/// The update plan and the copy of run `o`. The run's record comes after the load and before the
/// last token record.
proof fn lemma_run_on<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    o: (int, int),
) -> (on: (int, int))
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log) && lg.log.has(o),
    ensures
        run_by(p, r, lg, o, on) && 0 < lg.log.rec(o) < lg.log.ks.last() && (lg.log.up)(o).step
            == lg.log.rec(o),
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    reveal(runs_logged);
    lemma_rec_order(t.us, t, o, o);
    assert(t.fs[o.0] > 0);
    let (x, n) = choose|x: int, n: int| #[trigger]
        run_by(p, r, OneLog { table_index: ti, buffer: b, log: t }, o, (x, n));
    (x, n)
}

/// **The upload of a run** is an event of its record with a part on this GPU, the one event of its
/// plan that writes the table, and it writes the run's place.
proof fn lemma_table_copy<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    o: (int, int),
) -> (on: (int, int))
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log) && lg.log.has(o),
    ensures
        run_by(p, r, lg, o, on) && 0 < lg.log.rec(o) < lg.log.ks.last() && (lg.log.up)(o).step
            == lg.log.rec(o),
        ({
            let (q, c, e) = (
                lg.log.rec(o),
                p.update@[lg.table_index][on.0].copies@[on.1],
                (lg.log.up)(o),
            );
            &&& is_event(d, r, e) && is_upload(d, r, e) && parts(d, r, e).contains(at.0) && e.unit
                == c.upload && e.local == 0
            &&& contract_of(d, r.invocations[q].plan, c.upload as int).events.len() == 1
            &&& only_upload_writes(d, r.invocations[q].plan, c.upload as int, 0, id_of(lg.buffer))
            &&& forall|m: Mem| #[trigger]
                views_write_bytes(m, r.invocations[q].args, event_of(d, r, e).writes) == byte_range(
                    lg.log.place(o),
                    lg.log.us[o.0].sent[o.1].spec_bytes().len(),
                )
            &&& lg.log.us[o.0].sent[o.1].spec_bytes().len() > 0
        }),
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let (x, n) = lemma_run_on(p, d, r, at, lg, o);
    lemma_ground(ti, p, d, r, at, b, t);
    lemma_last_listed(ti, p, d, r, at, b, t);
    let (raw, u, size, q, run) = (
        p.opened.1.raw,
        p.update@[ti][x],
        p.tables[ti].shape,
        t.rec(o),
        t.us[o.0].sent[o.1],
    );
    let (st, c, e) = (r.invocations[q], u.copies@[n], (t.up)(o));
    lemma_plan_copy(ti, p, d, (x, n));
    lemma_record_args(p, d, r, q);
    lemma_place_in(p, d, r, at, lg, q);
    let len = size.1 * u.rows;
    lemma_const_bytes(raw, st.plan, st.args, c.slot.0, 4 * len);
    lemma_upload_event(raw, r, q, c.upload as int);
    assert(st.args.ints == ints_den(run_ints(u, size.1, run.spec_first_row()))) by {
        lemma_frame_ints(p, d, r, q);
    }
    assert forall|m: Mem| #[trigger]
        views_write_bytes(m, st.args, event_of(d, r, e).writes) == byte_range(
            t.place(o),
            run.spec_bytes().len(),
        ) by {
        lemma_run_range(raw, u, size, run.spec_first_row(), n, st.args, m);
    }
    let y = t.place(o);
    let m0: Mem = arbitrary();
    assert(views_write_bytes(m0, st.args, event_of(d, r, e).writes).contains(y)) by {
        assert(byte_range(t.place(o), run.spec_bytes().len()).contains(y));
    }
    lemma_part_there(d, r, e, m0, y);
    (x, n)
}

/// A record's arguments are its frame's.
proof fn lemma_frame_ints<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    q: int,
)
    requires
        path_holds(p, d, r) && 0 <= q < p.lists.0.len(),
    ensures
        r.invocations[q].args == frame_args(p.lists.0[q].frame),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
}

/// The event of a unit that uploads is an upload in the core's sense.
proof fn lemma_upload_event(raw: DeploymentData, r: Run, q: int, u: int)
    requires
        copies_ok(raw) && input_bounds_ok(raw),
        0 <= q < r.invocations.len() && invocation_shape_ok(raw.den(), r.invocations[q]) && args_ok(
            raw.den(),
            r.invocations[q].plan,
            r.invocations[q].args,
        ),
        forall|v: int|
            0 <= v < r.invocations[q].units.len() ==> (
            #[trigger] r.invocations[q].units[v]).events.len() == contract_of(
                raw.den(),
                r.invocations[q].plan,
                v,
            ).events.len(),
        0 <= u < raw.plans@[r.invocations[q].plan as int].units@.len(),
        upload_in(
            raw.devices@,
            raw.plans@[r.invocations[q].plan as int].frame,
            contract_at(raw, r.invocations[q].plan as int, u),
        ),
        contract_at(raw, r.invocations[q].plan as int, u).events@.len() == 1,
        contract_at(raw, r.invocations[q].plan as int, u).events@[0].launches@.len() == 1,
    ensures
        ({
            let e = EventRef { step: q as nat, unit: u as nat, local: 0 };
            is_event(raw.den(), r, e) && is_upload(raw.den(), r, e) && contract_of(
                raw.den(),
                r.invocations[q].plan,
                u,
            ).events.len() == 1
        }),
{
    let (d, st) = (raw.den(), r.invocations[q]);
    let v = st.plan as int;
    let e = EventRef { step: q as nat, unit: u as nat, local: 0 };
    lemma_bounds_unit(raw, v, u);
    lemma_unit_contract(raw, v, u);
    let (kd, f) = (contract_at(raw, v, u), raw.plans@[v].frame);
    assert(d.plans[v].units.len() == raw.plans@[v].units@.len()) by {
        reveal(PlanData::den);
    }
    assert(st.units[u].events.len() == contract_of(d, st.plan, u).events.len());
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[0]);
    lemma_upload_den(raw, f, kd);
    let (kc, _, _) = lemma_copy_planned(raw, v, u, st.args, 0);
    lemma_copy_one_launch(kc);
    reveal(is_upload);
}

/// The record of run `o` comes before the last token record, and belongs to `o` alone.
proof fn lemma_rec_order(us: Seq<TableUpdate>, t: TableRuns, o: (int, int), o2: (int, int))
    requires
        us == t.us && t.ks.len() == t.us.len() && t.fs.len() == t.us.len(),
        forall|h: int, l: int| 0 <= h < l < t.us.len() ==> #[trigger] t.ks[h] < #[trigger] t.fs[l],
        forall|h: int| 0 <= h < t.us.len() ==> #[trigger] t.fs[h] + t.us[h].sent.len() <= t.ks[h],
        t.has(o) && t.has(o2),
    ensures
        t.rec(o) < t.ks.last(),
        t.rec(o) == t.rec(o2) ==> o == o2,
{
    let n = t.us.len() - 1;
    assert(t.fs[o.0] + t.us[o.0].sent.len() <= t.ks[o.0] && t.fs[o2.0] + t.us[o2.0].sent.len()
        <= t.ks[o2.0] && t.fs[n] + t.us[n].sent.len() <= t.ks[n]);
    if o.0 < n {
        assert(t.ks[o.0] < t.fs[n]);
    }
    if o.0 < o2.0 {
        assert(t.ks[o.0] < t.fs[o2.0]);
    } else if o2.0 < o.0 {
        assert(t.ks[o2.0] < t.fs[o.0]);
    }
}

/// **The entry of a run's upload sends the run's patch to the table.**
proof fn lemma_item_is_run<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    o: (int, int),
    m: int,
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log) && lg.log.has(o),
        0 <= m < r.logs[at.0].len() && entry_has(r.logs[at.0][m], (lg.log.up)(o)),
    ensures
        sent(r, lg.log.region(at.0), lg.log.patch(o, m)),
        r.logs[at.0][m] is Op && r.logs[at.0][m]->Op_at == (lg.log.up)(o),
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let on = lemma_table_copy(p, d, r, at, lg, o);
    lemma_ground(ti, p, d, r, at, b, t);
    let (q, run, e, ent) = (t.rec(o), t.us[o.0].sent[o.1], (t.up)(o), r.logs[at.0][m]);
    let qi = lemma_logged_item(p, d, r, (at.0, m), e);
    lemma_item_event(p, d, r, qi);
    let w = p.lists.0[q].ws[qi.1];
    lemma_update_upload(p, d, r, (ti, on.0), qi);
    lemma_own_staged(p, at.0, qi, ent);
    let (dst, fill) = (w.work->Upload_dst, w.work->Upload_fill as int);
    let slot = p.lists.0[q].ws[fill].work->Host_dst;
    let bytes = p.lists.0[q].left.get(fill);
    let len = run.spec_bytes().len();
    assert(dst.addr() == t.place(o) && dst.len() == len) by {
        let m0: Mem = arbitrary();
        assert(views_write_bytes(m0, r.invocations[q].args, event_of(d, r, e).writes)
            == dst.addrs());
        assert(dst.addrs() =~= byte_range(dst.addr(), dst.len()));
        lemma_same_range(dst.addr(), dst.len(), t.place(o), len);
    }
    let c = (B::copy_code(), slot, dst, bytes);
    assert(upload_of(p.lists, qi, c)) by {
        reveal(upload_of);
    }
    lemma_slot_len(p, d, r, at, lg, o, (on, qi));
    let up = (qi, c);
    assert(run_on_list(ti, p, d, r, up, (on.0, run), t.us[o.0].after)) by {
        lemma_frame_ints(p, d, r, q);
    }
    let (n, y) = lemma_run_placed(ti, p, d, r, up, (on.0, run), t.us[o.0].after);
    assert(seq![y][0] == y && p.opened.1.raw.den() == d) by {
        lemma_raw_plans(p, d);
    }
    let copy = p.update@[ti][on.0].copies@[n];
    lemma_upload_sent(p, r, qi, c, copy, (seq![y], y, run.spec_bytes()), (at.0, m));
    assert(run.spec_bytes().subrange(0, len as int) =~= run.spec_bytes());
    assert(bytes == run.spec_bytes());
    assert(ent->Op_at == e) by {
        reveal(entry_has);
    }
    lemma_runs_ordered(ti, p, d, r, at, b, t);
    lemma_run_bytes(t, o);
    assert(t.place(o) == addr_plus(t.region(at.0).at, t.patch(o, m).first));
    assert(sent(r, t.region(at.0), Patch { entry: m, first: t.patch(o, m).first, bytes }));
}

/// The updates and their records, as `runs_logged` has them, are in order (`runs_ordered`).
proof fn lemma_runs_ordered<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    b: BufferIx,
    t: TableRuns,
)
    requires
        runs_logged(ti, p, d, r, at, b, t),
    ensures
        runs_ordered(t),
{
    reveal(runs_logged);
}

/// A record of an update plan is no copy's, so what it copies from the host was filled by its own
/// host unit.
proof fn lemma_update_upload<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    of: (int, int),
    qi: (int, int),
)
    requires
        path_holds(p, d, r),
        0 <= of.0 < p.tables.len() && 0 <= of.1 < p.update@[of.0].len(),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].ws.len(),
        r.invocations[qi.0].plan == p.update@[of.0][of.1].plan,
        from_host(p.lists.0[qi.0].ws[qi.1].work),
    ensures
        p.lists.0[qi.0].ws[qi.1].work is Upload,
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    lemma_notes_kept(p, d, of.0);
    assert(p.opened.0.spec_plans()[p.update@[of.0][of.1].plan as int].spec_plan_invocation_kind() is Update);
    if p.lists.0[qi.0].ws[qi.1].work is RestoreCopy {
        lemma_planned_alone(d, p.sides, p.host, p.opened.0, (p.lists.0, p.lists.2), qi.0, qi.1);
        assert(p.lists.2[qi.0].plan == r.invocations[qi.0].plan);
    }
}

/// The slot of a run's upload is as long as the run.
proof fn lemma_slot_len<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    o: (int, int),
    of: ((int, int), (int, int)),
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log) && lg.log.has(o) && run_by(
            p,
            r,
            lg,
            o,
            of.0,
        ),
        of.1.0 == lg.log.rec(o) && 0 <= of.1.1 < p.lists.0[of.1.0].ws.len(),
        ({
            let w = p.lists.0[of.1.0].ws[of.1.1];
            w.work is Upload && w.unit == p.update@[lg.table_index][of.0.0].copies@[of.0.1].upload
                && w.local == 0 && owner_id(p.sides, w.owner) == at.0
        }),
    ensures
        ({
            let ws = p.lists.0[of.1.0].ws;
            ws[ws[of.1.1].work->Upload_fill as int].work->Host_dst.len()
                == lg.log.us[o.0].sent[o.1].spec_bytes().len()
        }),
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let ((x, n), qi) = of;
    let (q, run, raw, u, size) = (
        qi.0,
        t.us[o.0].sent[o.1],
        p.opened.1.raw,
        p.update@[ti][x],
        p.tables[ti].shape,
    );
    let on = lemma_run_on(p, d, r, at, lg, o);
    lemma_ground(ti, p, d, r, at, b, t);
    lemma_last_listed(ti, p, d, r, at, b, t);
    lemma_plan_copy(ti, p, d, (x, n));
    lemma_record_args(p, d, r, q);
    lemma_item_event(p, d, r, qi);
    lemma_frame_ints(p, d, r, q);
    let (st, c, w) = (r.invocations[q], u.copies@[n], p.lists.0[q].ws[qi.1]);
    lemma_const_bytes(raw, st.plan, st.args, c.slot.0, 4 * (size.1 * u.rows));
    lemma_const_bytes(raw, st.plan, st.args, c.dst.0, 4 * (size.1 * size.0));
    lemma_bounds_unit(raw, u.plan as int, c.upload as int);
    lemma_unit_contract(raw, u.plan as int, c.upload as int);
    lemma_contract_den(contract_at(raw, u.plan as int, c.upload as int));
    let slot = p.lists.0[q].ws[w.work->Upload_fill as int].work->Host_dst;
    lemma_run_call::<B>(
        raw,
        u,
        size,
        run.spec_first_row(),
        (n, at.0),
        (st.args, slot, w.work->Upload_dst),
    );
}

/// **Each run has its entry before the token record's.**
proof fn lemma_run_there<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    o: (int, int),
) -> (w: int)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log) && lg.log.has(o),
    ensures
        0 <= w < at.1 && entry_has(r.logs[at.0][w], (lg.log.up)(o)),
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let on = lemma_table_copy(p, d, r, at, lg, o);
    lemma_ground(ti, p, d, r, at, b, t);
    lemma_last_listed(ti, p, d, r, at, b, t);
    let (q, e) = (t.rec(o), (t.up)(o));
    let w = lemma_event_entry(p, d, r, at.0, e);
    lemma_stands(ti, p, d, r, at, b, t);
    // An entry from where the last token record stands on is of a record from it on.
    assert(w < at.1) by {
        reveal(record_pos);
        if at.1 <= w {
            assert(entry_has(r.logs[at.0][w], e));
        }
    }
    w
}

/// If a record was sent whole, each of its events with a part on a GPU has its entry on that GPU's
/// log.
proof fn lemma_event_entry<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    g: DeviceId,
    e: EventRef,
) -> (w: int)
    requires
        path_holds(p, d, r) && r.logs.contains_key(g) && !is_host(d.devices, g),
        e.step < p.lists.0.len() && p.lists.0[e.step as int].placed.len()
            == p.lists.0[e.step as int].ws.len(),
        is_event(d, r, e) && parts(d, r, e).contains(g),
    ensures
        0 <= w < r.logs[g].len() && entry_has(r.logs[g][w], e),
{
    let (q, s) = (e.step as int, p.sides);
    let rec = p.lists.0[q];
    let j = lemma_gpu_row(p, d, r, g);
    let owner = LogOwner::Device(j);
    lemma_record_args(p, d, r, q);
    assert(launched_on(
        contract_of(d, r.invocations[q].plan, e.unit as int).events[e.local as int],
        s.devices()[j as int].view().device,
    ));
    assert(has_item(rec.ws, e.unit as int, e.local as int, owner)) by {
        reveal(built);
        assert(owner == LogOwner::Device((j as int) as usize));
    }
    let i = choose|i: int|
        0 <= i < rec.ws.len() && (#[trigger] rec.ws[i]).unit == e.unit && rec.ws[i].local == e.local
            && rec.ws[i].owner == owner;
    assert(submissions_logged(s, p.lists.0)) by {
        lemma_path(p, d, r);
        lemma_state(p, d);
        lemma_listed_logged(p.host, s, p.lists, d);
    }
    lemma_submission_logged(s, p.lists.0, q, i);
    lemma_item_parts(s, q as nat, rec.ws[i]);
    rec.placed[i].1 as int
}

/// Buffer `b` is on device `g` if the plan's data says so.
proof fn lemma_base_device(raw: DeploymentData, q: nat, args: Args, b: BufferIx, n: int)
    requires
        q < raw.plans@.len() && args_ok(raw.den(), q, args) && const_len(
            raw.plans@[q as int].frame,
            b.0 as int,
            n,
        ),
    ensures
        args.base[id_of(b)].device == DeviceId(device_of(raw.plans@[q as int].frame, b.0) as nat),
{
    let f = raw.plans@[q as int].frame;
    lemma_const_bytes(raw, q, args, b.0, n);
    reveal(const_len);
    reveal(PlanData::den);
    reveal(FrameData::den);
    assert(raw.den().plans[q as int].frame.buffers.contains_key(id_of(b)));
}

/// **An upload of an update plan on this GPU is the one of the table there**: each GPU gets one
/// upload a record.
proof fn lemma_one_upload<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    o: (int, int),
    eo: (EventRef, Addr),
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log) && lg.log.has(o),
        eo.0.step == lg.log.rec(o) && is_upload(d, r, eo.0) && eo.1.device == at.0,
        eo.0.unit < d.plans[r.invocations[eo.0.step as int].plan as int].units.len(),
        eo.0.local < contract_of(
            d,
            r.invocations[eo.0.step as int].plan,
            eo.0.unit as int,
        ).events.len(),
        forall|m: Mem| #[trigger]
            views_write_bytes(
                m,
                r.invocations[eo.0.step as int].args,
                event_of(d, r, eo.0).writes,
            ).contains(eo.1),
    ensures
        eo.0 == (lg.log.up)(o),
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let (e, y) = eo;
    let (x, n) = lemma_table_copy(p, d, r, at, lg, o);
    lemma_ground(ti, p, d, r, at, b, t);
    lemma_last_listed(ti, p, d, r, at, b, t);
    let (q, u, raw, size) = (t.rec(o), p.update@[ti][x], p.opened.1.raw, p.tables[ti].shape);
    let (st, f) = (r.invocations[q], raw.plans@[u.plan as int].frame);
    lemma_plan_copy(ti, p, d, (x, n));
    let c2 = lemma_copy_unit(raw, r, (u.plan as int, u.copies@), e);
    lemma_plan_copy(ti, p, d, (x, c2));
    assert(e.local == 0) by {
        let (v, z) = (u.plan as int, u.copies@[c2].upload as int);
        lemma_bounds_unit(raw, v, z);
        lemma_unit_contract(raw, v, z);
        lemma_contract_den(contract_at(raw, v, z));
    }
    assert forall|m: Mem| #[trigger]
        views_write_bytes(
            m,
            st.args,
            contract_of(d, st.plan, u.copies@[c2].upload as int).events[0].writes,
        ).contains(y) by {
        assert(views_write_bytes(m, st.args, event_of(d, r, e).writes).contains(y));
    }
    lemma_copy_device(p, d, r, at, lg, o, ((x, c2), y));
    lemma_record_args(p, d, r, q);
    lemma_place_in(p, d, r, at, lg, q);
    lemma_base_device(raw, st.plan, st.args, u.copies@[n].dst, 4 * (size.1 * size.0));
    assert(c2 == n) by {
        reveal(uploads_listed);
        if c2 < n {
            assert(device_of(f, u.copies@[c2].dst.0) != device_of(f, u.copies@[n].dst.0));
        } else if n < c2 {
            assert(device_of(f, u.copies@[n].dst.0) != device_of(f, u.copies@[c2].dst.0));
        }
    }
}

/// If the upload of a copy writes a byte of this GPU, the copy is for the table there. `of`: the
/// update plan and the copy, and the byte.
proof fn lemma_copy_device<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    o: (int, int),
    of: ((int, int), Addr),
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log) && lg.log.has(o),
        sent_by(
            lg.table_index,
            p,
            r,
            lg.log.rec(o),
            (of.0.0, lg.log.us[o.0].sent[o.1]),
            lg.log.us[o.0].after,
        ),
        0 <= of.0.1 < p.update@[lg.table_index][of.0.0].copies@.len() && of.1.device == at.0,
        ({
            let st = r.invocations[lg.log.rec(o)];
            let k = contract_of(
                d,
                st.plan,
                p.update@[lg.table_index][of.0.0].copies@[of.0.1].upload as int,
            );
            forall|m: Mem| #[trigger]
                views_write_bytes(m, st.args, k.events[0].writes).contains(of.1)
        }),
    ensures
        DeviceId(
            device_of(
                p.opened.1.raw.plans@[p.update@[lg.table_index][of.0.0].plan as int].frame,
                p.update@[lg.table_index][of.0.0].copies@[of.0.1].dst.0,
            ) as nat,
        ) == at.0,
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let ((x, c), y) = of;
    let on = lemma_run_on(p, d, r, at, lg, o);
    lemma_ground(ti, p, d, r, at, b, t);
    lemma_last_listed(ti, p, d, r, at, b, t);
    let (q, u, raw, size, run) = (
        t.rec(o),
        p.update@[ti][x],
        p.opened.1.raw,
        p.tables[ti].shape,
        t.us[o.0].sent[o.1],
    );
    let (st, z) = (r.invocations[q], u.copies@[c]);
    lemma_plan_copy(ti, p, d, (x, c));
    lemma_record_args(p, d, r, q);
    lemma_frame_ints(p, d, r, q);
    lemma_const_bytes(raw, st.plan, st.args, z.slot.0, 4 * (size.1 * u.rows));
    lemma_const_bytes(raw, st.plan, st.args, z.dst.0, 4 * (size.1 * size.0));
    lemma_base_device(raw, st.plan, st.args, z.dst, 4 * (size.1 * size.0));
    let m0: Mem = arbitrary();
    lemma_run_range(raw, u, size, run.spec_first_row(), c, st.args, m0);
    assert(views_write_bytes(
        m0,
        st.args,
        contract_of(d, st.plan, z.upload as int).events[0].writes,
    ).contains(y));
}

/// The copy of an update plan whose upload is occurrence `e`.
proof fn lemma_copy_unit(
    raw: DeploymentData,
    r: Run,
    of: (int, Seq<StagedCopy>),
    e: EventRef,
) -> (c: int)
    requires
        input_bounds_ok(raw) && 0 <= of.0 < raw.plans@.len() && uploads_listed(raw, of.0, of.1),
        r.invocations[e.step as int].plan == of.0 && e.unit < raw.den().plans[of.0].units.len(),
        e.local < contract_of(raw.den(), of.0 as nat, e.unit as int).events.len() && is_upload(
            raw.den(),
            r,
            e,
        ),
    ensures
        0 <= c < of.1.len() && of.1[c].upload == e.unit,
{
    let v = of.0;
    assert(raw.den().plans[v].units.len() == raw.plans@[v].units@.len()) by {
        reveal(PlanData::den);
    }
    lemma_bounds_unit(raw, v, e.unit as int);
    lemma_unit_contract(raw, v, e.unit as int);
    let kd = contract_at(raw, v, e.unit as int);
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[e.local as int]);
    assert(from_peer(kd)) by {
        reveal(is_upload);
        lemma_launch_den(kd.events@[e.local as int].launches@[0]);
        reveal(from_peer);
        assert(kd.events@[e.local as int].launches@[0].peer is Some);
    }
    reveal(uploads_listed);
    assert(from_peer(contract_at(raw, v, e.unit as int)));
    choose|c: int| 0 <= c < of.1.len() && (#[trigger] of.1[c]).upload == e.unit
}

/// **An occurrence that is no upload of a run writes no byte of the table**, from a memory that
/// meets its integer facts.
proof fn lemma_occurrence_misses<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    e: EventRef,
    mx: (Mem, Addr),
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log),
        0 < e.step <= lg.log.ks.last() && plan_event(
            d,
            r.invocations[e.step as int].plan,
            e.unit as int,
            e.local as int,
        ),
        forall|o: (int, int)| #[trigger] lg.log.has(o) ==> e != (lg.log.up)(o),
        ints_hold(event_of(d, r, e).int_pre, mx.0, r.invocations[e.step as int].args),
        byte_range(lg.log.base, (4 * lg.log.len) as nat).contains(mx.1),
    ensures
        !views_write_bytes(
            mx.0,
            r.invocations[e.step as int].args,
            event_of(d, r, e).writes,
        ).contains(mx.1),
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let (q, st) = (e.step as int, r.invocations[e.step as int]);
    lemma_ground(ti, p, d, r, at, b, t);
    lemma_last_listed(ti, p, d, r, at, b, t);
    lemma_place_in(p, d, r, at, lg, q);
    lemma_record_args(p, d, r, q);
    if sends_runs(ti, p, r, q) {
        let o = choose|o: (int, int)| #[trigger] t.has(o) && t.rec(o) == q;
        let on = lemma_table_copy(p, d, r, at, lg, o);
        reveal(only_upload_writes);
    } else {
        lemma_other_leaves(p, d, r, ti, b, q);
        reveal(never_written);
    }
}

/// **An entry after a run's that has no run's upload leaves the table as it is.** `w`, `m`: the
/// run's entry and this one.
proof fn lemma_entry_rests<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    o: (int, int),
    wm: (int, int),
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log),
        0 <= wm.0 < wm.1 < at.1 && lg.log.has(o) && entry_has(r.logs[at.0][wm.0], (lg.log.up)(o)),
        forall|o2: (int, int)| #[trigger]
            lg.log.has(o2) ==> !entry_has(r.logs[at.0][wm.1], (lg.log.up)(o2)),
    ensures
        forall|k: int|
            0 <= k < lg.log.region(at.0).len ==> leaves(
                d,
                r,
                r.logs[at.0][wm.1],
                #[trigger] addr_plus(lg.log.region(at.0).at, k),
            ),
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let (w, m) = wm;
    let ent = r.logs[at.0][m];
    lemma_ground(ti, p, d, r, at, b, t);
    lemma_stands(ti, p, d, r, at, b, t);
    let on = lemma_run_on(p, d, r, at, lg, o);
    assert forall|e: EventRef| #[trigger] entry_has(ent, e) implies 0 < e.step <= t.ks.last()
        && plan_event(d, r.invocations[e.step as int].plan, e.unit as int, e.local as int) by {
        lemma_logs_ordered(r);
        reveal(logs_ordered);
        reveal(record_pos);
        assert(logged(r.logs, at.0, w, (t.up)(o)) && logged(r.logs, at.0, m, e));
        let qi = lemma_logged_item(p, d, r, (at.0, m), e);
        lemma_item_event(p, d, r, qi);
    }
    assert forall|k: int| 0 <= k < t.region(at.0).len implies leaves(
        d,
        r,
        ent,
        #[trigger] addr_plus(t.region(at.0).at, k),
    ) by {
        lemma_entry_apart(p, d, r, at, lg, m, addr_plus(t.base, k));
    }
}

/// An entry that has no upload of a run leaves byte `x` of the table as it is.
proof fn lemma_entry_apart<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    m: int,
    x: Addr,
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log),
        0 <= m < at.1 && byte_range(lg.log.base, (4 * lg.log.len) as nat).contains(x),
        forall|o: (int, int)| #[trigger]
            lg.log.has(o) ==> !entry_has(r.logs[at.0][m], (lg.log.up)(o)),
        forall|e: EventRef| #[trigger]
            entry_has(r.logs[at.0][m], e) ==> 0 < e.step <= lg.log.ks.last() && plan_event(
                d,
                r.invocations[e.step as int].plan,
                e.unit as int,
                e.local as int,
            ),
    ensures
        leaves(d, r, r.logs[at.0][m], x),
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let ent = r.logs[at.0][m];
    lemma_ground(ti, p, d, r, at, b, t);
    if stages(ent, x) {
        lemma_staged_apart(p, d, r, at, lg, m, x);
    } else if entry_stores(d, r, ent).contains(x) && !(ent is Op && ent->Op_staged is Some) {
        let (e, m1) = lemma_stored_by(d, r, ent, x);
        assert(entry_has(ent, e));
        lemma_occurrence_misses(p, d, r, at, lg, e, (m1, x));
    }
}

/// What `runs_logged` says of the table's buffer: some entry fact reads it, and each plan states,
/// or leaves alone, what such a fact says is kept.
proof fn lemma_read_ground<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    b: BufferIx,
    t: TableRuns,
)
    requires
        runs_logged(ti, p, d, r, at, b, t),
    ensures
        kept_stated(p.opened.1.raw) && entry_words_off_host(d) && table_read(p.opened.1.raw, b),
{
    reveal(runs_logged);
}

/// **A run's upload writes into its own table's buffer**, whatever the memory `mx.0` holds. `w`:
/// the table, the update plan and the run's first row. `c`: the copy.
proof fn lemma_run_in_table<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    w: (int, int, int),
    c: int,
    v: Args,
    mx: (Mem, Addr),
)
    requires
        path_state(p, d) && p.opened.1.raw.den() == d && copies_ok(p.opened.1.raw)
            && input_bounds_ok(p.opened.1.raw),
        0 <= w.0 < p.tables.len() && 0 <= w.1 < p.update@[w.0].len() && 0 <= c
            < p.update@[w.0][w.1].copies@.len(),
        0 <= w.2 && w.2 + p.update@[w.0][w.1].rows <= p.tables[w.0].shape.0,
        v.ints == ints_den(run_ints(p.update@[w.0][w.1], p.tables[w.0].shape.1, w.2)) && args_ok(
            d,
            p.update@[w.0][w.1].plan as nat,
            v,
        ),
    ensures
        ({
            let (u, x) = (p.update@[w.0][w.1], mx.1);
            let (k, f) = (
                contract_of(d, u.plan as nat, u.copies@[c].upload as int),
                d.plans[u.plan as int].frame,
            );
            &&& k.events.len() == 1
            &&& views_write_bytes(mx.0, v, k.events[0].writes).contains(x) ==> buffer_bytes(
                v,
                f,
                id_of(u.copies@[c].dst),
            ).contains(x) && buffer_device(f, id_of(u.copies@[c].dst)) == x.device
        }),
{
    let (raw, u, size) = (p.opened.1.raw, p.update@[w.0][w.1], p.tables[w.0].shape);
    let (y, q) = (u.copies@[c], u.plan as nat);
    lemma_plan_copy(w.0, p, d, (w.1, c));
    assert(0 < size.1) by {
        reveal(update_opened);
    }
    lemma_const_bytes(raw, q, v, y.slot.0, 4 * (size.1 * u.rows));
    lemma_const_bytes(raw, q, v, y.dst.0, 4 * (size.1 * size.0));
    lemma_run_range(raw, u, size, w.2, c, v, mx.0);
    lemma_base_device(raw, q, v, y.dst, 4 * (size.1 * size.0));
    assert(0 <= size.1 * w.2 && size.1 * w.2 + size.1 * u.rows <= size.1 * size.0) by {
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(size.1, w.2, u.rows as int);
        vstd::arithmetic::mul::lemma_mul_inequality(w.2 + u.rows, size.0, size.1);
        vstd::arithmetic::mul::lemma_mul_is_commutative(size.1, size.0);
        vstd::arithmetic::mul::lemma_mul_is_commutative(size.1, w.2 + u.rows);
        vstd::arithmetic::mul::lemma_mul_nonnegative(size.1, w.2);
    }
    assert(buffer_device(d.plans[q as int].frame, id_of(y.dst)) == v.base[id_of(y.dst)].device) by {
        reveal(const_len);
        reveal(PlanData::den);
        reveal(DeploymentData::den);
        reveal(FrameData::den);
    }
}

/// Every plan has the buffer that an entry fact reads (`of`: the plan of the fact, the fact and the
/// buffer).
proof fn lemma_read_there(raw: DeploymentData, ats: Ragged<usize>, of: (int, int, BufferIx), v: int)
    requires
        kept_stated(raw) && entry_words_off_host(raw.den()) && kept_allocation_ranges_ok(raw, ats),
        0 <= of.0 < raw.plans@.len() && entry_word_buffer(raw, of.0, of.1, of.2.0) && 0 <= v
            < raw.plans@.len(),
    ensures
        of.2.0 < raw.plans@[v].frame.buffers@.len(),
{
    lemma_entry_word_read(raw, of.0, of.1, of.2.0);
    let qw = lemma_read_buffer(raw, ats, id_of(of.2));
    assert(same_buffer(raw, qw.0, v, qw.1));
}

/// **Two tables share no byte in a record.** `b` is the buffer of table `ti`. Copy `w.2` of update
/// plan `w.1` fills the buffer of another table `w.0`, on a GPU (`lemma_tables_part`,
/// `lemma_entry_word_alone`).
proof fn lemma_tables_bytes<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    b: BufferIx,
    q: int,
    w: (int, int, int),
)
    requires
        path_holds(p, d, r) && p.opened.1.raw.den() == d && kept_stated(p.opened.1.raw)
            && entry_words_off_host(d) && table_read(p.opened.1.raw, b),
        0 <= ti < p.tables.len() && 0 <= w.0 < p.tables.len() && w.0 != ti && is_table(
            rows_of(p.update@[ti], Some(p.tables[ti].shape)),
            b,
        ),
        0 <= w.1 < p.update@[w.0].len() && 0 <= w.2 < p.update@[w.0][w.1].copies@.len(),
        0 <= q < r.invocations.len() && r.invocations[q].plan == p.update@[w.0][w.1].plan,
        !is_host(
            d.devices,
            buffer_device(
                d.plans[r.invocations[q].plan as int].frame,
                id_of(p.update@[w.0][w.1].copies@[w.2].dst),
            ),
        ),
    ensures
        ({
            let (st, f) = (r.invocations[q], d.plans[r.invocations[q].plan as int].frame);
            buffer_bytes(st.args, f, id_of(b)).disjoint(
                buffer_bytes(st.args, f, id_of(p.update@[w.0][w.1].copies@[w.2].dst)),
            )
        }),
{
    let (raw, u) = (p.opened.1.raw, p.update@[w.0][w.1]);
    lemma_path(p, d, r);
    lemma_plan_copy(w.0, p, d, (w.1, w.2));
    reveal(table_read);
    let (v, z) = choose|v: int, z: int|
        0 <= v < raw.plans@.len() && #[trigger] entry_word_buffer(raw, v, z, b.0);
    lemma_homes_kept(p, d);
    p.homes.lemma_fits(raw, u.plan as int);
    lemma_read_there(raw, p.homes.allocation_ranges_of_plans(), (v, z, b), u.plan as int);
    lemma_tables_part(ti, p, d, b, w);
    lemma_entry_word_alone(
        raw,
        r,
        p.placed,
        p.homes.allocation_ranges_of_plans(),
        p.homes.at_open(),
        (v, z, b.0),
        (q, u.copies@[w.2].dst.0),
    );
}

/// **An upload of another table's update writes no byte of this one**, whatever the memory holds
/// when it runs: it writes its own table's buffer (`lemma_run_in_table`), which shares no byte with
/// this one's (`lemma_tables_bytes`).
proof fn lemma_other_upload<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    w: (int, int, int),
    ex: (EventRef, Addr),
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log),
        0 < ex.0.step <= lg.log.ks.last() && plan_event(
            d,
            r.invocations[ex.0.step as int].plan,
            ex.0.unit as int,
            ex.0.local as int,
        ) && is_upload(d, r, ex.0),
        updates_by(p, r, ex.0.step as int, w) && !sends_runs(
            lg.table_index,
            p,
            r,
            ex.0.step as int,
        ),
        byte_range(lg.log.base, (4 * lg.log.len) as nat).contains(ex.1),
        forall|m: Mem| #[trigger]
            views_write_bytes(
                m,
                r.invocations[ex.0.step as int].args,
                event_of(d, r, ex.0).writes,
            ).contains(ex.1),
    ensures
        false,
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let (e, x) = ex;
    let (q, st) = (e.step as int, r.invocations[e.step as int]);
    lemma_ground(ti, p, d, r, at, b, t);
    lemma_read_ground(ti, p, d, r, at, b, t);
    lemma_last_listed(ti, p, d, r, at, b, t);
    lemma_place_in(p, d, r, at, lg, q);
    lemma_record_args(p, d, r, q);
    let (raw, u) = (p.opened.1.raw, p.update@[w.0][w.1]);
    assert(w.0 != ti);
    assert(uploads_listed(raw, u.plan as int, u.copies@) && u.plan < raw.plans@.len()) by {
        lemma_update_plan(w.0, p, d, w.1);
        reveal(update_opened);
    }
    assert(raw.den().plans[u.plan as int].units.len() == raw.plans@[u.plan as int].units@.len())
        by {
        reveal(PlanData::den);
        reveal(DeploymentData::den);
    }
    let c = lemma_copy_unit(raw, r, (u.plan as int, u.copies@), e);
    let m0: Mem = arbitrary();
    lemma_run_in_table(p, d, w, c, st.args, (m0, x));
    assert(e.local == 0);
    assert(views_write_bytes(m0, st.args, event_of(d, r, e).writes).contains(x));
    lemma_tables_bytes(ti, p, d, r, b, q, (w.0, w.1, c));
}

/// The homes of the plans' allocations, as the path keeps them.
proof fn lemma_homes_kept<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment)
    requires
        path_state(p, d),
    ensures
        kept_allocation_ranges_ok(p.opened.1.raw, p.homes.allocation_ranges_of_plans())
            && memory_of(p.opened.1.raw, p.placed, p.homes.allocation_ranges_of_plans()),
        p.homes.fits(p.opened.1.raw),
{
    lemma_state(p, d);
    p.homes.lemma_kept(p.opened.1.raw);
}

/// Another table's copy goes to a buffer that is not `b`, in another allocation.
proof fn lemma_tables_part<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    b: BufferIx,
    w: (int, int, int),
)
    requires
        path_state(p, d) && p.opened.1.raw.den() == d && 0 <= ti < p.tables.len() && 0 <= w.0
            < p.tables.len() && w.0 != ti,
        is_table(rows_of(p.update@[ti], Some(p.tables[ti].shape)), b),
        0 <= w.1 < p.update@[w.0].len() && 0 <= w.2 < p.update@[w.0][w.1].copies@.len(),
        b.0 < p.opened.1.raw.plans@[p.update@[w.0][w.1].plan as int].frame.buffers@.len(),
    ensures
        ({
            let (f, b2) = (
                p.opened.1.raw.plans@[p.update@[w.0][w.1].plan as int].frame,
                p.update@[w.0][w.1].copies@[w.2].dst,
            );
            &&& b2.0 < f.buffers@.len() && f.buffers@[b2.0 as int].alloc
                != f.buffers@[b.0 as int].alloc
        }),
{
    let (raw, u) = (p.opened.1.raw, p.update@[w.0][w.1]);
    lemma_state_table(p, d, ti);
    lemma_state_table(p, d, w.0);
    lemma_plan_copy(w.0, p, d, (w.1, w.2));
    reveal(table_opened);
    reveal(updates_opened);
    let c = lemma_copy_of(
        raw,
        p.update@[ti],
        p.opened.1.load_plan as usize,
        p.tables[ti].shape,
        b,
        0,
    );
    assert(p.update@[ti][0].copies@[c].dst == b);
    lemma_two_copies(raw, p.update, (ti, w.0), c, (w.1, w.2));
    reveal(const_len);
}

/// An entry that has no upload of a run staged no byte of the table.
proof fn lemma_staged_apart<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    m: int,
    x: Addr,
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log),
        0 <= m < at.1 && byte_range(lg.log.base, (4 * lg.log.len) as nat).contains(x),
        forall|o: (int, int)| #[trigger]
            lg.log.has(o) ==> !entry_has(r.logs[at.0][m], (lg.log.up)(o)),
        forall|e: EventRef| #[trigger]
            entry_has(r.logs[at.0][m], e) ==> 0 < e.step <= lg.log.ks.last() && plan_event(
                d,
                r.invocations[e.step as int].plan,
                e.unit as int,
                e.local as int,
            ),
    ensures
        !stages(r.logs[at.0][m], x),
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let ent = r.logs[at.0][m];
    if stages(ent, x) {
        let e = ent->Op_at;
        let q = e.step as int;
        assert(entry_has(ent, e)) by {
            reveal(entry_has);
        }
        lemma_ground(ti, p, d, r, at, b, t);
        lemma_staged_writes(p, d, r, (at.0, m), x);
        lemma_place_in(p, d, r, at, lg, q);
        let m0: Mem = arbitrary();
        assert(views_write_bytes(m0, r.invocations[q].args, event_of(d, r, e).writes).contains(x));
        if sends_runs(ti, p, r, q) {
            let o = choose|o: (int, int)| #[trigger] t.has(o) && t.rec(o) == q;
            lemma_one_upload(p, d, r, at, lg, o, (e, x));
        } else if is_update(p, r, q) {
            let w = choose|w: (int, int, int)| #[trigger] updates_by(p, r, q, w);
            lemma_other_upload(p, d, r, at, lg, w, (e, x));
        } else {
            lemma_copy_is_first(p, d, r, (at.0, m), e);
            assert(contract_of(d, r.invocations[q].plan, e.unit as int).events[0].int_pre.len()
                == 0) by {
                lemma_upload_off_host(d, r, e);
                assert(event_of(d, r, e) == contract_of(
                    d,
                    r.invocations[q].plan,
                    e.unit as int,
                ).events[0]);
                reveal(is_upload);
            }
            assert(ints_hold(event_of(d, r, e).int_pre, m0, r.invocations[q].args));
            lemma_occurrence_misses(p, d, r, at, lg, e, (m0, x));
        }
    }
}

/// An upload is the first event of its unit, since a copy has only one event.
proof fn lemma_copy_is_first<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    e: EventRef,
)
    requires
        path_holds(p, d, r) && copies_ok(p.opened.1.raw) && input_bounds_ok(p.opened.1.raw)
            && p.opened.1.raw.den() == d,
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len() && !is_host(d.devices, at.0),
        entry_has(r.logs[at.0][at.1], e) && is_upload(d, r, e),
    ensures
        e.local == 0,
{
    let raw = p.opened.1.raw;
    let qi = lemma_logged_item(p, d, r, at, e);
    lemma_item_event(p, d, r, qi);
    lemma_record_args(p, d, r, qi.0);
    let (v, u) = (r.invocations[qi.0].plan as int, e.unit as int);
    assert(raw.plans@.len() == d.plans.len() && d.plans[v].units.len()
        == raw.plans@[v].units@.len()) by {
        reveal(DeploymentData::den);
        reveal(PlanData::den);
    }
    lemma_bounds_unit(raw, v, u);
    lemma_unit_contract(raw, v, u);
    let kd = contract_at(raw, v, u);
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[e.local as int]);
    reveal(is_upload);
    lemma_launch_den(kd.events@[e.local as int].launches@[0]);
    lemma_peer_one_event(raw, raw.plans@[v].units@[u].contract.0 as int, e.local as int, 0);
}

/// **What the walk over the log of `at.0` found up to entry `hi`**: the channel of the table's
/// patches `ps`, the run `os[i]` that each patch is, from an entry that has its upload, and a patch
/// for each entry before `hi` that has a run's upload.
spec fn walked(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    t: TableRuns,
    hi: int,
    po: (Seq<Patch>, Seq<(int, int)>),
) -> bool {
    let (ps, os) = po;
    &&& channel(d, r, t.region(at.0), hi, ps) && patches_of(t, ps, os)
    &&& forall|i: int|
        0 <= i < ps.len() ==> 0 <= (#[trigger] ps[i]).entry < hi && entry_has(
            r.logs[at.0][ps[i].entry],
            (t.up)(os[i]),
        )
    &&& forall|m: int, o: (int, int)|
        0 <= m < hi && t.has(o) && #[trigger] entry_has(r.logs[at.0][m], #[trigger] (t.up)(o))
            ==> exists|i: int| 0 <= i < ps.len() && os[i] == o && ps[i].entry == m
}

/// **Entries in log order hold runs in the order of their records**: entry `wm.0` has run `o.0`'s
/// upload and the later entry `wm.1` has run `o.1`'s.
proof fn lemma_entries_ordered<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    wm: (int, int),
    o: ((int, int), (int, int)),
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log),
        lg.log.has(o.0) && lg.log.has(o.1) && 0 <= wm.0 < wm.1 < at.1,
        entry_has(r.logs[at.0][wm.0], (lg.log.up)(o.0)),
        entry_has(r.logs[at.0][wm.1], (lg.log.up)(o.1)),
    ensures
        lg.log.rec(o.0) < lg.log.rec(o.1),
{
    let t = lg.log;
    lemma_ground(lg.table_index, p, d, r, at, lg.buffer, t);
    let on0 = lemma_run_on(p, d, r, at, lg, o.0);
    let on1 = lemma_run_on(p, d, r, at, lg, o.1);
    lemma_logs_ordered(r);
    reveal(logs_ordered);
    assert(logged(r.logs, at.0, wm.0, (t.up)(o.0)) && logged(r.logs, at.0, wm.1, (t.up)(o.1)));
    assert(t.rec(o.0) == t.rec(o.1) ==> o.0 == o.1) by {
        reveal(runs_logged);
        lemma_rec_order(t.us, t, o.0, o.1);
    }
}

/// **An entry with one run's upload has no other run's.** `o.0`: the run whose upload the entry is.
proof fn lemma_entry_one_run<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    m: int,
    o: ((int, int), (int, int)),
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log),
        lg.log.has(o.0) && lg.log.has(o.1),
        r.logs[at.0][m] is Op && r.logs[at.0][m]->Op_at == (lg.log.up)(o.0),
        entry_has(r.logs[at.0][m], (lg.log.up)(o.1)),
    ensures
        o.1 == o.0,
{
    let t = lg.log;
    let on0 = lemma_run_on(p, d, r, at, lg, o.0);
    let on1 = lemma_run_on(p, d, r, at, lg, o.1);
    assert((t.up)(o.1) == (t.up)(o.0)) by {
        reveal(entry_has);
    }
    reveal(runs_logged);
    lemma_rec_order(t.us, t, o.1, o.0);
}

/// **Entry `mo.0`, with run `mo.1`'s upload, adds the run's patch** to the walk.
proof fn lemma_walk_send<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    po: (Seq<Patch>, Seq<(int, int)>),
    mo: (int, (int, int)),
) -> (po2: (Seq<Patch>, Seq<(int, int)>))
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log),
        0 <= mo.0 < at.1 && walked(d, r, at, lg.log, mo.0, po),
        lg.log.has(mo.1) && entry_has(r.logs[at.0][mo.0], (lg.log.up)(mo.1)),
    ensures
        walked(d, r, at, lg.log, mo.0 + 1, po2),
{
    let (ti, b, t) = (lg.table_index, lg.buffer, lg.log);
    let (g, (m, o)) = (t.region(at.0), mo);
    let (ps, os) = po;
    lemma_ground(ti, p, d, r, at, b, t);
    lemma_item_is_run(p, d, r, at, lg, o, m);
    let pt = t.patch(o, m);
    lemma_send(d, r, g, m, ps, pt);
    let (ps2, os2) = (ps.push(pt), os.push(o));
    assert forall|i: int| 0 <= i < os.len() implies t.rec(#[trigger] os2[i]) < t.rec(o) by {
        assert(os2[i] == os[i] && ps[i].entry < m);
        lemma_entries_ordered(p, d, r, at, lg, (ps[i].entry, m), (os[i], o));
    }
    assert forall|m2: int, o2: (int, int)|
        0 <= m2 < m + 1 && t.has(o2) && #[trigger] entry_has(
            r.logs[at.0][m2],
            #[trigger] (t.up)(o2),
        ) implies exists|i: int| 0 <= i < ps2.len() && os2[i] == o2 && ps2[i].entry == m2 by {
        if m2 == m {
            lemma_entry_one_run(p, d, r, at, lg, m, (o, o2));
            assert(os2[os.len() as int] == o2 && ps2[os.len() as int].entry == m2);
        } else {
            let i = choose|i: int| 0 <= i < ps.len() && os[i] == o2 && ps[i].entry == m2;
            assert(os2[i] == o2 && ps2[i].entry == m2);
        }
    }
    assert forall|i: int| 0 <= i < ps2.len() implies 0 <= (#[trigger] ps2[i]).entry < m + 1
        && entry_has(r.logs[at.0][ps2[i].entry], (t.up)(os2[i])) by {
        if i < ps.len() {
            assert(ps2[i] == ps[i] && os2[i] == os[i]);
        }
    }
    assert forall|i: int| 0 <= i < os2.len() implies t.has(#[trigger] os2[i]) && ps2[i] == t.patch(
        os2[i],
        ps2[i].entry,
    ) by {
        if i < os.len() {
            assert(ps2[i] == ps[i] && os2[i] == os[i]);
        }
    }
    assert forall|i: int, l: int| 0 <= i < l < os2.len() implies t.rec(#[trigger] os2[i]) < t.rec(
        #[trigger] os2[l],
    ) by {
        if l < os.len() {
            assert(os2[i] == os[i] && os2[l] == os[l]);
        }
    }
    (ps2, os2)
}

/// **An entry with no run's upload adds no patch** to the walk: before the first patch the channel
/// starts again after it, and after the first patch the entry leaves the table
/// (`lemma_entry_rests`).
proof fn lemma_walk_rest<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    m: int,
    po: (Seq<Patch>, Seq<(int, int)>),
)
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log),
        0 <= m < at.1 && walked(d, r, at, lg.log, m, po),
        forall|o: (int, int)| #[trigger]
            lg.log.has(o) ==> !entry_has(r.logs[at.0][m], (lg.log.up)(o)),
    ensures
        walked(d, r, at, lg.log, m + 1, po),
{
    let t = lg.log;
    let g = t.region(at.0);
    let (ps, os) = po;
    lemma_ground(lg.table_index, p, d, r, at, lg.buffer, t);
    if ps.len() == 0 {
        lemma_start(d, r, g, m + 1);
        assert(ps =~= Seq::<Patch>::empty());
    } else {
        lemma_entry_rests(p, d, r, at, lg, os[0], (ps[0].entry, m));
        lemma_rest(d, r, g, m, ps);
    }
    assert forall|m2: int, o2: (int, int)|
        0 <= m2 < m + 1 && t.has(o2) && #[trigger] entry_has(
            r.logs[at.0][m2],
            #[trigger] (t.up)(o2),
        ) implies exists|i: int| 0 <= i < ps.len() && os[i] == o2 && ps[i].entry == m2 by {
        if m2 == m {
            assert(!entry_has(r.logs[at.0][m], (t.up)(o2)));
        }
    }
}

/// **The walk over the log up to entry `hi`**: an entry with a run's upload sends the run's patch
/// (`lemma_walk_send`), and every other one adds none (`lemma_walk_rest`).
proof fn lemma_walk<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    lg: OneLog,
    hi: int,
) -> (po: (Seq<Patch>, Seq<(int, int)>))
    requires
        runs_logged(lg.table_index, p, d, r, at, lg.buffer, lg.log),
        0 <= hi <= at.1,
    ensures
        walked(d, r, at, lg.log, hi, po),
    decreases hi,
{
    let t = lg.log;
    let g = t.region(at.0);
    lemma_ground(lg.table_index, p, d, r, at, lg.buffer, t);
    if hi == 0 {
        lemma_start(d, r, g, 0);
        return (Seq::empty(), Seq::empty());
    }
    let m = hi - 1;
    let (ps, os) = lemma_walk(p, d, r, at, lg, m);
    if exists|o: (int, int)| #[trigger] t.has(o) && entry_has(r.logs[at.0][m], (t.up)(o)) {
        let o = choose|o: (int, int)| #[trigger] t.has(o) && entry_has(r.logs[at.0][m], (t.up)(o));
        lemma_walk_send(p, d, r, at, lg, (ps, os), (m, o))
    } else {
        lemma_walk_rest(p, d, r, at, lg, m, (ps, os));
        (ps, os)
    }
}

/// **The channel of the block table on GPU `at.0` up to entry `at.1`**: the runs' patches, which
/// leave the last update's words (`lemma_runs_content`).
// verus-lint: allow(bytes): the table's bytes, as the channel delivers them
proof fn lemma_runs_channel<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    b: BufferIx,
    t: TableRuns,
) -> (ps: Seq<Patch>)
    requires
        runs_logged(ti, p, d, r, at, b, t),
    ensures
        channel(d, r, t.region(at.0), at.1, ps),
        content(ps, (4 * t.len) as nat) matches Some(bs) && holds_words(
            bs,
            0,
            t.len,
            t.us.last().after,
        ),
{
    let lg = OneLog { table_index: ti, buffer: b, log: t };
    lemma_ground(ti, p, d, r, at, b, t);
    let (ps, os) = lemma_walk(p, d, r, at, lg, at.1);
    assert forall|o: (int, int)| #[trigger] t.has(o) implies exists|x: int|
        0 <= x < os.len() && os[x] == o by {
        let w = lemma_run_there(p, d, r, at, lg, o);
        assert(entry_has(r.logs[at.0][w], (t.up)(o)));
    }
    lemma_runs_ordered(ti, p, d, r, at, b, t);
    lemma_runs_content(t, ps, os);
    ps
}

} // verus!
