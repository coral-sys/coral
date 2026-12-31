//! **`records_right` in another run, over a call that submits nothing, and when the session
//! opens.** The check of a log entry reads the entry, its record's plan and arguments, and the
//! entries before it with theirs (`log_left`). So it stays if the log's beginning and the records
//! stay (`lemma_entry_stays`). Every entry of a path's logs is of a record on the path's list
//! (`lemma_logged_listed`). A host read and a `Saw` are no uploads, so a call that submits nothing
//! adds no entry to check.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::host::{lemma_sources_named, lemma_unit_bound};
#[cfg(verus_keep_ghost)]
use super::names::lemma_one_record;
#[cfg(verus_keep_ghost)]
use super::slots::lemma_copy_words;
#[cfg(verus_keep_ghost)]
use super::records_sent::{
    is_restore_upload_entry, lemma_restore_upload_checked, lemma_host_item, lemma_upload_listed,
};
use super::super::*;
use super::super::clauses::*;
use super::super::steps::open::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::{built, built_item, copy_right, writes_all};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::planned::{lemma_planned_at, runs_subs, works_planned};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::record_works::part_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::load_names;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened::load_ints::{
    copy_states, hold_of_zeros, lemma_zeros_checked, load_ints_ok, zero_filled, zeros_copied,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{lemma_opened_host_free, opened_ok, top_ints_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::host_free::lemma_host_event_free;
use coral_runtime_execution::session::path::calls::InvocationSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_later_parts, lemma_loaded_fit, lemma_loaded_item, lemma_unit_left, item_read_weight,
    item_read_zeros,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::run_half::lemma_path_args;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::run_same::lemma_same_sent;
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::pinned_ingress::lemma_load_fix;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::producer::{lemma_records_args, lemma_records_args_intro};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::{
    copy_entry, entries_checked, entry_checked, lemma_left_stays, lemma_shorter_stays, log_left,
    log_stays, upload_checked,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::params_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{const_len, lemma_const_bytes, slot_whole};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::whole_write::{
    lemma_whole_bytes, lemma_whole_reads, reads_whole, writes_whole,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::host_units::on_host;
use coral_runtime_runner::loader::entry::ArrayLayout;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::held::logs_extended;
use coral_runtime_runner::runner::record::LogOwner;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    captures_of, entry_matches_event, lemma_host_owner, lemma_item_parts, log_of, occurrence,
    owner_id, owner_in,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::lemma_grew_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{
    lemma_logged_entry, lemma_logged_replay, lemma_submission_logged,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_listed_entries, lemma_listed_item, lemma_listed_logged, lemma_log_of_owners, listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::{
    lemma_listed_number, lemma_listed_owners_same,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::reads_planned::{
    lemma_read_planned_terms, lemma_reads_planned_at, reads_planned,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::replayed::{lemma_replay_lists, lemma_replay_lists_on};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::owner_order::lemma_owner_log;
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::copies_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::named::lemma_copy_reads_named;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::plan::lemma_copy_planned;
use coral_plan_ir::data::{ContractData, DeploymentData, FrameData};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, lemma_launch_den};
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::place::{lemma_tiles_disjoint, tiles_apart};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::verify::readout_facts;
use coral_runtime_plugin::plugin::backend::{DevRange, SlotView};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copy_sent, frame_args};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::read_sent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{in_slot, names_honest, source_byte, sources_apart, unit_sized};
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    args_ok, buffer_bytes, buffer_span, contract_of, is_host, launched_on, plan_event,
    invocation_args_ok, unit_host_built,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes};
use coral_spec::model::graph::StepId;
use coral_spec::execution::memory::{Addr, Args, BufferId, DeviceId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{addr_plus, byte_range};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_meets::lemma_source_of;
use coral_spec::execution::run::{EventRef, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, is_upload, logged, parts};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::staged_tables::only_upload_writes;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::plans_run;
use super::slot_fills::FillAt;
#[cfg(verus_keep_ghost)]
use super::slot_fills::{lemma_fill_left, lemma_same_range};
#[cfg(verus_keep_ghost)]
use super::uploads_sent::upload_of;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- An entry's check stays
/// **An entry that passed its record's check passed it in the other run too.**
pub(crate) proof fn lemma_entry_stays(d: Deployment, a: Run, b: Run, dev: DeviceId, n: int)
    requires
        0 <= n,
        log_stays(a, b, dev, n + 1),
        a.logs[dev][n] is Op,
        entry_checked(d, a, dev, n),
    ensures
        entry_checked(d, b, dev, n),
{
    lemma_shorter_stays(a, b, dev, n + 1, n);
    lemma_left_stays(d, a, b, dev, n);
    let s = a.logs[dev][n];
    assert(b.logs[dev][n] == s);
    assert(entry_has(s, s->Op_at)) by {
        reveal(entry_has);
    }
    reveal(entry_checked);
}

// ---------------------------------------------------------------- What a path's logs hold
/// The owner whose log is `dev`'s.
pub(crate) proof fn lemma_row_of<B: Backend>(s: Sides<B>, r: Run, dev: DeviceId) -> (owner:
    LogOwner)
    requires
        s.inv() && s.logs_are(r.logs),
        r.logs.contains_key(dev),
    ensures
        owner_in(s, owner) && log_of(s, owner) == r.logs[dev],
        owner_id(s, owner) == dev,
{
    reveal(Sides::logs_are);
    lemma_log_of_owners(s);
    s.lemma_owners_fit();
    if exists|i: int| 0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == dev {
        let i = choose|i: int|
            0 <= i < s.devices().len() && #[trigger] s.devices()[i].view().device == dev;
        assert(owner_in(s, LogOwner::Device(i as usize)));
        LogOwner::Device(i as usize)
    } else {
        let j = choose|j: int| 0 <= j < s.hosts().len() && #[trigger] s.hosts()[j].host() == dev;
        assert(owner_in(s, LogOwner::Host(j as usize)));
        LogOwner::Host(j as usize)
    }
}

/// **Every occurrence on a log of the path is of a record on its list**: either a record placed the
/// entry, or the entry is a listed host read's.
pub(crate) proof fn lemma_logged_listed<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    e: EventRef,
)
    requires
        path_holds(p, d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len(),
        entry_has(r.logs[at.0][at.1], e),
    ensures
        e.step < p.lists.2.len() && p.lists.2.len() == r.invocations.len(),
{
    let (s, l, n) = (p.sides, p.lists, at.1);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(l.2, r);
    lemma_listed_number(p.host, s, l, d);
    lemma_listed_entries(p.host, s, l, d);
    let owner = lemma_row_of(s, r, at.0);
    let ent = r.logs[at.0][n];
    if ent is Replay {
        let (q, i) = lemma_logged_replay(p.host, s, l.0, l.1, owner, n);
        let rec = (l.0[q].k, l.0[q].frame, l.0[q].ws);
        let (first, run) = lemma_replay_lists(
            rec,
            i,
            owner_id(s, owner),
            ent,
            captures_of(s, owner),
            l.0[q].held,
        );
        assert(exists|j: int|
            0 <= j < ent->Replay_launches.len() && (#[trigger] ent->Replay_launches[j]).0 == e) by {
            reveal(entry_has);
        }
        let j = choose|j: int|
            0 <= j < ent->Replay_launches.len() && (#[trigger] ent->Replay_launches[j]).0 == e;
        let x = lemma_replay_lists_on(rec, first, run, owner_id(s, owner), ent, j);
        lemma_item_parts(s, rec.0, rec.2[x]);
    } else {
        reveal(entry_has);
        lemma_op_from(p, d, owner, n);
    }
}

/// **Where an `Op` of the path's logs comes from**: an item of a record on the list, placed there;
/// or a listed host read, whose call has no words. In both cases its record is on the list.
proof fn lemma_op_from<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    owner: LogOwner,
    n: int,
) -> (from: Option<(int, int)>)
    requires
        path_state(p, d),
        owner_in(p.sides, owner) && 0 <= n < log_of(p.sides, owner).len(),
        log_of(p.sides, owner)[n] is Op,
    ensures
        log_of(p.sides, owner)[n]->Op_at.step < p.lists.2.len(),
        match from {
            Some((q, i)) => 0 <= q < p.lists.0.len() && 0 <= i < p.lists.0[q].placed.len() && i
                < p.lists.0[q].ws.len() && p.lists.0[q].placed[i] == (owner, n as nat)
                && p.lists.0[q].ws[i].owner == owner,
            None => exists|code: Seq<u8>|
                log_of(p.sides, owner)[n]->Op_sent == #[trigger] read_sent(code),
        },
{
    let (s, l) = (p.sides, p.lists);
    let ent = log_of(s, owner)[n];
    lemma_state(p, d);
    lemma_listed_number(p.host, s, l, d);
    lemma_listed_entries(p.host, s, l, d);
    lemma_logged_entry(p.host, s, l.0, l.1, owner, n);
    if exists|q: int|
        #![trigger l.1[q]]
        0 <= q < l.1.len() && ent->Op_at == l.1[q].at && ent->Op_sent == read_sent(l.1[q].code) {
        let q = choose|q: int|
            #![trigger l.1[q]]
            0 <= q < l.1.len() && ent->Op_at == l.1[q].at && ent->Op_sent == read_sent(l.1[q].code);
        assert(reads_planned(d, s, l.2, l.1)) by {
            reveal(listed);
        }
        lemma_reads_planned_at(d, s, l.2, l.1, q);
        lemma_read_planned_terms(d, s, l.2, l.1[q]);
        None
    } else {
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
        reveal(entry_matches_event);
        reveal(entry_has);
        Some((q, i))
    }
}

/// **An upload on the logs was there before any call that puts no record on the list**: only a
/// record places an upload.
proof fn lemma_upload_was_there<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    r: (Run, Run),
    at: (DeviceId, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        path_holds(p.0, d, r.0) && path_holds(p.1, d, r.1),
        path_later(p.0, p.1) && p.1.lists.0 == p.0.lists.0,
        r.1.logs.contains_key(at.0) && 0 <= at.1 < r.1.logs[at.0].len(),
        copy_entry(r.1.logs[at.0][at.1], c.0, c.1, c.2, c.3),
    ensures
        r.0.logs.contains_key(at.0) && at.1 < r.0.logs[at.0].len(),
{
    let (p0, p1) = p;
    let (s0, s1, recs) = (p0.sides, p1.sides, p0.lists.0);
    lemma_path(p0, d, r.0);
    lemma_path(p1, d, r.1);
    lemma_state(p0, d);
    lemma_state(p1, d);
    lemma_later_parts(p0, p1);
    lemma_grew_facts(s0, s1);
    let owner = lemma_row_of(s1, r.1, at.0);
    let from = lemma_op_from(p1, d, owner, at.1);
    let ent = r.1.logs[at.0][at.1];
    let sent = copy_sent(c.0, seq![(c.1, c.2)]);
    assert(ent->Op_sent[0] == sent && sent.words.len() == 3) by {
        reveal(copy_sent);
    }
    assert(from is Some) by {
        if from is None {
            let code = choose|code: Seq<u8>| ent->Op_sent == #[trigger] read_sent(code);
            assert(read_sent(code)[0].words.len() == 0);
        }
    }
    let (q, i) = from->Some_0;
    lemma_listed_logged(p0.host, s0, p0.lists, d);
    lemma_submission_logged(s0, recs, q, i);
    lemma_listed_owners_same(p1.host, (s0, s1), p1.lists, d);
    assert(p1.lists.0[q].ws[i].owner == owner);
    lemma_owner_log(s0, owner, r.0.logs);
}

// ---------------------------------------------------------------- What a fill leaves in its slot
// ---------------------------------------------------------------- The statements
/// `records_right` holds of another run too. The path's lists say that every logged entry is of a
/// record on the list.
pub(in crate::execution_state) proof fn lemma_records_alike<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    a: Served,
    b: Served,
)
    requires
        alike(a, b),
        path_holds(p, a.d, a.r),
        records_right(a),
    ensures
        records_right(b),
{
    reveal(alike);
    reveal(records_right);
    let (d, r0, r1) = (a.d, a.r, b.r);
    lemma_same_sent(r0, r1);
    lemma_records_args(d, r0);
    assert forall|k: int| 0 <= k < r1.invocations.len() implies invocation_args_ok(
        d,
        #[trigger] r1.invocations[k],
    ) by {
        assert(invocation_args_ok(d, r0.invocations[k]));
        assert forall|u: int| 0 <= u < r1.invocations[k].units.len() implies (
        #[trigger] r1.invocations[k].units[u]).events.len() == contract_of(
            d,
            r1.invocations[k].plan,
            u,
        ).events.len() by {
            assert(r0.invocations[k].units[u].events.len()
                == r1.invocations[k].units[u].events.len());
        }
    }
    lemma_records_args_intro(d, r1);
    assert(entries_checked(d, r1)) by {
        reveal(entries_checked);
        assert forall|dev: DeviceId, n: int|
            r1.logs.contains_key(dev) && 0 <= n < r1.logs[dev].len() && (
            #[trigger] r1.logs[dev][n]) is Op implies entry_checked(d, r1, dev, n) by {
            assert(entry_checked(d, r0, dev, n)) by {
                assert(r0.logs[dev][n] is Op);
            }
            assert forall|m: int, e: EventRef|
                0 <= m < n + 1 && #[trigger] entry_has(
                    r0.logs[dev][m],
                    e,
                ) implies r1.invocations[e.step as int].plan == r0.invocations[e.step as int].plan
                && r1.invocations[e.step as int].args == r0.invocations[e.step as int].args by {
                lemma_logged_listed(p, d, r0, (dev, m), e);
            }
            lemma_entry_stays(d, r0, r1, dev, n);
        }
    }
}

/// `records_right` holds after a call that submits nothing. The logs have more only where the host
/// read an outbox or saw a record finished, and each such read is its plan's.
pub(in crate::execution_state) proof fn lemma_quiet_records<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.turned(),
        quiet_beside(t),
        same_steps_run(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
    ensures
        records_right(t.w2),
{
    let (p0, p1, d, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w.d, t.w.r, t.w2.r);
    assert(path_holds(p0, d, r0) && records_right(t.w)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    assert(t.w2.d == d) by {
        reveal(same_steps_run);
    }
    assert(path_later(p0, p1) && p1.lists.0 == p0.lists.0 && p1.lists.2 == p0.lists.2) by {
        reveal(quiet_beside);
    }
    lemma_path(p1, d, r1);
    lemma_path_args(p1, d, r1);
    reveal(records_right);
    lemma_quiet_entries((p0, p1), d, (r0, r1));
}

/// Every entry of the later logs passed its record's check: an upload among them is an old one.
proof fn lemma_quiet_entries<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    r: (Run, Run),
)
    requires
        path_holds(p.0, d, r.0) && path_holds(p.1, d, r.1),
        path_later(p.0, p.1) && p.1.lists.0 == p.0.lists.0 && p.1.lists.2 == p.0.lists.2,
        entries_checked(d, r.0),
    ensures
        entries_checked(d, r.1),
{
    let (r0, r1) = r;
    lemma_path(p.0, d, r0);
    lemma_path(p.1, d, r1);
    lemma_records_are(p.0.lists.2, r0);
    lemma_records_are(p.1.lists.2, r1);
    lemma_logs_later(p.0, p.1, d, r0, r1);
    reveal(entries_checked);
    assert forall|dev: DeviceId, n: int|
        r1.logs.contains_key(dev) && 0 <= n < r1.logs[dev].len() && (
        #[trigger] r1.logs[dev][n]) is Op implies entry_checked(d, r1, dev, n) by {
        if r0.logs.contains_key(dev) && n < r0.logs[dev].len() {
            assert(r1.logs[dev][n] == r0.logs[dev][n]);
            assert forall|m: int| 0 <= m < n + 1 implies (#[trigger] r1.logs[dev][m])
                == r0.logs[dev][m] by {}
            assert forall|m: int, e: EventRef|
                0 <= m < n + 1 && #[trigger] entry_has(
                    r0.logs[dev][m],
                    e,
                ) implies r1.invocations[e.step as int].plan == r0.invocations[e.step as int].plan
                && r1.invocations[e.step as int].args == r0.invocations[e.step as int].args by {
                lemma_logged_listed(p.0, d, r0, (dev, m), e);
                assert(p.0.lists.2[e.step as int].plan == r0.invocations[e.step as int].plan);
            }
            lemma_entry_stays(d, r0, r1, dev, n);
        } else {
            reveal(entry_checked);
            assert forall|code: Seq<u8>, slot: DevRange, dst: DevRange, bytes: Seq<u8>|
                !#[trigger] copy_entry(r1.logs[dev][n], code, slot, dst, bytes) by {
                if copy_entry(r1.logs[dev][n], code, slot, dst, bytes) {
                    lemma_upload_was_there(p, d, r, (dev, n), (code, slot, dst, bytes));
                }
            }
        }
    }
}

/// Each log of a run of the earlier path is the beginning of the same log of a run of the later
/// one.
pub(crate) proof fn lemma_logs_later<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    d: Deployment,
    r0: Run,
    r1: Run,
)
    requires
        path_holds(p0, d, r0) && path_holds(p1, d, r1),
        path_later(p0, p1),
    ensures
        forall|dev: DeviceId| #[trigger]
            r0.logs.contains_key(dev) ==> r1.logs.contains_key(dev) && r0.logs[dev].is_prefix_of(
                r1.logs[dev],
            ),
{
    lemma_path(p0, d, r0);
    lemma_path(p1, d, r1);
    lemma_state(p0, d);
    lemma_state(p1, d);
    lemma_later_parts(p0, p1);
    lemma_grew_facts(p0.sides, p1.sides);
    p0.sides.lemma_logs_are_logs(r0.logs);
    p1.sides.lemma_logs_are_logs(r1.logs);
    reveal(logs_extended);
}

// ---------------------------------------------------------------- The load
/// Two ranges of `n` bytes, `n` more than 0, one inside the other, begin at the same address.
proof fn lemma_range_inside(a: Addr, b: Addr, n: nat)
    requires
        n > 0,
        byte_range(a, n).subset_of(byte_range(b, n)),
    ensures
        a == b,
{
    assert(byte_range(a, n).contains(a) && byte_range(a, n).contains(addr_plus(a, n - 1)));
}

/// **An upload that writes buffer `z.0` whole from buffer `z.1`** copies from the place of `z.1` to
/// the place of `z.0`. `c` are its slot and its destination, `n` bytes each.
proof fn lemma_upload_places<B: Backend>(
    dx: DeploymentData,
    qu: (int, int),
    args: Args,
    dev: DeviceId,
    c: (DevRange, DevRange),
    z: (BufferIx, BufferIx),
    n: int,
)
    requires
        copies_ok(dx) && input_bounds_ok(dx) && args_ok(dx.den(), qu.0 as nat, args),
        0 <= qu.0 < dx.plans@.len() && 0 <= qu.1 < dx.plans@[qu.0].units@.len(),
        ({
            let k = contract_of(dx.den(), qu.0 as nat, qu.1);
            &&& k.events.len() == 1 && k.events[0].launches.len() == 1
                && k.events[0].launches[0].peer is Some
            &&& copy_right::<B>(k.events[0].launches, dev, args, c.0, c.1) && writes_all(
                k.events[0],
                args,
                c.1,
            )
        }),
        ({
            let kd = dx.contracts@[dx.plans@[qu.0].units@[qu.1].contract.0 as int];
            writes_whole(kd, z.0, n) && reads_whole(kd, z.1, n)
        }),
        n > 0 && c.0.len() == c.1.len(),
        args.base.contains_key(BufferId(z.0.0 as nat)) && args.base.contains_key(
            BufferId(z.1.0 as nat),
        ),
    ensures
        args.base[BufferId(z.0.0 as nat)] == c.1.addr() && args.base[BufferId(z.1.0 as nat)]
            == c.0.addr() && c.1.len() == n,
{
    let m: Mem = arbitrary();
    let k = contract_of(dx.den(), qu.0 as nat, qu.1);
    lemma_bounds_unit(dx, qu.0, qu.1);
    lemma_unit_contract(dx, qu.0, qu.1);
    let kd = dx.contracts@[dx.plans@[qu.0].units@[qu.1].contract.0 as int];
    lemma_contract_den(kd);
    let (kf, _, _) = lemma_copy_planned(dx, qu.0, qu.1, args, 0);
    lemma_whole_bytes(kd, z.0, n, m, args);
    assert(views_write_bytes(m, args, k.events[0].writes) == c.1.addrs());
    lemma_same_range(c.1.addr(), c.1.len(), args.base[BufferId(z.0.0 as nat)], n as nat);
    lemma_copy_words::<B>(k.events[0].launches, dev, args, c.0, c.1, m);
    lemma_copy_reads_named(kf, args, m, c.0.addr(), c.0.len() as int);
    lemma_whole_reads(kd, z.1, n, m, args);
    lemma_range_inside(args.base[BufferId(z.1.0 as nat)], c.0.addr(), n as nat);
}

/// **What the host kernel did for a submitted host item**: it ran the unit that the item's plan
/// names, bound to its source and its slot, which share no byte. What it left is what the record's
/// upload staged.
pub(crate) proof fn lemma_item_ran<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
) -> (u: (K::Unit, SlotView))
    requires
        path_holds(p, d, r),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].placed.len() && qi.1
            < p.lists.0[qi.0].ws.len(),
        p.lists.0[qi.0].ws[qi.1].work is Host,
    ensures
        ({
            let (x, st, k) = (p.lists.0[qi.0], r.invocations[qi.0], p.host.0);
            let (src, from, dst) = (
                x.ws[qi.1].work->Host_from.range(),
                x.ws[qi.1].work->Host_from@,
                x.ws[qi.1].work->Host_dst,
            );
            &&& k.contract(u.0) == contract_of(d, st.plan, x.ws[qi.1].unit as int) && k.contract(
                u.0,
            ).events.len() > 0
            &&& k.binds(u.0, st.args, src, u.1.range) && k.runs(u.0, from, src, u.1) && from.len()
                == src.len()
            &&& x.placed[qi.1].0 == x.ws[qi.1].owner
            &&& u.1.range == dst && u.1.bytes == x.left.get(qi.1) && u.1.bytes.len() == dst.len()
                && src.addrs().disjoint(dst.addrs())
        }),
{
    let (s, l, (q, i)) = (p.sides, p.lists, qi);
    let x = l.0[q];
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_listed_number(p.host, s, l, d);
    lemma_listed_logged(p.host, s, l, d);
    lemma_submission_logged(s, l.0, q, i);
    lemma_unit_left(s, l.0, l.1, q, i);
    let j = x.placed[i].0->Host_0;
    let n = x.placed[i].1 as int;
    lemma_host_owner(s, j);
    s.lemma_ran_at(j as int, n);
    let h = s.hosts()[j as int].host();
    lemma_owner_log(s, x.ws[i].owner, r.logs);
    lemma_item_parts(s, x.k, x.ws[i]);
    let e = occurrence(x.k, x.ws[i]);
    assert(logged(r.logs, h, n, e));
    let u = lemma_unit_bound(p, d, r, (h, n), e);
    lemma_sources_named(p, d, r);
    let w = s.ran()[(h, n)];
    let src = x.ws[i].work->Host_from.range();
    let read = lemma_source_of(p.host.0, u.0, r.invocations[q].args, w, u.1);
    read.lemma_view_ext(src);
    u.1.range.lemma_view_ext(x.ws[i].work->Host_dst);
    assert(x.ws[i].work->Host_from@.len() == src.len()) by {
        reveal(names_honest);
        reveal(unit_sized);
    }
    assert forall|a: Addr| src.addrs().contains(a) implies !(
    #[trigger] x.ws[i].work->Host_dst.addrs().contains(a)) by {
        reveal(sources_apart);
        assert(source_byte(w, a) is Some);
        assert(!in_slot(w, a));
    }
    u
}

/// **The unit that filled a slot is the only one that writes it.** A run of a unit leaves its whole
/// slot written, at any memory, since the unit asks nothing of it, and any other unit than the fill
/// writes no byte there.
pub(crate) proof fn lemma_slot_unit<B: Backend, K: HostKernel<B>>(
    k: K,
    unit: K::Unit,
    f: FillAt,
    u: int,
    src: DevRange,
    from: Seq<u8>,
    after: SlotView,
)
    requires
        f.at.0 >= 0 && k.contract(unit) == contract_of(f.d.den(), f.at.0 as nat, u) && k.contract(
            unit,
        ).events[0].int_pre.len() == 0,
        k.binds(unit, f.args, src, after.range) && k.runs(unit, from, src, after),
        from.len() == src.len() && after.bytes.len() == after.range.len(),
        plan_event(f.d.den(), f.at.0 as nat, u, 0) && args_ok(f.d.den(), f.at.0 as nat, f.args),
        only_upload_writes(f.d.den(), f.at.0 as nat, f.at.1, 0, BufferId(f.slot.0 as nat)),
        buffer_bytes(f.args, f.d.den().plans[f.at.0].frame, BufferId(f.slot.0 as nat))
            == byte_range(f.slot_at(), f.n as nat),
        after.range.addr() == f.slot_at() && f.n > 0 && after.range.len() > 0,
    ensures
        u == f.at.1,
{
    let m: Mem = arbitrary();
    let e = k.contract(unit).events[0];
    k.lemma_fits(unit, f.args, src, from, after, m);
    assert(ints_hold(e.int_pre, m, f.args));
    if u != f.at.1 {
        let x = f.slot_at();
        lemma_not_written(f, u, m);
        assert(after.range.addrs().contains(x));
        assert(views_write_bytes(m, f.args, e.writes).contains(x));
        assert(byte_range(f.slot_at(), f.n as nat).contains(x));
        assert(false);
    }
}

/// Event 0 of a unit other than the fill writes no byte of the fill's slot, from a memory that
/// meets its precondition.
proof fn lemma_not_written(f: FillAt, u: int, m: Mem)
    requires
        f.at.0 >= 0 && u != f.at.1,
        plan_event(f.d.den(), f.at.0 as nat, u, 0) && args_ok(f.d.den(), f.at.0 as nat, f.args),
        only_upload_writes(f.d.den(), f.at.0 as nat, f.at.1, 0, BufferId(f.slot.0 as nat)),
        buffer_bytes(f.args, f.d.den().plans[f.at.0].frame, BufferId(f.slot.0 as nat))
            == byte_range(f.slot_at(), f.n as nat),
        ints_hold(contract_of(f.d.den(), f.at.0 as nat, u).events[0].int_pre, m, f.args),
    ensures
        views_write_bytes(
            m,
            f.args,
            contract_of(f.d.den(), f.at.0 as nat, u).events[0].writes,
        ).disjoint(byte_range(f.slot_at(), f.n as nat)),
{
    reveal(only_upload_writes);
}

/// **What a host unit of the load read is all zeros if some byte of its source belongs to no
/// weight.**
proof fn lemma_read_zeros<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    o: OpenedWith<B, K>,
    w: Served,
    f: int,
    z: (int, BufferIx, BufferIx),
    n: int,
)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
        0 <= f < s.path.view().lists.0[0].ws.len(),
        s.path.view().lists.0[0].ws[f].work is Host,
        n > 0 && s.path.view().lists.0[0].ws[f].work->Host_from.range().addrs().contains(
            w.r.invocations[0].args.base[BufferId(z.2.0 as nat)],
        ),
        zero_filled(
            s.path.view().opened.1.raw,
            s.path.view().opened.1.load_plan,
            s.path.startup().spec_opened_plans().spec_checked_checkpoint().facts(),
            z,
            n,
        ),
    ensures
        item_read_zeros(s.path.view().lists.0[0].ws[f]),
{
    let p = s.path.view();
    let x = p.lists.0[0];
    let (src, from) = (x.ws[f].work->Host_from.range(), x.ws[f].work->Host_from@);
    let a = w.r.invocations[0].args.base[BufferId(z.2.0 as nat)];
    lemma_load_record(s, o, w);
    lemma_load_item(s, o, f);
    if item_read_weight(p.load, x.frame, x.ws[f]) {
        let t = choose|t: int|
            0 <= t < p.load.facts.len() && part_of(
                x.frame,
                (#[trigger] p.load.facts[t]).0.0 as u64,
                p.load.facts[t].1,
                src,
                from,
            );
        let im = p.load.facts[t];
        lemma_weight_apart(s, o, w, t, z, n);
        reveal(part_of);
        assert(byte_range(a, n as nat).contains(a));
        assert(byte_range(w.r.invocations[0].args.base[im.0], im.1.len()).contains(a));
        assert(false);
    }
}

/// **The host unit that fills the slot of the load's zero block is the one that verified startup
/// checked, and it left zeros.** `f` is its item. `z` are the unit, the slot's buffer and the inbox
/// that `zero_filled` names, of `n` bytes each. No other unit writes a byte of that slot, and what
/// it read is no weight, since the inbox shares no byte with one.
proof fn lemma_load_zeros<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    o: OpenedWith<B, K>,
    w: Served,
    f: int,
    z: (int, BufferIx, BufferIx),
    n: int,
)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
        0 <= f < s.path.view().lists.0[0].ws.len(),
        s.path.view().lists.0[0].ws[f].work is Host,
        s.path.view().lists.0[0].ws[f].work->Host_dst.addr()
            == w.r.invocations[0].args.base[BufferId(z.1.0 as nat)],
        s.path.view().lists.0[0].ws[f].work->Host_dst.len() == n,
        zero_filled(
            s.path.view().opened.1.raw,
            s.path.view().opened.1.load_plan,
            s.path.startup().spec_opened_plans().spec_checked_checkpoint().facts(),
            z,
            n,
        ),
    ensures
        s.path.view().lists.0[0].ws[f].unit == z.0,
        unit_host_built(w.d, w.r.invocations[0].plan, z.0),
        forall|i: int| 0 <= i < n ==> #[trigger] s.path.view().lists.0[0].left.get(f)[i] == 0u8,
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    let (dx, load, x) = (p.opened.1.raw, p.opened.1.load_plan, p.lists.0[0]);
    lemma_load_record(s, o, w);
    lemma_load_item(s, o, f);
    let (unit, sv) = lemma_item_ran(p, d, r, (0, f));
    let (k, u) = (p.host.0, x.ws[f].unit as int);
    let (src, from) = (x.ws[f].work->Host_from.range(), x.ws[f].work->Host_from@);
    let fill = FillAt {
        d: dx,
        at: (load, z.0),
        slot: z.1,
        inbox: z.2,
        n,
        args: r.invocations[0].args,
    };
    lemma_zero_fill(fill, s.path.startup().spec_opened_plans().spec_checked_checkpoint().facts());
    lemma_fill_free(p, d, r, f);
    lemma_slot_unit(k, unit, fill, u, src, from, sv);
    lemma_host_item(p, d, r, (0, f));
    lemma_fill_left(k, unit, fill, src, from, sv);
    let a = fill.inbox_at();
    assert(byte_range(a, n as nat).contains(a));
    lemma_read_zeros(s, o, w, f, z, n);
    lemma_zeros_moved(fill, src, from, sv);
}

/// Zeros in the source are zeros in the slot.
proof fn lemma_zeros_moved(f: FillAt, src: DevRange, from: Seq<u8>, after: SlotView)
    requires
        from.len() == src.len(),
        byte_range(f.inbox_at(), f.n as nat).subset_of(src.addrs()),
        forall|i: int|
            0 <= i < f.n ==> #[trigger] after.bytes[i] == from[f.inbox_at().offset + i
                - src.base()],
        forall|t: int| 0 <= t < from.len() ==> #[trigger] from[t] == 0,
    ensures
        forall|i: int| 0 <= i < f.n ==> #[trigger] after.bytes[i] == 0u8,
{
    assert forall|i: int| 0 <= i < f.n implies #[trigger] after.bytes[i] == 0u8 by {
        let y = addr_plus(f.inbox_at(), i);
        assert(byte_range(f.inbox_at(), f.n as nat).contains(y));
        assert(src.addrs().contains(y));
        assert(from[f.inbox_at().offset + i - src.base()] == 0);
    }
}

/// `zero_filled` gives a right fill (`FillAt::right`), and the rest of what the lemmas here need of
/// it.
proof fn lemma_zero_fill(f: FillAt, found: Seq<(usize, ArrayLayout)>)
    requires
        input_bounds_ok(f.d) && 0 <= f.at.0 < f.d.plans@.len() && args_ok(
            f.d.den(),
            f.at.0 as nat,
            f.args,
        ),
        zero_filled(f.d, f.at.0, found, (f.at.1, f.slot, f.inbox), f.n),
    ensures
        f.right() && f.n > 0 && f.args.base.contains_key(BufferId(f.slot.0 as nat)),
        only_upload_writes(f.d.den(), f.at.0 as nat, f.at.1, 0, BufferId(f.slot.0 as nat)),
        buffer_bytes(f.args, f.d.den().plans[f.at.0].frame, BufferId(f.slot.0 as nat))
            == byte_range(f.slot_at(), f.n as nat),
        buffer_bytes(f.args, f.d.den().plans[f.at.0].frame, BufferId(f.inbox.0 as nat))
            == byte_range(f.inbox_at(), f.n as nat),
        f.inbox.0 < f.d.plans@[f.at.0].frame.buffers@.len(),
        forall|x: int|
            0 <= x < found.len() ==> tiles_apart(
                f.d.plans@[f.at.0].frame.den(),
                BufferId(f.inbox.0 as nat),
                BufferId((#[trigger] found[x]).1.buffer as nat),
            ),
{
    let (d, q) = (f.d, f.at.0);
    reveal(zero_filled);
    assert(const_len(d.plans@[q].frame, f.slot.0 as int, f.n) && f.n > 0) by {
        reveal(slot_whole);
    }
    assert(f.slot.0 < d.plans@[q].frame.buffers@.len() && f.inbox.0
        < d.plans@[q].frame.buffers@.len()) by {
        reveal(const_len);
    }
    lemma_const_bytes(d, q as nat, f.args, f.slot.0, f.n);
    lemma_const_bytes(d, q as nat, f.args, f.inbox.0, f.n);
    lemma_plan_den(d.plans@[q]);
    assert(d.den().plans[q] == d.plans@[q].den()) by {
        reveal(DeploymentData::den);
    }
    assert(d.den().plans[q].frame.buffers.contains_key(BufferId(f.slot.0 as nat))
        && d.den().plans[q].frame.buffers.contains_key(BufferId(f.inbox.0 as nat))) by {
        reveal(FrameData::den);
    }
    lemma_tiles_disjoint(
        d.den(),
        q as nat,
        f.args,
        BufferId(f.inbox.0 as nat),
        BufferId(f.slot.0 as nat),
    );
    reveal(FillAt::right);
}

/// The load's record as the session keeps it: it is on the list, was built from its plan, is one of
/// the run's, and its plan is one that the session opened.
proof fn lemma_load_listed<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_holds(p, d, r) && p.lists.0.len() > 0,
    ensures
        listed(p.host, p.sides, p.lists, d) && works_planned(
            d,
            p.sides,
            p.host,
            p.opened.0,
            (p.lists.0, p.lists.2),
        ) && runs_subs(r, p.lists.2),
        plans_run(d, p.lists.2) && p.lists.2.len() > 0 && p.lists.2[0].plan
            == r.invocations[0].plan,
        opened_ok::<B, K>(p.opened.0, p.opened.1, p.host.0) && p.opened.1.deployment == d,
        forall|j: int|
            0 <= j < p.sides.hosts().len() ==> is_host(
                d.devices,
                (#[trigger] p.sides.hosts()[j]).host(),
            ),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, d);
    reveal(runs_subs);
}

/// A host unit of the load is built as its plan says.
proof fn lemma_fill_built<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    f: int,
)
    requires
        path_holds(p, d, r),
        p.lists.0.len() > 0 && 0 <= f < p.lists.0[0].placed.len() && f < p.lists.0[0].ws.len(),
        p.lists.0[0].ws[f].work is Host,
    ensures
        built_item::<B, K>(d, r, p.sides, p.host, 0, p.lists.0[0].ws, f),
{
    lemma_load_listed(p, d, r);
    lemma_planned_at(d, r, p.sides, p.host, p.opened.0, p.lists, 0);
    reveal(built);
}

/// A host unit of the load runs on the host that its item names, and has an event.
proof fn lemma_fill_on_host<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    f: int,
)
    requires
        path_holds(p, d, r),
        p.lists.0.len() > 0 && 0 <= f < p.lists.0[0].placed.len() && f < p.lists.0[0].ws.len(),
        p.lists.0[0].ws[f].work is Host,
    ensures
        ({
            let (wf, q) = (p.lists.0[0].ws[f], r.invocations[0].plan);
            plan_event(d, q, wf.unit as int, 0) && on_host(
                d,
                q,
                wf.unit as int,
                owner_id(p.sides, wf.owner),
            )
        }),
{
    let (s, wf) = (p.sides, p.lists.0[0].ws[f]);
    let (u, q) = (wf.unit as int, r.invocations[0].plan);
    let h = owner_id(s, wf.owner);
    lemma_fill_built(p, d, r, f);
    assert(u < d.plans[q as int].units.len() && wf.local < contract_of(d, q, u).events.len()
        && parts(d, r, occurrence(0, wf)).contains(h)) by {
        reveal(built_item);
    }
    let k = contract_of(d, q, u);
    assert(is_host(d.devices, h) && k.events.len() == 1 && k.events[0].launches.len() == 1
        && k.events[0].launches[0].device == h) by {
        lemma_load_listed(p, d, r);
        lemma_listed_item(p.host, s, p.lists, d, 0, f);
        let (unit, sv) = lemma_item_ran(p, d, r, (0, f));
        p.host.0.lemma_sent(
            unit,
            r.invocations[0].args,
            wf.work->Host_from.range(),
            sv.range,
            arbitrary(),
        );
        lemma_item_parts(s, 0, wf);
        assert(launched_on(k.events[0], h));
    }
    reveal(on_host);
}

/// **A host unit of the load asks nothing of the memory that it starts from** (`host_units_free`),
/// and has one event.
proof fn lemma_fill_free<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    f: int,
)
    requires
        path_holds(p, d, r),
        p.lists.0.len() > 0 && 0 <= f < p.lists.0[0].placed.len() && f < p.lists.0[0].ws.len(),
        p.lists.0[0].ws[f].work is Host,
    ensures
        r.invocations[0].plan < p.opened.1.raw.plans@.len(),
        contract_of(
            d,
            r.invocations[0].plan,
            p.lists.0[0].ws[f].unit as int,
        ).events[0].int_pre.len() == 0,
        plan_event(d, r.invocations[0].plan, p.lists.0[0].ws[f].unit as int, 0),
{
    let (wf, q) = (p.lists.0[0].ws[f], r.invocations[0].plan);
    lemma_fill_on_host(p, d, r, f);
    lemma_load_listed(p, d, r);
    assert(p.opened.1.raw.den() == d && readout_facts(p.opened.1.raw)) by {
        reveal(opened_ok);
    }
    assert(q < p.opened.1.raw.plans@.len()) by {
        reveal(plans_run);
        reveal(DeploymentData::den);
    }
    lemma_opened_host_free::<B, K>(p.opened.0, p.opened.1, p.host.0);
    lemma_host_event_free(p.opened.1.raw, q as int, wf.unit as int, 0, owner_id(p.sides, wf.owner));
}

/// **Record 0 of a session that was just opened** runs the load plan, at the top of each
/// parameter's range, and verified startup's facts about the plan data hold.
proof fn lemma_load_record<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>, w: Served)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
    ensures
        ({
            let (p, r) = (s.path.view(), w.r);
            let (dx, load) = (p.opened.1.raw, p.opened.1.load_plan);
            &&& p.lists.0.len() == 1 && p.lists.2.len() == 1 && r.invocations.len() == 1
                && r.invocations[0].plan == load && 0 <= load < dx.plans@.len()
            &&& r.invocations[0].args == frame_args(p.lists.0[0].frame)
            &&& dx.den() == w.d && input_bounds_ok(dx) && copies_ok(dx) && args_ok(
                w.d,
                load as nat,
                r.invocations[0].args,
            )
            &&& load_ints_ok(
                dx,
                load,
                s.path.startup().spec_opened_plans().spec_checked_checkpoint().facts(),
            )
        }),
{
    let (p, r) = (s.path.view(), w.r);
    lemma_one_record(s, o);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, r);
    lemma_listed_number(p.host, p.sides, p.lists, w.d);
    lemma_path_args(p, w.d, r);
    lemma_records_args(w.d, r);
    s.path.lemma_view_opened();
    assert(p.lists.2[0].args == r.invocations[0].args && p.lists.2[0].plan
        == r.invocations[0].plan);
    assert(invocation_args_ok(w.d, r.invocations[0]));
    assert(p.opened.1.raw.den() == w.d) by {
        reveal(opened_ok);
    }
    assert(copies_ok(p.opened.1.raw) && readout_facts(p.opened.1.raw) && load_ints_ok(
        p.opened.1.raw,
        p.opened.1.load_plan,
        s.path.startup().spec_opened_plans().spec_checked_checkpoint().facts(),
    )) by {
        reveal(opened);
    }
    assert(p.lists.2[0].plan < p.opened.1.raw.plans@.len()) by {
        reveal(plans_run);
        reveal(DeploymentData::den);
    }
}

/// What the load says of its host item `f`, in the path of the opened session.
proof fn lemma_load_item<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>, f: int)
    requires
        opened(s, o),
        0 <= f < s.path.view().lists.0[0].ws.len(),
        s.path.view().lists.0[0].ws[f].work is Host,
    ensures
        f < s.path.view().lists.0[0].placed.len(),
        frame_args(s.path.view().lists.0[0].frame).ints == ints_den(
            top_ints_of(s.path.view().opened.1.raw.plans@[s.path.view().opened.1.load_plan].frame),
        ),
        item_read_weight(
            s.path.view().load,
            s.path.view().lists.0[0].frame,
            s.path.view().lists.0[0].ws[f],
        ) || item_read_zeros(s.path.view().lists.0[0].ws[f]),
{
    reveal(opened);
    lemma_later_parts(o.path.1, s.path.view());
    lemma_loaded_item(
        o.path,
        o.tables,
        InvocationSteps { steps: seq![StepId(0)], names: load_names() },
        f,
    );
}

/// **No weight's bytes are where the load's zero block is**: weight `t` lies in its buffer
/// (`lemma_loaded_fit`), and that buffer shares no byte with the inbox.
proof fn lemma_weight_apart<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    o: OpenedWith<B, K>,
    w: Served,
    t: int,
    z: (int, BufferIx, BufferIx),
    n: int,
)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
        0 <= t < s.path.view().load.facts.len(),
        w.r.invocations[0].args.ints == ints_den(
            top_ints_of(s.path.view().opened.1.raw.plans@[s.path.view().opened.1.load_plan].frame),
        ),
        zero_filled(
            s.path.view().opened.1.raw,
            s.path.view().opened.1.load_plan,
            s.path.startup().spec_opened_plans().spec_checked_checkpoint().facts(),
            z,
            n,
        ),
    ensures
        ({
            let (args, im) = (w.r.invocations[0].args, s.path.view().load.facts[t]);
            &&& im.0.0 <= u64::MAX
            &&& byte_range(args.base[im.0], im.1.len()).disjoint(
                byte_range(args.base[BufferId(z.2.0 as nat)], n as nat),
            )
        }),
{
    let (p, args) = (s.path.view(), w.r.invocations[0].args);
    let (dx, load, im) = (p.opened.1.raw, p.opened.1.load_plan, p.load.facts[t]);
    let (found, f) = (
        s.path.startup().spec_opened_plans().spec_checked_checkpoint().facts(),
        dx.plans@[load].frame,
    );
    lemma_load_record(s, o, w);
    s.path.lemma_view_opened();
    lemma_load_fix(
        s.path.startup().spec_opened_plans().spec_checked_checkpoint(),
        s.path.startup().opened_from().files,
    );
    assert(im.0 == BufferId(found[t].1.buffer as nat));
    assert(im.0.0 < f.buffers@.len() && (buffer_span(
        args,
        f.den(),
        f.buffers@[im.0.0 as int].den(),
    ) matches Some((lo, hi)) && im.1.len() <= hi - lo)) by {
        reveal(opened);
        lemma_later_parts(o.path.1, p);
        lemma_loaded_fit(
            o.path,
            o.tables,
            InvocationSteps { steps: seq![StepId(0)], names: load_names() },
            t,
            args,
        );
    }
    let fill = FillAt { d: dx, at: (load, z.0), slot: z.1, inbox: z.2, n, args };
    lemma_zero_fill(fill, found);
    let inbox = BufferId(z.2.0 as nat);
    lemma_plan_den(dx.plans@[load]);
    assert(w.d.plans[load].frame == f.den()) by {
        reveal(DeploymentData::den);
    }
    assert(f.den().buffers.contains_key(im.0) && f.den().buffers[im.0]
        == f.buffers@[im.0.0 as int].den() && f.den().buffers.contains_key(inbox)) by {
        reveal(FrameData::den);
    }
    lemma_tiles_disjoint(w.d, load as nat, args, inbox, im.0);
    let (lo, hi) = buffer_span(args, f.den(), f.den().buffers[im.0])->Some_0;
    assert(args.base.contains_key(im.0));
    assert(buffer_bytes(args, f.den(), im.0) == byte_range(args.base[im.0], (hi - lo) as nat));
    assert forall|x: Addr| #[trigger]
        byte_range(args.base[im.0], im.1.len()).contains(x) implies !byte_range(
        args.base[inbox],
        n as nat,
    ).contains(x) by {
        assert(buffer_bytes(args, f.den(), im.0).contains(x));
        assert(!buffer_bytes(args, f.den(), inbox).contains(x));
    }
}

/// **An upload of the load that states integers passed**: it copied zeros, and its facts hold of
/// them.
proof fn lemma_load_checked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    o: OpenedWith<B, K>,
    w: Served,
    at: (DeviceId, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
        w.r.logs.contains_key(at.0) && 0 <= at.1 < w.r.logs[at.0].len(),
        copy_entry(w.r.logs[at.0][at.1], c.0, c.1, c.2, c.3),
        !unit_host_built(
            w.d,
            w.r.invocations[w.r.logs[at.0][at.1]->Op_at.step as int].plan,
            w.r.logs[at.0][at.1]->Op_at.unit as int,
        ),
    ensures
        ({
            let (e, r) = (w.r.logs[at.0][at.1]->Op_at, w.r);
            let st = r.invocations[e.step as int];
            upload_checked(
                contract_of(w.d, st.plan, e.unit as int).events[e.local as int],
                st.args,
                c.1,
                c.2,
                c.3,
                log_left(w.d, r, at.0, at.1),
            )
        }),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    let held = log_left(d, r, at.0, at.1);
    if is_restore_upload_entry(d, r, at) {
        lemma_restore_upload_checked(p, d, r, at, c);
    } else {
        lemma_load_record(s, o, w);
        let (q, i) = lemma_upload_listed(p, d, r, at, c);
        reveal(upload_of);
        let (x, args, load, dx) = (
            p.lists.0[0],
            r.invocations[0].args,
            p.opened.1.load_plan,
            p.opened.1.raw,
        );
        let (f, u, j) = (
            x.ws[i].work->Upload_fill as int,
            x.ws[i].unit as int,
            x.ws[i].local as int,
        );
        let kd = dx.contracts@[dx.plans@[load].units@[u].contract.0 as int];
        let ev = contract_of(d, load as nat, u).events[j];
        lemma_load_upload(p, d, r, i, at.0);
        if ev.int_post.len() == 0 {
            reveal(upload_checked);
        } else {
            let found = s.path.startup().spec_opened_plans().spec_checked_checkpoint().facts();
            assert(copy_states(kd.events@[j])) by {
                reveal(copy_states);
            }
            reveal(load_ints_ok);
            let (z, n) = choose|z: (BufferIx, BufferIx), n: int| #[trigger]
                zeros_copied(dx, load, found, kd, z, n);
            lemma_copied_checked(s, o, w, (i, at.0), z, n, held);
        }
    }
}

/// The case of an upload that `zeros_copied` speaks of: upload item `it.0` of the load, on device
/// `it.1`.
proof fn lemma_copied_checked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    o: OpenedWith<B, K>,
    w: Served,
    it: (int, DeviceId),
    z: (BufferIx, BufferIx),
    n: int,
    held: Mem,
)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
        0 <= it.0 < s.path.view().lists.0[0].ws.len(),
        s.path.view().lists.0[0].ws[it.0].work is Upload,
        owner_id(s.path.view().sides, s.path.view().lists.0[0].ws[it.0].owner) == it.1,
        !unit_host_built(
            w.d,
            w.r.invocations[0].plan,
            s.path.view().lists.0[0].ws[it.0].unit as int,
        ),
        ({
            let (dx, load, x) = (
                s.path.view().opened.1.raw,
                s.path.view().opened.1.load_plan,
                s.path.view().lists.0[0],
            );
            let f = x.ws[it.0].work->Upload_fill as int;
            &&& zeros_copied(
                dx,
                load,
                s.path.startup().spec_opened_plans().spec_checked_checkpoint().facts(),
                dx.contracts@[dx.plans@[load].units@[x.ws[it.0].unit as int].contract.0 as int],
                z,
                n,
            )
            &&& x.ws[f].work is Host && x.left.get(f).len() == x.ws[f].work->Host_dst.len()
                == x.ws[it.0].work->Upload_dst.len()
        }),
    ensures
        ({
            let x = s.path.view().lists.0[0];
            let (u, f) = (x.ws[it.0].unit as int, x.ws[it.0].work->Upload_fill as int);
            upload_checked(
                contract_of(w.d, w.r.invocations[0].plan, u).events[x.ws[it.0].local as int],
                w.r.invocations[0].args,
                x.ws[f].work->Host_dst,
                x.ws[it.0].work->Upload_dst,
                x.left.get(f),
                held,
            )
        }),
{
    let (p, d, r, i) = (s.path.view(), w.d, w.r, it.0);
    let (dx, load, x, args) = (
        p.opened.1.raw,
        p.opened.1.load_plan,
        p.lists.0[0],
        r.invocations[0].args,
    );
    let (u, f) = (x.ws[i].unit as int, x.ws[i].work->Upload_fill as int);
    let (slot, dst) = (x.ws[f].work->Host_dst, x.ws[i].work->Upload_dst);
    let kd = dx.contracts@[dx.plans@[load].units@[u].contract.0 as int];
    let found = s.path.startup().spec_opened_plans().spec_checked_checkpoint().facts();
    lemma_load_record(s, o, w);
    lemma_load_upload(p, d, r, i, it.1);
    reveal(zeros_copied);
    let (fu, inbox) = choose|fu: int, inbox: BufferIx| #[trigger]
        zero_filled(dx, load, found, (fu, z.1, inbox), n);
    let fill = FillAt { d: dx, at: (load, fu), slot: z.1, inbox, n, args };
    lemma_zero_fill(fill, found);
    lemma_const_bytes(dx, load as nat, args, z.0.0, n);
    lemma_upload_places::<B>(dx, (load, u), args, it.1, (slot, dst), z, n);
    lemma_load_zeros(s, o, w, f, (fu, z.1, inbox), n);
    lemma_load_item(s, o, f);
    assert(params_are(top_ints_of(dx.plans@[load].frame), args)) by {
        reveal(params_are);
    }
    lemma_zeros_pass(kd, fill, u, z.0, (dst, slot), x.left.get(f), held);
}

/// The upload's facts hold after it if the slot has zeros. The upload writes no byte of the slot,
/// because only the slot's fill writes it. Where no memory meets the upload's precondition, nothing
/// is asked.
proof fn lemma_zeros_pass(
    kd: ContractData,
    f: FillAt,
    u: int,
    to: BufferIx,
    c: (DevRange, DevRange),
    bytes: Seq<u8>,
    held: Mem,
)
    requires
        f.at.0 >= 0 && contract_of(f.d.den(), f.at.0 as nat, u) == kd.den() && kd.den().events[0]
            == kd.events@[0].den(),
        plan_event(f.d.den(), f.at.0 as nat, u, 0) && args_ok(f.d.den(), f.at.0 as nat, f.args) && u
            != f.at.1,
        only_upload_writes(f.d.den(), f.at.0 as nat, f.at.1, 0, BufferId(f.slot.0 as nat)),
        buffer_bytes(f.args, f.d.den().plans[f.at.0].frame, BufferId(f.slot.0 as nat))
            == byte_range(f.slot_at(), f.n as nat),
        writes_all(kd.den().events[0], f.args, c.0),
        hold_of_zeros(
            kd.events@[0].int_post@,
            top_ints_of(f.d.plans@[f.at.0].frame),
            to,
            f.slot,
            f.n,
        ),
        params_are(top_ints_of(f.d.plans@[f.at.0].frame), f.args),
        f.args.base.contains_key(BufferId(to.0 as nat)) && f.args.base[BufferId(to.0 as nat)]
            == c.0.addr(),
        f.args.base.contains_key(BufferId(f.slot.0 as nat)) && f.slot_at() == c.1.addr()
            && c.1.len() == f.n && bytes.len() == f.n,
        forall|i: int| 0 <= i < f.n ==> #[trigger] bytes[i] == 0u8,
    ensures
        upload_checked(kd.den().events[0], f.args, c.1, c.0, bytes, held),
{
    let ev = kd.den().events[0];
    if exists|m: Mem| #[trigger] ints_hold(ev.int_pre, m, f.args) {
        let m = choose|m: Mem| #[trigger] ints_hold(ev.int_pre, m, f.args);
        assert(views_write_bytes(m, f.args, ev.writes) == c.0.addrs());
        lemma_not_written(f, u, m);
        assert(c.1.addrs() == byte_range(f.slot_at(), f.n as nat));
        assert forall|x: Addr| #[trigger] c.1.addrs().contains(x) implies !c.0.addrs().contains(
            x,
        ) by {}
        assert(c.1.addrs().disjoint(c.0.addrs()));
        lemma_zeros_checked(
            kd,
            top_ints_of(f.d.plans@[f.at.0].frame),
            (to, f.slot),
            f.args,
            c,
            bytes,
            held,
        );
    } else {
        reveal(upload_checked);
    }
}

/// What the plan says of upload item `i` of the load: its event is the one in the plan data, with
/// one launch that has a peer, and it copies from the slot that its fill wrote to the item's
/// destination.
proof fn lemma_load_upload<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    i: int,
    dev: DeviceId,
)
    requires
        path_holds(p, d, r),
        p.lists.0.len() > 0 && 0 <= i < p.lists.0[0].ws.len() && r.invocations[0].plan
            < p.opened.1.raw.plans@.len(),
        p.lists.0[0].ws[i].work is Upload,
        owner_id(p.sides, p.lists.0[0].ws[i].owner) == dev,
        p.opened.1.raw.den() == d && input_bounds_ok(p.opened.1.raw),
    ensures
        ({
            let (dx, q, ws) = (p.opened.1.raw, r.invocations[0].plan, p.lists.0[0].ws);
            let (u, j, dst, f) = (
                ws[i].unit as int,
                ws[i].local as int,
                ws[i].work->Upload_dst,
                ws[i].work->Upload_fill as int,
            );
            let (k, kd) = (
                contract_of(d, q, u),
                dx.contracts@[dx.plans@[q as int].units@[u].contract.0 as int],
            );
            &&& u < dx.plans@[q as int].units@.len() && 0 <= j < kd.events@.len() && k == kd.den()
                && k.events.len() == kd.events@.len()
            &&& k.events[j] == kd.events@[j].den() && k.events[j].int_post.len()
                == kd.events@[j].int_post@.len()
            &&& k.events[j].launches.len() == 1 && k.events[j].launches[0].peer is Some
                && kd.events@[j].launches@.len() == 1 && kd.events@[j].launches@[0].peer is Some
            &&& f < ws.len() && ws[f].work is Host && copy_right::<B>(
                k.events[j].launches,
                dev,
                r.invocations[0].args,
                ws[f].work->Host_dst,
                dst,
            )
            &&& writes_all(k.events[j], r.invocations[0].args, dst) && plan_event(d, q, u, j)
        }),
{
    let (s, l) = (p.sides, p.lists);
    let ws = l.0[0].ws;
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_records_are(l.2, r);
    lemma_listed_number(p.host, s, l, d);
    assert(runs_subs(r, l.2)) by {
        reveal(runs_subs);
    }
    lemma_planned_at(d, r, s, p.host, p.opened.0, l, 0);
    assert(built_item::<B, K>(d, r, s, p.host, 0, ws, i)) by {
        reveal(built);
    }
    lemma_item_parts(s, 0, ws[i]);
    reveal(built_item);
    let (dx, q, u, j) = (
        p.opened.1.raw,
        r.invocations[0].plan as int,
        ws[i].unit as int,
        ws[i].local as int,
    );
    lemma_plan_den(dx.plans@[q]);
    assert(d.plans[q] == dx.plans@[q].den()) by {
        reveal(DeploymentData::den);
    }
    lemma_bounds_unit(dx, q, u);
    lemma_unit_contract(dx, q, u);
    let kd = dx.contracts@[dx.plans@[q].units@[u].contract.0 as int];
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[j]);
    assert(is_upload(d, r, occurrence(0, ws[i])));
    reveal(is_upload);
    lemma_launch_den(kd.events@[j].launches@[0]);
}

/// The load record's entries are its plan's, and each copies bytes that verified startup checked
/// against the pinned files.
pub(in crate::execution_state) proof fn lemma_open_records<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, o: OpenedWith<B, K>, w: Served)
    requires
        opened(s, o),
        s.is_run(w),
        path_holds(s.path.view(), w.d, w.r),
    ensures
        records_right(w),
{
    let (p, d, r) = (s.path.view(), w.d, w.r);
    lemma_path(p, d, r);
    lemma_path_args(p, d, r);
    reveal(records_right);
    assert(entries_checked(d, r)) by {
        reveal(entries_checked);
        assert forall|dev: DeviceId, n: int|
            r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && (
            #[trigger] r.logs[dev][n]) is Op implies entry_checked(d, r, dev, n) by {
            let e = r.logs[dev][n]->Op_at;
            let st = r.invocations[e.step as int];
            reveal(entry_checked);
            assert forall|code: Seq<u8>, slot: DevRange, dst: DevRange, bytes: Seq<u8>| #[trigger]
                copy_entry(r.logs[dev][n], code, slot, dst, bytes) && !unit_host_built(
                    d,
                    st.plan,
                    e.unit as int,
                ) implies upload_checked(
                contract_of(d, st.plan, e.unit as int).events[e.local as int],
                st.args,
                slot,
                dst,
                bytes,
                log_left(d, r, dev, n),
            ) by {
                lemma_load_checked(s, o, w, (dev, n), (code, slot, dst, bytes));
            }
        }
    }
}

} // verus!
