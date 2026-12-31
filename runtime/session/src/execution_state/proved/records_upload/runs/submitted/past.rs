//! **The tables of a record while it runs** (`lemma_cells_on_past`, `lemma_pages_on_past`). Where
//! an op of the record starts, on the op's own past, the GPU's copy of its block has the batch's
//! tables that the block was checked with, and the block table has the pages of its batched
//! requests.
//!
//! For finished records the session has these words already (`tables_hold`, `block_everywhere`,
//! `slots_checked`), but that proof rests on a run in which no two calls race. A proof that a copy
//! concurrent with a step does not race cannot use it, because it would assume what it shows. So
//! nothing here asks that a record ended. The words are read off the GPU's log: what the log had
//! left before the record's own copies (`tables_logged`, noted when the record is handed in), the
//! bytes of that copy (`lemma_chain_staged`), and that no later entry of the record writes either
//! (`lemma_own_leaves`). What the log left is in the op's past (`log_there::lemma_left_on_past`),
//! whatever ran at the same time.
//!
//! **It holds of a record that was handed in half**, since its ops may run too. The notes of the
//! updates do not speak of such a record, so the words are kept record by record.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
mod sent;
mod chain;

use super::*;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::names::{lemma_load_kind, lemma_one_record};
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::records::{lemma_logged_listed, lemma_logs_later};
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::records_upload_staged::{
    checked_for, checked_of, lemma_checked_for, lemma_planned_args, table_there,
};
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::serving_paged::lemma_pages_at;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::slots::plan_facts;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::written::{goes_on, lemma_made_goes_on, lemma_sent_goes_on};
use crate::execution_state::proved::records_upload_staged::Checked;
#[cfg(verus_keep_ghost)]
use crate::execution_state::clauses::judged_at;
use crate::execution_state::steps::open::OpenedWith;
#[cfg(verus_keep_ghost)]
use crate::execution_state::steps::{open::opened, run::alike};
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::records_upload::{
    lemma_block_somewhere, lemma_cells_in_copy, lemma_upload_off_host, store_checked, tables_at,
    words_of,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::concurrent_copies::pre_and_apart;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::inbox_given::{inbox_given, part_taken};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::words::copied_before;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::rows_list;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::run_same::lemma_same_sent;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::sources::pages_at;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_pages::{slot_table, slots_here};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::{lemma_left_staged, lemma_left_stays, log_stays};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::last_stager::lemma_left_leaves;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_fit::log_there::log_readable;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::byte_in;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::block_table::pages_there;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::cell_facts::{same_place, same_tables_at};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::buffer_holds_words;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::page_words::buffer_word;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::cells_match;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{
    block_checked, block_in, part_in_memory, stores_match,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{
    chain_ok, part_of, part_opened, places_opened, stands_before,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_uploads::upload_ends;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_of::{facts_on_table, rows_apart};
use coral_runtime_table_checks::staged_facts::{
    apart_kv::KvIds,
    record_cells::{CellTables, WindowAt},
    record_check::{InboxPart, InvocationCheckInputs},
    record_open::UploadChain,
    record_uploads::BlockUpload,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{events_in_order, run_of_record};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::built_of::lemma_events_in_order_lines;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::owner_order::lemma_owner_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::two_queues::off_step_stream;
use coral_runtime_runner::runner::order::buffers::{Touches, SlotUses};
use coral_runtime_runner::runner::{graph::RunEvent, record::EventWork};
use coral_plan_units::paged_read::TableAt;
use coral_runtime_plugin::plugin::backend::InvocationFrame;
use coral_plan_dataflow::kept_named::PageKey;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::names_slots;
use coral_runtime_execution::session::covers::JudgedTables;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_spec::execution::host::HostWorkEntry;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_mem;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use chain::{
    lemma_args_are, lemma_byte_to_reader, lemma_chain_device, lemma_chain_logged,
    lemma_chain_staged,
};

#[cfg(verus_keep_ghost)]
use sent::{
    lemma_kept_before, lemma_old_copy, lemma_places_right, lemma_same_record, lemma_slot_on_past,
    lemma_submitted_plans, lemma_table_on_past, lemma_table_sent, lemma_token_noted,
    lemma_updates_run_none, lemma_written_lens,
};

verus! {

// ---------------------------------------------------------------- What the walk reads
/// What the lemmas here read of the session's path and its plans.
pub(in crate::execution_state) open spec fn path_read<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    path_holds(p, d, r) && plan_facts(p, d) && input_bounds_ok(p.opened.1.raw)
}

/// Every occurrence in entry `at` is of record `k`, and none is event `by`.
spec fn entry_of_record(r: Run, at: (DeviceId, int), k: int, by: (int, int)) -> bool {
    forall|e: EventRef| #[trigger]
        entry_has(r.logs[at.0][at.1], e) ==> e.step == k && !(e.unit == by.0 && e.local == by.1)
}

/// If nothing writes a buffer, then only the event at `(-1, -1)`, which does not exist, writes it.
proof fn lemma_never_is_only(d: Deployment, q: nat, b: BufferId)
    requires
        never_written(d, q, b),
    ensures
        only_upload_writes(d, q, -1, -1, b),
{
    reveal(never_written);
    reveal(only_upload_writes);
}

// ---------------------------------------------------------------- 1. An entry of the record leaves
// what its plan does not write
/// **An entry of record `k` leaves a byte as it is if, of all events of its plan, only `by` writes
/// the byte's buffer**, and `by` is not in the entry. The entry neither staged the byte nor may
/// store to it.
proof fn lemma_own_leaves<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    k: int,
    of: (BufferId, (int, int)),
    x: Addr,
)
    requires
        path_read(p, d, r) && copies_ask_none(p, d),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len() && !is_host(d.devices, at.0),
        0 < k < p.lists.0.len() && !is_update(p, r, k),
        entry_of_record(r, at, k, of.1),
        only_upload_writes(d, r.invocations[k].plan, of.1.0, of.1.1, of.0),
        buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            of.0,
        ).contains(x),
    ensures
        leaves(d, r, r.logs[at.0][at.1], x),
{
    let (ent, st) = (r.logs[at.0][at.1], r.invocations[k]);
    lemma_free_copies(p, d, r, k);
    lemma_record_args(p, d, r, k);
    if !leaves(d, r, ent, x) {
        let (e, m) = if stages(ent, x) {
            (ent->Op_at, arbitrary::<Mem>())
        } else {
            lemma_stored_by(d, r, ent, x)
        };
        assert(entry_has(ent, e)) by {
            reveal(entry_has);
        }
        let qi = lemma_logged_item(p, d, r, at, e);
        lemma_item_event(p, d, r, qi);
        assert(plan_event(d, st.plan, e.unit as int, e.local as int));
        if stages(ent, x) {
            lemma_staged_writes(p, d, r, at, x);
            lemma_copy_is_first(p, d, r, at, e);
            assert(contract_of(d, st.plan, e.unit as int).events[0].int_pre.len() == 0) by {
                lemma_upload_off_host(d, r, e);
                assert(event_of(d, r, e) == contract_of(d, st.plan, e.unit as int).events[0]);
                reveal(is_upload);
                assert(contract_of(d, st.plan, e.unit as int) == contract_of(
                    d,
                    r.invocations[k].plan,
                    e.unit as int,
                ));
            }
        }
        assert(ints_hold(event_of(d, r, e).int_pre, m, st.args) && views_write_bytes(
            m,
            st.args,
            event_of(d, r, e).writes,
        ).contains(x));
        reveal(only_upload_writes);
        assert(event_of(d, r, e) == contract_of(d, st.plan, e.unit as int).events[e.local as int]);
        assert(false);
    }
}

/// The entries `n.0` to `n.1 - 1`, if all are the record's, keep the byte in what the log left.
proof fn lemma_kept_between<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, (int, int)),
    k: int,
    of: (BufferId, (int, int)),
    x: Addr,
)
    requires
        path_read(p, d, r) && copies_ask_none(p, d),
        r.logs.contains_key(at.0) && 0 <= at.1.0 <= at.1.1 <= r.logs[at.0].len() && !is_host(
            d.devices,
            at.0,
        ),
        0 < k < p.lists.0.len() && !is_update(p, r, k),
        forall|m: int| at.1.0 <= m < at.1.1 ==> #[trigger] entry_of_record(r, (at.0, m), k, of.1),
        only_upload_writes(d, r.invocations[k].plan, of.1.0, of.1.1, of.0),
        buffer_bytes(
            r.invocations[k].args,
            d.plans[r.invocations[k].plan as int].frame,
            of.0,
        ).contains(x),
        log_left(d, r, at.0, at.1.0).bytes.contains_key(x),
    ensures
        log_left(d, r, at.0, at.1.1).bytes.contains_key(x) && log_left(d, r, at.0, at.1.1).bytes[x]
            == log_left(d, r, at.0, at.1.0).bytes[x],
    decreases at.1.1 - at.1.0,
{
    let (g, n) = at;
    if n.0 < n.1 {
        lemma_kept_between(p, d, r, (g, (n.0, n.1 - 1)), k, of, x);
        assert(entry_of_record(r, (g, n.1 - 1), k, of.1));
        lemma_own_leaves(p, d, r, (g, n.1 - 1), k, of, x);
        lemma_left_leaves(d, r, g, n.1 - 1, x);
    }
}

// ---------------------------------------------------------------- 2. The copy that stands before a
// reader
/// The logs of the path's run list their occurrences in the plans' order.
proof fn lemma_path_ordered<B: Backend, K: HostKernel<B>>(p: PathView<B, K>, d: Deployment, r: Run)
    requires
        path_holds(p, d, r),
    ensures
        logs_ordered(r),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_sides_in_order(&p.sides, r);
    lemma_logs_ordered(r);
}

/// What the lists say of the entry that holds a reader: the item that placed it, the reader's own
/// item, and that a replay has only launches between them. `before`: the item that was placed, the
/// reader's item and the first item of the entry.
proof fn lemma_reader_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    e: EventRef,
) -> (r0: (int, int, int))
    requires
        path_holds(p, d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len() && !is_host(d.devices, at.0),
        entry_has(r.logs[at.0][at.1], e),
    ensures
        e.step < p.lists.0.len(),
        ({
            let x = p.lists.0[e.step as int];
            &&& 0 <= r0.2 <= r0.0 < x.placed.len() && r0.2 <= r0.1 < x.ws.len()
            &&& e == occurrence(e.step, x.ws[r0.1]) && owner_id(p.sides, x.ws[r0.1].owner) == at.0
                && x.ws[r0.1].owner is Device && owner_in(p.sides, x.ws[r0.1].owner)
            &&& events_in_order(e.step, x.ws)
            &&& forall|i: int| r0.2 <= i < r0.1 ==> (#[trigger] x.ws[i]).work is Launch
        }),
        forall|e2: EventRef| #[trigger] entry_has(r.logs[at.0][at.1], e2) ==> e2.step == e.step,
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
        assert forall|e2: EventRef| #[trigger] entry_has(ent, e2) implies e2.step == q by {
            reveal(entry_has);
            let j2 = choose|j2: int|
                0 <= j2 < ent->Replay_launches.len() && (#[trigger] ent->Replay_launches[j2]).0
                    == e2;
            let y = lemma_replay_lists_on(rec, first, run, at.0, ent, j2);
            lemma_item_parts(s, rec.0, rec.2[y]);
        }
        let j2 = choose|j2: int|
            0 <= j2 < ent->Replay_launches.len() && (#[trigger] ent->Replay_launches[j2]).0 == e;
        assert(0 <= j2 < ent->Replay_launches.len() && ent->Replay_launches[j2].0 == e) by {
            reveal(entry_has);
        }
        let x = lemma_replay_lists_on(rec, first, run, at.0, ent, j2);
        lemma_item_parts(s, rec.0, rec.2[x]);
        lemma_run_event(rec, first, run, at.0, x);
        lemma_run_event(rec, first, run, at.0, i);
        assert forall|y: int| first <= y < x implies (#[trigger] rec.2[y]).work is Launch by {
            lemma_run_event(rec, first, run, at.0, y);
        }
        (i, x, first)
    } else {
        let qi = lemma_logged_item(p, d, r, at, e);
        reveal(own_entry);
        reveal(entry_has);
        lemma_logged_entry(p.host, s, l.0, l.1, owner, n);
        let w = p.lists.0[qi.0].ws[qi.1];
        lemma_item_parts(s, qi.0 as nat, w);
        assert(w.owner is Device && owner_in(s, w.owner)) by {
            lemma_item_on_gpu(p, d, r, qi);
        }
        (qi.1, qi.1, qi.1)
    }
}

/// Event `y` of a run of launches is a launch, on the run's one device.
proof fn lemma_run_event(
    rec: (nat, InvocationFrame, Seq<EventWork>),
    first: int,
    run: Seq<RunEvent>,
    dev: DeviceId,
    y: int,
)
    requires
        run_of_record(rec, first, run, dev) && first <= y < first + run.len(),
    ensures
        0 <= first && first + run.len() <= rec.2.len(),
        rec.2[y].owner == rec.2[first].owner && rec.2[y].owner is Device && rec.2[y].work is Launch,
{
    reveal(run_of_record);
    let q = y - first;
    assert(run[q].ix.len() >= 0 && rec.2[first + q] == rec.2[y]);
}

/// An item for a GPU's log names a device's log (`LogOwner::Device`).
proof fn lemma_item_on_gpu<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
)
    requires
        path_holds(p, d, r),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].placed.len() && qi.1
            < p.lists.0[qi.0].ws.len(),
        !is_host(d.devices, owner_id(p.sides, p.lists.0[qi.0].ws[qi.1].owner)),
    ensures
        p.lists.0[qi.0].ws[qi.1].owner is Device && owner_in(
            p.sides,
            p.lists.0[qi.0].ws[qi.1].owner,
        ),
{
    let (s, x) = (p.sides, p.lists.0[qi.0]);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_listed_logged(p.host, s, p.lists, d);
    lemma_submission_logged(s, p.lists.0, qi.0, qi.1);
    lemma_log_of_owners(s);
    s.lemma_owners_fit();
    lemma_owner_number(s, x.ws[qi.1].owner);
    if let LogOwner::Host(j) = x.ws[qi.1].owner {
        assert(owner_in(s, LogOwner::Host(j)) && owner_id(s, LogOwner::Host(j))
            == s.hosts()[j as int].host());
    }
}

/// **A copy from the host that the plan has before a reader comes before the reader on the GPU's
/// log**, also in a record that was handed in half. `w`: the copy's item and its entry.
proof fn lemma_copy_before<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    e: EventRef,
    by: EventRef,
) -> (w: (int, int))
    requires
        path_holds(p, d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len() && !is_host(d.devices, at.0),
        entry_has(r.logs[at.0][at.1], e) && by.step == e.step && ref_lt(by, e),
        is_event(d, r, by) && is_upload(d, r, by) && parts(d, r, by).contains(at.0),
    ensures
        e.step < p.lists.0.len(),
        ({
            let x = p.lists.0[e.step as int];
            &&& 0 <= w.0 < x.placed.len() && w.0 < x.ws.len() && x.ws[w.0].unit == by.unit
                && x.ws[w.0].local == by.local && owner_id(p.sides, x.ws[w.0].owner) == at.0
            &&& x.placed[w.0] == (x.ws[w.0].owner, w.1 as nat) && from_host(x.ws[w.0].work)
        }),
        0 <= w.1 < at.1 && entry_has(r.logs[at.0][w.1], by),
{
    let (q, s, g) = (e.step as int, p.sides, at.0);
    let (i, x1, first) = lemma_reader_item(p, d, r, at, e);
    let rec = p.lists.0[q];
    let j = lemma_gpu_row(p, d, r, g);
    let owner = LogOwner::Device(j);
    lemma_record_args(p, d, r, q);
    assert(launched_on(
        contract_of(d, r.invocations[q].plan, by.unit as int).events[by.local as int],
        s.devices()[j as int].view().device,
    ));
    assert(has_item(rec.ws, by.unit as int, by.local as int, owner)) by {
        reveal(built);
        assert(owner == LogOwner::Device((j as int) as usize));
    }
    let i0 = choose|i0: int|
        0 <= i0 < rec.ws.len() && (#[trigger] rec.ws[i0]).unit == by.unit && rec.ws[i0].local
            == by.local && rec.ws[i0].owner == owner;
    lemma_item_parts(s, q as nat, rec.ws[i0]);
    lemma_item_parts(s, q as nat, rec.ws[x1]);
    lemma_item_event(p, d, r, (q, i0));
    assert(by == occurrence(q as nat, rec.ws[i0]) && from_host(rec.ws[i0].work));
    lemma_same_gpu_row(p, d, r, rec.ws[x1].owner, j);
    assert(i0 < x1) by {
        lemma_events_in_order_lines(q as nat, rec.ws);
        if x1 < i0 {
            assert(ref_lt(occurrence(q as nat, rec.ws[x1]), occurrence(q as nat, rec.ws[i0])));
        }
    }
    assert(i0 < first) by {
        if first <= i0 {
            assert(rec.ws[i0].work is Launch);
        }
    }
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_listed_number(p.host, s, p.lists, d);
    lemma_listed_logged(p.host, s, p.lists, d);
    lemma_submission_logged(s, p.lists.0, q, i0);
    let n0 = rec.placed[i0].1 as int;
    assert(entry_has(r.logs[g][n0], by));
    lemma_path_ordered(p, d, r);
    assert(n0 < at.1) by {
        assert(logged(r.logs, g, n0, by) && logged(r.logs, g, at.1, e));
        reveal(logs_ordered);
        if n0 == at.1 {
            let qi = lemma_logged_item(p, d, r, at, by);
            lemma_item_event(p, d, r, qi);
            assert(r.logs[g][n0] is Op);
            reveal(entry_has);
        }
    }
    (i0, n0)
}

/// Two device logs of one GPU have one owner.
proof fn lemma_same_gpu_row<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    owner: LogOwner,
    j: usize,
)
    requires
        path_holds(p, d, r) && owner is Device && owner_in(p.sides, owner) && j
            < p.sides.devices().len(),
        owner_id(p.sides, owner) == p.sides.devices()[j as int].view().device,
    ensures
        owner == LogOwner::Device(j),
{
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_log_of_owners(p.sides);
    p.sides.lemma_owners_apart();
    lemma_owner_number(p.sides, owner);
    let k = owner->Device_0;
    assert(owner_in(p.sides, LogOwner::Device(k)) && p.sides.devices()[k as int].view().device
        == p.sides.devices()[j as int].view().device);
    assert(k as int == j as int);
}

/// Between the copy and the reader the log has only entries of this record, and the copy is in none
/// of them.
proof fn lemma_between_is_own<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    e: EventRef,
    w: (int, EventRef),
)
    requires
        path_holds(p, d, r),
        r.logs.contains_key(at.0) && 0 <= w.0 < at.1 < r.logs[at.0].len() && !is_host(
            d.devices,
            at.0,
        ),
        entry_has(r.logs[at.0][at.1], e) && entry_has(r.logs[at.0][w.0], w.1) && w.1.step == e.step,
    ensures
        forall|m: int|
            w.0 < m <= at.1 ==> #[trigger] entry_of_record(
                r,
                (at.0, m),
                e.step as int,
                (w.1.unit as int, w.1.local as int),
            ),
{
    let g = at.0;
    lemma_path_ordered(p, d, r);
    let (a, b, c) = lemma_reader_item(p, d, r, at, e);
    assert forall|m: int| w.0 < m <= at.1 implies #[trigger] entry_of_record(
        r,
        (g, m),
        e.step as int,
        (w.1.unit as int, w.1.local as int),
    ) by {
        assert forall|e2: EventRef| #[trigger] entry_has(r.logs[g][m], e2) implies e2.step == e.step
            && !(e2.unit == w.1.unit && e2.local == w.1.local) by {
            reveal(logs_ordered);
            assert(logged(r.logs, g, w.0, w.1) && logged(r.logs, g, m, e2) && logged(
                r.logs,
                g,
                at.1,
                e,
            ));
            assert(ref_lt(w.1, e2));
            if m < at.1 {
                assert(ref_lt(e2, e));
            }
        }
    }
}

// ---------------------------------------------------------------- 3. What that copy staged
/// The copy of a chain of the plan: its item, its entry, and the part of the block that the chain's
/// inbox was given.
ghost struct LoggedChainCopy {
    /// The record.
    k: int,
    /// The item of its copy.
    i: int,
    /// The number of its entry.
    n: int,
    /// The chain that the copy belongs to.
    c: UploadChain,
    /// The part of the block that the chain's inbox has.
    part: InboxPart,
}

/// `a` is the copy of a chain of its record's plan, on GPU `g`, and is in that GPU's log.
spec fn chain_there<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    g: DeviceId,
    a: LoggedChainCopy,
) -> bool {
    let (x, q) = (p.lists.0[a.k], r.invocations[a.k].plan as int);
    &&& 0 <= a.k < p.lists.0.len() && 0 <= a.i < x.placed.len() && a.i < x.ws.len()
        && x.ws[a.i].unit == a.c.by.0 && x.ws[a.i].local == a.c.by.1
    &&& owner_id(p.sides, x.ws[a.i].owner) == g && x.placed[a.i] == (x.ws[a.i].owner, a.n as nat)
        && from_host(x.ws[a.i].work)
    &&& r.logs.contains_key(g) && 0 <= a.n < r.logs[g].len() && entry_has(
        r.logs[g][a.n],
        EventRef { step: a.k as nat, unit: a.c.by.0 as nat, local: a.c.by.1 as nat },
    )
    &&& chain_ok(p.opened.1.raw, q, a.c) && part_opened(p.opened.1.raw, q, a.part) && a.part.buffer
        == a.c.inbox
}

// ---------------------------------------------------------------- 4. What a reader finds
/// **An op that reads a table**: op `i`, seen from op `n`. Up to `n` each op met its facts and no
/// two race. `m` is its entry in the log of GPU `g`.
pub(in crate::execution_state) ghost struct Reader {
    /// What the host's threads ran.
    pub(in crate::execution_state) ran: IMap<(DeviceId, int), HostWorkEntry>,
    /// The uses of the slots.
    pub(in crate::execution_state) side: (Touches, SlotUses),
    /// The op.
    pub(in crate::execution_state) i: int,
    /// The op from which it is seen.
    pub(in crate::execution_state) n: int,
    /// Its GPU.
    pub(in crate::execution_state) g: DeviceId,
    /// Its entry there.
    pub(in crate::execution_state) m: int,
}

/// **The logs of the reader's run can be read, and its record is neither the load nor an update.**
/// Nothing here says that a record ended, or that no two calls race after op `n`.
pub(in crate::execution_state) open spec fn reads_log<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
) -> bool {
    &&& path_read(p, d, r) && copies_ask_none(p, d) && log_readable(d, r, u.ran, u.side)
        && !is_host(d.devices, u.g)
    &&& 0 <= u.i <= u.n < r.trace.ops.len() && pre_and_apart(d, r, u.n) && logged(
        r.logs,
        u.g,
        u.m,
        op_ref(r.trace.ops[u.i]),
    ) && !off_step_stream(r.logs[u.g][u.m])
    &&& 0 < r.trace.ops[u.i].step && !(
    p.opened.0.spec_plans()[r.invocations[r.trace.ops[u.i].step as int].plan as int].spec_plan_invocation_kind() is Update)
}

/// The chain `c` of the reader's plan brings a part of the block to the reader's GPU, by a copy
/// before the reader's event.
pub(in crate::execution_state) open spec fn chain_before<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    u: Reader,
    c: UploadChain,
) -> bool {
    let (o, raw) = (r.trace.ops[u.i], p.opened.1.raw);
    let st = r.invocations[o.step as int];
    chain_ok(raw, st.plan as int, c) && stands_before(c.by, o.unit as int, o.local as int)
        && st.args.base[BufferId(c.dev.0 as nat)].device == u.g
}

/// The occurrence of the chain's copy, in the reader's record.
spec fn copy_ref(r: Run, u: Reader, c: UploadChain) -> EventRef {
    EventRef { step: r.trace.ops[u.i].step, unit: c.by.0 as nat, local: c.by.1 as nat }
}

/// The unit that a chain names has one event, and it is an upload.
proof fn lemma_upload_is_one(raw: DeploymentData, d: Deployment, r: Run, by: EventRef)
    requires
        raw.den() == d && input_bounds_ok(raw) && copies_ok(raw) && events_touch_own_devices(d)
            && by.local == 0 && by.step < r.invocations.len(),
        invocation_shape_ok(d, r.invocations[by.step as int]) && args_ok(
            d,
            r.invocations[by.step as int].plan,
            r.invocations[by.step as int].args,
        ),
        r.invocations[by.step as int].plan < d.plans.len() && by.unit
            < raw.plans@[r.invocations[by.step as int].plan as int].units@.len(),
        d.plans[r.invocations[by.step as int].plan as int].units.len()
            == raw.plans@[r.invocations[by.step as int].plan as int].units@.len(),
        r.invocations[by.step as int].units.len()
            == d.plans[r.invocations[by.step as int].plan as int].units.len(),
        r.invocations[by.step as int].units[by.unit as int].events.len() == contract_of(
            d,
            r.invocations[by.step as int].plan,
            by.unit as int,
        ).events.len(),
        upload_in(
            raw.devices@,
            raw.plans@[r.invocations[by.step as int].plan as int].frame,
            contract_at(raw, r.invocations[by.step as int].plan as int, by.unit as int),
        ),
    ensures
        contract_at(raw, r.invocations[by.step as int].plan as int, by.unit as int).events@.len()
            == 1,
        contract_of(d, r.invocations[by.step as int].plan, by.unit as int) == contract_at(
            raw,
            r.invocations[by.step as int].plan as int,
            by.unit as int,
        ).den(),
        is_event(d, r, by) && is_upload(d, r, by),
{
    let (q, v) = (r.invocations[by.step as int].plan as int, by.unit as int);
    let kd = contract_at(raw, q, v);
    let st = r.invocations[by.step as int];
    lemma_bounds_unit(raw, q, v);
    lemma_unit_contract(raw, q, v);
    lemma_contract_den(kd);
    assert(event_chain_ok(st.units[v]));
    let ev = event_of(d, r, by);
    assert(plan_event(d, q as nat, v, 0) && ev == kd.den().events[0] && ev.launches.len() > 0);
    lemma_event_den(kd.events@[0]);
    lemma_upload_den(raw, raw.plans@[q].frame, kd);
    lemma_launch_den(kd.events@[0].launches@[0]);
    lemma_peer_one_event(raw, raw.plans@[q].units@[v].contract.0 as int, 0, 0);
    let (kc, _, _) = lemma_copy_planned(raw, q, v, st.args, 0);
    lemma_copy_one_launch(kc);
    reveal(is_upload);
    assert(peer_is_host(d, ev.launches[0]));
}

/// **The GPU's copy of the block is there where the reader starts.**
pub(in crate::execution_state) proof fn lemma_block_on_past<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    c: UploadChain,
    part: InboxPart,
    block: Seq<u8>,
)
    requires
        reads_log(p, d, r, u) && chain_before(p, r, u, c),
        part_opened(p.opened.1.raw, r.invocations[r.trace.ops[u.i].step as int].plan as int, part)
            && part.buffer == c.inbox,
        part_taken(
            p.lists.0[r.trace.ops[u.i].step as int].frame,
            p.lists.0[r.trace.ops[u.i].step as int].ws,
            part,
            block,
        ),
    ensures
        part_in_memory(
            past_mem(d, r, u.i),
            r.invocations[r.trace.ops[u.i].step as int].args,
            InboxPart { buffer: c.dev, ..part },
            block,
        ),
{
    let a = lemma_chain_logged(p, d, r, u, c, part);
    let (raw, st, m) = (p.opened.1.raw, r.invocations[a.k], past_mem(d, r, u.i));
    let (q, dev) = (st.plan as int, BufferId(c.dev.0 as nat));
    lemma_chain_staged(p, d, r, u.g, a, block);
    let (base, ent) = (st.args.base[dev], r.logs[u.g][a.n]);
    assert(only_upload_writes(d, q as nat, c.by.0 as int, c.by.1 as int, dev) && buffer_bytes(
        st.args,
        d.plans[q].frame,
        dev,
    ) == byte_range(base, c.len as nat)) by {
        lemma_args_are(p, d, r, a.k);
        reveal(DeploymentData::den);
        reveal(chain_ok);
        lemma_const_bytes(raw, q as nat, st.args, c.dev.0, c.len as int);
    }
    reveal(part_in_memory);
    assert forall|t: int| part.start <= t < part.end implies byte_in(
        m,
        addr_plus(base, t - part.start),
        #[trigger] block[t],
    ) by {
        let x = addr_plus(base, t - part.start);
        assert(byte_in(
            ent->Op_staged->Some_0,
            addr_plus(base, t - part.start),
            block[part.start + (t - part.start)],
        ));
        assert(byte_range(base, c.len as nat).contains(x));
        lemma_left_staged(d, r, u.g, a.n, x);
        lemma_byte_to_reader(p, d, r, u, a.n + 1, (dev, (c.by.0 as int, c.by.1 as int)), x);
    }
}

// ---------------------------------------------------------------- 5. What is noted of a record as
// it is handed in
/// Entry `at` is a copy from the host of record `k`.
pub(in crate::execution_state) open spec fn entry_is_host_copy(
    r: Run,
    at: (DeviceId, int),
    k: int,
) -> bool {
    r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len() && r.logs[at.0][at.1] is Op
        && r.logs[at.0][at.1]->Op_staged is Some && r.logs[at.0][at.1]->Op_at.step == k
}

/// **What record `k` was checked for, and that before any copy of the record the log had left each
/// block table that it reads as the record was checked with it.** This is fixed when the record is
/// handed in: a later entry does not change it. It also holds of a record that was handed in half.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn tables_logged<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
    x: Checked,
) -> bool {
    let st = r.invocations[k];
    &&& checked_for(x, st.args) && x.plan == st.plan && x.raw == p.opened.1.raw && places_opened(
        x.raw,
        x.plan,
        x.uploads_and_places.1,
    )
    // The places are the ones that verified startup found, and the block tables are the path's.
    &&& x.uploads_and_places.1 == p.opened.0.spec_plans()[x.plan].spec_table_places() && x.tables
        == rows_list(p.update, p.shapes())
    &&& inbox_given(
        p.lists.0[k].frame,
        p.lists.0[k].ws,
        x.uploads_and_places.1.parts@,
        x.block_and_made.0,
    )
    &&& forall|at: (DeviceId, int), e: int, b: BufferIx| #[trigger]
        entry_is_host_copy(r, at, k) && !is_host(d.devices, at.0) && 0 <= e
            < x.uploads_and_places.1.cells@.len() && #[trigger] is_table(x.tables[e], b)
            && table_read(x.raw, b) && st.args.base[BufferId(b.0 as nat)].device == at.0
            ==> table_there(d, r, at, k, b, words_of(x.parts, e))
}

/// The tables of the block for store `e`, as the record was checked with them.
pub(in crate::execution_state) open spec fn tables_of(x: Checked, e: int) -> JudgedTables {
    judged_at(x.block_and_made.1, e)
}

// ---------------------------------------------------------------- 6. The row tables
/// The part of the block that has a store's batch tables.
proof fn lemma_cells_part(x: Checked, args: Args, e: int, c: UploadChain) -> (part: InboxPart)
    requires
        checked_for(x, args) && places_opened(x.raw, x.plan, x.uploads_and_places.1) && 0 <= e
            < x.uploads_and_places.1.cells@.len(),
        x.uploads_and_places.1.cells@[e].at.slots.buf == c.inbox.0,
    ensures
        x.uploads_and_places.1.parts@.contains(part) && part.buffer == c.inbox && part_opened(
            x.raw,
            x.plan,
            part,
        ),
{
    reveal(places_opened);
    assert(part_of(x.uploads_and_places.1.parts@, x.uploads_and_places.1.cells@[e].at.slots.buf));
    reveal(part_of);
    let i = choose|i: int|
        0 <= i < x.uploads_and_places.1.parts@.len() && (
        #[trigger] x.uploads_and_places.1.parts@[i]).buffer.0 == c.inbox.0;
    assert(part_opened(x.raw, x.plan, x.uploads_and_places.1.parts@[i]));
    x.uploads_and_places.1.parts@[i]
}

/// **What was noted of record `k`, for the store `e` whose tables lie in the inbox of chain `c`**:
/// the record's check, and the part of its block that went to that inbox.
proof fn lemma_part_noted<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    k: int,
    of: (Checked, int),
    c: UploadChain,
) -> (part: InboxPart)
    requires
        tables_logged(p, d, r, k, of.0) && 0 <= of.1 < of.0.uploads_and_places.1.cells@.len()
            && of.0.uploads_and_places.1.cells@[of.1].at.slots.buf == c.inbox.0,
    ensures
        checked_for(of.0, r.invocations[k].args) && of.0.plan == r.invocations[k].plan && of.0.raw
            == p.opened.1.raw,
        of.0.uploads_and_places.1.parts@.contains(part) && part.buffer == c.inbox && part_opened(
            of.0.raw,
            of.0.plan,
            part,
        ),
        part_taken(p.lists.0[k].frame, p.lists.0[k].ws, part, of.0.block_and_made.0),
{
    let (x, e) = of;
    reveal(tables_logged);
    let part = lemma_cells_part(x, r.invocations[k].args, e, c);
    reveal(inbox_given);
    let i = x.uploads_and_places.1.parts@.index_of(part);
    assert(x.uploads_and_places.1.parts@[i] == part);
    part
}

/// The tables at a chain's GPU buffer are the inbox's tables, moved to that buffer.
proof fn lemma_same_there(t: CellTables, there: CellTables, dev: BufferIx, len: int)
    requires
        same_tables_at(t, there, len),
        there.starts.buf == dev.0 && there.lens.buf == dev.0 && there.slots.buf == dev.0 && (
        there.window matches Some(w) ==> w.first.buf == dev.0),
    ensures
        there == tables_at(t, dev),
{
    reveal(same_tables_at);
    reveal(same_place);
    let at = tables_at(t, dev);
    assert(there.starts == at.starts && there.lens == at.lens && there.slots == at.slots);
    match (t.window, there.window) {
        (Some(a), Some(b)) => {
            assert(b == WindowAt { first: TableAt { buf: dev.0, at: a.first.at }, ..a });
        },
        _ => {},
    }
    assert(there.window == at.window);
}

/// A copy of one part whose two ends are both the GPU's buffer. The lemmas of the check ask that a
/// memory after a copy has the part at both ends, and a memory that has it only on the GPU meets
/// that for this copy.
pub(in crate::execution_state) open spec fn at_dev(c: UploadChain, part: InboxPart) -> BlockUpload {
    BlockUpload {
        unit: 0,
        contract: 0,
        part,
        slot: c.dev,
        dev: c.dev,
        from: arbitrary(),
        like: None,
    }
}

/// **The GPU's copy of a store's batch tables matches the batch where the reader starts.** `of`:
/// what the record was checked for, and the store. `by`: the tables, and the chain that brought
/// them.
pub(in crate::execution_state) proof fn lemma_cells_on_past<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    of: (Checked, int),
    by: (CellTables, UploadChain),
)
    requires
        reads_log(p, d, r, u) && chain_before(p, r, u, by.1),
        tables_logged(p, d, r, r.trace.ops[u.i].step as int, of.0) && 0 <= of.1
            < of.0.uploads_and_places.1.cells@.len(),
        same_tables_at(of.0.uploads_and_places.1.cells@[of.1].at, by.0, by.1.len as int),
        ({
            let t = of.0.uploads_and_places.1.cells@[of.1].at;
            &&& t.starts.buf == by.1.inbox.0 && t.lens.buf == by.1.inbox.0 && t.slots.buf
                == by.1.inbox.0 && (t.window matches Some(w) ==> w.first.buf == by.1.inbox.0)
            &&& by.0.starts.buf == by.1.dev.0 && by.0.lens.buf == by.1.dev.0 && by.0.slots.buf
                == by.1.dev.0 && (by.0.window matches Some(w) ==> w.first.buf == by.1.dev.0)
        }),
    ensures
        cells_match(
            past_mem(d, r, u.i),
            r.invocations[r.trace.ops[u.i].step as int].args,
            tables_of(of.0, of.1).pages,
            tables_of(of.0, of.1).batch,
            by.0,
        ),
        exists|m2: Mem, a2: Args|
            cells_match(
                m2,
                a2,
                tables_of(of.0, of.1).pages,
                tables_of(of.0, of.1).batch,
                tables_of(of.0, of.1).cells,
            ),
{
    let ((x, e), (there, c)) = (of, by);
    let k = r.trace.ops[u.i].step as int;
    let (st, m, block, made, t) = (
        r.invocations[k],
        past_mem(d, r, u.i),
        x.block_and_made.0,
        x.block_and_made.1,
        x.uploads_and_places.1.cells@[e].at,
    );
    let part = lemma_part_noted(p, d, r, k, of, c);
    lemma_block_on_past(p, d, r, u, c, part, block);
    let up = at_dev(c, part);
    assert(block_in(m, st.args, upload_ends(up), block)) by {
        reveal(block_in);
        assert(upload_ends(up)[0] == InboxPart { buffer: c.dev, ..part } && upload_ends(up)[1]
            == InboxPart { buffer: c.dev, ..part });
    }
    assert(block_checked(block, made) && made.parts == x.uploads_and_places.1.parts@ && made.cells
        == x.uploads_and_places.1.cells@) by {
        reveal(checked_for);
    }
    lemma_cells_in_copy(m, st.args, up, block, made, e);
    lemma_same_there(t, there, c.dev, c.len as int);
    let w = lemma_cells_somewhere(m, st.args, up, block, made, e);
    assert(cells_match(
        w.0,
        w.1,
        tables_of(x, e).pages,
        tables_of(x, e).batch,
        tables_of(x, e).cells,
    ));
}

/// Some memory has the block at its inboxes, so there is a memory in which the tables match as the
/// check read them.
proof fn lemma_cells_somewhere(
    m: Mem,
    args: Args,
    u: BlockUpload,
    block: Seq<u8>,
    made: InvocationCheckInputs,
    e: int,
) -> (w: (Mem, Args))
    requires
        block_checked(block, made) && 0 <= e < made.cells.len() && made.parts.contains(u.part)
            && block_in(m, args, upload_ends(u), block),
    ensures
        cells_match(
            w.0,
            w.1,
            judged_at(made, e).pages,
            judged_at(made, e).batch,
            judged_at(made, e).cells,
        ),
{
    let a = args.base[BufferId(u.dev.0 as nat)];
    let (m2, a2) = (
        crate::execution_state::proved::records_upload::beside(m, a, made.parts, block),
        crate::execution_state::proved::records_upload::beside_args(
            args,
            a,
            BufferId(u.part.buffer.0 as nat),
        ),
    );
    reveal(block_checked);
    lemma_block_somewhere(m, args, u, made.parts, block);
    assert(cells_match(m2, a2, made.pages[e], made.batch->0, made.cells[e].at)) by {
        reveal(stores_match);
    }
    (m2, a2)
}

/// **The block table has the pages of the record's batched requests where the reader starts.** `c`:
/// a chain whose copy comes before the reader. Every op that reads the lengths of the batched
/// requests has one. `by`: how the reader finds a page, and how many positions one cached position
/// stands for.
pub(in crate::execution_state) proof fn lemma_pages_on_past<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    of: (Checked, int),
    c: UploadChain,
    by: (PageKey, int),
)
    requires
        reads_log(p, d, r, u) && chain_before(p, r, u, c),
        tables_logged(p, d, r, r.trace.ops[u.i].step as int, of.0) && 0 <= of.1
            < of.0.uploads_and_places.1.cells@.len(),
        exists|m2: Mem, a2: Args|
            cells_match(
                m2,
                a2,
                tables_of(of.0, of.1).pages,
                tables_of(of.0, of.1).batch,
                tables_of(of.0, of.1).cells,
            ),
        of.0.uploads_and_places.1.cells@[of.1].at.slots.buf == c.inbox.0,
        is_table(of.0.tables[of.1], BufferIx(by.0.table)) && table_read(
            of.0.raw,
            BufferIx(by.0.table),
        ),
        r.invocations[r.trace.ops[u.i].step as int].args.base[BufferId(by.0.table as nat)].device
            == u.g,
        by.0.width == of.0.tables[of.1].width && by.0.kind is I32 && by.1 * by.0.rows
            == of.0.uploads_and_places.1.cells@[of.1].at.cells,
    ensures
        pages_at(
            past_mem(d, r, u.i),
            r.invocations[r.trace.ops[u.i].step as int].args,
            by.0,
            by.1,
            tables_of(of.0, of.1),
        ),
{
    let ((x, e), (key, n)) = (of, by);
    let k = r.trace.ops[u.i].step as int;
    let (st, m, b) = (r.invocations[k], past_mem(d, r, u.i), BufferIx(key.table));
    let (words, id) = (words_of(x.parts, e), BufferId(key.table as nat));
    lemma_table_on_past(p, d, r, u, of, c, b);
    assert(checked_for(x, st.args)) by {
        reveal(tables_logged);
    }
    assert(pages_there(words, x.tables[e].width, x.block_and_made.1.pages[e].units)
        && x.block_and_made.1.cells == x.uploads_and_places.1.cells@) by {
        reveal(checked_for);
        assert(store_checked(
            x.raw,
            x.plan,
            x.block_and_made.1,
            e,
            x.tables[e],
            words_of(x.parts, e),
        ));
        reveal(store_checked);
    }
    lemma_pages_at(m, st.args, key, n, tables_of(x, e), words, x.tables[e].width);
}

// ---------------------------------------------------------------- 8. The two in the words of the
// plan's checks
/// Every chain of the reader's plan ends on the reader's GPU.
pub(in crate::execution_state) open spec fn chains_on<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    r: Run,
    u: Reader,
) -> bool {
    let st = r.invocations[r.trace.ops[u.i].step as int];
    forall|c: UploadChain| #[trigger]
        chain_ok(p.opened.1.raw, st.plan as int, c) ==> st.args.base[BufferId(
            c.dev.0 as nat,
        )].device == u.g
}

/// All chains end on the reader's GPU if the deployment has only one: a chain ends on a listed
/// device that is no host.
pub(in crate::execution_state) proof fn lemma_chains_on<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
)
    requires
        reads_log(p, d, r, u),
        forall|x: DeviceId| x.0 < d.devices.len() && !#[trigger] is_host(d.devices, x) ==> x == u.g,
    ensures
        chains_on(p, r, u),
{
    let (raw, e) = (p.opened.1.raw, op_ref(r.trace.ops[u.i]));
    let k = e.step as int;
    let (a, b, c) = lemma_reader_item(p, d, r, (u.g, u.m), e);
    lemma_record_args(p, d, r, k);
    let st = r.invocations[k];
    let q = st.plan as int;
    assert(d.plans.len() == raw.plans@.len()) by {
        reveal(DeploymentData::den);
    }
    assert forall|c: UploadChain| #[trigger] chain_ok(raw, q, c) implies st.args.base[BufferId(
        c.dev.0 as nat,
    )].device == u.g by {
        lemma_chain_device(raw, d, q, st.args, c);
        assert(!is_host(d.devices, st.args.base[BufferId(c.dev.0 as nat)].device));
    }
}

/// **The batch tables that a reader reads**, by what verified startup says of a unit that reads
/// them (`words::tables_before`): those in the GPU's copy of the block, sent before the unit.
pub(in crate::execution_state) proof fn lemma_read_tables<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    of: (Checked, int),
    by: (CellTables, UploadChain),
)
    requires
        reads_log(p, d, r, u) && chains_on(p, r, u),
        tables_logged(p, d, r, r.trace.ops[u.i].step as int, of.0) && 0 <= of.1
            < of.0.uploads_and_places.1.cells@.len(),
        copied_before(
            of.0.raw,
            of.0.plan,
            of.0.uploads_and_places.1.cells@[of.1].at,
            by.0,
            r.trace.ops[u.i].unit as int,
            by.1,
        ),
    ensures
        chain_before(p, r, u, by.1) && of.0.uploads_and_places.1.cells@[of.1].at.slots.buf
            == by.1.inbox.0,
        cells_match(
            past_mem(d, r, u.i),
            r.invocations[r.trace.ops[u.i].step as int].args,
            tables_of(of.0, of.1).pages,
            tables_of(of.0, of.1).batch,
            by.0,
        ),
        exists|m2: Mem, a2: Args|
            cells_match(
                m2,
                a2,
                tables_of(of.0, of.1).pages,
                tables_of(of.0, of.1).batch,
                tables_of(of.0, of.1).cells,
            ),
{
    let ((x, e), (there, c)) = (of, by);
    reveal(copied_before);
    assert(x.plan == r.invocations[r.trace.ops[u.i].step as int].plan && x.raw == p.opened.1.raw)
        by {
        reveal(tables_logged);
    }
    lemma_cells_on_past(p, d, r, u, (x, e), (there, c));
}

/// **A writer's slots are the checked ones** (`step_pages::slots_here`): each cache fact of its
/// event is about the store's block table, and names the slot table of a chain that the plan sent
/// before the event.
pub(in crate::execution_state) proof fn lemma_slots_on_past<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    x: Checked,
    e: int,
)
    requires
        reads_log(p, d, r, u) && chains_on(p, r, u),
        tables_logged(p, d, r, r.trace.ops[u.i].step as int, x) && 0 <= e
            < x.uploads_and_places.1.cells@.len() && rows_apart(x.tables),
        ({
            let o = r.trace.ops[u.i];
            facts_on_table(
                contract_at(x.raw, x.plan, o.unit as int).events@[o.local as int].int_pre@,
                x.tables[e],
            )
        }),
    ensures
        ({
            let o = r.trace.ops[u.i];
            let st = r.invocations[o.step as int];
            slots_here(
                contract_of(d, st.plan, o.unit as int).events[o.local as int],
                (past_mem(d, r, u.i), st.args),
                x.uploads_and_places.1.cells@[e].at.cells as int,
                (tables_of(x, e).pages, tables_of(x, e).batch),
            )
        }),
{
    let (o, ref0) = (r.trace.ops[u.i], op_ref(r.trace.ops[u.i]));
    let (a0, b0, c0) = lemma_reader_item(p, d, r, (u.g, u.m), ref0);
    let st = r.invocations[o.step as int];
    let (v, j) = (o.unit as int, o.local as int);
    let (ev, m, t) = (
        contract_of(d, st.plan, v).events[j],
        past_mem(d, r, u.i),
        x.uploads_and_places.1.cells@[e].at,
    );
    let by = (tables_of(x, e).pages, tables_of(x, e).batch);
    lemma_args_are(p, d, r, o.step as int);
    assert(plan_event(d, st.plan, v, j)) by {
        lemma_item_event(p, d, r, (o.step as int, b0));
        lemma_item_parts(p.sides, o.step as nat, p.lists.0[o.step as int].ws[b0]);
    }
    reveal(slots_here);
    assert forall|i: int|
        0 <= i < ev.int_pre.len() && names_slots(#[trigger] ev.int_pre[i]) implies exists|
        it: (KvIds, CellTables),
    | #[trigger]
        slot_table(ev.int_pre[i], (m, st.args), it, t.cells as int, by) by {
        let it = lemma_slot_on_past(p, d, r, u, x, e, i);
    }
}

/// **The token record of a submission is noted**: what it was checked for, and that the log had
/// left the words of each table before its copies.
pub(in crate::execution_state) proof fn lemma_submitted_logged<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s)
            && crate::execution_state::proved::records_upload::uploads_tied(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r) && written_right(t.new.written()),
        s.c.record().made().cells.len() > 0
            ==> crate::execution_state::proved::records_upload::new_cells_apart(s.taken),
        kept_stated(t.old.path.view().opened.1.raw),
    ensures
        tables_logged(
            t.new.path.view(),
            t.w2.d,
            t.w2.r,
            t.old.path.view().lists.2.len() + s.updates() as int,
            checked_of(t, s),
        ),
{
    let (p0, p, d, r, x) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r, checked_of(t, s));
    let k = p0.lists.2.len() + s.updates() as int;
    assert(d == t.w.d && t.old.fault is None && p.opened == p0.opened && p.update == p0.update
        && p.shapes() == p0.shapes() && 0 <= k < p.lists.0.len() && k < p.lists.2.len()) by {
        lemma_submission_ground(t, s);
        lemma_later_parts(p0, p);
        lemma_lists_len(p, d, r);
    }
    lemma_checked_for(t, s, k);
    lemma_submitted_plans(t, s);
    lemma_args_are(p, d, r, k);
    let st = r.invocations[k];
    lemma_places_right(t, s);
    assert forall|at: (DeviceId, int), e: int, b: BufferIx| #[trigger]
        entry_is_host_copy(r, at, k) && !is_host(d.devices, at.0) && 0 <= e
            < x.uploads_and_places.1.cells@.len() && #[trigger] is_table(x.tables[e], b)
            && table_read(x.raw, b) && st.args.base[BufferId(b.0 as nat)].device
            == at.0 implies table_there(d, r, at, k, b, words_of(x.parts, e)) by {
        lemma_table_sent(t, s, at, e, b);
    }
    reveal(tables_logged);
}

/// **What was noted of a record stays**, whatever the session hands in after it: the log's
/// beginning is the same, and what the log had left before the record's copies depends only on that
/// beginning.
pub(in crate::execution_state) proof fn lemma_logged_stays<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    r: (Run, Run),
    k: int,
    x: Checked,
)
    requires
        path_holds(p.0, d, r.0) && path_holds(p.1, d, r.1) && path_later(p.0, p.1),
        0 <= k < p.0.lists.0.len() && tables_logged(p.0, d, r.0, k, x),
    ensures
        tables_logged(p.1, d, r.1, k, x),
{
    let ((p0, p1), (r0, r1)) = (p, r);
    lemma_path(p0, d, r0);
    lemma_path(p1, d, r1);
    lemma_later_parts(p0, p1);
    lemma_lists_len(p0, d, r0);
    lemma_lists_len(p1, d, r1);
    lemma_records_are(p0.lists.2, r0);
    lemma_records_are(p1.lists.2, r1);
    lemma_logs_later(p0, p1, d, r0, r1);
    assert(p1.lists.0[k] == p0.lists.0[k] && p1.lists.2[k] == p0.lists.2[k]);
    assert(r1.invocations[k].plan == r0.invocations[k].plan && r1.invocations[k].args
        == r0.invocations[k].args) by {
        lemma_same_record(p0, p1, r0, r1, k);
    }
    reveal(tables_logged);
    let st = r1.invocations[k];
    assert forall|at: (DeviceId, int), e: int, b: BufferIx| #[trigger]
        entry_is_host_copy(r1, at, k) && !is_host(d.devices, at.0) && 0 <= e
            < x.uploads_and_places.1.cells@.len() && #[trigger] is_table(x.tables[e], b)
            && table_read(x.raw, b) && st.args.base[BufferId(b.0 as nat)].device
            == at.0 implies table_there(d, r1, at, k, b, words_of(x.parts, e)) by {
        lemma_old_copy(p, d, r, k, at);
        assert(entry_is_host_copy(r0, at, k));
        assert(table_there(d, r0, at, k, b, words_of(x.parts, e)));
        assert(log_stays(r0, r1, at.0, at.1)) by {
            assert forall|m: int| 0 <= m < at.1 implies (#[trigger] r1.logs[at.0][m])
                == r0.logs[at.0][m] by {}
            assert forall|m: int, e2: EventRef|
                0 <= m < at.1 && #[trigger] entry_has(
                    r0.logs[at.0][m],
                    e2,
                ) implies r1.invocations[e2.step as int].plan == r0.invocations[e2.step as int].plan
                && r1.invocations[e2.step as int].args == r0.invocations[e2.step as int].args by {
                lemma_logged_listed(p0, d, r0, (at.0, m), e2);
                lemma_same_record(p0, p1, r0, r1, e2.step as int);
            }
        }
        lemma_left_stays(d, r0, r1, at.0, at.1);
        reveal(table_there);
    }
}

// ---------------------------------------------------------------- 10. For every record on the list
/// Records of a plan of this kind run steps of requests, and find their pages in the block tables.
/// A load, an update, a pass that only proposes, a copy and a record of values do not.
pub(in crate::execution_state) open spec fn runs_steps(kind: InvocationKind) -> bool {
    kind is Tokens || kind is TakesInput || kind is RunsStep
}

/// What record `k` was checked with is noted, and it is the block that the session's own clause
/// speaks of (`record_made`). So its batched requests and pages are those that the engine's record
/// took. `w`: what that clause reads.
pub(in crate::execution_state) open spec fn noted<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    w: Written<K::Unit>,
    d: Deployment,
    r: Run,
    k: int,
) -> bool {
    exists|x: Checked| #[trigger]
        tables_logged(p, d, r, k, x) && record_made(w, k, x.block_and_made.1, x.block_and_made.0)
}

/// **Each record on the list that runs steps of requests is noted**, also one that was handed in
/// half. This is the session's clause.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn tables_kept<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    w: Written<K::Unit>,
    d: Deployment,
    r: Run,
) -> bool {
    forall|k: int|
        0 <= k < p.lists.2.len() && runs_steps(
            p.opened.0.spec_plans()[(
            #[trigger] p.lists.2[k]).plan as int].spec_plan_invocation_kind(),
        ) ==> noted(p, w, d, r, k)
}

/// **The clause stays over a call whose new records run no steps or are noted**, such as
/// a call that hands in a pass, a copy or a record of values, or a host's read.
pub(in crate::execution_state) proof fn lemma_tables_kept<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    w: (Written<K::Unit>, Written<K::Unit>),
    d: Deployment,
    r: (Run, Run),
)
    requires
        path_holds(p.0, d, r.0) && path_holds(p.1, d, r.1) && path_later(p.0, p.1) && tables_kept(
            p.0,
            w.0,
            d,
            r.0,
        ),
        goes_on(w.0, w.1) && w.0.kinds.len() == p.0.lists.2.len() && w.0.lists.0.len()
            == w.0.kinds.len() && w.0.lists.2.len() == w.0.kinds.len(),
        forall|k: int|
            p.0.lists.2.len() <= k < p.1.lists.2.len() && runs_steps(
                p.1.opened.0.spec_plans()[(
                #[trigger] p.1.lists.2[k]).plan as int].spec_plan_invocation_kind(),
            ) ==> noted(p.1, w.1, d, r.1, k),
    ensures
        tables_kept(p.1, w.1, d, r.1),
{
    let ((p0, p1), (r0, r1), (w0, w1)) = (p, r, w);
    lemma_later_parts(p0, p1);
    lemma_lists_len(p0, d, r0);
    reveal(tables_kept);
    assert forall|k: int|
        0 <= k < p1.lists.2.len() && runs_steps(
            p1.opened.0.spec_plans()[(
            #[trigger] p1.lists.2[k]).plan as int].spec_plan_invocation_kind(),
        ) implies noted(p1, w1, d, r1, k) by {
        if k < p0.lists.2.len() {
            assert(p1.lists.2[k] == p0.lists.2[k]);
            assert(noted(p0, w0, d, r0, k));
            let x = choose|x: Checked| #[trigger]
                tables_logged(p0, d, r0, k, x) && record_made(
                    w0,
                    k,
                    x.block_and_made.1,
                    x.block_and_made.0,
                );
            lemma_logged_stays((p0, p1), d, (r0, r1), k, x);
            lemma_made_goes_on(w0, w1, k, x.block_and_made.1, x.block_and_made.0);
        }
    }
}

/// **The clause holds after a submission**, whole or cut off: the records before the token record
/// are updates, and the token record is noted.
pub(in crate::execution_state) proof fn lemma_submit_kept<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r) && written_right(t.new.written()),
    ensures
        tables_kept(t.new.path.view(), t.new.written(), t.w2.d, t.w2.r),
{
    let (p0, p1, d, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w.r, t.w2.r);
    let (w0, w1) = (t.old.written(), t.new.written());
    lemma_kept_before(t, s);
    lemma_updates_run_none(t, s);
    let k0 = p0.lists.2.len() + s.updates() as int;
    if p1.lists.2.len() == k0 + 1 {
        assert(on_list(t, s));
        lemma_token_noted(t, s);
    }
    lemma_sent_goes_on(t, s);
    lemma_written_lens(w0);
    lemma_tables_kept((p0, p1), (w0, w1), d, (r0, r1));
}

/// **The clause stays over a call that hands in no record of steps**: a host's read, a record that
/// was seen to end, a pass, a copy, a record of values.
pub(in crate::execution_state) proof fn lemma_turn_kept<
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
        t.turned() && t.w2.d == t.w.d && path_holds(t.new.path.view(), t.w2.d, t.w2.r)
            && path_later(t.old.path.view(), t.new.path.view()),
        goes_on(t.old.written(), t.new.written()),
        forall|k: int|
            t.old.path.view().lists.2.len() <= k < t.new.path.view().lists.2.len() ==> !runs_steps(
                t.new.path.view().opened.0.spec_plans()[(
                #[trigger] t.new.path.view().lists.2[k]).plan as int].spec_plan_invocation_kind(),
            ),
    ensures
        tables_kept(t.new.path.view(), t.new.written(), t.w2.d, t.w2.r),
{
    assert(t.old.run_holds(t.w));
    assert(path_holds(t.old.path.view(), t.w.d, t.w.r) && tables_kept(
        t.old.path.view(),
        t.old.written(),
        t.w.d,
        t.w.r,
    )) by {
        reveal(ExecutionState::run_holds);
    }
    assert(written_right(t.old.written())) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_written_lens(t.old.written());
    lemma_tables_kept(
        (t.old.path.view(), t.new.path.view()),
        (t.old.written(), t.new.written()),
        t.w.d,
        (t.w.r, t.w2.r),
    );
}

/// The clause holds of a session that was just opened, which has only the load.
pub(in crate::execution_state) proof fn lemma_open_kept<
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
        opened(s, o) && path_holds(s.path.view(), w.d, w.r),
    ensures
        tables_kept(s.path.view(), s.written(), w.d, w.r),
{
    lemma_one_record(s, o);
    lemma_load_kind(s.path.view(), w);
    reveal(tables_kept);
}

/// If the clause holds of one run of a session, it holds of any other: it reads the logs, and the
/// plans and arguments of the records.
pub(in crate::execution_state) proof fn lemma_tables_alike<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    w: Written<K::Unit>,
    a: Served,
    b: Served,
)
    requires
        alike(a, b) && path_holds(p, a.d, a.r) && path_holds(p, b.d, b.r) && tables_kept(
            p,
            w,
            a.d,
            a.r,
        ),
    ensures
        tables_kept(p, w, b.d, b.r),
{
    let (d, r0, r1) = (a.d, a.r, b.r);
    reveal(alike);
    lemma_same_sent(r0, r1);
    lemma_lists_len(p, d, r0);
    lemma_lists_len(p, d, r1);
    reveal(tables_kept);
    assert forall|k: int|
        0 <= k < p.lists.2.len() && runs_steps(
            p.opened.0.spec_plans()[(
            #[trigger] p.lists.2[k]).plan as int].spec_plan_invocation_kind(),
        ) implies noted(p, w, d, r1, k) by {
        assert(noted(p, w, d, r0, k));
        let x = choose|x: Checked| #[trigger]
            tables_logged(p, d, r0, k, x) && record_made(
                w,
                k,
                x.block_and_made.1,
                x.block_and_made.0,
            );
        lemma_logged_alike(p, d, (r0, r1), k, x);
    }
}

/// What is noted of one record in one run is noted in the other.
proof fn lemma_logged_alike<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: (Run, Run),
    k: int,
    x: Checked,
)
    requires
        path_holds(p, d, r.0) && path_holds(p, d, r.1) && r.1.logs == r.0.logs && 0 <= k
            < p.lists.2.len() && tables_logged(p, d, r.0, k, x),
    ensures
        tables_logged(p, d, r.1, k, x),
{
    let (r0, r1) = r;
    lemma_path(p, d, r0);
    lemma_path(p, d, r1);
    lemma_records_are(p.lists.2, r0);
    lemma_records_are(p.lists.2, r1);
    lemma_same_record(p, p, r0, r1, k);
    reveal(tables_logged);
    let st = r1.invocations[k];
    assert forall|at: (DeviceId, int), e: int, b: BufferIx| #[trigger]
        entry_is_host_copy(r1, at, k) && !is_host(d.devices, at.0) && 0 <= e
            < x.uploads_and_places.1.cells@.len() && #[trigger] is_table(x.tables[e], b)
            && table_read(x.raw, b) && st.args.base[BufferId(b.0 as nat)].device
            == at.0 implies table_there(d, r1, at, k, b, words_of(x.parts, e)) by {
        assert(entry_is_host_copy(r0, at, k));
        assert(table_there(d, r0, at, k, b, words_of(x.parts, e)));
        assert(log_stays(r0, r1, at.0, at.1)) by {
            assert forall|m: int, e2: EventRef|
                0 <= m < at.1 && #[trigger] entry_has(
                    r0.logs[at.0][m],
                    e2,
                ) implies r1.invocations[e2.step as int].plan == r0.invocations[e2.step as int].plan
                && r1.invocations[e2.step as int].args == r0.invocations[e2.step as int].args by {
                lemma_logged_listed(p, d, r0, (at.0, m), e2);
                lemma_same_record(p, p, r0, r1, e2.step as int);
            }
        }
        lemma_left_stays(d, r0, r1, at.0, at.1);
        reveal(table_there);
    }
}

// ---------------------------------------------------------------- 11. What it refuses, and what it
// lets in
/// **A record is refused if its table had other words when its copies went**: the log had left a
/// word, `v`, that is not the one that the record was checked with. This refuses a server that
/// sends a step's update after the step, or leaves it out.
proof fn lemma_other_word_refused<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    kx: (int, Checked),
    at: (DeviceId, int),
    eb: (int, BufferIx),
    iv: (int, Option<int>),
)
    requires
        entry_is_host_copy(r, at, kx.0) && !is_host(d.devices, at.0) && 0 <= eb.0
            < kx.1.uploads_and_places.1.cells@.len() && is_table(kx.1.tables[eb.0], eb.1)
            && table_read(kx.1.raw, eb.1),
        r.invocations[kx.0].args.base[BufferId(eb.1.0 as nat)].device == at.0,
        0 <= iv.0 < words_of(kx.1.parts, eb.0).len(),
        buffer_word(
            log_left(d, r, at.0, at.1),
            r.invocations[kx.0].args,
            eb.1,
            WordKindData::I32,
            iv.0,
        ) == iv.1 && iv.1 != Some(words_of(kx.1.parts, eb.0)[iv.0] as int),
    ensures
        !tables_logged(p, d, r, kx.0, kx.1),
{
    let (k, x) = kx;
    if tables_logged(p, d, r, k, x) {
        assert(table_there(d, r, at, k, eb.1, words_of(x.parts, eb.0))) by {
            reveal(tables_logged);
        }
        reveal(table_there);
        reveal(buffer_holds_words);
    }
}

/// **A copy that runs on the copy stream is allowed**, whatever it stores: what the log left is the
/// same after it. That it stores into no table is asked of the session
/// (`concurrent_copies::copies_off_staged`).
proof fn lemma_copy_stream_entry_allowed(d: Deployment, r: Run, g: DeviceId, n: int, x: Addr)
    requires
        0 <= n && off_step_stream(r.logs[g][n]) && log_left(d, r, g, n).bytes.contains_key(x),
    ensures
        log_left(d, r, g, n + 1).bytes.contains_key(x) && log_left(d, r, g, n + 1).bytes[x]
            == log_left(d, r, g, n).bytes[x],
{
    lemma_left_leaves(d, r, g, n, x);
}

} // verus!
