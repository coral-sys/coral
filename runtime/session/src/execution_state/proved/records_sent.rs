//! **The records after a submission** (`lemma_submit_records`). Each record's arguments fit its
//! plan, which the path keeps true. Each upload on the logs passed its record's check. An older one
//! passed before the call, and its check reads only what was on the log before it
//! (`lemma_entry_stays`). A newer one is of a record that the call put on the list
//! (`lemma_new_upload`): a run of the block table (`lemma_run_checked`), or the token record's
//! block (`lemma_block_checked`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::staged_copy::{moves, staged_copy};
#[cfg(verus_keep_ghost)]
use super::records::{lemma_entry_stays, lemma_logged_listed, lemma_logs_later, lemma_row_of};
#[cfg(verus_keep_ghost)]
use super::records_upload::{new_cells_apart, table_read, uploads_tied};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::{ahead, lemma_run_from, lemma_update_given};
#[cfg(verus_keep_ghost)]
use super::records_upload_staged::{lemma_block_checked, written_page_tables_have_fact};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::homes::kept::entry_word_buffer;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::pages::{pages_opened, tables_stated};
use coral_runtime_table_checks::staged_facts::apart_kv::KvIds;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::apart_in;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_stated::kept_stated;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::built::built_item;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened::update_ints::lemma_update_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{lemma_copy_says_none, lemma_opened_kept, opened_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::says_no_word;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::uploads_staged::{copy_matches_event, no_kept_source};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_build_asked, lemma_later_parts, lemma_part_given, lemma_run_opened, lemma_submit_listed,
    lemma_updates_kept, lemma_words_sent,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::{build_gives, path_later};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{
    bytes_taken, lemma_path, lemma_run_inside, lemma_state,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::run_half::lemma_path_args;
use coral_runtime_execution::session::path::view::PathView;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::{
    copy_entry, entries_checked, entry_checked, upload_checked,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_staged_copies::log::log_left;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::lemma_grew_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{lemma_logged_entry, lemma_submission_logged};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::{
    lemma_listed_number, lemma_listed_owners_same,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::{
    lemma_listed_entries, lemma_listed_item, lemma_listed_logged,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::owner_order::lemma_owner_log;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::{
    entry_matches_event, lemma_item_parts, occurrence, owner_id,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::block_table::words_below;
use coral_runtime_table_checks::staged_facts::device_table::TableRun;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::{run_right, update_of};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::{step_checked, table_checked};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_open::{
    contract_at, run_copy, run_ints, update_opened,
};
use coral_runtime_session_tables::origins::StoreCell;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::{all_sourced, lemma_new_cell_apart, sourced};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::lemma_bounds_unit;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_plan_den, lemma_unit_contract};
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{copy_sent, frame_args, staged_mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::ptr_word;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::host::read_sent;
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{
    contract_of, host_built, is_host, launched_on, unit_host_built,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ints_hold;
use coral_spec::execution::memory::{Addr, DeviceId, Mem};
use coral_spec::execution::run::{EventRef, Run, SlotWord};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_has, event_of, parts};
#[cfg(verus_keep_ghost)]
use super::uploads_sent::{
    entry_sent, inbox_has, lemma_item_built, lemma_raw_plans, lemma_run_placed, lemma_update_plan,
    lemma_upload_sent, run_on_list, upload_of,
};
#[cfg(verus_keep_ghost)]
use super::super::steps::propose::*;
#[cfg(verus_keep_ghost)]
use super::passed::lemma_passed;
#[cfg(verus_keep_ghost)]
use super::records_upload_staged::{copy_made, lemma_copy_made, lemma_plain_entry, lemma_tables_there};
#[cfg(verus_keep_ghost)]
use super::slots::lemma_plan_facts;
#[cfg(verus_keep_ghost)]
use super::launches::from_host;
#[cfg(verus_keep_ghost)]
use super::upload_item::{lemma_restore_upload_states_no_fact, lemma_item_matches_event};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::input_bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::submit::pass::lemma_pass_listed;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The upload that an entry is of
/// Two copies whose calls are the same word for word have the same source, and destinations that
/// begin at the same address.
proof fn lemma_one_copy(a: (Seq<u8>, DevRange, DevRange), b: (Seq<u8>, DevRange, DevRange))
    requires
        copy_sent(a.0, seq![(a.1, a.2)]) == copy_sent(b.0, seq![(b.1, b.2)]),
    ensures
        a.1 == b.1 && a.2.addr() == b.2.addr(),
{
    reveal(copy_sent);
    let (ra, rb) = (seq![(a.1, a.2)], seq![(b.1, b.2)]);
    let (wa, wb) = (copy_sent(a.0, ra).words, copy_sent(b.0, rb).words);
    assert(0int / 3 == 0 && 1int / 3 == 0 && 2int / 3 == 0);
    assert(wa.len() == 3 && wb.len() == 3);
    assert(wa[0] == ptr_word(a.1.addr()) && wb[0] == ptr_word(b.1.addr()));
    assert(wa[1] == ptr_word(a.2.addr()) && wb[1] == ptr_word(b.2.addr()));
    assert(wa[2] == SlotWord::Scalar(Some(a.1.len() as int), 8) && wb[2] == SlotWord::Scalar(
        Some(b.1.len() as int),
        8,
    ));
    a.1.lemma_ext(b.1);
}

/// Two staged memories that begin at one address and are equal have the same range and the same
/// bytes.
proof fn lemma_one_staged(a: (DevRange, Seq<u8>), b: (DevRange, Seq<u8>))
    requires
        a.0.addr() == b.0.addr(),
        a.1.len() == a.0.len() && b.1.len() == b.0.len(),
        staged_mem(a.0, a.1) == staged_mem(b.0, b.1),
    ensures
        a == b,
{
    let (ma, mb) = (staged_mem(a.0, a.1), staged_mem(b.0, b.1));
    let at = |i: int| Addr { device: a.0.device(), offset: a.0.base() + i };
    if a.0.len() < b.0.len() {
        assert(b.0.addrs().contains(at(a.0.len() as int)) && mb.bytes.contains_key(
            at(a.0.len() as int),
        ));
        assert(!ma.bytes.contains_key(at(a.0.len() as int)));
    } else if b.0.len() < a.0.len() {
        assert(a.0.addrs().contains(at(b.0.len() as int)) && ma.bytes.contains_key(
            at(b.0.len() as int),
        ));
        assert(!mb.bytes.contains_key(at(b.0.len() as int)));
    }
    a.0.lemma_ext(b.0);
    assert forall|i: int| 0 <= i < a.1.len() implies a.1[i] == b.1[i] by {
        assert(a.0.addrs().contains(at(i)));
        assert(ma.bytes[at(i)] == a.1[i] && mb.bytes[at(i)] == b.1[i]);
    }
    assert(a.1 =~= b.1);
}

/// The item of a host unit is of a unit that the engine's host code builds.
pub(crate) proof fn lemma_host_item<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
)
    requires
        path_holds(p, d, r),
        0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < p.lists.0[qi.0].placed.len() && qi.1
            < p.lists.0[qi.0].ws.len(),
        p.lists.0[qi.0].placed[qi.1].0 == p.lists.0[qi.0].ws[qi.1].owner,
        p.lists.0[qi.0].ws[qi.1].work is Host,
    ensures
        unit_host_built(d, r.invocations[qi.0].plan, p.lists.0[qi.0].ws[qi.1].unit as int),
{
    let (s, l, q, i) = (p.sides, p.lists, qi.0, qi.1);
    let (ws, w) = (l.0[q].ws, l.0[q].ws[i]);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_listed_item(p.host, s, l, d, q, i);
    lemma_item_built(p, d, r, qi);
    reveal(built_item);
    lemma_item_parts(s, q as nat, w);
    let (at, dev) = (occurrence(q as nat, w), owner_id(s, w.owner));
    let e = event_of(d, r, at);
    assert(parts(d, r, at).contains(dev) && is_host(d.devices, dev));
    assert(launched_on(e, dev));
    let n = choose|n: int| 0 <= n < e.launches.len() && (#[trigger] e.launches[n]).device == dev;
    let k = contract_of(d, r.invocations[q].plan, w.unit as int);
    assert(k.events[w.local as int].launches[n].device == dev);
    assert(host_built(k, d.devices));
}

/// **An entry that copies staged bytes, of a unit that no host builds, is a copy from the host of a
/// record on the list.** The result is the item that placed it.
proof fn lemma_staged_listed<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
) -> (qi: (int, int))
    requires
        path_holds(p, d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len(),
        copy_entry(r.logs[at.0][at.1], c.0, c.1, c.2, c.3),
        !unit_host_built(
            d,
            r.invocations[r.logs[at.0][at.1]->Op_at.step as int].plan,
            r.logs[at.0][at.1]->Op_at.unit as int,
        ),
    ensures
        ({
            let x = p.lists.0[qi.0];
            &&& 0 <= qi.0 < p.lists.0.len() && 0 <= qi.1 < x.placed.len() && qi.1 < x.held.len()
                && qi.1 < x.ws.len() && x.k == qi.0
            &&& from_host(x.ws[qi.1].work) && r.logs[at.0][at.1]->Op_at == (EventRef {
                step: qi.0 as nat,
                unit: x.ws[qi.1].unit as nat,
                local: x.ws[qi.1].local as nat,
            })
            &&& x.placed[qi.1] == (x.ws[qi.1].owner, at.1 as nat) && owner_id(
                p.sides,
                x.ws[qi.1].owner,
            ) == at.0
            &&& entry_matches_event(
                p.host,
                (x.k, x.frame, x.ws),
                qi.1,
                (p.sides.sid(), at.0, p.sides.uses_copy_stream()),
                r.logs[at.0][at.1],
                x.held[qi.1],
                x.left,
            )
        }),
{
    let (s, l, n) = (p.sides, p.lists, at.1);
    let ent = r.logs[at.0][n];
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_listed_number(p.host, s, l, d);
    lemma_listed_entries(p.host, s, l, d);
    let owner = lemma_row_of(s, r, at.0);
    lemma_logged_entry(p.host, s, l.0, l.1, owner, n);
    assert(!exists|q: int|
        #![trigger l.1[q]]
        0 <= q < l.1.len() && ent->Op_at == l.1[q].at && ent->Op_sent == read_sent(l.1[q].code))
        by {
        if exists|q: int|
            #![trigger l.1[q]]
            0 <= q < l.1.len() && ent->Op_at == l.1[q].at && ent->Op_sent == read_sent(
                l.1[q].code,
            ) {
            let q = choose|q: int|
                #![trigger l.1[q]]
                0 <= q < l.1.len() && ent->Op_at == l.1[q].at && ent->Op_sent == read_sent(
                    l.1[q].code,
                );
            reveal(copy_sent);
            assert(ent->Op_sent[0].words.len() == 3 && read_sent(l.1[q].code)[0].words.len() == 0);
        }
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
    let x = l.0[q];
    lemma_item_parts(s, x.k, x.ws[i]);
    assert(ent->Op_at == occurrence(x.k, x.ws[i])) by {
        reveal(entry_matches_event);
        reveal(entry_has);
    }
    if x.ws[i].work is Host {
        lemma_host_item(p, d, r, (q, i));
    }
    reveal(entry_matches_event);
    (q, i)
}

/// **An upload out of a host cache slot has no fact to check**: its plan says none.
pub(crate) proof fn lemma_restore_upload_checked<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        path_holds(p, d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len(),
        copy_entry(r.logs[at.0][at.1], c.0, c.1, c.2, c.3),
        !unit_host_built(
            d,
            r.invocations[r.logs[at.0][at.1]->Op_at.step as int].plan,
            r.logs[at.0][at.1]->Op_at.unit as int,
        ),
        is_restore_upload_entry(d, r, at),
    ensures
        sent_checked(d, r, at, c),
{
    let raw = p.opened.1.raw;
    let qi = lemma_staged_listed(p, d, r, at, c);
    let q = r.invocations[qi.0].plan as int;
    let (u, j) = (p.lists.0[qi.0].ws[qi.1].unit as int, p.lists.0[qi.0].ws[qi.1].local as int);
    lemma_restore_upload_states_no_fact(p, d, r, qi);
    lemma_path(p, d, r);
    lemma_state(p, d);
    lemma_item_built(p, d, r, qi);
    assert(raw.den() == d && input_bounds_ok(raw)) by {
        reveal(opened_ok);
        reveal(readout_facts);
    }
    assert(u < d.plans[q].units.len() && j < contract_of(d, q as nat, u).events.len()) by {
        reveal(built_item);
    }
    lemma_plan_den(raw.plans@[q]);
    assert(d.plans[q] == raw.plans@[q].den() && q < raw.plans@.len()) by {
        reveal(DeploymentData::den);
    }
    lemma_bounds_unit(raw, q, u);
    lemma_unit_contract(raw, q, u);
    lemma_contract_den(contract_at(raw, q, u));
    lemma_event_den(contract_at(raw, q, u).events@[j]);
    assert(contract_of(d, q as nat, u).events[j].int_post.len() == 0) by {
        reveal(says_no_word);
    }
    reveal(ints_hold);
    reveal(upload_checked);
}

/// The event of entry `at` touches a kept source of its plan. Such an entry is a copy out of a host
/// cache slot.
pub(crate) open spec fn is_restore_upload_entry(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
) -> bool {
    let e = r.logs[at.0][at.1]->Op_at;
    !no_kept_source(d, r.invocations[e.step as int].plan, e.unit as int, e.local as int)
}

/// **An entry that copies staged bytes, of a unit that no host builds, and not out of a host cache
/// slot, is an upload of a record on the list.** The result is the item that placed it.
pub(crate) proof fn lemma_upload_listed<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
) -> (qi: (int, int))
    requires
        path_holds(p, d, r),
        r.logs.contains_key(at.0) && 0 <= at.1 < r.logs[at.0].len(),
        copy_entry(r.logs[at.0][at.1], c.0, c.1, c.2, c.3),
        !unit_host_built(
            d,
            r.invocations[r.logs[at.0][at.1]->Op_at.step as int].plan,
            r.logs[at.0][at.1]->Op_at.unit as int,
        ),
        !is_restore_upload_entry(d, r, at),
    ensures
        upload_of(p.lists, qi, c),
        r.logs[at.0][at.1]->Op_at == (EventRef {
            step: qi.0 as nat,
            unit: p.lists.0[qi.0].ws[qi.1].unit as nat,
            local: p.lists.0[qi.0].ws[qi.1].local as nat,
        }),
        p.lists.0[qi.0].placed[qi.1] == (p.lists.0[qi.0].ws[qi.1].owner, at.1 as nat),
        owner_id(p.sides, p.lists.0[qi.0].ws[qi.1].owner) == at.0,
{
    let ent = r.logs[at.0][at.1];
    let (q, i) = lemma_staged_listed(p, d, r, at, c);
    let x = p.lists.0[q];
    lemma_item_matches_event(p, d, r, (q, i));
    lemma_item_parts(p.sides, x.k, x.ws[i]);
    assert(x.ws[i].work is Upload) by {
        reveal(copy_matches_event);
    }
    reveal(entry_matches_event);
    assert(x.ws[i].work is Upload);
    let (dst, fill) = (x.ws[i].work->Upload_dst, x.ws[i].work->Upload_fill as int);
    let slot = x.ws[fill].work->Host_dst;
    let code = B::copy_code();
    assert(ent->Op_sent[0] == copy_sent(code, seq![(slot, dst)]) && ent->Op_sent[0] == copy_sent(
        c.0,
        seq![(c.1, c.2)],
    ));
    lemma_one_copy((code, slot, dst), (c.0, c.1, c.2));
    lemma_one_staged((dst, x.left.get(fill)), (c.2, c.3));
    reveal(upload_of);
    (q, i)
}

/// **An upload that was not on the logs before a call is of a record that the call put on the
/// list.**
pub(in crate::execution_state) proof fn lemma_new_upload<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    r: (Run, Run),
    at: (DeviceId, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
) -> (qi: (int, int))
    requires
        path_holds(p.0, d, r.0) && path_holds(p.1, d, r.1),
        path_later(p.0, p.1),
        r.1.logs.contains_key(at.0) && 0 <= at.1 < r.1.logs[at.0].len(),
        !(r.0.logs.contains_key(at.0) && at.1 < r.0.logs[at.0].len()),
        copy_entry(r.1.logs[at.0][at.1], c.0, c.1, c.2, c.3),
        !unit_host_built(
            d,
            r.1.invocations[r.1.logs[at.0][at.1]->Op_at.step as int].plan,
            r.1.logs[at.0][at.1]->Op_at.unit as int,
        ),
        !is_restore_upload_entry(d, r.1, at),
    ensures
        upload_of(p.1.lists, qi, c),
        p.0.lists.2.len() <= qi.0 < p.1.lists.2.len(),
        r.1.logs[at.0][at.1]->Op_at == (EventRef {
            step: qi.0 as nat,
            unit: p.1.lists.0[qi.0].ws[qi.1].unit as nat,
            local: p.1.lists.0[qi.0].ws[qi.1].local as nat,
        }),
        owner_id(p.1.sides, p.1.lists.0[qi.0].ws[qi.1].owner) == at.0,
{
    let (p0, p1) = p;
    let (s0, s1) = (p0.sides, p1.sides);
    lemma_path(p0, d, r.0);
    lemma_path(p1, d, r.1);
    lemma_state(p0, d);
    lemma_state(p1, d);
    lemma_later_parts(p0, p1);
    lemma_grew_facts(s0, s1);
    lemma_listed_number(p0.host, s0, p0.lists, d);
    lemma_listed_number(p1.host, s1, p1.lists, d);
    let (q, i) = lemma_upload_listed(p1, d, r.1, at, c);
    assert(0 <= q < p1.lists.0.len() && 0 <= i < p1.lists.0[q].placed.len() && i
        < p1.lists.0[q].ws.len()) by {
        reveal(upload_of);
    }
    if q < p0.lists.0.len() {
        assert(p1.lists.0[q] == p0.lists.0[q]);
        let owner = p0.lists.0[q].ws[i].owner;
        lemma_listed_logged(p0.host, s0, p0.lists, d);
        lemma_submission_logged(s0, p0.lists.0, q, i);
        lemma_listed_owners_same(p1.host, (s0, s1), p1.lists, d);
        lemma_owner_log(s0, owner, r.0.logs);
        assert(false);
    }
    (q, i)
}

// ---------------------------------------------------------------- What a fill leaves in its slot
// ---------------------------------------------------------------- The two kinds of new upload
/// The upload of an entry that the submission logged passed its record's check.
// verus-lint: allow(bytes): the copy's code and the slot's bytes, as the log and the record keep them
pub(crate) open spec fn sent_checked(
    d: Deployment,
    r: Run,
    at: (DeviceId, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
) -> bool {
    let e = r.logs[at.0][at.1]->Op_at;
    let st = r.invocations[e.step as int];
    upload_checked(
        contract_of(d, st.plan, e.unit as int).events[e.local as int],
        st.args,
        c.1,
        c.2,
        c.3,
        log_left(d, r, at.0, at.1),
    )
}

/// **A run of the block table passes** (`lemma_update_checked`). The record's update plan has the
/// run's length, and the upload copies the run to its place in one GPU's table. The upload's fill
/// left the run's bytes in the slot, and each word is a page of the pool.
proof fn lemma_run_checked<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Sending<'t, L::Ops, R>,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        t.turned(),
        submitted(t, s),
        path_holds(t.old.path.view(), t.w2.d, t.w.r) && path_holds(
            t.new.path.view(),
            t.w2.d,
            t.w2.r,
        ),
        entry_sent(t, at, qi, c),
        qi.0 < t.old.path.view().lists.2.len() + s.updates(),
    ensures
        sent_checked(t.w2.d, t.w2.r, at, c),
{
    let (p0, p1, d, r) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w2.r);
    let (q, k0) = (qi.0, p0.lists.2.len() as int);
    lemma_path(p0, d, t.w.r);
    lemma_path(p1, d, r);
    reveal(sent_path);
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    lemma_later_parts(p0, p1);
    // The table that the run belongs to.
    let (ti, j) = lemma_run_from(s.c.updates(), s.c.updates()@.len() as int, q - k0);
    let (run, f) = (s.c.updates()@[ti][j], k0 + ahead(s.c.updates(), ti));
    lemma_update_given(p0.update, p0.tables, s.c.updates(), (p1.lists.0, p1.lists.2), k0, ti);
    let x = lemma_run_opened(
        p0.update@[ti],
        p0.tables[ti].shape.1,
        s.c.updates()@[ti],
        (p1.lists.0, p1.lists.2),
        f,
        j,
    );
    assert(build_gives((p0, p0), (s.tables.0, s.tables.0), s.g, Ok(s.c))) by {
        reveal(sent_record);
    }
    lemma_words_sent(p0, s.tables.0, s.g, s.c, ti);
    let g = s.c.tables()[ti]->Some_0;
    assert(s.c.tables()[ti] is Some && run_right(run, g.update.width, g.update.after)) by {
        reveal(step_checked);
        assert(table_checked(s.c.record().made(), ti, s.c.updates()@[ti], s.c.tables()[ti]));
        reveal(table_checked);
        reveal(update_of);
        assert(g.update.sent[j] == run);
    }
    lemma_run_inside(run, g.update.width, g.rows, g.update.after);
    lemma_records_are(p1.lists.2, r);
    let rec = p1.lists.0[q];
    assert(f + j == q);
    assert(r.invocations[q].plan == p1.update@[ti][x].plan && run.spec_row_count()
        == p1.update@[ti][x].rows);
    assert(frame_args(rec.frame).ints == ints_den(
        run_ints(p1.update@[ti][x], p1.tables[ti].shape.1, run.spec_first_row()),
    ));
    assert(c.1.len() == c.2.len() && c.3.len() == c.1.len());
    assert(run.spec_bytes().len() == 4 * (p1.tables[ti].shape.1 * run.spec_row_count()));
    let u = p1.update@[ti][x];
    assert forall|n: int| 0 <= n < u.copies@.len() implies inbox_has(
        rec,
        #[trigger] u.copies@[n],
        run,
    ) by {
        assert(bytes_taken(
            p1.lists.0[f + j].frame,
            p1.lists.0[f + j].ws,
            p0.update@[ti][x].copies@[n].inbox,
            run.spec_bytes(),
        ));
        let y = lemma_part_given(rec.frame, rec.ws, u.copies@[n].inbox, run.spec_bytes());
        reveal(inbox_has);
    }
    assert(path_holds(p1, d, r) && upload_of(p1.lists, qi, c));
    assert(0 <= run.spec_first_row() && run.spec_first_row() + run.spec_row_count()
        <= p1.tables[ti].shape.0);
    assert(run_right(run, p1.tables[ti].shape.1, g.update.after) && words_below(
        g.update.after,
        p1.tables[ti].page_count,
    ));
    assert(run_on_list(ti, p1, d, r, (qi, c), (x, run), g.update.after));
    lemma_update_entry(
        ti,
        p1,
        d,
        r,
        (qi, c),
        (x, run),
        (g.update.after, log_left(d, r, at.0, at.1)),
    );
}

/// The facts of an update plan's upload, at the entry of the record that sent run `on.1` by plan
/// `on.0`. `had`: the table's words after the update, and what the device held.
proof fn lemma_update_entry<B: Backend, K: HostKernel<B>>(
    ti: int,
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    up: ((int, int), (Seq<u8>, DevRange, DevRange, Seq<u8>)),
    on: (int, TableRun),
    had: (Seq<u32>, Mem),
)
    requires
        run_on_list(ti, p, d, r, up, on, had.0),
    ensures
        ({
            let ((qi, c), st) = (up, r.invocations[up.0.0]);
            let w = p.lists.0[qi.0].ws[qi.1];
            upload_checked(
                contract_of(d, st.plan, w.unit as int).events[w.local as int],
                st.args,
                c.1,
                c.2,
                c.3,
                had.1,
            )
        }),
{
    let ((qi, c), (x, run), raw, st) = (up, on, p.opened.1.raw, r.invocations[up.0.0]);
    let size = p.tables[ti].shape;
    let (u, w) = (p.update@[ti][x], p.lists.0[qi.0].ws[qi.1]);
    lemma_path(p, d, r);
    lemma_raw_plans(p, d);
    let (n, y) = lemma_run_placed(ti, p, d, r, up, on, had.0);
    assert(seq![y][0] == y);
    lemma_upload_sent(
        p,
        r,
        qi,
        c,
        u.copies@[n],
        (seq![y], y, run.spec_bytes()),
        (c.2.addr().device, 0),
    );
    assert(run.spec_bytes().subrange(0, run.spec_bytes().len() as int) =~= run.spec_bytes());
    lemma_update_plan(ti, p, d, x);
    lemma_updates_kept(p, d, ti);
    lemma_update_checked(
        (raw, p.update@[ti], size, p.tables[ti].page_count),
        (x, n),
        run,
        had.0,
        st.args,
        (c.1, c.2),
        had.1,
    );
    let kd = contract_at(raw, u.plan as int, u.copies@[n].upload as int);
    lemma_state(p, d);
    assert(u.plan < raw.plans@.len() && w.unit < raw.plans@[u.plan as int].units@.len()) by {
        lemma_update_plan(ti, p, d, x);
        reveal(update_opened);
        reveal(run_copy);
        reveal(staged_copy);
        assert(run_copy(
            raw,
            u.plan as int,
            u.copies@[n],
            u.first,
            4 * (size.1 * u.rows),
            4 * (size.1 * size.0),
        ));
    }
    lemma_bounds_unit(raw, u.plan as int, w.unit as int);
    lemma_unit_contract(raw, u.plan as int, w.unit as int);
    lemma_contract_den(kd);
    assert(kd.events@.len() == 1) by {
        lemma_update_plan(ti, p, d, x);
        reveal(update_opened);
        assert(run_copy(
            raw,
            u.plan as int,
            u.copies@[n],
            u.first,
            4 * (size.1 * u.rows),
            4 * (size.1 * size.0),
        ));
        reveal(run_copy);
        reveal(staged_copy);
        reveal(moves);
    }
    assert(contract_of(d, st.plan, w.unit as int).events[w.local as int] == kd.events@[0].den());
}

/// **No new step of the token record is in a cell that holds an older step of one of its batched
/// requests**: the engine took only empty cells for the record (`lemma_records_sourced`).
proof fn lemma_new_cells<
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
        submitted(t, s),
    ensures
        forall|i: int, j: int, r: int, y: int, at: StoreCell|
            s.taken.is_new_step(i, j) && #[trigger] s.taken.lies(i, j, at) && 0 <= r
                < s.taken.requests.len() && 0 <= y < s.taken.requests[r].old
                ==> !#[trigger] s.taken.lies(r, y, at),
{
    reveal(sent_links);
    let l = s.linked;
    let all = l.taken();
    let k = all.len() - 1;
    l.lemma_records_sourced(0);
    assert(all.last() == s.taken && sourced(all, k)) by {
        reveal(all_sourced);
    }
    assert forall|i: int, j: int, r: int, y: int, at: StoreCell|
        s.taken.is_new_step(i, j) && #[trigger] s.taken.lies(i, j, at) && 0 <= r
            < s.taken.requests.len() && 0 <= y
            < s.taken.requests[r].old implies !#[trigger] s.taken.lies(r, y, at) by {
        lemma_new_cell_apart(all, k, (i, j), (r, y), at);
    }
}

/// **What the check of the token record's block needs besides the submission**
/// (`lemma_block_checked`). The uploads that it was checked for are its plan's (`sent_record`). Its
/// new steps are in cells of their own. And verified startup found that each table by which a plan
/// writes a cache is read by an entry fact of that plan, and is the same in every plan.
pub(super) proof fn lemma_block_given<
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
        t.turned(),
        submitted(t, s),
        path_holds(t.old.path.view(), t.w.d, t.w.r),
    ensures
        uploads_tied(t, s) && new_cells_apart(s.taken),
        kept_stated(t.old.path.view().opened.1.raw) && written_page_tables_have_fact(
            t.old.path.view().opened.1.raw,
            s.at.plan as int,
        ),
{
    let p = t.old.path.view();
    let (raw, q) = (p.opened.1.raw, s.at.plan as int);
    lemma_new_cells(t, s);
    assert(new_cells_apart(s.taken)) by {
        reveal(new_cells_apart);
    }
    assert(uploads_tied(t, s) && 0 <= q < p.opened.0.spec_plans().len()) by {
        reveal(sent_record);
        reveal(uploads_tied);
        lemma_build_asked(p, s.g, q);
    }
    lemma_tables_read(t, q);
}

/// Each table by which plan `q` writes a cache is read by one of the plan's entry facts, and is the
/// same in every plan: verified startup found it.
proof fn lemma_tables_read<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, q: int)
    requires
        t.turned(),
        path_holds(t.old.path.view(), t.w.d, t.w.r),
        0 <= q < t.old.path.view().opened.0.spec_plans().len(),
    ensures
        kept_stated(t.old.path.view().opened.1.raw) && written_page_tables_have_fact(
            t.old.path.view().opened.1.raw,
            q,
        ),
{
    let p = t.old.path.view();
    let raw = p.opened.1.raw;
    lemma_path(p, t.w.d, t.w.r);
    lemma_state(p, t.w.d);
    lemma_opened_kept(p.opened.0, p.opened.1, p.host.0);
    assert(tables_stated(raw, q) && q < raw.plans@.len()) by {
        t.old.lemma_plans_right();
        reveal(plans_right);
        assert(pages_opened(raw, q, p.opened.0.spec_plans()[q].spec_params()));
    }
    assert forall|ids: KvIds| #[trigger] apart_in(raw, q, ids) implies table_read(
        raw,
        ids.block,
    ) by {
        reveal(tables_stated);
        let g = choose|g: int| #[trigger] entry_word_buffer(raw, q, g, ids.block.0);
        assert(entry_word_buffer(raw, q, g, ids.block.0));
        reveal(table_read);
    }
}

// ---------------------------------------------------------------- The join
/// An entry that was on the logs before a call passes after it.
pub(in crate::execution_state) proof fn lemma_old_entry<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    r: (Run, Run),
    at: (DeviceId, int),
)
    requires
        path_holds(p.0, d, r.0) && path_holds(p.1, d, r.1),
        path_later(p.0, p.1),
        entries_checked(d, r.0),
        r.0.logs.contains_key(at.0) && 0 <= at.1 < r.0.logs[at.0].len(),
        r.1.logs[at.0][at.1] is Op,
    ensures
        entry_checked(d, r.1, at.0, at.1),
{
    let ((p0, p1), (r0, r1), (dev, n)) = (p, r, at);
    lemma_path(p0, d, r0);
    lemma_path(p1, d, r1);
    lemma_later_parts(p0, p1);
    lemma_records_are(p0.lists.2, r0);
    lemma_records_are(p1.lists.2, r1);
    lemma_logs_later(p0, p1, d, r0, r1);
    assert(r1.logs[dev][n] == r0.logs[dev][n]);
    assert(entry_checked(d, r0, dev, n)) by {
        reveal(entries_checked);
        assert(r0.logs[dev][n] is Op);
    }
    assert forall|m: int| 0 <= m < n + 1 implies (#[trigger] r1.logs[dev][m])
        == r0.logs[dev][m] by {}
    assert forall|m: int, e: EventRef|
        0 <= m < n + 1 && #[trigger] entry_has(
            r0.logs[dev][m],
            e,
        ) implies r1.invocations[e.step as int].plan == r0.invocations[e.step as int].plan
        && r1.invocations[e.step as int].args == r0.invocations[e.step as int].args by {
        lemma_logged_listed(p0, d, r0, (dev, m), e);
        let k = e.step as int;
        assert(p1.lists.2[k] == p0.lists.2[k]);
        assert(p0.lists.2[k].plan == r0.invocations[k].plan && p1.lists.2[k].plan
            == r1.invocations[k].plan);
    }
    lemma_entry_stays(d, r0, r1, dev, n);
}

/// **The new records' arguments and checks are their plans'.** An upload's staged bytes are what a
/// host unit made from the block that was checked (`written_right`), so the facts of its entry hold
/// of them.
pub(in crate::execution_state) proof fn lemma_submit_records<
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
        t.turned(),
        submitted(t, s),
        run_later(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        written_right(t.new.written()),
    ensures
        records_right(t.w2),
{
    let (p0, p1, d, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w.d, t.w.r, t.w2.r);
    assert(path_holds(p0, d, r0) && records_right(t.w)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    assert(t.w2.d == d) by {
        reveal(run_later);
    }
    lemma_path(p0, d, r0);
    lemma_path(p1, d, r1);
    lemma_path_args(p1, d, r1);
    assert(path_later(p0, p1) && p1.lists.2.len() <= p0.lists.2.len() + s.updates() + 1 && p0.next
        == p0.lists.2.len()) by {
        reveal(sent_path);
        lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
        lemma_sent_all(t, s);
    }
    reveal(records_right);
    assert(entries_checked(d, r1)) by {
        reveal(entries_checked);
        assert forall|dev: DeviceId, n: int|
            r1.logs.contains_key(dev) && 0 <= n < r1.logs[dev].len() && (
            #[trigger] r1.logs[dev][n]) is Op implies entry_checked(d, r1, dev, n) by {
            if r0.logs.contains_key(dev) && n < r0.logs[dev].len() {
                lemma_old_entry((p0, p1), d, (r0, r1), (dev, n));
            } else {
                lemma_new_entry(t, s, (dev, n));
            }
        }
    }
}

/// Before a submission every record on the list had been submitted whole, since the session goes
/// on.
proof fn lemma_sent_all<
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
        t.turned(),
        submitted(t, s),
    ensures
        t.old.path.view().next == t.old.path.view().lists.2.len(),
{
    let p = t.old.path.view();
    assert(t.old.fault is None) by {
        reveal(sent_links);
    }
    assert(path_state(p, t.w.d) && p.sides.live()) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
        lemma_path(p, t.w.d, t.w.r);
        t.old.lemma_numbers_right();
        reveal(numbers_right);
    }
    lemma_state(p, t.w.d);
    lemma_listed_number(p.host, p.sides, p.lists, t.w.d);
}

/// **An entry that the submission logged passes**: it is no upload, or it is an upload of a run of
/// the block table or of the token record.
proof fn lemma_new_entry<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, at: (DeviceId, int))
    requires
        t.turned(),
        submitted(t, s),
        run_later(t.w, t.w2),
        path_holds(t.old.path.view(), t.w.d, t.w.r) && path_holds(
            t.new.path.view(),
            t.w2.d,
            t.w2.r,
        ),
        path_later(t.old.path.view(), t.new.path.view()),
        t.old.path.view().next == t.old.path.view().lists.2.len(),
        t.new.path.view().lists.2.len() <= t.old.path.view().lists.2.len() + s.updates() + 1,
        written_right(t.new.written()),
        t.w2.r.logs.contains_key(at.0) && 0 <= at.1 < t.w2.r.logs[at.0].len()
            && t.w2.r.logs[at.0][at.1] is Op,
        !(t.w.r.logs.contains_key(at.0) && at.1 < t.w.r.logs[at.0].len()),
    ensures
        entry_checked(t.w2.d, t.w2.r, at.0, at.1),
{
    let (p0, p1, d, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w.r, t.w2.r);
    assert(t.w.d == d) by {
        reveal(run_later);
    }
    let ent = r1.logs[at.0][at.1];
    let st = r1.invocations[ent->Op_at.step as int];
    let e = contract_of(d, st.plan, ent->Op_at.unit as int).events[ent->Op_at.local as int];
    reveal(entry_checked);
    assert forall|code: Seq<u8>, slot: DevRange, dst: DevRange, bytes: Seq<u8>| #[trigger]
        copy_entry(ent, code, slot, dst, bytes) && !unit_host_built(
            d,
            st.plan,
            ent->Op_at.unit as int,
        ) implies upload_checked(e, st.args, slot, dst, bytes, log_left(d, r1, at.0, at.1)) by {
        let c = (code, slot, dst, bytes);
        if is_restore_upload_entry(d, r1, at) {
            lemma_restore_upload_checked(p1, d, r1, at, c);
        } else {
            let qi = lemma_new_upload((p0, p1), d, (r0, r1), at, c);
            assert(entry_sent(t, at, qi, c));
            if qi.0 < p0.lists.2.len() + s.updates() {
                lemma_run_checked(t, s, at, qi, c);
            } else {
                lemma_block_given(t, s);
                lemma_block_checked(t, s, at, qi, c);
            }
        }
        assert(sent_checked(d, r1, at, c));
    }
}

// ---------------------------------------------------------------- A pass
/// **A pass's arguments and entries are its plan's.** An older entry stays, and a new upload has
/// the facts by which the pass's block was checked.
pub(in crate::execution_state) proof fn lemma_passed_records<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.turned(),
        passed_out(t, s),
        run_later(t.w, t.w2),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
        t.new.state_holds(),
    ensures
        records_right(t.w2),
{
    let (p0, p1, d, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w.d, t.w.r, t.w2.r);
    lemma_passed(t, s);
    assert(path_holds(p0, d, r0) && records_right(t.w)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
    assert(t.w2.d == d) by {
        reveal(run_later);
    }
    lemma_path(p0, d, r0);
    lemma_path(p1, d, r1);
    lemma_path_args(p1, d, r1);
    reveal(records_right);
    assert(entries_checked(d, r1)) by {
        reveal(entries_checked);
        assert forall|dev: DeviceId, n: int|
            r1.logs.contains_key(dev) && 0 <= n < r1.logs[dev].len() && (
            #[trigger] r1.logs[dev][n]) is Op implies entry_checked(d, r1, dev, n) by {
            if r0.logs.contains_key(dev) && n < r0.logs[dev].len() {
                lemma_old_entry((p0, p1), d, (r0, r1), (dev, n));
            } else {
                lemma_passed_entry(t, s, (dev, n));
            }
        }
    }
}

/// **An upload of a record that copies has no fact to check**: its plan says none (`says_no_word`).
proof fn lemma_copy_says_nothing<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    s: Passing,
    at: (DeviceId, int),
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        t.turned(),
        passed_out(t, s) && s.copy is Some && pass_listed(t),
        t.w2.d == t.w.d && t.new.state_holds(),
        path_holds(t.old.path.view(), t.w.d, t.w.r) && path_holds(
            t.new.path.view(),
            t.w2.d,
            t.w2.r,
        ),
        entry_sent(t, at, qi, c) && qi.0 == t.old.path.view().lists.2.len(),
    ensures
        sent_checked(t.w2.d, t.w2.r, at, c),
{
    let (p1, d, r1, q) = (t.new.path.view(), t.w2.d, t.w2.r, s.plan as int);
    let raw = p1.opened.1.raw;
    let at_event = r1.logs[at.0][at.1]->Op_at;
    let (u, j) = (at_event.unit as int, at_event.local as int);
    lemma_passed(t, s);
    lemma_path(p1, d, r1);
    lemma_state(p1, d);
    lemma_records_are(p1.lists.2, r1);
    assert(p1.opened.0.spec_plans()[q].spec_plan_invocation_kind() is Copies) by {
        reveal(passed_out);
        reveal(pass_sent);
    }
    assert(p1.opened.1.raw.den() == d && readout_facts(raw) && input_bounds_ok(raw)) by {
        t.new.lemma_raw_is_deployment();
        t.new.lemma_readout_facts();
        reveal(ExecutionState::is_run);
        t.new.path.lemma_view_opened();
    }
    lemma_plan_facts(t.new, t.w2);
    lemma_copy_made(p1, d, r1, qi, c);
    assert(0 <= u < raw.plans@[q].units@.len() && 0 <= j < contract_at(raw, q, u).events@.len()
        && contract_of(d, q as nat, u) == contract_at(raw, q, u).den()) by {
        reveal(copy_made);
    }
    lemma_copy_says_none::<B, K>(p1.opened.0, p1.opened.1, p1.host.0, q, (u, j));
    lemma_contract_den(contract_at(raw, q, u));
    lemma_event_den(contract_at(raw, q, u).events@[j]);
    assert(contract_of(d, q as nat, u).events[j].int_post.len() == 0);
    reveal(ints_hold);
    reveal(upload_checked);
}

/// An entry that the pass logged passes: it is no upload, or it is one of the pass's own.
proof fn lemma_passed_entry<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, at: (DeviceId, int))
    requires
        t.turned(),
        passed_out(t, s),
        t.w2.d == t.w.d && t.new.state_holds(),
        path_holds(t.old.path.view(), t.w.d, t.w.r) && path_holds(
            t.new.path.view(),
            t.w2.d,
            t.w2.r,
        ),
        t.w2.r.logs.contains_key(at.0) && 0 <= at.1 < t.w2.r.logs[at.0].len()
            && t.w2.r.logs[at.0][at.1] is Op,
        !(t.w.r.logs.contains_key(at.0) && at.1 < t.w.r.logs[at.0].len()),
    ensures
        entry_checked(t.w2.d, t.w2.r, at.0, at.1),
{
    let (p0, p1, d, r0, r1) = (t.old.path.view(), t.new.path.view(), t.w2.d, t.w.r, t.w2.r);
    let ent = r1.logs[at.0][at.1];
    let st = r1.invocations[ent->Op_at.step as int];
    let e = contract_of(d, st.plan, ent->Op_at.unit as int).events[ent->Op_at.local as int];
    lemma_passed(t, s);
    reveal(entry_checked);
    assert forall|code: Seq<u8>, slot: DevRange, dst: DevRange, bytes: Seq<u8>| #[trigger]
        copy_entry(ent, code, slot, dst, bytes) && !unit_host_built(
            d,
            st.plan,
            ent->Op_at.unit as int,
        ) implies upload_checked(e, st.args, slot, dst, bytes, log_left(d, r1, at.0, at.1)) by {
        let c = (code, slot, dst, bytes);
        if is_restore_upload_entry(d, r1, at) {
            lemma_restore_upload_checked(p1, d, r1, at, c);
        } else {
            let qi = lemma_new_upload((p0, p1), d, (r0, r1), at, c);
            let (k, places) = (p0.lists.2.len() as int, s.made.plan.places);
            assert(qi.0 == k && pass_listed(t));
            if s.copy is Some {
                lemma_copy_says_nothing(t, s, at, qi, c);
            } else {
                lemma_path(p0, d, r0);
                lemma_path(p1, d, r1);
                lemma_state(p1, d);
                lemma_records_are(p1.lists.2, r1);
                reveal(passed_out);
                reveal(pass_sent);
                lemma_pass_listed(
                    (p0, p1),
                    s.tables,
                    (s.plan as int, s.made.params, (places.parts@, s.block)),
                    s.r,
                    d,
                );
                assert(p1.opened.1.raw.den() == d && readout_facts(p1.opened.1.raw)
                    && input_bounds_ok(p1.opened.1.raw)) by {
                    t.new.lemma_raw_is_deployment();
                    t.new.lemma_readout_facts();
                    reveal(ExecutionState::is_run);
                    t.new.path.lemma_view_opened();
                }
                lemma_plan_facts(t.new, t.w2);
                lemma_tables_read(t, s.plan as int);
                lemma_tables_there(t, s, at, qi, c);
                lemma_plain_entry(p1, d, r1, (s.made, s.block), at, qi, c);
                assert(sent_checked(d, r1, at, c));
            }
        }
    }
}

} // verus!
