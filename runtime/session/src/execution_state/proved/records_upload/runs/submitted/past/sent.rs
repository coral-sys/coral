//! What a table and a copy of an older record sent stands on the device as they sent it, slot by
//! slot.
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::cache_slots::{
    device_tables, lemma_fact_chain, lemma_fact_den, lemma_live_most, lemma_tables_placed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::submit_gives;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_pages::slot_table;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::upload_checks::copy_entry;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::apart_kv::{KvIds, kv_fact};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::device_table::buffer_holds_words;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_cells::CellTables;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{UploadChain, places_opened};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::table_of::{
    blocks_on, facts_on_table, rows_apart, stores_on,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::between::lemma_grew_facts;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_owners_same;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::owner_order::lemma_owner_log;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::names_slots;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::past_mem;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::records::lemma_logs_later;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::records_sent::lemma_block_given;
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::records_upload::{lemma_words_carried, words_of};
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::records_upload_staged::{
    Checked, checked_for, checked_of, copy_made, lemma_copies_ask_none, lemma_copy_made,
    lemma_judged_table, table_there,
};
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::slots::{lemma_plan_facts, plan_facts};
#[cfg(verus_keep_ghost)]
use crate::execution_state::proved::written_tokens::lemma_token_made;
#[cfg(verus_keep_ghost)]
use super::{
    Reader, chain_before, chains_on, entry_is_host_copy, lemma_cells_on_past, lemma_item_on_gpu,
    lemma_never_is_only, lemma_part_noted, lemma_path_ordered, lemma_submitted_logged, noted,
    path_read, reads_log, runs_steps, tables_kept, tables_logged, tables_of,
};
#[cfg(verus_keep_ghost)]
use super::chain::{lemma_args_are, lemma_byte_to_reader, lemma_chain_logged, lemma_chain_staged};
#[cfg(verus_keep_ghost)]
use super::super::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- 7. The block table
/// **The block table's words are there where the reader starts**: the log had left them before the
/// copy of the reader's record, and no later entry of the record writes them.
pub(super) proof fn lemma_table_on_past<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    of: (Checked, int),
    c: UploadChain,
    b: BufferIx,
)
    requires
        reads_log(p, d, r, u) && chain_before(p, r, u, c),
        tables_logged(p, d, r, r.trace.ops[u.i].step as int, of.0) && 0 <= of.1
            < of.0.uploads_and_places.1.cells@.len()
            && of.0.uploads_and_places.1.cells@[of.1].at.slots.buf == c.inbox.0,
        is_table(of.0.tables[of.1], b) && table_read(of.0.raw, b)
            && r.invocations[r.trace.ops[u.i].step as int].args.base[BufferId(b.0 as nat)].device
            == u.g,
    ensures
        buffer_holds_words(
            past_mem(d, r, u.i),
            r.invocations[r.trace.ops[u.i].step as int].args,
            b,
            words_of(of.0.parts, of.1),
        ),
        r.invocations[r.trace.ops[u.i].step as int].args.base.contains_key(BufferId(b.0 as nat)),
{
    let (x, e) = of;
    let k = r.trace.ops[u.i].step as int;
    let (st, m, words, id) = (
        r.invocations[k],
        past_mem(d, r, u.i),
        words_of(x.parts, e),
        BufferId(b.0 as nat),
    );
    let part = lemma_part_noted(p, d, r, k, of, c);
    let a = lemma_chain_logged(p, d, r, u, c, part);
    let at = (u.g, a.n);
    assert(table_there(d, r, at, k, b, words)) by {
        lemma_chain_staged(p, d, r, u.g, a, x.block_and_made.0);
        reveal(tables_logged);
        assert(entry_is_host_copy(r, at, k));
    }
    assert(buffer_holds_words(log_left(d, r, u.g, a.n), st.args, b, words)
        && st.args.base.contains_key(id) && never_written(d, st.plan, id) && buffer_bytes(
        st.args,
        d.plans[st.plan as int].frame,
        id,
    ) == byte_range(st.args.base[id], (4 * words.len()) as nat)) by {
        reveal(table_there);
    }
    lemma_never_is_only(d, st.plan, id);
    let h = log_left(d, r, u.g, a.n);
    assert forall|y: Addr| #[trigger]
        h.bytes.contains_key(y) && byte_range(st.args.base[id], (4 * words.len()) as nat).contains(
            y,
        ) implies m.bytes.contains_key(y) && m.bytes[y] == h.bytes[y] by {
        lemma_byte_to_reader(p, d, r, u, a.n, (id, (-1, -1)), y);
    }
    lemma_words_carried(h, m, st.args, b, words);
}

/// The slot table that one cache fact of a writer's event names is the checked one. `it`: the
/// fact's buffers and the tables that it reads.
pub(super) proof fn lemma_slot_on_past<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    u: Reader,
    x: Checked,
    e: int,
    i: int,
) -> (it: (KvIds, CellTables))
    requires
        reads_log(p, d, r, u) && chains_on(p, r, u),
        tables_logged(p, d, r, r.trace.ops[u.i].step as int, x) && 0 <= e
            < x.uploads_and_places.1.cells@.len() && rows_apart(x.tables),
        ({
            let o = r.trace.ops[u.i];
            let st = r.invocations[o.step as int];
            &&& facts_on_table(
                contract_at(x.raw, x.plan, o.unit as int).events@[o.local as int].int_pre@,
                x.tables[e],
            )
            &&& st.plan < d.plans.len() && args_ok(d, st.plan, st.args) && plan_event(
                d,
                st.plan,
                o.unit as int,
                o.local as int,
            )
            &&& 0 <= i < contract_of(d, st.plan, o.unit as int).events[o.local as int].int_pre.len()
            &&& names_slots(
                contract_of(d, st.plan, o.unit as int).events[o.local as int].int_pre[i],
            )
        }),
    ensures
        ({
            let o = r.trace.ops[u.i];
            let st = r.invocations[o.step as int];
            slot_table(
                contract_of(d, st.plan, o.unit as int).events[o.local as int].int_pre[i],
                (past_mem(d, r, u.i), st.args),
                it,
                x.uploads_and_places.1.cells@[e].at.cells as int,
                (tables_of(x, e).pages, tables_of(x, e).batch),
            )
        }),
{
    let o = r.trace.ops[u.i];
    let st = r.invocations[o.step as int];
    let (raw, q, v, j) = (x.raw, x.plan, o.unit as int, o.local as int);
    let (ev, m, t) = (
        contract_of(d, st.plan, v).events[j],
        past_mem(d, r, u.i),
        x.uploads_and_places.1.cells@[e].at,
    );
    let by = (tables_of(x, e).pages, tables_of(x, e).batch);
    assert(x.plan == st.plan && raw == p.opened.1.raw && places_opened(
        raw,
        q,
        x.uploads_and_places.1,
    ) && checked_for(x, st.args)) by {
        reveal(tables_logged);
    }
    assert(stores_on(x.uploads_and_places.1.cells@, x.tables)) by {
        reveal(checked_for);
    }
    let (ids, c, e2) = lemma_fact_chain(raw, q, x.uploads_and_places.1, (v, j, i));
    lemma_fact_den(raw, q, (v, j, i));
    assert(is_table(x.tables[e], ids.block)) by {
        reveal(facts_on_table);
        assert(contract_at(raw, q, v).events@[j].int_pre@[i].den() == kv_fact(ids));
    }
    assert(e2 == e) by {
        reveal(stores_on);
        reveal(blocks_on);
        let bs = x.uploads_and_places.1.cells@[e2].blocks@;
        assert(bs[bs.index_of(ids.block)] == ids.block);
        reveal(rows_apart);
    }
    let there = device_tables(t, ids);
    lemma_tables_placed(raw, q, t, ids, c);
    lemma_cells_on_past(p, d, r, u, (x, e), (there, c));
    lemma_live_most(raw, q, st.args, t, ids.token_count_param.0);
    assert(slot_table(ev.int_pre[i], (m, st.args), (ids, there), t.cells as int, by)) by {
        reveal(slot_table);
    }
    (ids, there)
}

// ---------------------------------------------------------------- 9. Who notes it, and that it
// stays
/// The path after a submission reads the plans that verified startup checked.
pub(super) proof fn lemma_submitted_plans<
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
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
    ensures
        path_read(t.new.path.view(), t.w2.d, t.w2.r) && copies_ask_none(t.new.path.view(), t.w2.d),
{
    let (p0, p) = (t.old.path.view(), t.new.path.view());
    lemma_submission_ground(t, s);
    lemma_later_parts(p0, p);
    assert(t.old.state_holds()) by {
        reveal(ExecutionState::holds);
    }
    lemma_plan_facts(t.old, t.w);
    lemma_copies_ask_none(p, t.w2.d);
}

/// The places of the token record's block are the ones that verified startup found.
pub(super) proof fn lemma_places_right<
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
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
    ensures
        places_opened(
            checked_of(t, s).raw,
            checked_of(t, s).plan,
            checked_of(t, s).uploads_and_places.1,
        ),
{
    let (p0, x) = (t.old.path.view(), checked_of(t, s));
    lemma_submission_ground(t, s);
    lemma_state(p0, t.w2.d);
    lemma_plan_listed(t, s);
    reveal(opened_ok);
    assert(coral_runtime_execution::session::opened_ok::plan_ok::<B, K>(
        p0.opened.0.spec_plans()[x.plan],
        p0.opened.1,
        p0.host.0,
        p0.opened.0.spec_hosts(),
        x.plan,
    ));
    reveal(coral_runtime_execution::session::opened_ok::plan_ok);
}

/// The token record's plan is one of the opened ones.
pub(super) proof fn lemma_plan_listed<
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
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
    ensures
        t.w2.r.invocations[t.old.path.view().lists.2.len() + s.updates() as int].plan == s.at.plan
            && s.at.plan < t.w2.d.plans.len(),
        t.w2.d.plans.len() == t.old.path.view().opened.1.raw.plans@.len(),
{
    let (p0, p) = (t.old.path.view(), t.new.path.view());
    let k = p0.lists.2.len() + s.updates() as int;
    lemma_submission_ground(t, s);
    lemma_later_parts(p0, p);
    lemma_lists_len(p, t.w2.d, t.w2.r);
    lemma_args_are(p, t.w2.d, t.w2.r, k);
    lemma_submitted_plans(t, s);
    reveal(DeploymentData::den);
}

/// **One block table of the token record**: the log had left the words that the record was checked
/// with before the copy that is entry `at`.
pub(super) proof fn lemma_table_sent<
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
    e: int,
    b: BufferIx,
)
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r) && written_right(t.new.written()),
        crate::execution_state::proved::records_upload::uploads_tied(t, s) && kept_stated(
            t.old.path.view().opened.1.raw,
        ),
        path_read(t.new.path.view(), t.w2.d, t.w2.r) && copies_ask_none(t.new.path.view(), t.w2.d),
        ({
            let (k, x) = (t.old.path.view().lists.2.len() + s.updates() as int, checked_of(t, s));
            &&& checked_for(x, t.w2.r.invocations[k].args) && entry_is_host_copy(t.w2.r, at, k)
                && !is_host(t.w2.d.devices, at.0) && 0 <= e < x.uploads_and_places.1.cells@.len()
            &&& is_table(x.tables[e], b) && table_read(x.raw, b)
                && t.w2.r.invocations[k].args.base[BufferId(b.0 as nat)].device == at.0
        }),
    ensures
        table_there(
            t.w2.d,
            t.w2.r,
            at,
            t.old.path.view().lists.2.len() + s.updates() as int,
            b,
            words_of(checked_of(t, s).parts, e),
        ),
{
    let (qi, c) = lemma_copy_sent(t, s, at);
    assert(s.c.record().made().cells == checked_of(t, s).uploads_and_places.1.cells@) by {
        reveal(checked_for);
    }
    lemma_judged_table(t, s, e);
    coral_runtime_execution::session::path::groups::lemma_state_rows(t.old.path.view());
    lemma_table_logged(e, t, s, at, qi, c, b);
    reveal(table_there);
}

/// A unit of one event with one launch, on a device that is no host, is not built by the engine's
/// host code.
pub(super) proof fn lemma_one_launch_unit(d: Deployment, q: nat, v: int)
    requires
        contract_of(d, q, v).events.len() == 1 && contract_of(d, q, v).events[0].launches.len()
            == 1,
        !is_host(d.devices, contract_of(d, q, v).events[0].launches[0].device),
    ensures
        !unit_host_built(d, q, v),
{
}

/// The unit of an upload runs on no host.
pub(super) proof fn lemma_upload_unit<B: Backend, K: HostKernel<B>>(
    p: PathView<B, K>,
    d: Deployment,
    r: Run,
    qi: (int, int),
    c: (Seq<u8>, DevRange, DevRange, Seq<u8>),
)
    requires
        path_read(p, d, r) && upload_of(p.lists, qi, c) && !is_host(
            d.devices,
            owner_id(p.sides, p.lists.0[qi.0].ws[qi.1].owner),
        ),
    ensures
        !unit_host_built(d, r.invocations[qi.0].plan, p.lists.0[qi.0].ws[qi.1].unit as int),
{
    let (q, v) = (r.invocations[qi.0].plan, p.lists.0[qi.0].ws[qi.1].unit as int);
    lemma_copy_made(p, d, r, qi, c);
    assert(contract_of(d, q, v).events.len() == 1) by {
        reveal(copy_made);
        lemma_contract_den(contract_at(p.opened.1.raw, q as int, v));
    }
    lemma_one_launch_unit(d, q, v);
}

/// The token record sends no kept slot back: only a plan that copies does.
pub(super) proof fn lemma_token_sends_none<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, qi: (int, int))
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r) && qi.0 == t.old.path.view().lists.2.len()
            + s.updates(),
        0 <= qi.0 < t.new.path.view().lists.0.len() && 0 <= qi.1
            < t.new.path.view().lists.0[qi.0].ws.len(),
    ensures
        !(t.new.path.view().lists.0[qi.0].ws[qi.1].work is RestoreCopy),
{
    let (p, d, r) = (t.new.path.view(), t.w2.d, t.w2.r);
    if p.lists.0[qi.0].ws[qi.1].work is RestoreCopy {
        assert(p.opened.0.spec_plans()[p.lists.2[qi.0].plan as int].spec_plan_invocation_kind() is Copies)
            by {
            lemma_path(p, d, r);
            lemma_state(p, d);
            coral_runtime_execution::session::control::planned::lemma_planned_alone(
                d,
                p.sides,
                p.host,
                p.opened.0,
                (p.lists.0, p.lists.2),
                qi.0,
                qi.1,
            );
        }
        lemma_token_kind(t, s);
    }
}

/// An entry of the token record that staged bytes is one of its uploads, with the call that the log
/// has.
pub(super) proof fn lemma_copy_sent<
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
) -> (qc: ((int, int), (Seq<u8>, DevRange, DevRange, Seq<u8>)))
    requires
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r) && plan_facts(t.new.path.view(), t.w2.d)
            && input_bounds_ok(t.new.path.view().opened.1.raw),
        entry_is_host_copy(t.w2.r, at, t.old.path.view().lists.2.len() + s.updates() as int)
            && !is_host(t.w2.d.devices, at.0),
    ensures
        entry_sent(t, at, qc.0, qc.1) && qc.0.0 == t.old.path.view().lists.2.len() + s.updates(),
{
    let (p, d, r) = (t.new.path.view(), t.w2.d, t.w2.r);
    let k = t.old.path.view().lists.2.len() + s.updates() as int;
    let ent = r.logs[at.0][at.1];
    let e = ent->Op_at;
    assert(entry_has(ent, e)) by {
        reveal(entry_has);
    }
    let qi = lemma_logged_item(p, d, r, at, e);
    let (x, w) = (p.lists.0[qi.0], p.lists.0[qi.0].ws[qi.1]);
    lemma_own_staged(p, at.0, qi, ent);
    assert(!(w.work is Host)) by {
        if w.work is Host {
            lemma_host_row(p, d, r, qi);
        }
    }
    assert(!(w.work is RestoreCopy)) by {
        if w.work is RestoreCopy {
            lemma_token_sends_none(t, s, qi);
        }
    }
    let (dst, fill) = (w.work->Upload_dst, w.work->Upload_fill as int);
    let c = (B::copy_code(), x.ws[fill].work->Host_dst, dst, x.left.get(fill));
    assert(upload_of(p.lists, qi, c)) by {
        reveal(upload_of);
    }
    assert(c.1.len() == c.2.len()) by {
        lemma_item_event(p, d, r, qi);
    }
    assert(copy_entry(ent, c.0, c.1, c.2, c.3)) by {
        reveal(own_entry);
        reveal(entry_matches_event);
    }
    lemma_upload_unit(p, d, r, qi, c);
    assert(t.old.path.view().lists.2.len() <= k < p.lists.2.len()) by {
        lemma_submission_ground(t, s);
    }
    (qi, c)
}

/// The token record's plan is not one that copies.
pub(super) proof fn lemma_token_kind<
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
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.new.path.view(), t.w2.d, t.w2.r),
    ensures
        !(
        t.new.path.view().opened.0.spec_plans()[t.new.path.view().lists.2[t.old.path.view().lists.2.len()
            + s.updates() as int].plan as int].spec_plan_invocation_kind() is Copies),
{
    lemma_submission_ground(t, s);
    lemma_later_parts(t.old.path.view(), t.new.path.view());
    assert(record_kind(s.kind)
        == t.old.path.view().opened.0.spec_plans()[s.at.plan as int].spec_plan_invocation_kind()
        && (s.kind is Tokens || s.kind is OneRequest)) by {
        reveal(sent_record);
    }
}

/// A record on both lists has one plan and one frame.
pub(super) proof fn lemma_same_record<B: Backend, K: HostKernel<B>>(
    p0: PathView<B, K>,
    p1: PathView<B, K>,
    r0: Run,
    r1: Run,
    k: int,
)
    requires
        records_are(p0.lists.2, r0) && records_are(p1.lists.2, r1) && p0.lists.2.is_prefix_of(
            p1.lists.2,
        ) && 0 <= k < p0.lists.2.len(),
    ensures
        k < r0.invocations.len() && k < r1.invocations.len() && r1.invocations[k].plan
            == r0.invocations[k].plan && r1.invocations[k].args == r0.invocations[k].args,
{
    lemma_records_are(p0.lists.2, r0);
    lemma_records_are(p1.lists.2, r1);
    assert(p1.lists.2[k] == p0.lists.2[k]);
}

/// A copy of an old record that is on the later log was on the earlier one: the record had already
/// placed it, and a log lists an occurrence once.
pub(super) proof fn lemma_old_copy<B: Backend, K: HostKernel<B>>(
    p: (PathView<B, K>, PathView<B, K>),
    d: Deployment,
    r: (Run, Run),
    k: int,
    at: (DeviceId, int),
)
    requires
        path_holds(p.0, d, r.0) && path_holds(p.1, d, r.1) && path_later(p.0, p.1),
        0 <= k < p.0.lists.0.len() && entry_is_host_copy(r.1, at, k) && !is_host(d.devices, at.0),
    ensures
        entry_is_host_copy(r.0, at, k),
{
    let ((p0, p1), (r0, r1)) = (p, r);
    let (ent, g) = (r1.logs[at.0][at.1], at.0);
    let e = ent->Op_at;
    assert(entry_has(ent, e)) by {
        reveal(entry_has);
    }
    lemma_later_parts(p0, p1);
    lemma_logs_later(p0, p1, d, r0, r1);
    let qi = lemma_logged_item(p1, d, r1, at, e);
    reveal(own_entry);
    let w = p1.lists.0[k].ws[qi.1];
    assert(p1.lists.0[k] == p0.lists.0[k] && qi.0 == k && qi.1 < p0.lists.0[k].placed.len());
    lemma_path(p0, d, r0);
    lemma_state(p0, d);
    lemma_path(p1, d, r1);
    lemma_state(p1, d);
    lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    lemma_listed_logged(p0.host, p0.sides, p0.lists, d);
    lemma_submission_logged(p0.sides, p0.lists.0, k, qi.1);
    lemma_item_on_gpu(p1, d, r1, qi);
    lemma_item_parts(p1.sides, k as nat, w);
    lemma_item_parts(p0.sides, k as nat, w);
    lemma_grew_facts(p0.sides, p1.sides);
    lemma_listed_owners_same(p1.host, (p0.sides, p1.sides), p1.lists, d);
    lemma_owner_log(p0.sides, w.owner, r0.logs);
    let n = p0.lists.0[k].placed[qi.1].1 as int;
    assert(owner_id(p0.sides, w.owner) == g);
    assert(r0.logs.contains_key(g) && 0 <= n < r0.logs[g].len() && entry_has(r0.logs[g][n], e));
    assert(r1.logs[g][n] == r0.logs[g][n]);
    lemma_path_ordered(p1, d, r1);
    reveal(logs_ordered);
    assert(logged(r1.logs, g, n, e) && logged(r1.logs, g, at.1, e));
    assert(n == at.1);
}

/// The lists that the clauses read have one length.
pub(super) proof fn lemma_written_lens<U>(x: Written<U>)
    requires
        written_right(x),
    ensures
        x.kinds.len() == x.lists.2.len() && x.lists.0.len() == x.lists.2.len(),
{
    reveal(written_right);
}

/// Of the records that a submission lists, only the last one, the token record, may run steps.
/// Those before it are updates.
pub(super) proof fn lemma_updates_run_none<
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
        path_holds(t.old.path.view(), t.w2.d, t.w.r) && path_holds(
            t.new.path.view(),
            t.w2.d,
            t.w2.r,
        ),
    ensures
        ({
            let (p0, p1) = (t.old.path.view(), t.new.path.view());
            &&& path_later(p0, p1) && p1.lists.2.len() <= p0.lists.2.len() + s.updates() + 1
            &&& forall|k: int|
                p0.lists.2.len() <= k < p1.lists.2.len() && runs_steps(
                    p1.opened.0.spec_plans()[(
                    #[trigger] p1.lists.2[k]).plan as int].spec_plan_invocation_kind(),
                ) ==> k == p0.lists.2.len() + s.updates()
        }),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.w2.d);
    lemma_path(p0, d, t.w.r);
    lemma_path(p1, d, t.w2.r);
    assert(submit_gives((p0, p1), s.tables, s.c, s.at, s.r)) by {
        reveal(sent_path);
    }
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    lemma_later_parts(p0, p1);
}

/// The token record of a submission is noted, and it is the block that the session's own clause
/// speaks of.
pub(super) proof fn lemma_token_noted<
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
        t.turned() && submitted(t, s) && run_later(t.w, t.w2) && on_list(t, s),
        path_holds(t.old.path.view(), t.w.d, t.w.r) && path_holds(t.new.path.view(), t.w2.d, t.w2.r)
            && written_right(t.new.written()),
    ensures
        noted(
            t.new.path.view(),
            t.new.written(),
            t.w2.d,
            t.w2.r,
            t.old.path.view().lists.2.len() + s.updates() as int,
        ),
{
    let (k, x) = (t.old.path.view().lists.2.len() + s.updates() as int, checked_of(t, s));
    lemma_block_given(t, s);
    lemma_submitted_logged(t, s);
    lemma_token_made(t, s);
    assert(tables_logged(t.new.path.view(), t.w2.d, t.w2.r, k, x) && record_made(
        t.new.written(),
        k,
        x.block_and_made.1,
        x.block_and_made.0,
    ));
}

/// What held of the session before the submission.
pub(super) proof fn lemma_kept_before<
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
    ensures
        t.w.d == t.w2.d && t.old.path.view().next == t.old.path.view().lists.2.len(),
        path_holds(t.old.path.view(), t.w2.d, t.w.r) && written_right(t.old.written())
            && tables_kept(t.old.path.view(), t.old.written(), t.w2.d, t.w.r),
{
    let (p0, w0, d, r0) = (t.old.path.view(), t.old.written(), t.w2.d, t.w.r);
    assert(t.w.d == d) by {
        reveal(run_later);
    }
    assert(path_holds(p0, d, r0) && written_right(w0) && p0.next == p0.lists.2.len()) by {
        reveal(sent_links);
        lemma_before(t);
    }
    assert(tables_kept(p0, w0, d, r0)) by {
        assert(t.old.run_holds(t.w));
        reveal(ExecutionState::run_holds);
    }
}

} // verus!
