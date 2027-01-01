//! **What each record was given, after a call**: `lemma_quiet_written` and `lemma_submit_written`,
//! as `steps` states them.
//!
//! `goes_on` says how `Written` may change: the lists, the kinds, the notes, the steps and what
//! they took in only grow, and what an older record took of the cells stays. Under it an older
//! record stays right (`lemma_record_goes_on`). A submission adds the runs of its update, whose
//! part is here, and its token record, which is `lemma_record_sent_written`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use coral_runtime_execution::session::names::SubmittedAs;
use coral_collections::lent::LentLists;
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::staged_facts::record_states::SpecUnitWords;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::written_tokens::lemma_record_sent_written;
#[cfg(verus_keep_ghost)]
use super::own_stores::lemma_words_sent;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::taken::cells_of;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::leaves_given::leaf_value_rules;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::kept_before::{keeps_at, lemma_kept_same};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{batched_requests_of_kind, step_across::names_over};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_build_checked, lemma_later_parts, lemma_submit_listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::submit_gives;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::all_runs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::{
    lemma_ahead_ends, lemma_runs_below_prefix, lemma_noted_at, lemma_run_from, lemma_table_later,
    lemma_tables_same, noted_all, tables_later,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::each_table::lemma_tables_count;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
use coral_runtime_execution::session::path::view::TableNotes;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::request_table::table_next;
use coral_runtime_execution::session::sources::{PagedInvocation, PagedRun};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::sources::record_batched_requests;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::steps_took::{
    inputs_below, lemma_ran, lemma_took, settled, took_next,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::block_table::pages_there;
use coral_runtime_table_checks::staged_facts::device_table::{TableRun, TableUpdate};
use coral_runtime_table_checks::staged_facts::record_check::InvocationCheckInputs;
use coral_runtime_table_checks::staged_facts::record_group::StepTableUpdate;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::{
    plan_reads_block_table, step_checked, table_checked, record_page_lists,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::owners::lemma_listed_number;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_chain_prefix, lemma_linked_in_turn, record_below};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::padded;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
use coral_spec::execution::plan_verifier::PlanInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Env;
use coral_spec::model::eval::{Outcome, Tensor};
use coral_spec::model::graph::{StepGraph, StepId, ValueId};
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::no_store;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What stays
/// **`x1` goes on from `x0`**: everything that an older record is read off only grew, and the
/// number of the first record that was not submitted whole moved only if it stood at the end of the
/// list.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn goes_on<U>(x0: Written<U>, x1: Written<U>) -> bool {
    &&& x1.raw == x0.raw && x1.opened == x0.opened && x1.edge == x0.edge && x1.chain == x0.chain
    &&& x0.lists.0.is_prefix_of(x1.lists.0) && x0.lists.2.is_prefix_of(x1.lists.2)
        && x0.kinds.is_prefix_of(x1.kinds)
    &&& tables_later(x0.tables, x1.tables)
    &&& x0.took.values.submap_of(x1.took.values) && x0.step_graph.steps.is_prefix_of(
        x1.step_graph.steps,
    )
    &&& forall|k: int|
        0 <= k < x0.kinds.len() && k < x0.taken.len() ==> k < x1.taken.len()
            && #[trigger] x1.taken[k] == x0.taken[k]
    &&& x1.next == x0.next || x0.next == x0.kinds.len()
    &&& forall|k: int, w: Seq<SpecUnitWords>| #[trigger] (x0.gave)(k, w) ==> (x1.gave)(k, w)
}

/// Batched requests whose chains end at a step of `d0` are the same when more steps are linked.
proof fn lemma_rows_go_on(
    d0: StepGraph,
    d1: StepGraph,
    st: PlanInvocation,
    p: PagedInvocation,
    w: PagedRun,
)
    requires
        record_batched_requests(d0, st, p, w),
        d0.steps.is_prefix_of(d1.steps),
        forall|s: int|
            0 <= s < p.taken.requests.len() && (#[trigger] p.taken.requests[s]).chain.len() > 0
                ==> p.taken.requests[s].chain.last().0 < d0.steps.len(),
    ensures
        record_batched_requests(d1, st, p, w),
{
    reveal(record_batched_requests);
    assert forall|i: int| 0 <= i < d0.steps.len() implies d1.steps[i] == d0.steps[i] by {
        assert(d1.steps.subrange(0, d0.steps.len() as int)[i] == d1.steps[i]);
    }
    let t = p.taken;
    assert forall|s: int|
        0 <= s < t.requests.len() && (#[trigger] t.requests[s]).chain.len()
            > 0 implies coral_runtime_session_tables::lineage::is_chain_to(
        d1,
        t.requests[s].chain.last(),
        w.edge,
        t.requests[s].chain,
    ) by {
        lemma_chain_prefix(d0, d1, t.requests[s].chain.last(), w.edge, t.requests[s].chain);
    }
}

/// The cells that an older record's block names stay the ones that it took.
proof fn lemma_cells_go_on<U>(x0: Written<U>, x1: Written<U>, m: InvocationCheckInputs, k: int)
    requires
        goes_on(x0, x1),
        0 <= k < x0.kinds.len() && k < x0.lists.2.len(),
        cells_named(x0, m, k),
    ensures
        cells_named(x1, m, k),
{
    reveal(goes_on);
    if m.cells.len() > 0 {
        assert(x1.taken[k] == x0.taken[k]);
        assert(x1.lists.2[k] == x0.lists.2[k]);
        assert forall|e: int| 0 <= e < x1.chain.len() implies record_batched_requests(
            x1.step_graph,
            bare(x1.lists.2[k]),
            PagedInvocation { tables: judged_at(m, e), taken: x1.taken[k] },
            PagedRun {
                records: Seq::empty(),
                store: (#[trigger] x1.chain[e]).0,
                units: x1.chain[e].1,
                edge: x1.edge,
            },
        ) by {
            assert(x0.chain[e] == x1.chain[e]);
            lemma_rows_go_on(
                x0.step_graph,
                x1.step_graph,
                bare(x0.lists.2[k]),
                PagedInvocation { tables: judged_at(m, e), taken: x0.taken[k] },
                PagedRun {
                    records: Seq::empty(),
                    store: x0.chain[e].0,
                    units: x0.chain[e].1,
                    edge: x0.edge,
                },
            );
        }
    }
}

/// **What the GPU held when an older record started stays**: it is read off the records before that
/// one.
pub(super) proof fn lemma_kept_goes_on<U>(x0: Written<U>, x1: Written<U>, k: int)
    requires
        goes_on(x0, x1),
        0 <= k <= x0.kinds.len() && x0.lists.2.len() == x0.kinds.len(),
    ensures
        x1.kept_at(k) == x0.kept_at(k),
{
    reveal(goes_on);
    let (w0, w1) = (keeps_at(x0.lists.2, x0.opened), keeps_at(x1.lists.2, x1.opened));
    assert forall|i: int| 0 <= i < k implies #[trigger] x1.kinds[i] == x0.kinds[i] && w1(i) == w0(
        i,
    ) by {
        assert(x1.lists.2[i] == x0.lists.2[i]);
    }
    lemma_kept_same((x1.kinds, w1), (x0.kinds, w0), k);
}

/// The pages that an update left are also said of longer notes.
proof fn lemma_table_words_later(
    a: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    b: (Seq<StepTableUpdate>, Seq<nat>, Seq<nat>),
    k: int,
    pages: LentLists<u32>,
)
    requires
        a.0.is_prefix_of(b.0) && a.1.is_prefix_of(b.1),
        table_words_noted(a, k, pages),
    ensures
        table_words_noted(b, k, pages),
{
    reveal(table_words_noted);
    let i = choose|i: int|
        0 <= i < a.0.len() && i < a.1.len() && #[trigger] a.1[i] == k && pages_there(
            a.0[i].update.after,
            a.0[i].update.width,
            pages,
        );
    assert(b.1[i] == a.1[i] && b.0[i] == a.0[i]);
}

/// Values that are all among those of `a` are among those of `b`, which holds all of `a`.
proof fn lemma_values_stay(v: Env, a: IMap<ValueId, Tensor>, b: IMap<ValueId, Tensor>)
    requires
        a.submap_of(b),
        forall|id: ValueId| #[trigger]
            v.contains_key(id) ==> a.contains_key(id) && v[id] == Outcome::Ok(a[id]),
    ensures
        forall|id: ValueId| #[trigger]
            v.contains_key(id) ==> b.contains_key(id) && v[id] == Outcome::Ok(b[id]),
{
    assert forall|id: ValueId| #[trigger] v.contains_key(id) implies b.contains_key(id) && v[id]
        == Outcome::Ok(b[id]) by {
        assert(a.contains_key(id) && v[id] == Outcome::Ok(a[id]));
        assert(a.dom().contains(id));
        assert(b.dom().contains(id));
        assert(b[id] =~= a[id]);
    }
}

/// **What an older record was given stays**, for the same block and the same `m`.
pub(super) proof fn lemma_made_goes_on<U>(
    x0: Written<U>,
    x1: Written<U>,
    k: int,
    m: InvocationCheckInputs,
    block: Seq<u8>,
)
    requires
        goes_on(x0, x1),
        0 <= k < x0.kinds.len() && x0.lists.0.len() == x0.kinds.len() && x0.lists.2.len()
            == x0.kinds.len(),
        record_made(x0, k, m, block),
    ensures
        record_made(x1, k, m, block),
{
    lemma_cells_go_on(x0, x1, m, k);
    lemma_kept_goes_on(x0, x1, k);
    reveal(goes_on);
    assert(x1.lists.0[k] == x0.lists.0[k] && x1.lists.2[k] == x0.lists.2[k] && x1.kinds[k]
        == x0.kinds[k]);
    assert(block_sent(x1.lists.0[k], m, block));
    lemma_values_stay(m.leaves.values, x0.took.values, x1.took.values);
    // The same `let` as in `record_made`: the solver matches the terms that it makes.
    let (s1, kind, tables) = (x1.lists.2[k], x1.kinds[k], x1.tables);
    let t0 = x0.tables;
    if k < x1.next {
        assert(k < x0.next);
        assert forall|t: int| #[trigger] plan_reads_block_table(m, t) implies 0 <= t < tables.len()
            && table_words_noted(tables[t].notes, k, record_page_lists(m, t)) by {
            assert(0 <= t < t0.len() && table_words_noted(t0[t].notes, k, record_page_lists(m, t)));
            lemma_table_later(t0, tables, t);
            lemma_table_words_later(t0[t].notes, tables[t].notes, k, record_page_lists(m, t));
        }
    }
    let po = x1.opened[s1.plan as int];
    let at = po.spec_table_places();
    assert(m.parts == at.parts@ && m.cells == at.cells@ && m.picks == at.picks && m.feed == at.feed
        && m.every_step == at.every_step);
    assert(m.requests_param == at.requests_param && m.picks_param == at.picks_param && m.aux_inputs
        == at.aux_inputs && units_read(kind, m.token_aux_inputs));
    assert(record_effects(kind).gets_store_words ==> (x0.gave)(k, m.words) || no_store(
        at.recurrent_states@,
    ));
    assert(m.recurrent_states == at.recurrent_states@ && (record_effects(kind).gets_store_words
        ==> (x1.gave)(k, m.words) || no_store(at.recurrent_states@)));
    assert(ints_den(m.params) == s1.args.ints && m.leaves.steps == s1.steps && names_over(
        s1.names,
        kind,
        m.leaves.names,
        x1.kept_at(k),
    ));
    assert(m.leaves.names == m.leaves.batch.names(m.leaves.load));
    assert(m.leaves.facts == po.spec_plan_entry_facts().facts() && m.leaves.graph
        == po.spec_plan_entry_facts().graph() && m.leaves.cx == po.spec_plan_entry_facts().cx());
    assert(m.leaves.load == StepId(0) && m.leaves.batch == batched_requests_of_kind(kind) && (
    m.carried.len() > 0 ==> record_effects(kind).carries));
    assert(m.batch == record_effects(kind).batch);
    assert(record_made(x1, k, m, block));
}

/// **An older record stays right.**
pub(super) proof fn lemma_record_goes_on<U>(x0: Written<U>, x1: Written<U>, k: int)
    requires
        goes_on(x0, x1),
        0 <= k < x0.kinds.len() && x0.lists.0.len() == x0.kinds.len() && x0.lists.2.len()
            == x0.kinds.len(),
        record_written(x0, k),
    ensures
        record_written(x1, k),
{
    reveal(record_written);
    let (m, block) = choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
        record_made(x0, k, m, block);
    lemma_made_goes_on(x0, x1, k, m, block);
    reveal(goes_on);
    assert(x1.lists.2[k] == x0.lists.2[k] && x1.kinds[k] == x0.kinds[k]);
}

/// A noted update stays one, in a longer list of records.
pub(super) proof fn lemma_update_goes_on(
    k0: Seq<SubmittedAs>,
    k1: Seq<SubmittedAs>,
    u: TableUpdate,
    first: nat,
    at: nat,
)
    requires
        k0.is_prefix_of(k1),
        update_written(k0, u, first, at),
    ensures
        update_written(k1, u, first, at),
{
    reveal(update_written);
    assert forall|q: int| first <= q < first + u.sent.len() implies (
    #[trigger] k1[q]) is Update by {
        assert(k1[q] == k0[q]);
    }
}

/// A run of some table's note stays a run of that note.
pub(super) proof fn lemma_note_goes_on(
    a: Seq<TableNotes>,
    b: Seq<TableNotes>,
    q: int,
    k: int,
    k1: int,
)
    requires
        tables_later(a, b),
        run_of_some(a, q, k),
        k <= k1,
    ensures
        run_of_some(b, q, k1),
{
    reveal(run_of_some);
    let (t, i) = choose|t: int, i: int|
        0 <= t < a.len() && #[trigger] run_of_note(a[t].notes, i, q, k);
    lemma_table_later(a, b, t);
    let (x, y) = (a[t].notes, b[t].notes);
    assert(y.0[i] == x.0[i] && y.1[i] == x.1[i] && y.2[i] == x.2[i]);
    assert(run_of_note(b[t].notes, i, q, k1));
}

/// **A call that adds no record keeps what each was given.**
proof fn lemma_same_records_written<U>(x0: Written<U>, x1: Written<U>)
    requires
        written_right(x0),
        goes_on(x0, x1),
        x1.lists.0 == x0.lists.0 && x1.lists.2 == x0.lists.2 && x1.kinds == x0.kinds && x1.tables
            == x0.tables && x1.taken == x0.taken,
        x1.next == x0.next && (x0.stopped ==> x1.stopped),
    ensures
        written_right(x1),
{
    reveal(written_right);
    assert forall|k: int|
        0 <= k < x1.kinds.len() && ((#[trigger] x1.kinds[k]) is Tokens || x1.kinds[k] is OneRequest
            || x1.kinds[k] is Values) implies record_written(x1, k) by {
        assert(record_written(x0, k));
        lemma_record_goes_on(x0, x1, k);
    }
}

// ---------------------------------------------------------------- A call that submits nothing
/// The state after a call that submits nothing goes on from the one before it, with the same
/// records and the same steps.
pub(in crate::execution_state) proof fn lemma_quiet_goes_on<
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
        t.before(),
        quiet_beside(t),
    ensures
        goes_on(t.old.written(), t.new.written()),
        t.new.written().kinds == t.old.written().kinds && t.new.written().lists.2
            == t.old.written().lists.2,
        t.new.written().step_graph == t.old.written().step_graph && t.new.handle.steps().schema()
            == t.old.handle.steps().schema(),
{
    let (x0, x1) = (t.old.written(), t.new.written());
    reveal(quiet_beside);
    lemma_later_parts(t.old.path.view(), t.new.path.view());
    assert(x1.chain =~= x0.chain);
    reveal(goes_on);
    assert(x0.lists.0.is_prefix_of(x0.lists.0) && x0.lists.2.is_prefix_of(x0.lists.2)
        && x0.kinds.is_prefix_of(x0.kinds));
    lemma_tables_same(x0.tables);
    assert(x0.step_graph.steps.is_prefix_of(x0.step_graph.steps));
}

/// What each record was given is read off lists that stay.
pub(in crate::execution_state) proof fn lemma_quiet_written<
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
        t.before(),
        quiet_beside(t),
    ensures
        written_right(t.new.written()),
        plans_right(t.new.path.view().opened.1.raw, t.new.path.view().opened.0.spec_plans()),
{
    let (x0, x1) = (t.old.written(), t.new.written());
    assert(written_right(x0) && plans_right(x0.raw, x0.opened)) by {
        t.old.lemma_written_right();
        t.old.lemma_plans_right();
    }
    reveal(quiet_beside);
    lemma_later_parts(t.old.path.view(), t.new.path.view());
    lemma_quiet_goes_on(t);
    lemma_same_records_written(x0, x1);
}

// ---------------------------------------------------------------- A submission
/// The numbers of the state before a submission: the session goes on, so every listed record was
/// submitted whole, and record 0 is one.
pub(super) proof fn lemma_before_sent<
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
        t.before(),
        submitted(t, s),
    ensures
        ({
            let (x0, d) = (t.old.written(), t.old.path.startup().served().d());
            &&& written_right(x0) && plans_right(x0.raw, x0.opened) && t.old.fault is None
            &&& 1 <= x0.next == x0.kinds.len() && x0.lists.2.len() == x0.next && x0.lists.0.len()
                == x0.next
            &&& t.old.ran() == t.old.handle.steps().step_graph().steps.len()
                && t.old.handle.taken().len() <= x0.next
            &&& path_state(t.old.path.view(), d) && path_state(t.new.path.view(), d)
                && t.new.path.startup() == t.old.path.startup()
            &&& t.new.path.view().lists.0.len() == t.new.path.view().lists.2.len()
        }),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    t.old.lemma_path_state_and_numbers();
    t.old.lemma_written_right();
    t.old.lemma_plans_right();
    t.old.lemma_caught_up();
    reveal(sent_links);
    reveal(sent_path);
    reveal(numbers_right);
    reveal(caught_up);
    lemma_state(p0, d);
    lemma_state(p1, d);
    lemma_listed_number(p0.host, p0.sides, p0.lists, d);
    lemma_listed_number(p1.host, p1.sides, p1.lists, d);
    assert(t.old.kinds@.len() == p0.lists.2.len()) by {
        reveal(written_right);
        assert(written_right(t.old.written()));
    }
}

/// The runs `sent` are those of the update `part`; without one there are none.
#[verifier::opaque]
spec fn part_sends(part: Option<StepTableUpdate>, sent: Seq<TableRun>) -> bool {
    match part {
        Some(b) => b.update.sent == sent,
        None => sent.len() == 0,
    }
}

/// **What a submission adds to the lists**: records that are updates, the runs `lists` of each
/// table one after another, then the token record; and one note for each table that it updates
/// (`parts`), if all went out.
#[verifier::opaque]
spec fn sent_more<U>(
    x0: Written<U>,
    x1: Written<U>,
    lists: Ragged<TableRun>,
    parts: Seq<Option<StepTableUpdate>>,
    ok: bool,
) -> bool {
    let (n, u) = (x0.kinds.len(), all_runs(lists).len());
    &&& x1.lists.0.len() == x1.kinds.len() && x1.lists.2.len() == x1.kinds.len() && n
        <= x1.kinds.len() <= n + u + 1
    &&& forall|q: int| n <= q < x1.kinds.len() && q < n + u ==> (#[trigger] x1.kinds[q]) is Update
    &&& x1.kinds.len() == n + u + 1 ==> !(x1.kinds[(n + u) as int] is Update)
    &&& lists@.len() == parts.len() && forall|i: int|
        0 <= i < lists@.len() ==> part_sends(#[trigger] parts[i], lists@[i])
    &&& ok ==> parts.len() == x0.tables.len() && x1.kinds.len() == n + u + 1 && x1.next == n + u + 1
        && x1.tables == noted_all(x0.tables, parts, lists, n as int)
    &&& !ok ==> x1.tables == x0.tables && x0.next <= x1.next <= n + u
}

/// The lists after a submission.
proof fn lemma_lists_sent<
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
        t.before(),
        submitted(t, s),
    ensures
        sent_more(t.old.written(), t.new.written(), s.c.updates(), s.c.tables(), s.r is Ok),
        t.old.kinds@.is_prefix_of(t.new.kinds@),
{
    let (p0, p1, d, u) = (
        t.old.path.view(),
        t.new.path.view(),
        t.old.path.startup().served().d(),
        s.updates(),
    );
    lemma_before_sent(t, s);
    assert(submit_gives_of(t, s)) by {
        reveal(sent_path);
    }
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    lemma_later_parts(p0, p1);
    assert(step_checked(s.c.record(), s.c.updates(), s.c.tables())) by {
        reveal(sent_record);
        lemma_build_checked((p0, p0), (s.tables.0, s.tables.0), s.g, s.c);
    }
    assert forall|i: int| 0 <= i < s.c.updates()@.len() implies part_sends(
        #[trigger] s.c.tables()[i],
        s.c.updates()@[i],
    ) by {
        reveal(step_checked);
        assert(table_checked(s.c.record().made(), i, s.c.updates()@[i], s.c.tables()[i]));
        reveal(table_checked);
        reveal(part_sends);
    }
    assert(s.c.updates()@.len() == s.c.tables().len()) by {
        reveal(step_checked);
    }
    let (k0, k1) = (t.old.kinds@, t.new.kinds@);
    let all = k0 + Seq::new(u, |i: int| SubmittedAs::Update).push(s.kind);
    assert(k1 == all.take(p1.lists.2.len() as int)) by {
        reveal(sent_ghosts);
    }
    assert(k0 =~= k1.subrange(0, k0.len() as int));
    assert forall|q: int| k0.len() <= q < k1.len() && q < k0.len() + u implies (
    #[trigger] k1[q]) is Update by {
        assert(k1[q] == all[q]);
    }
    if k1.len() == k0.len() + u + 1 {
        assert(k1[(k0.len() + u) as int] == s.kind);
        assert(s.kind is Tokens || s.kind is OneRequest) by {
            reveal(sent_record);
        }
    }
    reveal(sent_more);
}

/// **Which kinds the new records have**: updates, then the token record if it is on the list. The
/// older ones keep theirs.
pub(super) proof fn lemma_kinds_sent<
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
        t.before(),
        submitted(t, s),
    ensures
        ({
            let (k0, x1, u) = (t.old.kinds@, t.new.written(), s.updates());
            &&& k0.len() <= x1.kinds.len() <= k0.len() + u + 1 && x1.lists.0.len() == x1.kinds.len()
                && x1.lists.2.len() == x1.kinds.len()
            &&& forall|q: int| 0 <= q < k0.len() ==> #[trigger] x1.kinds[q] == k0[q]
            &&& forall|q: int|
                k0.len() <= q < x1.kinds.len() && q < k0.len() + u ==> (
                #[trigger] x1.kinds[q]) is Update
        }),
{
    lemma_lists_sent(t, s);
    reveal(sent_more);
    let (k0, k1) = (t.old.kinds@, t.new.kinds@);
    assert forall|q: int| 0 <= q < k0.len() implies #[trigger] k1[q] == k0[q] by {
        assert(k1.subrange(0, k0.len() as int)[q] == k1[q]);
    }
}

/// `submit`'s contract, as `sent_path` has it.
spec fn submit_gives_of<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    submit_gives((t.old.path.view(), t.new.path.view()), s.tables, s.c, s.at, s.r)
}

/// **What the steps took in stays**: a submission adds values at its own steps only (`lemma_took`).
proof fn lemma_values_sent<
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
        t.before(),
        submitted(t, s),
    ensures
        t.old.took@.values.submap_of(t.new.took@.values),
        t.old.handle.steps().step_graph().steps.is_prefix_of(
            t.new.handle.steps().step_graph().steps,
        ),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (a, b, w, l, v, n) = (
        t.old.handle.steps(),
        s.linked.steps(),
        t.w,
        t.links(),
        leaf_value_rules::<L::Ops, R>(t.old.handle.rule()),
        t.new.ran(),
    );
    lemma_before_sent(t, s);
    assert(submit_gives_of(t, s)) by {
        reveal(sent_path);
    }
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    lemma_ran(p0.lists.2, p1.lists.2, s.updates(), s.at.steps@.steps);
    assert(t.new.handle.steps() == b && a.step_graph().steps.is_prefix_of(b.step_graph().steps)
        && b.schema() == a.schema() && b.inv()) by {
        reveal(sent_links);
        lemma_linked_in_turn(a, s.links, b, s.tokens);
        s.linked.lemma_steps();
    }
    assert(s.at.steps@.steps.len() == b.step_graph().steps.len() - a.step_graph().steps.len()) by {
        reveal(sent_record);
    }
    assert(inputs_below(w.r)) by {
        reveal(ExecutionState::run_holds);
        reveal(requests_right);
        assert(t.old.run_holds(w));
    }
    assert(w.r.step_graph.steps.len() == t.old.ran() && w.r.ingress == t.old.took@.values) by {
        reveal(ExecutionState::is_run);
    }
    let tn = took_next(b, w, l, v, n);
    let step_graph = StepGraph { steps: b.step_graph().steps.take(n as int), ..b.step_graph() };
    let w2 = Served {
        r: Run { step_graph, ingress: tn.values, engine_fed: tn.fed, ..w.r },
        m: table_next(w.m, record_below(b.requests(), n), step_graph, l),
        ..w
    };
    assert(settled(b, w, w2, l, v, n)) by {
        reveal(settled);
    }
    // The step graph of the lineage is still the rule's, and each step has its line.
    super::requests::lemma_ground_of(t.old, w);
    b.lemma_lines();
    lemma_took(b, w, w2, l, v, n);
    assert(t.new.took@ == tn) by {
        reveal(sent_ghosts);
    }
}

/// **What each record took of the cells**: an older entry stays, and an update's record took none.
pub(super) proof fn lemma_taken_sent<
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
        t.before(),
        submitted(t, s),
    ensures
        ({
            let (a, b, k) = (
                t.old.written().taken,
                t.new.written().taken,
                (t.old.path.view().next + s.updates()) as int,
            );
            &&& b.len() == k + 1 && a.len() <= k
            &&& forall|q: int| 0 <= q < a.len() ==> #[trigger] b[q] == a[q]
            &&& forall|q: int| a.len() <= q < k ==> (#[trigger] b[q]).requests.len() == 0
            &&& !b[k].is_copy
        }),
{
    lemma_before_sent(t, s);
    reveal(sent_links);
    let a = t.old.handle.taken();
    let k = (t.old.path.view().next + s.updates()) as int;
    let m = padded(a, k, cells_of(t.old.handle.chain_stores()));
    assert(m.len() == k);
}

/// The notes of table `t` after a submission are right: the older ones as before, and the new one
/// has its table's own first record.
proof fn lemma_table_sent<U>(
    x0: Written<U>,
    x1: Written<U>,
    lists: Ragged<TableRun>,
    parts: Seq<Option<StepTableUpdate>>,
    ok: bool,
    t: int,
)
    requires
        written_right(x0),
        1 <= x0.next == x0.kinds.len(),
        goes_on(x0, x1),
        sent_more(x0, x1, lists, parts, ok),
        0 <= t < x1.tables.len(),
    ensures
        notes_written(x1.kinds, x1.tables[t].notes),
{
    let n = x0.kinds.len();
    assert(x1.tables.len() == x0.tables.len() && x0.kinds.is_prefix_of(x1.kinds)) by {
        reveal(goes_on);
        lemma_tables_count(x0.tables, x1.tables);
    }
    let (a, b) = (x0.tables[t].notes, x1.tables[t].notes);
    assert(notes_written(x0.kinds, a)) by {
        reveal(written_right);
    }
    reveal(notes_written);
    reveal(sent_more);
    if ok {
        lemma_noted_at(x0.tables, parts, lists, n as int, t);
        lemma_ahead_ends(lists, t);
        lemma_runs_below_prefix(lists, 0, t);
        reveal(part_sends);
        assert(part_sends(parts[t], lists@[t]));
    }
    assert forall|i: int| 0 <= i < b.0.len() implies update_written(
        x1.kinds,
        (#[trigger] b.0[i]).update,
        b.2[i],
        b.1[i],
    ) by {
        if i < a.0.len() {
            assert(b.0[i] == a.0[i] && b.1[i] == a.1[i] && b.2[i] == a.2[i]);
            lemma_update_goes_on(x0.kinds, x1.kinds, a.0[i].update, a.2[i], a.1[i]);
        } else {
            reveal(update_written);
        }
    }
}

/// Each new update record is a run of the note that its table got.
proof fn lemma_new_run<U>(
    x0: Written<U>,
    x1: Written<U>,
    lists: Ragged<TableRun>,
    parts: Seq<Option<StepTableUpdate>>,
    q: int,
    k: int,
)
    requires
        written_right(x0),
        sent_more(x0, x1, lists, parts, true),
        x0.kinds.len() <= q < x0.kinds.len() + all_runs(lists).len() <= k,
    ensures
        run_of_some(x1.tables, q, k),
{
    let n = x0.kinds.len() as int;
    reveal(sent_more);
    let (t, j) = lemma_run_from(lists, lists@.len() as int, q - n);
    lemma_noted_at(x0.tables, parts, lists, n, t);
    let a = x0.tables[t].notes;
    assert(notes_written(x0.kinds, a)) by {
        reveal(written_right);
    }
    reveal(notes_written);
    assert(part_sends(parts[t], lists@[t]));
    reveal(part_sends);
    assert(run_of_note(x1.tables[t].notes, a.0.len() as int, q, k));
    reveal(run_of_some);
}

/// The updates that are noted after a submission are right, and so is what the notes say of the
/// tables.
proof fn lemma_notes_sent<U>(
    x0: Written<U>,
    x1: Written<U>,
    lists: Ragged<TableRun>,
    parts: Seq<Option<StepTableUpdate>>,
    ok: bool,
)
    requires
        written_right(x0),
        !x0.stopped,
        1 <= x0.next == x0.kinds.len(),
        goes_on(x0, x1),
        sent_more(x0, x1, lists, parts, ok),
    ensures
        forall|t: int|
            0 <= t < x1.tables.len() ==> notes_written(x1.kinds, (#[trigger] x1.tables[t]).notes),
        updates_noted(x1.kinds, x1.tables, x1.next),
        ok ==> all_noted(x1.kinds, x1.tables),
{
    let (n, u) = (x0.kinds.len(), all_runs(lists).len());
    let (t0, t1) = (x0.tables, x1.tables);
    assert forall|t: int| 0 <= t < t1.len() implies notes_written(
        x1.kinds,
        (#[trigger] t1[t]).notes,
    ) by {
        lemma_table_sent(x0, x1, lists, parts, ok, t);
    }
    assert(updates_noted(x0.kinds, t0, x0.next) && all_noted(x0.kinds, t0)) by {
        reveal(written_right);
    }
    assert(tables_later(t0, t1) && forall|j: int| 0 <= j < n ==> x1.kinds[j] == x0.kinds[j]) by {
        reveal(goes_on);
    }
    reveal(sent_more);
    assert forall|q: int, k: int|
        0 <= q < k < x1.next && k < x1.kinds.len() && (#[trigger] x1.kinds[q]) is Update && ((
        #[trigger] x1.kinds[k]) is Tokens || x1.kinds[k] is OneRequest) implies run_of_some(
        t1,
        q,
        k,
    ) by {
        if q >= n {
            lemma_new_run(x0, x1, lists, parts, q, k);
        } else if k >= n {
            assert(x0.kinds[q] is Update);
            reveal(all_noted);
            lemma_note_goes_on(t0, t1, q, n as int, k);
        } else {
            reveal(updates_noted);
            assert(x0.kinds[q] is Update && (x0.kinds[k] is Tokens || x0.kinds[k] is OneRequest));
            lemma_note_goes_on(t0, t1, q, k, k);
        }
    }
    reveal(updates_noted);
    if ok {
        let k = x1.kinds.len() as int;
        assert forall|q: int| 0 <= q < k && (#[trigger] x1.kinds[q]) is Update implies run_of_some(
            t1,
            q,
            k,
        ) by {
            if q < n {
                assert(x0.kinds[q] is Update);
                reveal(all_noted);
                lemma_note_goes_on(t0, t1, q, n as int, k);
            } else {
                assert(q < n + u);
                lemma_new_run(x0, x1, lists, parts, q, k);
            }
        }
        reveal(all_noted);
    }
}

/// The state after a submission goes on from the one before it.
pub(super) proof fn lemma_sent_goes_on<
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
        t.before(),
        submitted(t, s),
    ensures
        goes_on(t.old.written(), t.new.written()),
{
    let (p0, p1, x0, x1) = (t.old.path.view(), t.new.path.view(), t.old.written(), t.new.written());
    lemma_before_sent(t, s);
    assert(submit_gives_of(t, s)) by {
        reveal(sent_path);
    }
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, t.old.path.startup().served().d());
    lemma_later_parts(p0, p1);
    lemma_lists_sent(t, s);
    lemma_values_sent(t, s);
    lemma_taken_sent(t, s);
    lemma_words_sent(t, s);
    assert(x1.chain =~= x0.chain) by {
        reveal(sent_links);
    }
    reveal(goes_on);
}

/// **Each new record was given what it is noted as**: the token record its checked block, and each
/// update record its run of a table. What the older ones were given is read off entries of the
/// lists that stay, and off values that the run keeps.
pub(in crate::execution_state) proof fn lemma_submit_written<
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
        t.before(),
        submitted(t, s),
    ensures
        written_right(t.new.written()),
        plans_right(t.new.path.view().opened.1.raw, t.new.path.view().opened.0.spec_plans()),
{
    let (x0, x1, u) = (t.old.written(), t.new.written(), s.updates());
    lemma_before_sent(t, s);
    lemma_sent_goes_on(t, s);
    lemma_lists_sent(t, s);
    lemma_taken_sent(t, s);
    lemma_notes_sent(x0, x1, s.c.updates(), s.c.tables(), s.r is Ok);
    assert(x1.stopped == !(s.r is Ok)) by {
        reveal(sent_ghosts);
    }
    let n = x0.kinds.len();
    lemma_kinds_sent(t, s);
    if on_list(t, s) {
        lemma_record_sent_written(t, s);
    }
    reveal(written_right);
    assert forall|k: int|
        0 <= k < x1.kinds.len() && ((#[trigger] x1.kinds[k]) is Tokens || x1.kinds[k] is OneRequest
            || x1.kinds[k] is Values) implies record_written(x1, k) by {
        if k < n {
            assert(record_written(x0, k)) by {
                assert(x0.kinds[k] is Tokens || x0.kinds[k] is OneRequest || x0.kinds[k] is Values);
            }
            lemma_record_goes_on(x0, x1, k);
        }
    }
    assert forall|k: int|
        0 <= k < x1.kinds.len() && k < x1.taken.len() && ((#[trigger] x1.kinds[k]) is Load
            || x1.kinds[k] is Update || x1.kinds[k] is Proposes
            || x1.kinds[k] is Values) implies x1.taken[k].requests.len() == 0 by {
        if k < n {
            assert(x0.kinds[k] is Load || x0.kinds[k] is Update || x0.kinds[k] is Proposes
                || x0.kinds[k] is Values);
        }
    }
    assert forall|k: int|
        0 <= k < x1.kinds.len() && k < x1.taken.len() && ((#[trigger] x1.kinds[k]) is Tokens
            || x1.kinds[k] is OneRequest) && x1.taken[k].requests.len()
            > 0 implies !x1.taken[k].is_copy by {
        if k < n {
            assert(x0.kinds[k] is Tokens || x0.kinds[k] is OneRequest);
        }
    }
    assert(plans_right(x1.raw, x1.opened)) by {
        reveal(goes_on);
    }
}

} // verus!
