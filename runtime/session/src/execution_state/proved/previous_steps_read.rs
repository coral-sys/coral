//! **A batched request that continues from an older step reads that step's state, and a request's
//! first step reads none** (`previous_step_ports_right`, one of the lines about records). A port
//! that reads the state of the step before counts by a word `has`. Three parts show that the word
//! is right:
//!
//! - Verified startup: the port counts by the word of one of the library's stores, in the copy that
//!   its kernels read, after the upload (`plan_back_ports_use_words`). A port that has the step
//!   before a request's piece of the batch finds the first batch token of the piece by the same
//!   store's row starts (`pieces_read_by_tables`).
//! - The session: the copy has the words that the store gave for the record's batch
//!   (`own_shown::lemma_session_shown`).
//! - The store: it sets `has` exactly for a request with a step before the record's own
//!   (`RequestStores::lemma_has`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::startup_facts;
#[cfg(verus_keep_ghost)]
use super::{
    own_shown::{
        known_run_facts, lemma_asked_in_run, lemma_session_known, lemma_session_shown, own_run,
        record_known, session_run_shown,
    },
    told_names::{lemma_shown_as_is, telling_of},
    serving_names::{lemma_session_ground, serving_at},
};
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    names::{
        batched_requests_in_step_graph,
        previous_steps::{carries_chain, flags_shown, lemma_backs_in_place, stores_flagged},
        in_session::{
            previous_step_ports_right, kept_for, kinds_opened_to, lemma_backs_lines,
            lemma_kinds_lines, lemma_recorded_lines, lemma_recorded_run, named_run,
        },
        items::record_kind,
        edges::session_edges,
        pieces_read_by_tables::pieces_read_by_tables,
        step_across::{has_words_match_graph, lemma_has_by_chain},
        lemma_named_lines, named_as, runs_none,
    },
    opened_ok::{opened_ok, plan_ok},
    opened_plans::tables_opened,
    session_run::lemma_records_are,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    served_list::{StoreListRun, PlacedList},
    served_shown::{only_restored, record_shown, shown, store_shown},
    staged_facts::{
        record_open_backs::{
            plan_back_ports_use_words, copy_named, stores_at, StoreNamed, StoresAt,
        },
        record_states::{RequestStateRead, SpecUnitWords},
    },
    store_driver::{has_words_match_batch, part_of, RequestStores, StoreDrivers},
    store_served::{request_starts_in_tables, store_words_in_tables},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{step_graph_links, schema_links, schema_ok};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{bounds::input_bounds_ok, data::DeploymentData};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::KeyParts;
use coral_spec::model::graph::{EdgeId, StepGraph};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::stores::StoreList;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::invocation_shape_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    frame_names::told::{lemma_told, lemma_told_batch, same_rows, told_batch},
    store_driver::all_keep,
    told_shown::{lemma_tables_told, under_names},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::PlanInvocation;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::BatchedRequest;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`

verus! {

/// The words that each store gave for record `j`, or none if the record said nothing to the stores.
spec fn words_said<R: RequestStores>(s: StoreListRun<R::Actions>, j: int) -> spec_fn(
    int,
) -> SpecUnitWords {
    |g: int|
        match s.recorded_actions[j] {
            Some(x) => R::words_of(x)[g],
            None => SpecUnitWords::nothing(),
        }
}

/// The stores of plan `plan`, as the list of kinds names them.
spec fn stores_listed<S: PlacedList>(d: DeploymentData, n: KeyParts, plan: int) -> StoresAt {
    let (tables, copies) = (S::tables(d, n, plan), S::copies(d, n, plan));
    Seq::new(
        tables.len(),
        |g: int|
            if tables[g] is Some {
                Some(StoreNamed { tables: tables[g]->0, copies: copies[g] })
            } else {
                None
            },
    )
}

/// **What the session shows of its stores says which batched requests of record `j` continue from
/// an older step.** `r` is the run as they are shown it. `of`: the record as it ran, its
/// batch, and the step graph with the edge on which a step goes on from the one before it.
proof fn lemma_record_flagged<S: PlacedList>(
    d: DeploymentData,
    n: KeyParts,
    r: Run,
    k: nat,
    s: StoreListRun<<S::Own as StoreDrivers>::Actions>,
    j: int,
    of: (PlanInvocation, Seq<BatchedRequest>, (StepGraph, EdgeId)),
)
    requires
        shown::<S>(d, n, r, k, s),
        0 <= j <= k,
        s.at == 0,
        r.invocations[j] == under_names(of.0, r.invocations[j].names),
        // The stores were told of the batch as it is, or of the same steps, one state for each.
        r.invocations[j] == of.0 && s.asked[j].requests == of.1 || all_keep(s.asked[j].keeps, 1)
            && same_rows(of.1, s.asked[j].requests),
        // The stores say `has` by the batch, which has to be what the graph says.
        forall|w: Seq<RequestStateRead>|
            #![trigger has_words_match_graph(w, of.2, of.1)]
            #![trigger has_words_match_batch(w, s.asked[j].requests)]
            has_words_match_batch(w, s.asked[j].requests) ==> has_words_match_graph(w, of.2, of.1),
    ensures
        stores_flagged(
            of.0,
            stores_listed::<S>(d, n, of.0.plan as int),
            words_said::<S::Own>(s, j),
            of.1,
            of.2,
        ),
{
    reveal(same_rows);
    let (st, batch) = (r.invocations[j], s.asked[j].requests);
    let (tables, copies) = (S::tables(d, n, st.plan as int), S::copies(d, n, st.plan as int));
    let listed = stores_listed::<S>(d, n, st.plan as int);
    let words = words_said::<S::Own>(s, j);
    reveal(shown);
    reveal(stores_flagged);
    assert(record_shown::<S>(d, n, r, j, s));
    reveal(record_shown);
    S::lemma_lens(d, n, st.plan as int, s.units);
    assert forall|g: int, c: int| #[trigger] copy_named(listed, g, c) implies flags_shown(
        of.0,
        listed[g]->0.tables,
        listed[g]->0.copies[c],
        words(g),
        of.1,
        of.2,
    ) by {
        assert(store_shown::<S>(d, n, r, (j, g), s));
        reveal(store_shown);
        if let Some(t) = tables[g] {
            let x = s.recorded_actions[j]->0;
            assert(s.asked[j].keeps[g] is Some);
            assert(part_of(batch, s.asked[j].keeps, g as nat) == batch);
            // A record that only restores something has a plan without any table.
            assert(!only_restored::<S>(d, n, r, j, s)) by {
                reveal(only_restored);
                assert(S::tables(d, n, st.plan as int)[g] is Some);
            }
            <S::Own as RequestStores>::lemma_has(x, batch, s.asked[j].keeps, 0, g);
            assert(store_words_in_tables(st, t, copies[g], s.units[g], batch.len(), words(g)));
            assert(request_starts_in_tables(st, t, copies[g], batch));
            if !(st == of.0 && batch == of.1) {
                assert(t.inbox.keeps == 1) by {
                    reveal(all_keep);
                    assert(s.asked[j].keeps[g] is Some);
                }
                assert(under_names(st, of.0.names) == of.0);
                lemma_tables_told(
                    st,
                    of.0.names,
                    t,
                    copies[g],
                    of.1,
                    batch,
                    (s.units[g], words(g)),
                );
            }
            let y = copies[g][c];
            reveal(store_words_in_tables);
            reveal(request_starts_in_tables);
            reveal(flags_shown);
        }
    }
}

/// A record that touched no store has a plan without any, so nothing is asked of its words.
proof fn lemma_untouched_flagged<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    q: int,
    on: (StepGraph, EdgeId),
    b: Seq<BatchedRequest>,
)
    requires
        serving_at(s, w, k, ck),
        <L::Kinds as StoreList>::all_kept(s.written().raw, s.path.view().opened.1.keys.parts),
        0 <= q <= k && q < s.own.recorded_actions().len() && s.own.recorded_actions()[q] is None,
    ensures
        ({
            let (x, n) = (s.written(), s.path.view().opened.1.keys.parts);
            let own = own_run(
                s.own,
                s.kinds@,
                x.lists.2,
                s.handle.steps().schema(),
                w.r.step_graph,
            );
            stores_flagged(
                w.r.invocations[q],
                stores_listed::<L::Kinds>(x.raw, n, w.r.invocations[q].plan as int),
                words_said::<<L::Kinds as PlacedList>::Own>(own, q),
                b,
                on,
            )
        }),
{
    let (x, n, r) = (s.written(), s.path.view().opened.1.keys.parts, w.r);
    let own = own_run(s.own, s.kinds@, x.lists.2, s.handle.steps().schema(), r.step_graph);
    let there = session_run_shown(s, w, k);
    let listed = stores_listed::<L::Kinds>(x.raw, n, r.invocations[q].plan as int);
    lemma_session_shown::<P, L, R, F, B, K, W>(s, w, k, ck);
    reveal(shown);
    reveal(stores_flagged);
    assert(record_shown::<L::Kinds>(x.raw, n, there, q, own));
    reveal(record_shown);
    L::Kinds::lemma_lens(x.raw, n, r.invocations[q].plan as int, own.units);
    assert forall|g: int, c: int| !#[trigger] copy_named(listed, g, c) by {
        if copy_named(listed, g, c) {
            assert(store_shown::<L::Kinds>(x.raw, n, there, (q, g), own));
            reveal(store_shown);
        }
    }
}

/// **What a store says of `has` by the batch that it was told of is what the step graph says**, for
/// record `q`.
proof fn lemma_told_flags<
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
    w: Served,
    k: nat,
    ck: Checkpoint<F>,
    q: int,
    bt: Batch,
)
    requires
        serving_at(s, w, k, ck),
        <L::Kinds as StoreList>::all_kept(s.written().raw, s.path.view().opened.1.keys.parts),
        0 <= q <= k && s.kinds@[q] == SubmittedAs::Tokens(bt)
            && s.own.recorded_actions()[q] is Some,
    ensures
        ({
            let (g, r) = (s.handle.steps().schema(), w.r);
            let asked = told_batch(telling_of(r.step_graph, g), bt.den());
            let there = session_run_shown(s, w, k).invocations[q];
            &&& there == under_names(r.invocations[q], there.names)
            &&& there == r.invocations[q] && asked == bt.den() || all_keep(
                s.own.keeps(s.written().lists.2[q].plan as int),
                1,
            )
            &&& forall|m: Seq<RequestStateRead>|
                #![trigger has_words_match_graph(m, (r.step_graph, session_edges(g).back), bt.den())]
                #![trigger has_words_match_batch(m, asked)]
                has_words_match_batch(m, asked) ==> has_words_match_graph(
                    m,
                    (r.step_graph, session_edges(g).back),
                    bt.den(),
                )
        }),
{
    let (x, g, r) = (s.written(), s.handle.steps().schema(), w.r);
    let (t, on, b) = (telling_of(r.step_graph, g), (r.step_graph, session_edges(g).back), bt.den());
    let asked = told_batch(t, b);
    let up = lemma_session_known(s, w, k, ck);
    lemma_asked_in_run::<L::Kinds, K::Unit>(s.path.view().opened.1.keys.parts, x, g, s.own, up, q);
    lemma_told_batch(t, b);
    assert(bt.wf() && batched_requests_in_step_graph(r.step_graph, g, s.kinds@[q]) && k
        < r.invocations.len()) by {
        reveal(known_run_facts);
        assert(record_known(x, g, r, q));
        reveal(record_known);
    }
    bt.lemma_batch();
    let there = session_run_shown(s, w, k).invocations[q];
    assert(there == under_names(r.invocations[q], there.names));
    if carries_chain(g) {
        lemma_shown_as_is(r, g, x.kinds, s.own.recorded_actions(), |j: int| x.kept_at(j), k);
        assert(there == r.invocations[q] && asked == b);
    }
    assert forall|m: Seq<RequestStateRead>|
        #![trigger has_words_match_graph(m, on, b)]
        #![trigger has_words_match_batch(m, asked)]
        has_words_match_batch(m, asked) implies has_words_match_graph(m, on, b) by {
        if carries_chain(g) {
            lemma_has_by_chain(m, r.step_graph, g, bt);
        } else {
            reveal(has_words_match_batch);
            reveal(has_words_match_graph);
            assert forall|i: int| 0 <= i < b.len() && (#[trigger] b[i]).count > 0 implies m[i].has
                == (parent(
                r.step_graph,
                b[i].chain[b[i].chain.len() - b[i].count],
                on.1,
            ) is Some) by {
                assert(b[i].wf() && asked[i].count == 1);
                lemma_told(r.step_graph, on.1, b[i]);
            }
        }
    }
}

/// **Each port that reads the step before a batch token reads the one that the step graph says, or
/// none for a request's first step**, for records 0 to `k`.
pub(super) proof fn lemma_back_words<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        serving_at(s, w, k, ck),
    ensures
        previous_step_ports_right(s.session(), w.d, w.r, k),
{
    let (p, h, x, r, g) = (s.path.view(), s.session(), s.written(), w.r, s.handle.steps().schema());
    let (j, n) = (named_run(h), p.opened.1.keys.parts);
    let own = own_run(s.own, s.kinds@, x.lists.2, g, r.step_graph);
    let shown_there = session_run_shown(s, w, k);
    let at_of = |q: int| x.opened[r.invocations[q].plan as int].spec_table_places();
    let recurrent_states = |q: int| stores_at(at_of(q).recurrent_states@, at_of(q).copies);
    let words = |q: int| words_said::<<L::Kinds as PlacedList>::Own>(own, q);
    lemma_session_ground(s, w, k, ck);
    lemma_records_are(p.lists.2, r);
    lemma_recorded_lines(h, r, k);
    lemma_recorded_run(h, r, k);
    lemma_kinds_lines(h, k);
    s.path.lemma_view_opened();
    assert(kinds_opened_to(h, k)) by {
        reveal(names_right);
    }
    assert(<L::Stores as StoreList>::all_kept(x.raw, n)) by {
        reveal(startup_facts);
    }
    L::lemma_kinds(x.raw, n, arbitrary());
    lemma_session_shown::<P, L, R, F, B, K, W>(s, w, k, ck);
    assert(own_opened::<L::Kinds, K::Unit>(
        x.raw,
        n,
        s.own.drivers().units(),
        s.own.plans(),
        x.opened,
    ) && schema_ok(g) && schema_links(g) == step_graph_links(h.links)) by {
        assert(s.state_holds());
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        s.handle.lemma_steps();
        s.handle.steps().lemma_schema();
    }
    lemma_finished_invocations(w.d, r, k);
    let on = (r.step_graph, session_edges(g).back);
    assert forall|q: int| 0 <= q <= k && q < r.invocations.len() implies ((
    #[trigger] j.kinds[q]) matches SubmittedAs::Tokens(bt) ==> runs_none(bt) || bt.wf()
        && plan_back_ports_use_words(x.raw, r.invocations[q].plan as int, recurrent_states(q))
        && pieces_read_by_tables(x.raw, r.invocations[q].plan as int, j.links, recurrent_states(q))
        && stores_flagged(r.invocations[q], recurrent_states(q), words(q), bt.den(), on)) by {
        if let SubmittedAs::Tokens(bt) = j.kinds[q] {
            let at = r.invocations[q].plan as int;
            assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
            lemma_named_lines(h.lists.2[q], q, h.kinds[q], kept_for(h, q));
            // A copy names one batched request that runs no step, so its names alone say all that
            // is asked.
            if h.kinds[q] is Copies {
                assert(runs_none(bt));
            } else {
                assert(record_kind(h.kinds[q])
                    == h.opened.0.spec_plans()[h.lists.2[q].plan as int].spec_plan_invocation_kind());
                assert(invocation_physical(w.d, r.invocations[q]));
                assert(0 <= at < x.opened.len()) by {
                    reveal(invocation_physical);
                    reveal(own_opened);
                }
                assert(plan_ok::<B, K>(
                    p.opened.0.spec_plans()[at],
                    p.opened.1,
                    p.host.0,
                    p.opened.0.spec_hosts(),
                    at,
                )) by {
                    reveal(opened_ok);
                }
                assert(plan_back_ports_use_words(x.raw, at, recurrent_states(q))
                    && pieces_read_by_tables(x.raw, at, j.links, recurrent_states(q))) by {
                    reveal(plan_ok);
                }
                assert(recurrent_states(q) =~= stores_listed::<L::Kinds>(x.raw, n, at)) by {
                    reveal(own_opened);
                    reveal(tables_opened);
                }
                bt.lemma_batch();
                assert(own.asked[q].requests == told_batch(telling_of(r.step_graph, g), bt.den()))
                    by {
                    reveal(shown);
                }
                lemma_told_batch(telling_of(r.step_graph, g), bt.den());
                assert(own.recorded_actions == s.own.recorded_actions() && k
                    < own.recorded_actions.len()) by {
                    reveal(shown);
                }
                let asked = told_batch(telling_of(r.step_graph, g), bt.den());
                assert(same_rows(bt.den(), asked)) by {
                    reveal(same_rows);
                    assert forall|i: int| 0 <= i < bt.den().len() implies (
                    #[trigger] bt.den()[i]).first == asked[i].first && bt.den()[i].count
                        == asked[i].count && bt.den()[i].way == asked[i].way by {}
                }
                assert(own.asked[q].keeps == s.own.keeps(x.lists.2[q].plan as int));
                if own.recorded_actions[q] is None {
                    // Such a record touches no store, and its plan has none.
                    lemma_untouched_flagged::<P, L, R, F, B, K, W>(s, w, k, ck, q, on, bt.den());
                } else {
                    lemma_told_flags(s, w, k, ck, q, bt);
                    lemma_record_flagged::<L::Kinds>(
                        x.raw,
                        n,
                        shown_there,
                        k,
                        own,
                        q,
                        (r.invocations[q], bt.den(), on),
                    );
                }
            }
        }
    }
    assert forall|q: int, u: int|
        0 <= q <= k && q < r.invocations.len() && 0 <= u < r.invocations[q].units.len() implies (
    #[trigger] r.invocations[q].units[u]).events.len() > 0 by {
        assert(invocation_physical(w.d, r.invocations[q]));
        assert(invocation_shape_ok(w.d, r.invocations[q])) by {
            reveal(invocation_physical);
        }
    }
    lemma_backs_in_place(h.fixed_at_startup.sem.codecs, x.raw, r, j, k, recurrent_states, words);
    lemma_backs_lines(h, w.d, r, k);
}

} // verus!
