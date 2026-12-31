//! **What the session shows of the library's own stores** (`served_shown::shown`), for a run up to
//! a finished record: what the author of a kind starts from (`StoreServed::lemma_given`).
//!
//! | what `shown` says of a record | where it comes from |
//! | --- | --- |
//! | the rows are those of its batch | `clauses::own_stores_match_records` |
//! | the batch is the run's | the record's names (`names_recorded`) |
//! | the kernels read the words that the stores gave | its block, checked for those words (`record_made`), which stands in memory (`block_stands`) |
//! | the store's buffers lie where they lay in the first record | each is read by an entry fact off the host (`StorePlaced::lemma_cells_read`, `weights_sourced::lemma_fact_stays`) |
//!
//! What verified startup gave is `clauses::own_opened`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::{
    restored_by_record::{restore_fits, left_there},
    copies_written::{copy_fits, said_of},
};
#[cfg(verus_keep_ghost)]
use super::copies_came::lemma_copy_or_none;
#[cfg(verus_keep_ghost)]
use super::{
    serving_names::{
        block_here, block_known, block_stands, lemma_block_stands, lemma_session_ground,
        listed_run, serving_at,
    },
    serving_pages::{lemma_ground, lemma_loaded, loaded},
};
#[cfg(verus_keep_ghost)]
use super::super::steps::lines::startup_facts;
use super::super::*;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    names::in_session::kinds_opened_to, session_run::lemma_records_are,
};
use coral_runtime_execution::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    in_session::{lemma_kinds_lines, lemma_recorded_lines},
    items::record_kind,
    lemma_named_lines, lemma_batched_requests_lines, batched_requests_in_step_graph,
    batched_requests_of_kind,
    edges::session_edges,
    previous_steps::carries_chain,
    step_across::{backs_named, batch_over, lemma_names_by_chain},
};
#[cfg(verus_keep_ghost)]
use super::told_names::{
    lemma_names_told, lemma_run_renamed, lemma_shown_as_is, lemma_told_in_run, lemma_told_ran,
    shown_run, telling_of, told_by_rounds, told_edge, told_names,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    frame_names::{
        batch_steps,
        told::{grows, lemma_told_batch, same_rows, told_batch},
    },
    names_carry::{agree_below_zero, lemma_state_sourced_renamed, renamed},
    store_driver::all_keep,
    stores::{entry_fact, entry_there},
    told_shown::{lemma_record_renamed, lemma_tables_told, under_names},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    lemma_input_edge, lemma_step_graph_links, schema_links, schema_ok, step_graph_links,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{page_copies::by_param, states_by_rows::states_named_by_rows};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::entry_sourced;
use coral_runtime_execution::session::opened_plans::PlanOpened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    opened_plans::tables_opened,
    stores_there::{lemma_everywhere_along, lemma_words_from_upload, lemma_words_in_run},
    weights_sourced::{lemma_fact_stays, weights_ready, RunUpToInvocation},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    frame_names::{frame_names, kind::InvocationKind},
    served_list::{
        units_per_request_in_tables, units_per_request_by_store, StoreRequest, StoreListRun,
        PlacedList, ServedList,
    },
    served_shown::{only_restored, cells_stay, record_shown, shown, store_shown},
    staged_facts::{
        params_are,
        record_check::{block_checked, InvocationCheckInputs},
        record_open_stores::stores_opened,
        record_states::{
            all_stated, lives_counted, no_store, batch_stated, starts_copy, starts_from_upload,
            words_from_upload,
        },
    },
    store_driver::{
        restores_one_state, part_of, batch_named, tells, cells_of_actions, words_inside,
        StoresWithHistories, RequestStores, StoreDrivers,
    },
    store_served::{
        batch_ran, cell_read, fact_cell, names_no_number, request_starts_in_tables,
        store_words_in_tables,
    },
    stores::{lemma_list_sourced, list_sourced},
    unit_restore::record_header,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{input_edge, StepSchema};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::SpecUnitWords;
use coral_plan_ir::data::*;
use coral_plan_units::key_forms::KeyParts;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::stores::StoreList;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{invocation_args_ok, PlanInvocation};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StepGraph, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{BufferId, ParamId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::unfinished_run::unfinished_physical;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`

verus! {

// ---------------------------------------------------------------- The run
/// The run as the list reads it. `d`: its step graph, by which the stores are told of each batch.
pub(crate) open spec fn own_run<S: RequestStores>(
    own: StoresWithHistories<S>,
    kinds: Seq<SubmittedAs>,
    records: Seq<SubmittedInvocation>,
    g: StepSchema,
    d: StepGraph,
) -> StoreListRun<S::Actions> {
    StoreListRun {
        histories: own.records(),
        recorded_actions: own.recorded_actions(),
        asked: Seq::new(
            own.recorded_actions().len(),
            |j: int|
                StoreRequest {
                    requests: if j < kinds.len() {
                        told_batch(telling_of(d, g), store_batch(kinds[j]))
                    } else {
                        Seq::empty()
                    },
                    keeps: own.keeps(records[j].plan as int),
                },
        ),
        at: 0,
        load: StepId(0),
        edge: told_edge(g),
        units: own.drivers().units(),
    }
}

/// The run `w.r` as the stores are shown it (`told_names::shown_run`).
pub(super) open spec fn run_shown<S: RequestStores, U>(
    x: Written<U>,
    g: StepSchema,
    own: StoresWithHistories<S>,
    w: RunUpToInvocation,
) -> Run {
    shown_run(w.r, g, x.kinds, own.recorded_actions(), |j: int| x.kept_at(j), w.last_record)
}

/// **What the session and the run say of the records up to `k`.** `g`: the session's step schema.
#[verifier::opaque]
pub(super) open spec fn known_run_facts<S: PlacedList, U>(
    n: KeyParts,
    x: Written<U>,
    g: StepSchema,
    own: StoresWithHistories<S::Own>,
    w: RunUpToInvocation,
) -> bool {
    let (d, r, k) = (x.raw, w.r, w.last_record);
    &&& unfinished_physical(d.den(), r, k) && weights_ready(d, w) && k < r.invocations.len()
    &&& S::all_kept(d, n) && own_opened::<S, U>(d, n, own.drivers().units(), own.plans(), x.opened)
    &&& own.right() && own_stores_match_records(
        own,
        x.kinds,
        x.lists.2,
        telling_of(x.step_graph, g),
    ) && grows(r.step_graph, x.step_graph) && k < x.kinds.len() && x.kinds.len() == x.lists.2.len()
    &&& forall|j: int, v: Seq<SpecUnitWords>| #[trigger] (x.gave)(j, v) ==> own.gave(j, v)
    &&& forall|j: int| 0 <= j <= k ==> #[trigger] record_known(x, g, r, j)
    &&& forall|j: int|
        0 <= j <= k ==> #[trigger] record_restore_shown::<S>(
            d,
            n,
            r.invocations[j],
            own,
            j,
            x.kinds[j] is Copies,
        )
}

/// The plan of record `j` says of no buffer by the record's numbers what it leaves there, or, of a
/// record that copies, the record restored that in each store.
#[verifier::opaque]
pub(super) open spec fn record_restore_shown<S: PlacedList>(
    d: DeploymentData,
    n: KeyParts,
    st: PlanInvocation,
    own: StoresWithHistories<S::Own>,
    j: int,
    copies: bool,
) -> bool {
    if copies {
        forall|t: int|
            0 <= t < own.drivers().units().len() ==> #[trigger] S::came(
                d,
                n,
                record_header(st),
                own.drivers().units(),
                t,
                own.records()[t].records[j],
            )
    } else {
        names_no_number(d, st.plan as int)
    }
}

/// Record `j` is the listed one, its plan is of its kind, and if it is a record of batch tokens,
/// the block that it was sent is in memory.
#[verifier::opaque]
pub(super) open spec fn record_known<U>(x: Written<U>, g: StepSchema, r: Run, j: int) -> bool {
    let (s, st, kind) = (x.lists.2[j], r.invocations[j], x.kinds[j]);
    &&& s.plan == st.plan && st.plan < x.opened.len() && record_kind(kind)
        == x.opened[s.plan as int].spec_plan_invocation_kind()
    &&& kind is Tokens ==> 0 < j && (kind->Tokens_0).wf() && batched_requests_in_step_graph(
        r.step_graph,
        g,
        kind,
    ) && backs_named(st.names, r.step_graph, session_edges(g).back, st.steps) && st.steps
        == batch_steps((kind->Tokens_0).den(), (kind->Tokens_0).den().len() as int) && exists|
        m: InvocationCheckInputs,
        block: Seq<u8>,
    | #[trigger]
        block_stands(x, r, j, m, block)
}

/// The buffers of a store lie where they lay in the first record.
proof fn lemma_cells_stay<S: PlacedList>(
    d: DeploymentData,
    n: KeyParts,
    w: RunUpToInvocation,
    j: int,
    g: int,
)
    requires
        weights_ready(d, w),
        S::all_kept(d, n),
        0 <= j <= w.last_record,
        0 <= g < S::cells(d, n).len(),
    ensures
        cells_stay(w.r.invocations[j], w.r.invocations[0], S::cells(d, n)[g]),
{
    let cells = S::cells(d, n)[g];
    reveal(cells_stay);
    S::lemma_cells_read(d, n);
    assert forall|i: int| 0 <= i < cells.len() implies cell_stays(w.r, j, #[trigger] cells[i]) by {
        assert(cell_read(d, S::cells(d, n)[g][i]));
        lemma_cell_stays(d, w, j, cells[i]);
    }
}

/// Buffer `b` lies in record `j` where it lay in the first.
spec fn cell_stays(r: Run, j: int, b: u64) -> bool {
    let b = BufferId(b as nat);
    r.invocations[j].args.base.contains_key(b) && r.invocations[j].args.base[b]
        == r.invocations[0].args.base[b]
}

/// One buffer that an entry fact reads.
proof fn lemma_cell_stays(d: DeploymentData, w: RunUpToInvocation, j: int, b: u64)
    requires
        weights_ready(d, w),
        cell_read(d, b),
        0 <= j <= w.last_record,
    ensures
        cell_stays(w.r, j, b),
{
    reveal(cell_read);
    let (q, x, c) = choose|q: int, x: int, c: int| #[trigger] fact_cell(d, q, x, c, b);
    lemma_fact_stays(d, w, (q, x), j, 0);
    assert(d.plans@[q].entry@[x]->Stores_view.cells@[c].buffer.0 == b);
}

// ---------------------------------------------------------------- A record of token rows
/// The batch of a token record is the run's.
proof fn lemma_batch_ran<U>(
    x: Written<U>,
    g: StepSchema,
    r: Run,
    j: int,
    m: InvocationCheckInputs,
    block: Seq<u8>,
)
    requires
        x.kinds[j] is Tokens,
        (x.kinds[j]->Tokens_0).wf() && batched_requests_in_step_graph(r.step_graph, g, x.kinds[j]),
        block_stands(x, r, j, m, block),
        carries_chain(g),
        backs_named(
            r.invocations[j].names,
            r.step_graph,
            session_edges(g).back,
            r.invocations[j].steps,
        ) && r.invocations[j].steps == batch_steps(
            (x.kinds[j]->Tokens_0).den(),
            (x.kinds[j]->Tokens_0).den().len() as int,
        ),
    ensures
        batch_ran(
            r.step_graph,
            r.invocations[j],
            input_edge(g)->Some_0,
            StepId(0),
            store_batch(x.kinds[j]),
        ),
{
    let b = x.kinds[j]->Tokens_0;
    let batch = b.den();
    b.lemma_batch();
    lemma_batched_requests_lines(r.step_graph, g, x.kinds[j]);
    lemma_batch_out(x, g, r, j, m, block);
    lemma_names_by_chain(
        r.invocations[j].names,
        b,
        x.kept_at(j),
        r.step_graph,
        g,
        r.invocations[j].steps,
    );
    reveal(batch_ran);
}

/// What a record of tokens went out with, under a rule that goes on from rounds too: the steps of
/// its batch, and names that say the step before each as the step graph does.
proof fn lemma_batch_out<U>(
    x: Written<U>,
    g: StepSchema,
    r: Run,
    j: int,
    m: InvocationCheckInputs,
    block: Seq<u8>,
)
    requires
        x.kinds[j] is Tokens,
        (x.kinds[j]->Tokens_0).wf() && batched_requests_in_step_graph(r.step_graph, g, x.kinds[j]),
        block_stands(x, r, j, m, block),
        backs_named(
            r.invocations[j].names,
            r.step_graph,
            session_edges(g).back,
            r.invocations[j].steps,
        ) && r.invocations[j].steps == batch_steps(
            (x.kinds[j]->Tokens_0).den(),
            (x.kinds[j]->Tokens_0).den().len() as int,
        ),
    ensures
        ({
            let (st, b) = (r.invocations[j], x.kinds[j]->Tokens_0);
            &&& batch_over(st.names, b, frame_names(b.den(), StepId(0)), x.kept_at(j))
            &&& forall|t: int|
                0 <= t < st.steps.len() ==> (#[trigger] st.steps[t]).0 < r.step_graph.steps.len()
        }),
{
    let b = x.kinds[j]->Tokens_0;
    b.lemma_batch();
    lemma_batched_requests_lines(r.step_graph, g, x.kinds[j]);
    reveal(block_stands);
    assert(m.leaves.names == frame_names(b.den(), StepId(0))) by {
        assert(m.leaves.batch == batched_requests_of_kind(x.kinds[j]));
    }
    reveal(backs_named);
}

/// **What the stores did in record `j` is for its batch as the run's graph tells it**, and that is
/// the batch which `own_run` says. Told by its rounds, each batched request runs one step at most,
/// and the plan keeps one state for each.
pub(super) proof fn lemma_asked_in_run<S: PlacedList, U>(
    n: KeyParts,
    x: Written<U>,
    g: StepSchema,
    own: StoresWithHistories<S::Own>,
    w: RunUpToInvocation,
    j: int,
)
    requires
        known_run_facts::<S, U>(n, x, g, own, w),
        0 <= j <= w.last_record,
        own.recorded_actions()[j] is Some && !(x.kinds[j] is Copies),
    ensures
        ({
            let (b, keeps) = (store_batch(x.kinds[j]), own.keeps(x.lists.2[j].plan as int));
            let asked = told_batch(telling_of(w.r.step_graph, g), b);
            &&& batch_named::<S::Own>(
                own.recorded_actions()[j]->0,
                asked,
                keeps,
                own.drivers().units(),
            )
            &&& asked.len() == b.len()
            &&& !carries_chain(g) ==> all_keep(keeps, 1) && forall|i: int|
                0 <= i < b.len() ==> (#[trigger] b[i]).count <= 1
            &&& x.kinds[j] is Tokens && !carries_chain(g) ==> agree_below_zero(
                w.r.invocations[j].names,
                told_names(telling_of(w.r.step_graph, g), x.kinds[j]->Tokens_0, x.kept_at(j)),
            )
        }),
{
    let (r, kind, b) = (w.r, x.kinds[j], store_batch(x.kinds[j]));
    let (t, u) = (telling_of(r.step_graph, g), telling_of(x.step_graph, g));
    reveal(known_run_facts);
    assert(record_known(x, g, r, j));
    reveal(record_known);
    assert(said_as(own, j, kind, x.lists.2[j].plan as int, u)) by {
        reveal(own_stores_match_records);
    }
    reveal(told_right);
    lemma_told_batch(t, b);
    lemma_told_batch(u, b);
    if kind is Tokens {
        let bt = kind->Tokens_0;
        bt.lemma_batch();
        let (m, block) = choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            block_stands(x, r, j, m, block);
        lemma_batch_out(x, g, r, j, m, block);
        lemma_told_in_run(r.step_graph, x.step_graph, g, b, r.invocations[j].steps);
        if !carries_chain(g) {
            lemma_names_told(
                r.invocations[j].names,
                bt,
                x.kept_at(j),
                r.step_graph,
                g,
                r.invocations[j].steps,
            );
        }
    } else {
        assert(told_batch(t, b) =~= told_batch(u, b));
    }
}

/// **Its kernels read the words that store `t` gave**: `m` and `block` are what it was sent.
proof fn lemma_kernels_read_store_words<U>(
    x: Written<U>,
    w: RunUpToInvocation,
    j: int,
    of: (InvocationCheckInputs, Seq<u8>),
    t: int,
    units: nat,
)
    requires
        unfinished_physical(x.raw.den(), w.r, w.last_record),
        0 < j <= w.last_record,
        x.kinds[j] is Tokens,
        block_stands(x, w.r, j, of.0, of.1),
        stores_opened(
            x.raw,
            w.r.invocations[j].plan as int,
            x.opened[w.r.invocations[j].plan as int].spec_table_places(),
        ),
        0 <= t < of.0.recurrent_states.len() && of.0.recurrent_states[t] is Some,
        t < of.0.words.len() ==> of.0.words[t].reads.len() == store_batch(x.kinds[j]).len()
            && words_inside(of.0.words[t], units),
    ensures
        ({
            let (st, batch, s) = (
                w.r.invocations[j],
                store_batch(x.kinds[j]),
                of.0.recurrent_states[t]->0,
            );
            let copies = x.opened[st.plan as int].spec_table_places().copies@[t];
            &&& request_starts_in_tables(st, s, copies, batch) && store_words_in_tables(
                st,
                s,
                copies,
                units,
                batch.len(),
                of.0.words[t],
            )
        }),
{
    let (d, r, st) = (x.raw, w.r, w.r.invocations[j]);
    let (m, block) = of;
    let po = x.opened[st.plan as int].spec_table_places();
    reveal(block_stands);
    assert(block_known(x, j, m, block) && listed_run(x, r, j) && block_here(
        d,
        r,
        j,
        m.parts,
        block,
    ));
    lemma_everywhere_along(d.den(), r, (w.last_record, j), m.parts, block);
    lemma_words_in_run(st, m, block, t);
    lemma_finished_invocations(d.den(), r, w.last_record);
    assert(invocation_args_ok(d.den(), st)) by {
        assert(invocation_physical(d.den(), r.invocations[j]));
        reveal(invocation_physical);
    }
    let (s, copies) = (m.recurrent_states[t]->0, po.copies@[t]);
    assert forall|c: int| 0 <= c < copies.len() implies words_from_upload(
        st,
        (#[trigger] copies[c]).by(),
        copies[c].at,
        m.words[t],
    ) && starts_from_upload(
        st,
        copies[c].by(),
        starts_copy(s, copies[c]),
        s.inbox.requests,
        store_batch(x.kinds[j]),
    ) by {
        lemma_words_from_upload(d, r, (w.last_record, j), po, m, block, (t, c));
    }
    // The parameter that says how many batched requests of the store run counts the batch: the
    // record check compared the two.
    let live = m.recurrent_states[t]->0.live;
    assert(st.args.ints.contains_key(ParamId(live as nat)) && st.args.ints[ParamId(live as nat)]
        == store_batch(x.kinds[j]).len()) by {
        reveal(block_checked);
        reveal(params_are);
        reveal(lives_counted);
        assert(m.recurrent_states[t] is Some);
        (x.kinds[j]->Tokens_0).lemma_batch();
    }
    assert(batch_stated(s, store_batch(x.kinds[j]))) by {
        reveal(block_checked);
        reveal(all_stated);
        assert(m.recurrent_states[t] is Some);
    }
    reveal(words_inside);
    reveal(request_starts_in_tables);
    reveal(store_words_in_tables);
}

// ---------------------------------------------------------------- The join
/// Record `j` and store `t`.
proof fn lemma_store_shown<S: PlacedList, U>(
    n: KeyParts,
    x: Written<U>,
    g: StepSchema,
    own: StoresWithHistories<S::Own>,
    w: RunUpToInvocation,
    j: int,
    t: int,
)
    requires
        known_run_facts::<S, U>(n, x, g, own, w),
        0 <= j <= w.last_record,
        0 <= t < own.drivers().units().len(),
    ensures
        store_shown::<S>(
            x.raw,
            n,
            run_shown(x, g, own, w),
            (j, t),
            own_run(own, x.kinds, x.lists.2, g, w.r.step_graph),
        ),
{
    let (d, r, st, kind) = (x.raw, w.r, w.r.invocations[j], x.kinds[j]);
    let shown = run_shown(x, g, own, w);
    let there = shown.invocations[j];
    lemma_record_renamed(
        d.den(),
        st,
        there.names,
        r.invocations[0],
        shown.invocations[0].names,
        S::cells(d, n)[t],
    );
    let s = own_run(own, x.kinds, x.lists.2, g, w.r.step_graph);
    let q = st.plan as int;
    let (tables, copies) = (S::tables(d, n, q), S::copies(d, n, q));
    reveal(known_run_facts);
    assert(record_known(x, g, r, j));
    reveal(record_known);
    assert(S::fits(d, n, s.units) && own.keeps(q) == units_per_request_by_store(tables)
        && tables_opened::<S, U>(d, n, x.opened[q], q)) by {
        reveal(own_opened);
        lemma_keeps(own);
    }
    S::lemma_lens(d, n, q, s.units);
    lemma_cells_stay::<S>(d, n, w, j, t);
    assert(there == under_names(st, there.names) && shown.invocations[0] == under_names(
        r.invocations[0],
        shown.invocations[0].names,
    ));
    own.lemma_found();
    S::lemma_fresh();
    assert(said_as(own, j, x.kinds[j], x.lists.2[j].plan as int, telling_of(x.step_graph, g))
        && x.kinds.len() <= own.recorded_actions().len()) by {
        reveal(own_stores_match_records);
    }
    assert(s.histories[t].records[j] == cells_of_actions::<S::Own>(s.recorded_actions[j], t)) by {
        reveal(tells);
    }
    assert(record_restore_shown::<S>(d, n, st, own, j, x.kinds[j] is Copies));
    assert(names_no_number(d, q) || S::came(
        d,
        n,
        record_header(there),
        s.units,
        t,
        s.histories[t].records[j],
    )) by {
        reveal(record_restore_shown);
    }
    reveal(tables_opened);
    reveal(no_store);
    assert(s.asked[j].keeps == units_per_request_by_store(tables) && units_per_request_by_store(
        tables,
    )[t] == units_per_request_in_tables(tables[t]));
    if tables[t] is Some {
        assert(kind is Tokens);
        let actions = own.recorded_actions()[j]->0;
        let batch = store_batch(kind);
        let asked = s.asked[j].requests;
        let (m, block) = choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            block_stands(x, r, j, m, block);
        assert(x.opened[q].spec_table_places().copies@ == copies);
        assert(m.recurrent_states == tables && own.recorded_actions()[j] is Some && m.words
            == <S::Own as RequestStores>::words_of(actions)) by {
            reveal(block_stands);
            assert(tables[t] is Some);
            assert((x.gave)(j, m.words));
        }
        lemma_asked_in_run::<S, U>(n, x, g, own, w, j);
        assert(m.words[t].reads.len() == batch.len() && words_inside(m.words[t], s.units[t])) by {
            reveal(batch_named);
            assert(part_of(asked, s.asked[j].keeps, t as nat) == asked);
        }
        lemma_kernels_read_store_words(x, w, j, (m, block), t, s.units[t]);
        if carries_chain(g) {
            lemma_shown_as_is(
                r,
                g,
                x.kinds,
                own.recorded_actions(),
                |i: int| x.kept_at(i),
                w.last_record,
            );
            lemma_told_batch(telling_of(r.step_graph, g), batch);
            lemma_batch_ran(x, g, r, j, m, block);
        } else {
            let bt = kind->Tokens_0;
            assert(told_by_rounds(g, x.kinds, own.recorded_actions(), j));
            lemma_told_ran(there, bt, x.kept_at(j), r.step_graph, g);
            lemma_told_batch(telling_of(r.step_graph, g), batch);
            assert((tables[t]->0).inbox.keeps == 1) by {
                reveal(all_keep);
                assert(own.keeps(q)[t] is Some);
            }
            assert(same_rows(asked, batch)) by {
                reveal(same_rows);
            }
            lemma_tables_told(
                st,
                there.names,
                tables[t]->0,
                copies[t],
                asked,
                batch,
                (s.units[t], m.words[t]),
            );
        }
    }
    reveal(store_shown);
}

/// A record that copies has no batch: its plan has no table of a store, and what it left in each is
/// what it restored there.
proof fn lemma_only_restored<S: PlacedList, U>(
    n: KeyParts,
    x: Written<U>,
    g: StepSchema,
    own: StoresWithHistories<S::Own>,
    w: RunUpToInvocation,
    j: int,
)
    requires
        known_run_facts::<S, U>(n, x, g, own, w),
        0 <= j <= w.last_record && x.kinds[j] is Copies,
    ensures
        only_restored::<S>(
            x.raw,
            n,
            run_shown(x, g, own, w),
            j,
            own_run(own, x.kinds, x.lists.2, g, w.r.step_graph),
        ),
{
    let (d, st, s) = (
        x.raw,
        w.r.invocations[j],
        own_run(own, x.kinds, x.lists.2, g, w.r.step_graph),
    );
    let p = st.plan as int;
    reveal(known_run_facts);
    assert(run_shown(x, g, own, w).invocations[j] == w.r.invocations[j]);
    assert(record_known(x, g, w.r, j));
    reveal(record_known);
    assert(S::fits(d, n, s.units) && tables_opened::<S, U>(d, n, x.opened[p], p)) by {
        reveal(own_opened);
    }
    S::lemma_lens(d, n, p, s.units);
    own.lemma_found();
    S::lemma_fresh();
    assert(no_store(S::tables(d, n, p))) by {
        reveal(tables_opened);
    }
    reveal(no_store);
    assert(record_restore_shown::<S>(d, n, st, own, j, true));
    reveal(record_restore_shown);
    reveal(only_restored);
}

/// Record `j`.
proof fn lemma_record_shown<S: PlacedList, U>(
    n: KeyParts,
    x: Written<U>,
    g: StepSchema,
    own: StoresWithHistories<S::Own>,
    w: RunUpToInvocation,
    j: int,
)
    requires
        known_run_facts::<S, U>(n, x, g, own, w),
        0 <= j <= w.last_record,
    ensures
        record_shown::<S>(
            x.raw,
            n,
            run_shown(x, g, own, w),
            j,
            own_run(own, x.kinds, x.lists.2, g, w.r.step_graph),
        ),
{
    let s = own_run(own, x.kinds, x.lists.2, g, w.r.step_graph);
    assert forall|t: int| 0 <= t < s.units.len() implies #[trigger] store_shown::<S>(
        x.raw,
        n,
        run_shown(x, g, own, w),
        (j, t),
        s,
    ) by {
        lemma_store_shown::<S, U>(n, x, g, own, w, j, t);
    }
    reveal(known_run_facts);
    assert(record_known(x, g, w.r, j));
    reveal(record_known);
    lemma_finished_invocations(x.raw.den(), w.r, w.last_record);
    assert(x.opened.len() == x.raw.plans@.len()) by {
        reveal(own_opened);
    }
    assert(said_as(own, j, x.kinds[j], x.lists.2[j].plan as int, telling_of(x.step_graph, g))
        && x.kinds.len() <= own.recorded_actions().len()) by {
        reveal(own_stores_match_records);
    }
    let there = run_shown(x, g, own, w).invocations[j];
    let none = Seq::<u64>::empty();
    let first = w.r.invocations[0];
    lemma_record_renamed(x.raw.den(), w.r.invocations[j], there.names, first, first.names, none);
    assert(there == under_names(w.r.invocations[j], there.names));
    if !(x.kinds[j] is Copies) && own.recorded_actions()[j] is Some {
        lemma_asked_in_run::<S, U>(n, x, g, own, w, j);
    }
    if x.kinds[j] is Copies && own.recorded_actions()[j] is Some {
        lemma_only_restored::<S, U>(n, x, g, own, w, j);
        reveal(restores_one_state);
    }
    reveal(batch_named);
    reveal(record_shown);
}

/// **What the session shows of its own stores for the run up to record `k`.**
pub(super) proof fn lemma_own_shown<S: PlacedList, U>(
    n: KeyParts,
    x: Written<U>,
    g: StepSchema,
    own: StoresWithHistories<S::Own>,
    w: RunUpToInvocation,
)
    requires
        known_run_facts::<S, U>(n, x, g, own, w),
    ensures
        shown::<S>(
            x.raw,
            n,
            run_shown(x, g, own, w),
            w.last_record,
            own_run(own, x.kinds, x.lists.2, g, w.r.step_graph),
        ),
{
    let s = own_run(own, x.kinds, x.lists.2, g, w.r.step_graph);
    assert forall|j: int| 0 <= j <= w.last_record implies #[trigger] record_shown::<S>(
        x.raw,
        n,
        run_shown(x, g, own, w),
        j,
        s,
    ) by {
        lemma_record_shown::<S, U>(n, x, g, own, w, j);
    }
    reveal(known_run_facts);
    assert(S::fits(x.raw, n, s.units)) by {
        reveal(own_opened);
    }
    assert(x.kinds.len() <= own.recorded_actions().len()) by {
        reveal(own_stores_match_records);
    }
    S::lemma_lens(x.raw, n, 0, s.units);
    S::lemma_fresh();
    own.lemma_found();
    reveal(tells);
    reveal(shown);
}

/// The run of a session as its own stores are shown it, up to record `k`.
pub(super) open spec fn session_run_shown<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat) -> Run {
    let x = s.written();
    shown_run(
        w.r,
        s.handle.steps().schema(),
        x.kinds,
        s.own.recorded_actions(),
        |j: int| x.kept_at(j),
        k,
    )
}

/// What the session and the run say of the records up to `k`, once record `k` has finished.
pub(super) proof fn lemma_session_known<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>) -> (up:
    RunUpToInvocation)
    requires
        serving_at(s, w, k, ck),
        <L::Kinds as StoreList>::all_kept(s.written().raw, s.path.view().opened.1.keys.parts),
    ensures
        up.r == w.r && up.last_record == k,
        known_run_facts::<L::Kinds, K::Unit>(
            s.path.view().opened.1.keys.parts,
            s.written(),
            s.handle.steps().schema(),
            s.own,
            up,
        ),
{
    let (p, x, h, r, g) = (s.path.view(), s.written(), s.session(), w.r, s.handle.steps().schema());
    let n = p.opened.1.keys.parts;
    lemma_session_ground(s, w, k, ck);
    lemma_loaded(s, w, k, ck);
    lemma_records_are(p.lists.2, r);
    lemma_recorded_lines(h, r, k);
    lemma_kinds_lines(h, k);
    assert(kinds_opened_to(h, k)) by {
        reveal(names_right);
    }
    assert(s.own.right() && own_stores_match_records(
        s.own,
        x.kinds,
        x.lists.2,
        telling_of(x.step_graph, g),
    ) && own_opened::<L::Kinds, K::Unit>(
        x.raw,
        n,
        s.own.drivers().units(),
        s.own.plans(),
        x.opened,
    )) by {
        reveal(ExecutionState::state_holds);
    }
    assert(grows(r.step_graph, x.step_graph)) by {
        reveal(grows);
        reveal(ExecutionState::is_run);
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        assert(r.step_graph.steps =~= x.step_graph.steps.subrange(
            0,
            r.step_graph.steps.len() as int,
        ));
        assert forall|i: int|
            0 <= i < r.step_graph.steps.len() implies #[trigger] x.step_graph.steps[i]
            == r.step_graph.steps[i] by {
            assert(x.step_graph.steps.subrange(0, r.step_graph.steps.len() as int)[i]
                == x.step_graph.steps[i]);
        }
    }
    assert forall|j: int| 0 <= j <= k implies #[trigger] record_known(x, g, r, j) by {
        assert(h.lists.2[j].plan == r.invocations[j].plan && record_kind(h.kinds[j])
            == h.opened.0.spec_plans()[h.lists.2[j].plan as int].spec_plan_invocation_kind());
        lemma_finished_invocations(w.d, r, k);
        assert(r.invocations[j].plan < x.opened.len()) by {
            assert(invocation_physical(w.d, r.invocations[j]));
            reveal(invocation_physical);
            reveal(own_opened);
        }
        if x.kinds[j] is Tokens {
            lemma_named_lines(
                h.lists.2[j],
                j,
                h.kinds[j],
                coral_runtime_execution::session::names::in_session::kept_for(h, j),
            );
            let (m, block) = lemma_block_stands(s, w, k, ck, j);
            assert(block_stands(x, r, j, m, block));
            let b = x.kinds[j]->Tokens_0;
            assert(batched_requests_of_kind(h.kinds[j]).steps() == batch_steps(
                b.den(),
                b.den().len() as int,
            ));
        }
        reveal(record_known);
    }
    assert forall|j: int| 0 <= j <= k implies #[trigger] record_restore_shown::<L::Kinds>(
        x.raw,
        n,
        r.invocations[j],
        s.own,
        j,
        x.kinds[j] is Copies,
    ) by {
        lemma_copy_or_none(s, w, k, ck, j);
        reveal(record_restore_shown);
        let z = s.copied();
        if s.kinds@[j] is Copies {
            s.own.lemma_records_len();
            super::copies_read::lemma_stores_len(s);
            assert(j < s.own.recorded_actions().len()) by {
                reveal(own_stores_match_records);
            }
            let said = said_of(z.records[j]);
            assert(restore_fits(z, j, said)) by {
                reveal(copy_fits);
            }
            reveal(restore_fits);
            assert(said == record_header(r.invocations[j]));
            assert forall|t: int|
                0 <= t
                    < s.own.drivers().units().len() implies #[trigger] <L::Kinds as PlacedList>::came(

                x.raw,
                n,
                record_header(r.invocations[j]),
                s.own.drivers().units(),
                t,
                s.own.records()[t].records[j],
            ) by {
                assert((z.came)(said, t, left_there(z, j, t)));
            }
        }
    }
    assert(known_run_facts::<L::Kinds, K::Unit>(n, x, g, s.own, loaded(p, r, k))) by {
        reveal(known_run_facts);
    }
    loaded(p, r, k)
}

/// **The same of a running session**, once record `k` has finished, for the kinds that its library
/// adds. They are kept, as the plan verifier found.
pub(super) proof fn lemma_session_shown<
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
        <L::Kinds as StoreList>::all_kept(s.written().raw, s.path.view().opened.1.keys.parts),
    ensures
        shown::<L::Kinds>(
            s.written().raw,
            s.path.view().opened.1.keys.parts,
            session_run_shown(s, w, k),
            k,
            own_run(
                s.own,
                s.kinds@,
                s.written().lists.2,
                s.handle.steps().schema(),
                w.r.step_graph,
            ),
        ),
{
    let (x, g) = (s.written(), s.handle.steps().schema());
    let up = lemma_session_known(s, w, k, ck);
    lemma_own_shown::<L::Kinds, K::Unit>(s.path.view().opened.1.keys.parts, x, g, s.own, up);
}

/// **The session's run and the one that its stores are shown agree at each key below 0**, where the
/// stores are told of rounds.
proof fn lemma_session_renamed<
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
        <L::Kinds as StoreList>::all_kept(s.written().raw, s.path.view().opened.1.keys.parts),
        !carries_chain(s.handle.steps().schema()),
    ensures
        renamed(w.r, session_run_shown(s, w, k)),
{
    let (x, g, n) = (s.written(), s.handle.steps().schema(), s.path.view().opened.1.keys.parts);
    let up = lemma_session_known(s, w, k, ck);
    assert forall|j: int|
        0 <= j <= k && j < w.r.invocations.len() && #[trigger] told_by_rounds(
            g,
            x.kinds,
            s.own.recorded_actions(),
            j,
        ) implies agree_below_zero(
        w.r.invocations[j].names,
        told_names(telling_of(w.r.step_graph, g), x.kinds[j]->Tokens_0, (|i: int| x.kept_at(i))(j)),
    ) by {
        lemma_asked_in_run::<L::Kinds, K::Unit>(n, x, g, s.own, up, j);
    }
    lemma_run_renamed(w.r, g, x.kinds, s.own.recorded_actions(), |j: int| x.kept_at(j), k);
}

/// What verified startup found of the plans of a rule that goes on from rounds.
pub(super) proof fn lemma_rounds_by_rows<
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
        !carries_chain(s.handle.steps().schema()),
    ensures
        states_named_by_rows::<L::Kinds>(s.written().raw),
{
    let g = s.handle.steps().schema();
    lemma_ground(s, w, k, ck);
    lemma_session_ground(s, w, k, ck);
    assert(schema_ok(g) && schema_links(g) == step_graph_links(s.links())) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        s.handle.lemma_steps();
        s.handle.steps().lemma_schema();
    }
    assert(s.links().across != s.links().input_edge) by {
        lemma_input_edge(g);
        lemma_step_graph_links(s.links());
        reveal(schema_links);
    }
    reveal(startup_facts);
}

/// **Every entry fact about a kind that the library adds itself has its source**, while record `k`
/// has finished: what the session shows of its stores is what each kind asks for.
pub(super) proof fn lemma_own_sourced<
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
        list_sourced::<L::Kinds>(s.written().raw, w.r, k),
{
    let (d, n, r) = (s.written().raw, s.path.view().opened.1.keys.parts, w.r);
    lemma_ground(s, w, k, ck);
    lemma_session_ground(s, w, k, ck);
    assert(<L::Stores as StoreList>::all_kept(d, n)) by {
        reveal(startup_facts);
    }
    L::lemma_kinds(d, n, arbitrary());
    let (x, g, shown) = (s.written(), s.handle.steps().schema(), session_run_shown(s, w, k));
    let shows = own_run(s.own, s.kinds@, x.lists.2, g, r.step_graph);
    lemma_session_shown::<P, L, R, F, B, K, W>(s, w, k, ck);
    <L::Kinds as ServedList>::lemma_each_store_shown(d, n, shown, k, shows);
    <L::Kinds as ServedList>::lemma_all_given(d, n, shown, k, shows);
    lemma_list_sourced::<L::Kinds>(d, n, shown, k);
    if carries_chain(g) {
        lemma_shown_as_is(r, g, x.kinds, s.own.recorded_actions(), |j: int| x.kept_at(j), k);
    } else {
        lemma_session_renamed(s, w, k, ck);
        assert(states_named_by_rows::<L::Kinds>(d)) by {
            lemma_rounds_by_rows(s, w, k, ck);
        }
        assert(forall|j: int| 0 <= j <= k ==> (#[trigger] r.invocations[j]).plan < d.plans@.len())
            by {
            super::copies_read::lemma_plans_there(s, w, k, ck);
        }
        reveal(list_sourced);
        assert forall|m: int, y: int|
            entry_there(d, r, k, (m, y)) && <L::Kinds as StoreList>::knows(entry_fact(d, r, (m, y)))
                && !by_param(entry_fact(d, r, (m, y))) implies #[trigger] entry_sourced(
            d.den(),
            r,
            m,
            y,
        ) by {
            assert(shown.invocations[m].plan == r.invocations[m].plan);
            assert(entry_sourced(d.den(), shown, m, y));
            lemma_state_sourced_renamed::<L::Kinds>(d, r, shown, k, (m, y));
        }
    }
}

} // verus!
