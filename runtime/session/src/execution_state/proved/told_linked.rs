//! **What the library's own stores were told of a record is what the step graph says of it**, once
//! its links are made ([`lemma_asked_linked`]), and stays so as more steps are linked
//! ([`lemma_told_stays`]).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::submit::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::told_rows::{asked_ahead, lemma_asked_at, lemma_asked_rows, one_step_at_most};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::kind::lemma_across_linked;
use coral_collections::ragged::Ragged;
use coral_runtime_execution::session::control::rows::BatchedRequestSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::lemma_next_lines;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    batched_requests_in_step_graph,
    edges::session_edges,
    previous_steps::carries_chain,
    step_across::{backs_named, laid_across, lemma_back_key, across_names, Across},
    with_kept,
};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{
    batch_steps, first_token_index, frame_names, kept_names, lemma_batch_len, lemma_batch_steps,
    lemma_kept_names, lemma_value_names,
    told::{
        grows, lemma_told_batch, lemma_told_batch_stays, lemma_told_linked, lemma_untold,
        same_rows, told_batch, Telling,
    },
    value_names, BatchedRequest,
};
use coral_runtime_session_tables::lineage::{Lineage, StepHandle, StepsToLink};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    lemma_input_edge, lemma_linked_in_turn, linked_in_turn, shape_ok,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ItemKey;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, StepId};
use vstd::prelude::*;

verus! {

/// What was foretold of the step before each new step is its parent in the graph.
proof fn lemma_foretold(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    bt: Batch,
    t: int,
)
    requires
        b.inv() && b.schema() == a.schema(),
        linked_in_turn(a, links, b, o),
        forall|i: int|
            0 <= i < links.len() ==> shape_ok(a.schema(), #[trigger] links[i]) && a.live_ok(
                links[i],
            ),
        kind_matches_links(a, links, SubmittedAs::Tokens(bt)),
        batched_requests_in_step_graph(b.step_graph(), b.schema(), SubmittedAs::Tokens(bt)),
        batch_steps(bt.den(), bt.den().len() as int) == steps_between(
            a.step_graph().steps.len(),
            b.step_graph().steps.len(),
        ),
        !carries_chain(a.schema()),
        0 <= t < batch_steps(bt.den(), bt.den().len() as int).len(),
    ensures
        ({
            let steps = batch_steps(bt.den(), bt.den().len() as int);
            &&& steps[t].0 < b.step_graph().steps.len()
            &&& across_told(a, links, steps.len())->0[t] == parent(
                b.step_graph(),
                steps[t],
                session_edges(b.schema()).back,
            )
        }),
{
    let steps = batch_steps(bt.den(), bt.den().len() as int);
    let (kind, n, prev) = (
        SubmittedAs::Tokens(bt),
        frame_names(bt.den(), StepId(0)),
        Seq::<StepId>::empty(),
    );
    let (d, e) = (b.step_graph(), session_edges(b.schema()).back);
    let w = across_told(a, links, steps.len());
    let names = with_kept(kind, laid_across(kind, n, w), prev);
    lemma_across_linked(a, links, b, o, bt, prev, steps);
    let (m, k) = (across_names(n, w), ItemKey { group: -3, index: t });
    lemma_kept_names(m, prev);
    lemma_value_names(kept_names(m, prev), bt.held@);
    lemma_back_key(names, d, e, steps, k);
    assert(kept_names(m, prev).contains_key(k) <==> m.contains_key(k));
    assert(steps[t].0 < d.steps.len()) by {
        reveal(backs_named);
    }
}

/// **Once the links are made, the stores were told what the step graph says.**
pub(super) proof fn lemma_asked_linked(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    bt: Batch,
    keeps: Seq<Option<u32>>,
)
    requires
        a.inv() && b.inv() && b.schema() == a.schema(),
        linked_in_turn(a, links, b, o),
        grows(a.step_graph(), b.step_graph()),
        forall|i: int|
            0 <= i < links.len() ==> shape_ok(a.schema(), #[trigger] links[i]) && a.live_ok(
                links[i],
            ),
        kind_matches_links(a, links, SubmittedAs::Tokens(bt)),
        batched_requests_in_step_graph(b.step_graph(), b.schema(), SubmittedAs::Tokens(bt)),
        batch_steps(bt.den(), bt.den().len() as int) == steps_between(
            a.step_graph().steps.len(),
            b.step_graph().steps.len(),
        ),
        one_step_at_most(a, bt.den(), keeps),
    ensures
        told_batch(telling(b), bt.den()) == asked_ahead(a, links, bt.den()),
        told_right(telling(b), bt.den(), keeps),
{
    reveal(same_rows);
    reveal(grows);
    let (t, rows) = (telling(b), bt.den());
    lemma_told_batch(t, rows);
    bt.lemma_batch();
    reveal(told_right);
    lemma_asked_rows(a, links, rows);
    if !carries_chain(a.schema()) {
        reveal(one_step_at_most);
        let (n, d, u, e) = (
            rows.len() as int,
            a.step_graph(),
            b.step_graph(),
            session_edges(b.schema()).back,
        );
        let steps = batch_steps(rows, n);
        lemma_batch_len(rows, n);
        let asked = asked_ahead(a, links, rows);
        assert forall|i: int| 0 <= i < n && (#[trigger] rows[i]).count == 1 implies told_batch(
            t,
            rows,
        )[i] == asked[i] && rows[i].chain.last().0 < u.steps.len() by {
            let at = first_token_index(rows, i);
            lemma_batch_steps(rows, n, i, 0);
            lemma_foretold(a, links, b, o, bt, at);
            assert(rows[i].wf());
            reveal(BatchedRequest::wf);
            assert(rows[i].chain[rows[i].chain.len() - rows[i].count + 0] == StepId(rows[i].first));
            assert(steps[at] == rows[i].chain.last());
            let before = across_told(a, links, steps.len())->0[at];
            // The link's parent is a step of the run already.
            assert(before matches Some(p) ==> p.0 < d.steps.len()) by {
                let f = choose|f: spec_fn(int) -> (int, BatchedRequestSteps)| #[trigger]
                    rows_ahead(a, links, bt, f);
                let (j, r) = f(i);
                assert(rows[i].chain.len() > 0);
                assert(steps[at] == StepId((d.steps.len() + at) as nat));
                lemma_next_lines(a, links[j], r.first as int, r);
                lemma_link_at(a, links, j, at, links.len() as int);
                let k = a.schema().rule.across as int;
                a.lemma_schema();
                lemma_input_edge(a.schema());
                Lineage::lemma_shape(a.schema(), links[j]);
                a.lemma_parent_live(links[j], k);
                if a.fact_of(links[j].parent(k)).step is Some {
                    a.lemma_fact_chain(links[j].parent(k));
                }
            }
            lemma_told_linked(d, u, e, before, rows[i]);
            lemma_asked_at(a, links, rows, i);
        }
        assert forall|i: int| 0 <= i < n && (#[trigger] rows[i]).count != 1 implies told_batch(
            t,
            rows,
        )[i] == asked[i] by {
            lemma_untold(u, e, rows[i]);
            lemma_asked_at(a, links, rows, i);
        }
        assert(told_batch(t, rows) =~= asked);
    }
}

/// **What they were told of an older record stays**: later steps change nothing of it.
pub(super) proof fn lemma_told_stays(
    t: Telling,
    u: Telling,
    b: Seq<BatchedRequest>,
    keeps: Seq<Option<u32>>,
)
    requires
        told_right(t, b, keeps) && t.across == u.across && grows(t.graph, u.graph),
    ensures
        told_right(u, b, keeps) && told_batch(u, b) == told_batch(t, b),
{
    reveal(grows);
    reveal(told_right);
    lemma_told_batch(t, b);
    if t.across is Some {
        lemma_told_batch_stays(t, u, b);
    } else {
        lemma_told_batch(u, b);
    }
}

} // verus!
