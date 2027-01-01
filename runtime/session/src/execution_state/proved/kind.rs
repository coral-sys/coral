//! `lemma_submit_kind`, as `steps` states it: each batched request of the token record is a chain
//! of the run, and ends at a step of the rule.
//!
//! What `kind_matches_links` says of the batched requests was read off the links before they were
//! made. A batched request has the chain that its link will end (`lemma_link_chain`: the links
//! before it only move the numbers, and those after it keep the chain). A record of one request
//! runs its one link (`lemma_last_kind`): the whole input, or a round that goes on from it.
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
use coral_runtime_execution::session::control::rows::BatchedRequestSteps;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::rows::{
    lemma_next_chain_at, lemma_next_first, lemma_next_lines, lemma_next_parent, next_are,
    next_chain,
};
use coral_runtime_execution::session::control::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{
    lemma_one_rows, lemma_single_ends, last_step_of_link, runs_one,
};
#[cfg(verus_keep_ghost)]
use super::super::submit::parts::stages_in_plan;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::served::{rows_served, serves_at};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{StageUses, Use};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::staged::{ends_staged, gives_as, lemma_batch_ends};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    batched_requests_in_step_graph, lemma_batched_requests_lines, rows_run, with_kept,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    edges::session_edges,
    previous_steps::carries_chain,
    step_across::{
        across_names, backs_named, laid_across, lemma_backs_kept, lemma_chain_named, lemma_own_step,
    },
};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{
    batch_steps, frame_names, lemma_batch_len, lemma_batch_steps, lemma_batch_token_at,
    BatchedRequest,
};
use coral_runtime_session_tables::lineage::{Lineage, StepsToLink, StepSchema, StepHandle, LinkInputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    is_chain_to, step_graph_links, edge, schema_links, input_edge, lemma_chain_prefix,
    lemma_step_graph_links, lemma_fact_through, lemma_links_of, lemma_first_parent,
    lemma_linked_in_turn, linked_each, linked_in_turn, linked_through, links_of, new_steps,
    shape_ok, lemma_input_edge, lemma_new_step_parent, lemma_parent_prefix, lemma_live_later,
    lemma_row_stages,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{device_feed_ok, links_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::schema_ok;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::model::graph::{StageId, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::parent;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The links, one after another
/// The rule's links are those of the lineage's schema, and its input stage is the rule's.
pub(super) proof fn lemma_schema_linked(g: StepSchema, d: Deployment, l: LinksV)
    requires
        schema_links(g) == step_graph_links(l),
        leaf_ground(d, l),
        schema_ok(g),
    ensures
        links_of(g, l),
        l.input_stage == StageId(g.rule.input_stage as nat),
{
    assert(links_of(g, l)) by {
        reveal(leaf_ground);
        reveal(links_ok);
        reveal(device_feed_ok);
        lemma_links_of(g, l);
    }
    lemma_step_graph_links(l);
    reveal(schema_links);
}

/// After `i` links the graph is the same, and the run has grown by their steps.
proof fn lemma_steps_so_far(
    ls: Seq<Lineage>,
    links: Seq<StepsToLink>,
    o: Ragged<StepHandle>,
    i: int,
)
    requires
        linked_each(ls, links, o),
        0 <= i <= links.len(),
    ensures
        ls[i].schema() == ls[0].schema(),
        ls[i].step_graph().steps.len() == ls[0].step_graph().steps.len() + steps_added_below(
            ls[0],
            links,
            i,
        ),
    decreases i,
{
    if i > 0 {
        let m = i - 1;
        lemma_steps_so_far(ls, links, o, m);
        assert(ls[m].inv() && ls[m + 1].linked(ls[m], links[m], o@[m])) by {
            reveal(linked_each);
        }
        Lineage::lemma_linked_grows(ls[m], ls[i], links[m], o@[m]);
        Lineage::lemma_linked_len(ls[m], ls[i], links[m], o@[m]);
    }
}

/// **With all the links made, the last step of link `i` has the chain that was foreseen for it** in
/// `a`, the session before them.
proof fn lemma_link_chain(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    r: BatchedRequestSteps,
)
    requires
        linked_in_turn(a, links, b, o),
        0 <= i < links.len(),
        shape_ok(a.schema(), links[i]),
        a.live_ok(links[i]),
        r.first == a.step_graph().steps.len() + steps_added_below(a, links, i),
        next_are(a, links[i], r.first as int, r),
    ensures
        b.fact(o@[i].last()) matches Some(f) && f.step is Some && f.chain == next_chain(
            a,
            links[i],
            r,
        ),
{
    reveal(linked_in_turn);
    reveal(linked_through);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    let l = links[i];
    assert(linked_each(ls, links, o)) by {
        reveal(linked_each);
    }
    assert(ls[0].inv()) by {
        reveal(linked_each);
    }
    assert(ls[i].inv() && ls[i + 1].linked(ls[i], l, o@[i])) by {
        reveal(linked_each);
    }
    lemma_steps_so_far(ls, links, o, i);
    lemma_next_lines(a, l, r.first as int, r);
    a.lemma_fits(l);
    a.lemma_parent_live(l, a.input_parent_index(l));
    lemma_fact_through(ls, links, o, 0, i, l.parent(a.input_parent_index(l)));
    Lineage::lemma_linked_last(ls[i], ls[i + 1], l, o@[i]);
    let t = o@[i].last();
    lemma_fact_through(ls, links, o, i + 1, links.len() as int, t);
    assert(b.fact(t)->0.chain =~= next_chain(a, l, r));
}

/// **With all the links made, each new step of link `i` has the link's parent on the edge between
/// records**, where that is an edge of its own. `m`: which of the link's new steps.
proof fn lemma_link_across(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    r: BatchedRequestSteps,
    m: int,
)
    requires
        linked_in_turn(a, links, b, o),
        0 <= i < links.len() && 0 <= m < r.count,
        shape_ok(a.schema(), links[i]),
        a.live_ok(links[i]),
        r.first == a.step_graph().steps.len() + steps_added_below(a, links, i),
        next_are(a, links[i], r.first as int, r),
        !carries_chain(a.schema()),
    ensures
        r.first + m < b.step_graph().steps.len(),
        parent(b.step_graph(), StepId((r.first + m) as nat), session_edges(b.schema()).back)
            == a.fact_of(links[i].parent(a.schema().rule.across as int)).step,
{
    reveal(linked_in_turn);
    reveal(linked_through);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    let (l, g) = (links[i], a.schema());
    assert(linked_each(ls, links, o)) by {
        reveal(linked_each);
    }
    assert(ls[0].inv() && ls[i].inv() && ls[i + 1].linked(ls[i], l, o@[i])) by {
        reveal(linked_each);
    }
    lemma_steps_so_far(ls, links, o, i);
    lemma_steps_so_far(ls, links, o, links.len() as int);
    lemma_next_lines(a, l, r.first as int, r);
    lemma_next_parent(a, l, r);
    a.lemma_fits(l);
    lemma_live_later(ls, links, o, i, l);
    lemma_first_parent(ls[i], ls[i + 1], l, o@[i], g.rule.across as int);
    lemma_input_edge(g);
    let k = g.rule.across as int;
    a.lemma_parent_live(l, k);
    lemma_fact_through(ls, links, o, 0, i, l.parent(k));
    Lineage::lemma_linked_len(ls[i], ls[i + 1], l, o@[i]);
    Lineage::lemma_linked_last(ls[i], ls[i + 1], l, o@[i]);
    lemma_fact_through(ls, links, o, i + 1, links.len() as int, o@[i].last());
    lemma_new_step_parent(ls[i], ls[i + 1], l, o@[i], m, k);
    let (d0, d1, s) = (ls[i + 1].step_graph(), b.step_graph(), StepId((r.first + m) as nat));
    assert forall|x: int| 0 <= x < d0.steps.len() implies d1.steps[x] == d0.steps[x] by {
        assert(d1.steps.subrange(0, d0.steps.len() as int)[x] == d1.steps[x]);
    }
    lemma_parent_prefix(d0, d1, s, edge(g, k));
}

/// Step `t` of a record of tokens: the step before it that its link foretold is its parent in the
/// step graph with all the links made, on the edge between records.
proof fn lemma_told_step(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    bt: Batch,
    t: int,
)
    requires
        linked_in_turn(a, links, b, o) && !carries_chain(a.schema()),
        forall|i: int|
            0 <= i < links.len() ==> shape_ok(a.schema(), #[trigger] links[i]) && a.live_ok(
                links[i],
            ),
        kind_matches_links(a, links, SubmittedAs::Tokens(bt)),
        batch_steps(bt.den(), bt.den().len() as int) == steps_between(
            a.step_graph().steps.len(),
            b.step_graph().steps.len(),
        ),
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
    let (rows, n0) = (bt.den(), a.step_graph().steps.len());
    let steps = batch_steps(rows, rows.len() as int);
    let at = choose|at: spec_fn(int) -> (int, BatchedRequestSteps)| #[trigger]
        rows_ahead(a, links, bt, at);
    bt.lemma_batch();
    lemma_batch_len(rows, rows.len() as int);
    let (s, m) = lemma_batch_token_at(rows, rows.len() as int, t);
    assert(rows[s].wf());
    lemma_own_step(rows, s, m);
    assert(rows[s].chain.len() > 0);
    let (i, r) = at(s);
    lemma_batch_steps(rows, rows.len() as int, s, m);
    assert(steps[t] == StepId((r.first + m) as nat) && steps[t] == StepId((n0 + t) as nat));
    lemma_next_lines(a, links[i], r.first as int, r);
    lemma_link_across(a, links, b, o, i, r, m);
    assert(steps_added_below(a, links, i + 1) == steps_added_below(a, links, i) + r.count);
    lemma_link_at(a, links, i, t, links.len() as int);
}

/// **The names that a record of tokens went out with name the step before each of its steps by the
/// step graph with its links made** (`backs_named`): what the links foretold is what they gave.
pub(super) proof fn lemma_across_linked(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    bt: Batch,
    prev: Seq<StepId>,
    steps: Seq<StepId>,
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
        steps == batch_steps(bt.den(), bt.den().len() as int),
        steps == steps_between(a.step_graph().steps.len(), b.step_graph().steps.len()),
    ensures
        ({
            let (kind, n) = (SubmittedAs::Tokens(bt), frame_names(bt.den(), StepId(0)));
            let across = across_told(a, links, steps.len());
            backs_named(
                with_kept(kind, laid_across(kind, n, across), prev),
                b.step_graph(),
                session_edges(b.schema()).back,
                steps,
            )
        }),
{
    let (kind, n, g) = (SubmittedAs::Tokens(bt), frame_names(bt.den(), StepId(0)), a.schema());
    let (d, e, n0) = (b.step_graph(), session_edges(b.schema()).back, a.step_graph().steps.len());
    assert(bt.wf());
    bt.lemma_batch();
    if carries_chain(g) {
        assert(laid_across(kind, n, None) == n);
        lemma_linked_in_turn(a, links, b, o);
        assert forall|t: int| 0 <= t < steps.len() implies (#[trigger] steps[t]).0
            < d.steps.len() by {
            assert(steps[t] == StepId((n0 + t) as nat));
        }
        lemma_chain_named(bt, d, b.schema(), steps);
    } else {
        let told = across_told(a, links, steps.len())->0;
        assert forall|t: int| 0 <= t < steps.len() implies (#[trigger] steps[t]).0 < d.steps.len()
            && told[t] == parent(d, steps[t], e) by {
            lemma_told_step(a, links, b, o, bt, t);
        }
        assert(backs_named(across_names(n, Some(told)), d, e, steps)) by {
            reveal(backs_named);
        }
    }
    lemma_backs_kept(across_names(n, across_told(a, links, steps.len())), bt, prev, (d, e), steps);
}

/// A live step ends its own chain, which lists the steps before it; its parent on the input edge is
/// the one before it there.
proof fn lemma_chain_end(b: Lineage, t: StepHandle)
    requires
        b.inv(),
        b.fact(t) matches Some(f) && f.step is Some,
    ensures
        ({
            let (s, c, e) = (
                b.fact(t)->0.step->0,
                b.fact(t)->0.chain,
                input_edge(b.schema())->Some_0,
            );
            &&& s.0 < b.step_graph().steps.len() && c.len() > 0 && c.last() == s && is_chain_to(
                b.step_graph(),
                s,
                e,
                c,
            )
            &&& c.len() > 1 ==> parent(b.step_graph(), s, e) == Some(c[c.len() - 2])
        }),
{
    b.lemma_fact_chain(t);
    b.lemma_chain_parents(t);
    let c = b.fact(t)->0.chain;
    assert(c[c.len() - 1] == c.last());
}

// ---------------------------------------------------------------- A record of token rows
/// **The batched requests of a record that was just linked**: each is the chain of its link's last
/// step.
proof fn lemma_batch_kind(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    lk: LinksV,
    bt: Batch,
)
    requires
        b.inv(),
        linked_in_turn(a, links, b, o),
        links_of(a.schema(), lk),
        forall|i: int|
            0 <= i < links.len() ==> shape_ok(a.schema(), #[trigger] links[i]) && a.live_ok(
                links[i],
            ),
        kind_matches_links(a, links, SubmittedAs::Tokens(bt)),
    ensures
        batched_requests_in_step_graph(b.step_graph(), b.schema(), SubmittedAs::Tokens(bt)),
        ends_staged(b.step_graph(), lk, SubmittedAs::Tokens(bt)),
        rows_run(SubmittedAs::Tokens(bt)),
{
    lemma_linked_in_turn(a, links, b, o);
    bt.lemma_batch();
    let at = choose|at: spec_fn(int) -> (int, BatchedRequestSteps)| #[trigger]
        rows_ahead(a, links, bt, at);
    let of = |s: int| at(s).0;
    assert forall|s: int|
        0 <= s < bt.requests@.len() && (#[trigger] bt.den()[s]).chain.len() > 0 implies {
        let i = of(s);
        &&& 0 <= i < links.len()
        &&& b.fact(o@[i].last()) matches Some(f) && f.step is Some && f.chain == bt.den()[s].chain
        &&& shape_ok(a.schema(), links[i]) && a.live_ok(links[i]) && gives_as(
            a,
            links[i],
            bt.requests@[s].gives,
        ) && bt.requests@[s].count == new_steps(a.schema(), links[i])
    } by {
        let (i, r) = at(s);
        lemma_link_chain(a, links, b, o, i, r);
        lemma_next_first(a, links[i], r.first as int, r);
    }
    lemma_batch_ends(a, links, b, o, lk, bt, of);
    assert(rows_run(SubmittedAs::Tokens(bt))) by {
        reveal(rows_run);
        assert forall|s: int|
            0 <= s < bt.den().len() && (#[trigger] bt.den()[s]).chain.len()
                > 0 implies bt.den()[s].count > 0 by {
            Lineage::lemma_shape(a.schema(), links[of(s)]);
        }
    }
    lemma_batched_requests_lines(b.step_graph(), b.schema(), SubmittedAs::Tokens(bt));
    let e = input_edge(b.schema())->Some_0;
    assert forall|s: int|
        0 <= s < bt.den().len() && (#[trigger] bt.den()[s]).chain.len() > 0 implies is_chain_to(
        b.step_graph(),
        bt.den()[s].chain.last(),
        e,
        bt.den()[s].chain,
    ) by {
        lemma_chain_end(b, o@[of(s)].last());
    }
}

/// A step that the record runs for the batched request `e` has its number counted back from the
/// last one.
proof fn lemma_counted_back(e: BatchedRequest, j: int)
    requires
        e.wf(),
        0 <= j < e.chain.len() && e.chain.len() - e.count <= j,
    ensures
        e.chain[j].0 == e.chain.last().0 - (e.chain.len() - 1 - j),
{
    reveal(BatchedRequest::wf);
    let at = e.chain.len() - e.count;
    assert(e.chain[at + (j - at)] == StepId((e.first + (j - at)) as nat));
    assert(e.chain[at + (e.count - 1)] == StepId((e.first + (e.count - 1)) as nat));
}

/// The new steps of the batched request `e`, which link `i` made: each is of a stage that the plan
/// with the entries `p` serves.
proof fn lemma_row_staged(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    e: BatchedRequest,
    p: Seq<StageUses>,
)
    requires
        b.inv(),
        linked_in_turn(a, links, b, o),
        0 <= i < links.len() && shape_ok(a.schema(), links[i]) && a.live_ok(links[i]),
        b.fact(o@[i].last()) matches Some(f) && f.step is Some && f.chain == e.chain,
        e.wf() && e.count == new_steps(a.schema(), links[i]),
        stages_in_plan(p, a, links),
    ensures
        forall|j: int|
            #![trigger e.chain[j]]
            0 <= j < e.chain.len() && e.chain.len() - e.count <= j ==> e.chain[j].0
                < b.step_graph().steps.len() && serves_at(
                p,
                b.step_graph().steps[e.chain[j].0 as int].stage,
                Use::BatchToken,
            ),
{
    lemma_row_stages(a, links, b, o, i);
    let (n, last) = (e.count as int, e.chain.last());
    assert(b.fact(o@[i].last())->0.step == Some(last)) by {
        b.lemma_chain_parents(o@[i].last());
    }
    assert forall|j: int|
        #![trigger e.chain[j]]
        0 <= j < e.chain.len() && e.chain.len() - e.count <= j implies e.chain[j].0
        < b.step_graph().steps.len() && serves_at(
        p,
        b.step_graph().steps[e.chain[j].0 as int].stage,
        Use::BatchToken,
    ) by {
        let k = j - (e.chain.len() - e.count);
        lemma_counted_back(e, j);
        assert(serves_at(p, a.stage_after(links[i], k), Use::BatchToken)) by {
            reveal(stages_in_plan);
        }
        assert(b.step_graph().steps[last.0 - (n - 1) + k].stage == a.stage_after(links[i], k));
    }
}

/// **Each new step of a record that was just linked is of a stage that the plan with the entries
/// `p` serves**, since the session compared its links with the plan (`stages_in_plan`).
pub(super) proof fn lemma_rows_staged(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    bt: Batch,
    p: Seq<StageUses>,
)
    requires
        b.inv(),
        linked_in_turn(a, links, b, o),
        forall|i: int|
            0 <= i < links.len() ==> shape_ok(a.schema(), #[trigger] links[i]) && a.live_ok(
                links[i],
            ),
        kind_matches_links(a, links, SubmittedAs::Tokens(bt)),
        stages_in_plan(p, a, links),
    ensures
        forall|s: int, j: int|
            #![trigger bt.den()[s].chain[j]]
            0 <= s < bt.den().len() && 0 <= j < bt.den()[s].chain.len() && bt.den()[s].chain.len()
                - bt.den()[s].count <= j ==> bt.den()[s].chain[j].0 < b.step_graph().steps.len()
                && serves_at(
                p,
                b.step_graph().steps[bt.den()[s].chain[j].0 as int].stage,
                Use::BatchToken,
            ),
{
    bt.lemma_batch();
    let at = choose|at: spec_fn(int) -> (int, BatchedRequestSteps)| #[trigger]
        rows_ahead(a, links, bt, at);
    assert forall|s: int, j: int|
        #![trigger bt.den()[s].chain[j]]
        0 <= s < bt.den().len() && 0 <= j < bt.den()[s].chain.len() && bt.den()[s].chain.len()
            - bt.den()[s].count <= j implies bt.den()[s].chain[j].0 < b.step_graph().steps.len()
        && serves_at(
        p,
        b.step_graph().steps[bt.den()[s].chain[j].0 as int].stage,
        Use::BatchToken,
    ) by {
        let e = bt.den()[s];
        assert(e.wf());
        let (i, r) = at(s);
        lemma_link_chain(a, links, b, o, i, r);
        lemma_next_first(a, links[i], r.first as int, r);
        lemma_row_staged(a, links, b, o, i, e, p);
    }
}

// ---------------------------------------------------------------- A record of one request
/// **The steps of a record that takes in its request's whole input**: they are the chain of the
/// last of them.
proof fn lemma_input_rows(a: Lineage, l: StepsToLink, b: Lineage, o: Seq<StepHandle>)
    requires
        a.inv() && b.inv(),
        shape_ok(a.schema(), l),
        a.live_ok(l),
        a.inputs_continue_request(l),
        b.linked(a, l, o),
        runs_one(a, l),
        l.take is Input,
    ensures
        last_step_of_link(a, l).last is None,
        ({
            let c = last_step_of_link(a, l).input;
            c.len() > 0 && is_chain_to(b.step_graph(), c.last(), input_edge(b.schema())->Some_0, c)
        }),
{
    lemma_one_rows(a, l);
    Lineage::lemma_linked_input(a, b, l, o);
    lemma_chain_end(b, o.last());
    assert(last_step_of_link(a, l).input =~= b.fact(o.last())->0.chain);
}

/// **The steps of a round**: the input's steps are the chain that they were, and the round's step
/// goes on from the last of them and from the round before.
proof fn lemma_round_rows(a: Lineage, l: StepsToLink, b: Lineage, o: Seq<StepHandle>)
    requires
        a.inv() && b.inv(),
        shape_ok(a.schema(), l),
        a.live_ok(l),
        b.linked(a, l, o),
        runs_one(a, l),
        l.take is Parent,
    ensures
        last_step_of_link(a, l).last == Some(StepId(a.step_graph().steps.len())),
        ({
            let (x, g, s) = (
                last_step_of_link(a, l),
                b.schema(),
                StepId(a.step_graph().steps.len()),
            );
            let e = input_edge(g)->Some_0;
            &&& x.input.len() > 0 && is_chain_to(b.step_graph(), x.input.last(), e, x.input)
            &&& parent(b.step_graph(), s, e) == Some(x.input.last()) && parent(
                b.step_graph(),
                s,
                edge(g, g.rule.across as int),
            ) == x.back
        }),
{
    let (u, t) = (l.parent(a.input_parent_index(l)), o.last());
    lemma_one_rows(a, l);
    a.lemma_fits(l);
    a.lemma_parent_live(l, a.input_parent_index(l));
    Lineage::lemma_linked_grows(a, b, l, o);
    lemma_chain_end(a, u);
    let c = a.fact(u)->0.chain;
    assert(is_chain_to(b.step_graph(), c.last(), input_edge(b.schema())->Some_0, c)) by {
        let n = a.step_graph().steps.len() as int;
        assert(a.step_graph().steps == b.step_graph().steps.subrange(0, n));
        assert forall|i: int| 0 <= i < n implies b.step_graph().steps[i]
            == a.step_graph().steps[i] by {
            assert(b.step_graph().steps.subrange(0, n)[i] == b.step_graph().steps[i]);
        }
        lemma_chain_prefix(
            a.step_graph(),
            b.step_graph(),
            c.last(),
            input_edge(a.schema())->Some_0,
            c,
        );
    }
    // The new step's chain is the input's with the step at its end.
    Lineage::lemma_linked_last(a, b, l, o);
    let c2 = b.fact(t)->0.chain;
    assert(c2.len() == c.len() + 1 && c2[c.len() - 1] == c[c.len() - 1]);
    lemma_chain_end(b, t);
    lemma_first_parent(a, b, l, o, a.schema().rule.across as int);
}

/// **The steps of a record that runs link `l` alone**: the whole input, or a round that goes on
/// from it.
proof fn lemma_last_kind(
    a: Lineage,
    l: StepsToLink,
    b: Lineage,
    o: Seq<StepHandle>,
    lk: LinksV,
    buffer_part: u32,
)
    requires
        a.inv() && b.inv(),
        shape_ok(a.schema(), l),
        a.live_ok(l),
        a.inputs_continue_request(l),
        a.parents_ok(l),
        b.linked(a, l, o),
        links_of(a.schema(), lk),
        lk.input_stage == StageId(a.schema().rule.input_stage as nat),
        runs_one(a, l),
    ensures
        batched_requests_in_step_graph(
            b.step_graph(),
            b.schema(),
            SubmittedAs::OneRequest { last_step: last_step_of_link(a, l), buffer_part },
        ),
        ends_staged(
            b.step_graph(),
            lk,
            SubmittedAs::OneRequest { last_step: last_step_of_link(a, l), buffer_part },
        ),
{
    lemma_single_ends(a, b, l, o, lk, buffer_part);
    if l.take is Input {
        lemma_input_rows(a, l, b, o);
    } else {
        assert(l.take is Parent) by {
            lemma_one_rows(a, l);
        }
        lemma_round_rows(a, l, b, o);
    }
    lemma_batched_requests_lines(
        b.step_graph(),
        b.schema(),
        SubmittedAs::OneRequest { last_step: last_step_of_link(a, l), buffer_part },
    );
}

/// Making a list of one link in turn is the same as making that link.
proof fn lemma_one_linked(a: Lineage, links: Seq<StepsToLink>, b: Lineage, o: Ragged<StepHandle>)
    requires
        linked_in_turn(a, links, b, o),
        links.len() == 1,
    ensures
        b.linked(a, links[0], o@[0]),
{
    reveal(linked_in_turn);
    reveal(linked_through);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    let i = 0int;
    assert(ls[i].inv() && ls[i + 1].linked(ls[i], links[i], o@[i]));
}

// ---------------------------------------------------------------- The statement
/// `lemma_across_linked` of the token record that a submission sent.
proof fn lemma_sent_across<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, bt: Batch)
    requires
        sent_record(t, s) && s.kind == SubmittedAs::Tokens(bt),
        s.linked.steps().inv(),
        linked_in_turn(t.old.handle.steps(), s.links, s.linked.steps(), s.tokens),
        forall|i: int|
            0 <= i < s.links.len() ==> shape_ok(
                t.old.handle.steps().schema(),
                #[trigger] s.links[i],
            ) && t.old.handle.steps().live_ok(s.links[i]),
        batched_requests_in_step_graph(
            s.linked.steps().step_graph(),
            s.linked.steps().schema(),
            s.kind,
        ),
    ensures
        backs_named(
            s.at.steps@.names,
            s.linked.steps().step_graph(),
            session_edges(s.linked.steps().schema()).back,
            s.at.steps@.steps,
        ),
{
    let (a, b) = (t.old.handle.steps(), s.linked.steps());
    reveal(sent_record);
    bt.lemma_batch();
    lemma_linked_in_turn(a, s.links, b, s.tokens);
    lemma_across_linked(a, s.links, b, s.tokens, bt, t.old.kept_now(), s.at.steps@.steps);
}

/// **Each batched request of the token record is a chain of the run, and ends at a step of the
/// rule**, an output step where it gives an output: what the numbers said before the links holds
/// once they are made (`lemma_batch_ends`, `lemma_next_chain_at`).
pub(in crate::execution_state) proof fn lemma_submit_kind<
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
        batched_requests_in_step_graph(
            s.linked.steps().step_graph(),
            s.linked.steps().schema(),
            s.kind,
        ),
        ends_staged(s.linked.steps().step_graph(), t.links(), s.kind) && rows_run(s.kind),
        kind_served(t, s),
        s.kind is Tokens ==> backs_named(
            s.at.steps@.names,
            s.linked.steps().step_graph(),
            session_edges(s.linked.steps().schema()).back,
            s.at.steps@.steps,
        ),
{
    reveal(kind_served);
    reveal(rows_run);
    let (h, lk, d) = (t.old.handle, t.links(), t.old.path.startup().served().d());
    let (a, b) = (h.steps(), s.linked.steps());
    assert(h.inv() && schema_links(a.schema()) == step_graph_links(lk) && leaf_ground(d, lk)) by {
        t.old.lemma_engine_and_leaf_ground();
        reveal(engine_right);
    }
    h.lemma_schema();
    lemma_schema_linked(a.schema(), d, lk);
    h.lemma_steps();
    assert(kind_matches_links(a, s.links, s.kind)) by {
        reveal(sent_record);
    }
    assert(s.linked.inv() && linked_in_turn(a, s.links, b, s.tokens)) by {
        reveal(sent_links);
    }
    assert forall|i: int| 0 <= i < s.links.len() implies h.available(#[trigger] s.links[i])
        && a.inputs_continue_request(s.links[i]) by {
        reveal(sent_links);
    }
    s.linked.lemma_steps();
    match s.kind {
        SubmittedAs::Tokens(bt) => {
            lemma_batch_kind(a, s.links, b, s.tokens, lk, bt);
            let p = t.old.path.view().opened.1.keys.plans@[s.at.plan as int].stages@;
            assert(stages_in_plan(p, a, s.links)) by {
                reveal(sent_record);
            }
            lemma_rows_staged(a, s.links, b, s.tokens, bt, p);
            assert(rows_served(p, b.step_graph(), bt)) by {
                reveal(rows_served);
            }
            lemma_sent_across(t, s, bt);
        },
        SubmittedAs::OneRequest { last_step, buffer_part } => {
            let l = s.links[0];
            assert(h.available(l));
            lemma_one_linked(a, s.links, b, s.tokens);
            lemma_last_kind(a, l, b, s.tokens@[0], lk, buffer_part);
        },
        _ => {},
    }
}

} // verus!
