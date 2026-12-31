//! **The new steps of a linked batched request, as the list of a record's leaf values needs them**
//! (`batched_request_in_run`): their stages, the request that they work for, their places on its
//! chain and the rows that they take in, all from the session's own tables.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::super::input_edge;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::linked_steps::{
    lemma_linked_step, lemma_row_stage, step_input_taken,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    step_graph_links, feeds_input_tokens, schema_links,
    keys::{value_links, token_of_key},
    lemma_step_graph_links, lemma_link_kinds, lemma_row_step, line, reqs_later,
    requests::values::held_step_input,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use crate::session::leaves_given::{
    asker, leaf_ground, lemma_before_kept, lemma_chain_before, batched_request_in_run,
    batched_request_staged, BatchedRequestAddedSteps,
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::links_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqInput, Served, input_value, input_token_step, steps_before};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use vstd::prelude::*;

verus! {

/// The row that the run holds at new step `j` of the link `l`. For a row of a prompt, which the
/// session keeps as its key, it is the token that the key stands for. For a fed row, or one of a
/// token that was already delivered to the client, it is the row itself.
// verus-lint: allow(no-new-open-spec): `held_step_input` of the line that the step gets
pub open spec fn row_held(old: Lineage, l: StepsToLink, j: int) -> Option<TensorDataV> {
    match step_input_taken(old, l, j) {
        Some(x) => Some(
            if feeds_input_tokens(l) {
                x
            } else {
                token_of_key(old.schema().links(), x)
            },
        ),
        None => None,
    }
}

/// `request` describes the new steps of the link `l`, given the session `old` before it: their
/// numbers, their stages, and the rows that they take in.
// verus-lint: allow(no-new-open-spec): what the maker of the list shows of the numbers it writes down
pub open spec fn row_says(
    old: Lineage,
    l: StepsToLink,
    lk: LinksV,
    r: BatchedRequestSteps,
    request: BatchedRequestAddedSteps,
) -> bool {
    &&& request.first == r.first && request.count == r.count && request.chain_steps_before
        == r.previous_step_count && request.fits()
    &&& forall|j: int|
        0 <= j < request.count ==> #[trigger] old.stage_after(l, j) == request.stage(j).of(lk)
    &&& forall|j: int|
        0 <= j < request.step_inputs@.len() ==> #[trigger] row_held(old, l, j) == Some(
            request.step_inputs@[j],
        )
}

/// What `lemma_batched_request_in_run` asks of the sessions `ss`, the link `l` and the run `at`:
/// the link was made between the first two, and the run has the steps of the third. `of`: the
/// batched request, and what its client asked.
spec fn linked_in_run(
    ss: (Lineage, Lineage, Lineage),
    l: StepsToLink,
    o: Seq<StepHandle>,
    r: BatchedRequestSteps,
    at: (Served, LinksV),
    of: (BatchedRequestAddedSteps, (ReqInput, u64)),
) -> bool {
    &&& ss.0.inv() && ss.1.inv() && ss.2.inv()
    &&& ss.0.live_ok(l) && shape_ok(ss.0.schema(), l) && ss.0.inputs_continue_request(l)
    &&& ss.1.linked(ss.0, l, o)
    &&& next_are(ss.0, l, ss.0.step_graph().steps.len() as int, r)
    &&& ss.2.schema() == ss.0.schema()
    &&& ss.1.step_graph().steps.is_prefix_of(ss.2.step_graph().steps)
    &&& ss.1.requests().steps.is_prefix_of(ss.2.requests().steps)
    &&& at.0.r.step_graph == ss.2.step_graph()
    &&& schema_links(ss.0.schema()) == step_graph_links(at.1) && input_edge(ss.0.schema()) == Some(
        at.1.input_edge,
    )
    &&& links_ok(optimized_graph(at.0.d), at.1) && optimized_graph(at.0.d).padding.pad is None
    &&& row_says(ss.0, l, at.1, r, of.0)
    &&& ss.2.requests().reqs[r.req].input == of.1.0 && ss.2.requests().reqs[r.req].resolved_seed
        == of.1.1
}

/// `batched_request_in_run` of the batched request's step `k`.
proof fn lemma_step_in_run(
    ss: (Lineage, Lineage, Lineage),
    l: StepsToLink,
    o: Seq<StepHandle>,
    r: BatchedRequestSteps,
    at: (Served, LinksV),
    of: (BatchedRequestAddedSteps, (ReqInput, u64)),
    k: int,
)
    requires
        linked_in_run(ss, l, o, r, at, of) && 0 <= k < of.0.count,
    ensures
        ({
            let ((w, lk), (request, asked), fin) = (at, of, ss.2);
            let (g, e) = (optimized_graph(w.d), lk.input_edge);
            let s = request.step(k);
            &&& s.0 < w.r.step_graph.steps.len() && w.r.step_graph.steps[s.0 as int].stage
                == request.stage(k).of(lk)
            &&& asker(fin.requests(), s).input == asked.0 && asker(fin.requests(), s).resolved_seed
                == asked.1
            &&& steps_before(g, w.r.step_graph, s, e) == request.chain_steps_before + k
            &&& request.step_inputs@.len() > 0 ==> line(fin.requests().steps, s).token is Some
                && held_step_input(value_links(lk), line(fin.requests().steps, s))
                == request.step_inputs@[k] && coral_spec::model::graph::instantiated(
                g,
                w.r.step_graph,
                input_value(lk, s),
            )
        }),
{
    let (request, asked) = of;
    let (w, lk) = at;
    let (old, new, fin) = ss;
    let e = lk.input_edge;
    let g = optimized_graph(w.d);
    lemma_linked_numbers(old, new, l, o, r);
    let s = request.step(k);
    lemma_linked_step(old, new, l, o, k);
    assert(new.step_graph().steps[s.0 as int] == fin.step_graph().steps.subrange(
        0,
        new.step_graph().steps.len() as int,
    )[s.0 as int]);
    assert(new.requests().steps[s.0 as int] == fin.requests().steps.subrange(
        0,
        new.requests().steps.len() as int,
    )[s.0 as int]);
    assert(line(fin.requests().steps, s) == line(new.requests().steps, s));
    assert(old.stage_after(l, k) == request.stage(k).of(lk));
    assert(steps_before(g, w.r.step_graph, s, e) == request.chain_steps_before + k) by {
        lemma_linked_step(old, new, l, o, 0);
        assert(input_edge(new.schema())->0 == e);
        new.lemma_chain_parents(o.last());
        let chain = new.fact_of(o.last()).chain;
        lemma_numbers_at(chain, r, k);
        lemma_chain_before(g, new.step_graph(), e, chain, r.previous_step_count + k);
        lemma_before_kept(g, new.step_graph(), fin.step_graph(), s, e);
    }
    if request.step_inputs@.len() > 0 {
        assert(value_links(lk) == old.schema().links()) by {
            lemma_link_kinds(old.schema());
            lemma_step_graph_links(lk);
        }
        assert(row_held(old, l, k) == Some(request.step_inputs@[k]));
        lemma_row_stage(fin, s);
        lemma_row_step(w, lk, s);
        reveal(input_token_step);
    }
}

/// **The steps of one linked batched request in the run.** `old` is the session before the link
/// `l`, `new` the one directly after it, and `fin` any later one, such as the session with all
/// batched requests of the record linked. The run `w` has the steps of `fin`.
pub proof fn lemma_batched_request_in_run(
    ss: (Lineage, Lineage, Lineage),
    l: StepsToLink,
    o: Seq<StepHandle>,
    r: BatchedRequestSteps,
    at: (Served, LinksV),
    request: BatchedRequestAddedSteps,
    asked: (ReqInput, u64),
)
    requires
        ss.0.inv() && ss.1.inv() && ss.2.inv(),
        ss.0.live_ok(l) && shape_ok(ss.0.schema(), l) && ss.0.inputs_continue_request(l),
        ss.1.linked(ss.0, l, o),
        next_are(ss.0, l, ss.0.step_graph().steps.len() as int, r),
        ss.2.schema() == ss.0.schema(),
        ss.1.step_graph().steps.is_prefix_of(ss.2.step_graph().steps),
        ss.1.requests().steps.is_prefix_of(ss.2.requests().steps),
        at.0.r.step_graph == ss.2.step_graph(),
        schema_links(ss.0.schema()) == step_graph_links(at.1) && input_edge(ss.0.schema()) == Some(
            at.1.input_edge,
        ),
        links_ok(optimized_graph(at.0.d), at.1) && optimized_graph(at.0.d).padding.pad is None,
        row_says(ss.0, l, at.1, r, request),
        ss.2.requests().reqs[r.req].input == asked.0 && ss.2.requests().reqs[r.req].resolved_seed
            == asked.1,
    ensures
        batched_request_in_run(at.0, at.1, ss.2.requests(), request, asked),
{
    let ((w, lk), fin) = (at, ss.2);
    let (g, e) = (optimized_graph(w.d), lk.input_edge);
    reveal(batched_request_in_run);
    reveal(batched_request_staged);
    assert forall|k: int| 0 <= k < request.count implies {
        let s = #[trigger] request.step(k);
        &&& s.0 < w.r.step_graph.steps.len() && w.r.step_graph.steps[s.0 as int].stage
            == request.stage(k).of(lk)
        &&& asker(fin.requests(), s).input == asked.0 && asker(fin.requests(), s).resolved_seed
            == asked.1
        &&& steps_before(g, w.r.step_graph, s, e) == request.chain_steps_before + k
        &&& request.step_inputs@.len() > 0 ==> line(fin.requests().steps, s).token is Some
            && held_step_input(value_links(lk), line(fin.requests().steps, s))
            == request.step_inputs@[k] && coral_spec::model::graph::instantiated(
            g,
            w.r.step_graph,
            input_value(lk, s),
        )
    } by {
        lemma_step_in_run(ss, l, o, r, at, (request, asked), k);
    }
}

} // verus!
