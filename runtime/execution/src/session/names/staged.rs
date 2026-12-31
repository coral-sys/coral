//! `batched_requests_staged` from lineage: the steps that a record names have the stages that its
//! keys need. Every step of the step graph follows only steps that the rule lets it follow
//! (`steps_follow`). So a chain on the input edge that ends at a step of the rule never reaches the
//! load step, and one that ends at a step with an input token holds only such steps. The steps of a
//! batched request that give outputs are output steps by the request's own link
//! (`Lineage::outputs`), which the record's builder asks before it says which they are.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::served::*;
use super::*;
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    lemma_chain_prefix, lemma_chained, lemma_parent_prefix, lemma_row_outputs, linked_in_turn,
    links_of, new_steps, shape_ok, steps_follow, StepHandle,
};
use coral_runtime_session_tables::lineage::StepsToLink;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::BatchEntry;
use coral_runtime_table_checks::batch::OutputSteps;
#[cfg(verus_keep_ghost)]
use coral_collections::ragged::Ragged;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{links_ok, load_edge_apart};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::{aux_input_kinds_ok, aux_input_edge};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{OperatorGraph, StageId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::LinksV;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::{may_follow, output_stage, token_stage, rule_stage};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::value_stage;
use vstd::prelude::*;

verus! {

/// The edges that a rule names are not the edge of any kind of value.
pub(crate) proof fn lemma_rule_edges(g: OperatorGraph, l: LinksV)
    requires
        links_ok(g, l),
    ensures
        !aux_input_edge(l, l.input_edge) && !aux_input_edge(l, l.across) && !aux_input_edge(
            l,
            l.within,
        ) && !aux_input_edge(l, l.load_edge),
        l.feed matches Some(f) ==> !aux_input_edge(l, f.edge),
{
    reveal(links_ok);
    reveal(aux_input_kinds_ok);
}

/// Each step of `c` except the first has the one before it as its parent on edge `e`.
pub(super) open spec fn chained(step_graph: StepGraph, e: EdgeId, c: Seq<StepId>) -> bool {
    forall|k: int| 0 < k < c.len() ==> parent(step_graph, #[trigger] c[k], e) == Some(c[k - 1])
}

/// A step of the rule has a step of the rule before it on every edge that is not the load edge. On
/// the input edge, the step before one with an input token has an input token too.
proof fn lemma_stage_before(l: LinksV, s: StageId, e: EdgeId, p: StageId)
    requires
        rule_stage(l, s),
        may_follow(l, s, e, p),
        l.feed is Some ==> l.fed && l.input_first,
    ensures
        rule_stage(l, p),
        token_stage(l, s) && e == l.input_edge && (!l.input_first ==> l.across != e && l.within
            != e) ==> token_stage(l, p),
{
    reveal(may_follow);
}

/// If the last step of a chain on the input edge is of the rule, all its steps are of the rule and
/// in the step graph. If the last one has an input token, all of them have one.
pub(super) proof fn lemma_chain_staged(step_graph: StepGraph, l: LinksV, c: Seq<StepId>, j: int)
    requires
        steps_follow(step_graph, l),
        chained(step_graph, l.input_edge, c),
        l.input_edge != l.load_edge,
        l.feed is Some ==> l.fed && l.input_first,
        !l.input_first ==> l.across != l.input_edge && l.within != l.input_edge,
        0 <= j < c.len(),
        in_step_graph(step_graph, c.last()) && rule_stage(l, stage_of(step_graph, c.last())),
        !aux_input_edge(l, l.input_edge),
    ensures
        in_step_graph(step_graph, c[j]) && rule_stage(l, stage_of(step_graph, c[j])),
        token_stage(l, stage_of(step_graph, c.last())) ==> token_stage(
            l,
            stage_of(step_graph, c[j]),
        ),
    decreases c.len() - j,
{
    if j < c.len() - 1 {
        lemma_chain_staged(step_graph, l, c, j + 1);
        reveal(steps_follow);
        let s = c[j + 1];
        assert(parent(step_graph, s, l.input_edge) == Some(c[j]));
        lemma_stage_before(l, stage_of(step_graph, s), l.input_edge, stage_of(step_graph, c[j]));
    }
}

/// **What the record's own links give about the steps at the ends of its batched requests.** In a
/// record of tokens or a copy, the last step of each batched request is of the rule, and the step
/// of each output is an output step. In a record that computes values, each step is of the stage of
/// a kind of value. In a record of one request, the last input step has an input token, and its own
/// step and the one before are output steps.
#[verifier::opaque]
pub open spec fn ends_staged(step_graph: StepGraph, l: LinksV, kind: SubmittedAs) -> bool {
    match kind {
        SubmittedAs::Tokens(bt) => {
            &&& forall|s: int|
                0 <= s < bt.requests@.len() && (#[trigger] bt.den()[s]).chain.len() > 0
                    ==> in_step_graph(step_graph, bt.den()[s].chain.last()) && rule_stage(
                    l,
                    stage_of(step_graph, bt.den()[s].chain.last()),
                )
            &&& forall|s: int, j: int| #[trigger]
                gives(bt, s, j) ==> in_step_graph(step_graph, output_step(bt, s, j))
                    && output_stage(l, stage_of(step_graph, output_step(bt, s, j)))
        },
        SubmittedAs::Copies(bt) => {
            &&& forall|s: int|
                0 <= s < bt.requests@.len() && (#[trigger] bt.den()[s]).chain.len() > 0
                    ==> in_step_graph(step_graph, bt.den()[s].chain.last()) && rule_stage(
                    l,
                    stage_of(step_graph, bt.den()[s].chain.last()),
                )
            &&& forall|s: int, j: int| #[trigger]
                gives(bt, s, j) ==> in_step_graph(step_graph, output_step(bt, s, j))
                    && output_stage(l, stage_of(step_graph, output_step(bt, s, j)))
        },
        // A step that computes a value is of the stage of a kind of value.
        SubmittedAs::Values(bt) => forall|s: int|
            0 <= s < bt.requests@.len() ==> in_step_graph(
                step_graph,
                (#[trigger] bt.den()[s]).chain.last(),
            ) && value_stage(l, stage_of(step_graph, bt.den()[s].chain.last())),
        SubmittedAs::OneRequest { last_step: x, .. } => {
            &&& in_step_graph(step_graph, x.input.last()) && token_stage(
                l,
                stage_of(step_graph, x.input.last()),
            )
            &&& x.last matches Some(s) ==> in_step_graph(step_graph, s) && output_stage(
                l,
                stage_of(step_graph, s),
            )
            &&& x.back matches Some(s) ==> in_step_graph(step_graph, s) && output_stage(
                l,
                stage_of(step_graph, s),
            )
        },
        _ => true,
    }
}

/// **A step graph that extends `step_graph` keeps `ends_staged`**: a later link only appends steps,
/// so what held of a record's batched requests when they were linked holds of the run.
pub proof fn lemma_ends_later(step_graph: StepGraph, later: StepGraph, l: LinksV, kind: SubmittedAs)
    requires
        ends_staged(step_graph, l, kind),
        step_graph.steps.is_prefix_of(later.steps),
    ensures
        ends_staged(later, l, kind),
{
    reveal(ends_staged);
    assert forall|x: StepId| in_step_graph(step_graph, x) implies in_step_graph(later, x)
        && #[trigger] stage_of(later, x) == stage_of(step_graph, x) by {
        assert(step_graph.steps[x.0 as int] == later.steps[x.0 as int]);
    }
}

/// **The batched requests are those of the longer step graph too**: the steps at their ends are in
/// `step_graph` (`ends_staged`), and a later link gives none of them another parent.
pub proof fn lemma_rows_later(
    step_graph: StepGraph,
    later: StepGraph,
    g: StepSchema,
    l: LinksV,
    kind: SubmittedAs,
)
    requires
        batched_requests_in_step_graph(step_graph, g, kind),
        ends_staged(step_graph, l, kind),
        step_graph.steps.is_prefix_of(later.steps),
    ensures
        batched_requests_in_step_graph(later, g, kind),
{
    reveal(ends_staged);
    let e = input_edge(g)->Some_0;
    assert forall|i: int| 0 <= i < step_graph.steps.len() implies later.steps[i]
        == step_graph.steps[i] by {}
    match kind {
        SubmittedAs::Tokens(bt) => {
            let b = bt.den();
            bt.lemma_batch();
            assert forall|s: int|
                0 <= s < b.len() && (#[trigger] b[s]).chain.len() > 0 implies is_chain_to(
                later,
                b[s].chain.last(),
                e,
                b[s].chain,
            ) by {
                lemma_chain_prefix(step_graph, later, b[s].chain.last(), e, b[s].chain);
            }
        },
        SubmittedAs::Copies(bt) => {
            let b = bt.den();
            bt.lemma_batch();
            assert forall|s: int|
                0 <= s < b.len() && (#[trigger] b[s]).chain.len() > 0 implies is_chain_to(
                later,
                b[s].chain.last(),
                e,
                b[s].chain,
            ) by {
                lemma_chain_prefix(step_graph, later, b[s].chain.last(), e, b[s].chain);
            }
        },
        SubmittedAs::Values(bt) => {
            let b = bt.den();
            bt.lemma_batch();
            assert forall|s: int|
                0 <= s < b.len() && (#[trigger] b[s]).chain.len() > 0 implies is_chain_to(
                later,
                b[s].chain.last(),
                e,
                b[s].chain,
            ) by {
                lemma_chain_prefix(step_graph, later, b[s].chain.last(), e, b[s].chain);
            }
        },
        SubmittedAs::OneRequest { last_step: x, .. } => {
            lemma_chain_prefix(step_graph, later, x.input.last(), e, x.input);
            if let Some(s) = x.last {
                lemma_parent_prefix(step_graph, later, s, e);
                lemma_parent_prefix(step_graph, later, s, edge(g, g.rule.across as int));
            }
        },
        _ => {},
    }
}

/// The step before a step of the rule on the edge between records is of the rule too. Where the
/// rule's rounds go on beside the input, it is an output step exactly if the later one is.
proof fn lemma_before_staged(step_graph: StepGraph, l: LinksV, s: StepId)
    requires
        steps_follow(step_graph, l) && load_edge_apart(l),
        in_step_graph(step_graph, s) && rule_stage(l, stage_of(step_graph, s)),
        rounds_apart(l) ==> l.across != l.input_edge,
        l.feed is Some ==> l.fed && l.input_first,
        !aux_input_edge(l, l.across),
    ensures
        before_staged(step_graph, l, s),
{
    if let Some(p) = parent(step_graph, s, l.across) {
        reveal(steps_follow);
        lemma_stage_before(l, stage_of(step_graph, s), l.across, stage_of(step_graph, p));
        if rounds_apart(l) {
            reveal(may_follow);
        }
    }
}

/// **`batched_requests_staged` of a record**, from the chains of its batched requests ((b) of
/// `records_named`), the stages at their ends and what lineage keeps of the whole step graph.
pub(crate) proof fn lemma_batched_requests_staged(
    step_graph: StepGraph,
    g: StepSchema,
    l: LinksV,
    kind: SubmittedAs,
)
    requires
        batched_requests_in_step_graph(step_graph, g, kind),
        batched_requests_wf(kind),
        ends_staged(step_graph, l, kind),
        steps_follow(step_graph, l),
        links_of(g, l),
        load_edge_apart(l),
        input_edge(g) == Some(l.input_edge),
        in_step_graph(step_graph, StepId(0)) && stage_of(step_graph, StepId(0)) == l.load_stage,
        !aux_input_edge(l, l.input_edge) && !aux_input_edge(l, l.across),
    ensures
        batched_requests_staged(step_graph, l, kind),
{
    reveal(ends_staged);
    reveal(links_of);
    let e = l.input_edge;
    match kind {
        SubmittedAs::Tokens(bt) => {
            let b = bt.den();
            bt.lemma_batch();
            reveal(batch_staged);
            assert forall|s: int, j: int|
                #![trigger b[s].chain[j]]
                0 <= s < b.len() && 0 <= j < b[s].chain.len() implies in_step_graph(
                step_graph,
                b[s].chain[j],
            ) && rule_stage(l, stage_of(step_graph, b[s].chain[j])) && before_staged(
                step_graph,
                l,
                b[s].chain[j],
            ) by {
                assert(b[s].chain.len() > 0);
                lemma_chained(step_graph, b[s].chain.last(), e, b[s].chain);
                lemma_chain_staged(step_graph, l, b[s].chain, j);
                lemma_before_staged(step_graph, l, b[s].chain[j]);
            }
            if rounds_apart(l) {
                assert forall|s: int, j: int|
                    #![trigger b[s].chain[j]]
                    0 <= s < b.len() && 0 <= j < b[s].chain.len() - 1 implies stage_of(
                    step_graph,
                    b[s].chain[j],
                ) == l.input_stage by {
                    lemma_chained(step_graph, b[s].chain.last(), e, b[s].chain);
                    super::readers::lemma_older_input(step_graph, l, b[s].chain, j);
                }
            }
        },
        SubmittedAs::Values(bt) => {
            bt.lemma_batch();
            reveal(is_value_record);
            reveal(values_staged);
        },
        SubmittedAs::OneRequest { last_step: x, .. } => {
            reveal(request_staged);
            lemma_chained(step_graph, x.input.last(), e, x.input);
            assert forall|j: int| 0 <= j < x.input.len() implies in_step_graph(
                step_graph,
                #[trigger] x.input[j],
            ) && token_stage(l, stage_of(step_graph, x.input[j])) by {
                lemma_chain_staged(step_graph, l, x.input, j);
            }
        },
        _ => {},
    }
}

/// The outputs of a batched request are those that its link `l` gives on the session `a`, before
/// the link is made.
// verus-lint: allow(no-new-open-spec): two numbers compared, which the record's builder shows of each row
pub open spec fn gives_as(a: Lineage, l: StepsToLink, g: OutputSteps) -> bool {
    a.output_steps_of(l) == (g.first as nat, g.count as nat)
}

/// The number of the last step of a batched request that runs steps.
proof fn lemma_chain_last(bt: Batch, s: int)
    requires
        bt.wf(),
        0 <= s < bt.requests@.len() && bt.requests@[s].count > 0,
    ensures
        bt.den()[s].chain.len() > 0 && bt.den()[s].chain.last() == StepId(
            (bt.requests@[s].first + bt.requests@[s].count - 1) as nat,
        ),
{
    reveal(Batch::wf);
    reveal(BatchEntry::wf);
    reveal(BatchedRequest::wf);
    bt.lemma_batch();
    let r = bt.requests@[s];
    assert(r.wf());
    r.lemma_den();
    assert(r.den().chain[r.den().chain.len() - r.den().count + (r.count - 1)] == StepId(
        (r.first + (r.count - 1)) as nat,
    ));
}

/// **`ends_staged` of a record of tokens that was just linked.** Linking `links` to the session `a`
/// gave `b` and the tokens `o`; `at` says which link each batched request with a chain comes from.
/// The outputs of a batched request are those that its link was found to give before it was made
/// (`Lineage::outputs`).
pub proof fn lemma_batch_ends(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    l: LinksV,
    bt: Batch,
    at: spec_fn(int) -> int,
)
    requires
        b.inv(),
        bt.wf(),
        linked_in_turn(a, links, b, o),
        links_of(a.schema(), l) && links_of(b.schema(), l),
        forall|s: int|
            0 <= s < bt.requests@.len() && (#[trigger] bt.den()[s]).chain.len() > 0 ==> {
                let i = at(s);
                &&& 0 <= i < links.len()
                &&& b.fact(o@[i].last()) matches Some(f) && f.step is Some && f.chain
                    == bt.den()[s].chain
                &&& shape_ok(a.schema(), links[i]) && a.live_ok(links[i]) && gives_as(
                    a,
                    links[i],
                    bt.requests@[s].gives,
                ) && bt.requests@[s].count == new_steps(a.schema(), links[i])
            },
    ensures
        ends_staged(b.step_graph(), l, SubmittedAs::Tokens(bt)),
{
    reveal(ends_staged);
    assert forall|s: int|
        0 <= s < bt.requests@.len() && (#[trigger] bt.den()[s]).chain.len() > 0 implies {
        let x = bt.den()[s].chain.last();
        in_step_graph(b.step_graph(), x) && rule_stage(l, stage_of(b.step_graph(), x))
    } by {
        let i = at(s);
        let t = o@[i].last();
        b.lemma_chain_parents(t);
        b.lemma_step_of_rule(t, l);
    }
    assert forall|s: int, j: int| #[trigger] gives(bt, s, j) implies in_step_graph(
        b.step_graph(),
        output_step(bt, s, j),
    ) && output_stage(l, stage_of(b.step_graph(), output_step(bt, s, j))) by {
        lemma_output_runs(bt, s, j);
        assert(bt.den()[s].chain.len() > 0);
        let (i, r) = (at(s), bt.requests@[s]);
        r.lemma_gives();
        b.lemma_chain_parents(o@[i].last());
        lemma_row_outputs(a, links, b, o, l, i);
        // The steps of the batched request have consecutive numbers, and its chain ends with the
        // last of them.
        lemma_chain_last(bt, s);
        assert(output_step(bt, s, j).0 == (b.fact(o@[i].last())->0.step->0).0 - (r.count - 1) + (
        r.emit_first() + j));
    }
}

} // verus!
