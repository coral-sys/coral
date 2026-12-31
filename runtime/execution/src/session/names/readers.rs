//! **A plan that reads the pages and writes nowhere in them runs only steps that no request reads
//! there** (`readers_serve`), decided once when the session opens.
//!
//! From the graph: under a rule that goes on from the whole input beside the step before, as the
//! rounds of a block do, a step that stands before another on the input edge is a step of the input
//! (`lemma_older_input`). A plan that does not serve the input stage samples each of its batch
//! tokens, so each step that its records run is an output step (`lemma_reader_steps`). So what a
//! later record reads in the pages was computed by a record whose plan leaves its rows.
//!
//! Beside such a plan no plan copies: a copy names a request's text up to its last step, and
//! nothing says here that this one is a step of the input.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::every_plan::PlanRefused;
use super::served::{check_rounds_apart, StageRefused, UseFault};
#[cfg(verus_keep_ghost)]
use super::served::{batch_staged, in_step_graph, rounds_apart, rows_fit, serves_at, stage_of};
#[cfg(verus_keep_ghost)]
use super::staged::{chained, lemma_chain_staged};
#[cfg(verus_keep_ghost)]
use super::*;
use crate::session::opened_plans::pages::reads_pages_at;
use crate::session::opened_plans::{OpenedPlans, PlanOpened};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{lemma_steps_all_give, steps_all_give};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    lemma_follow_prefix, lemma_step_graph_links, links_of, schema_links, steps_follow,
};
use coral_runtime_session_tables::lineage::Lineage;
#[cfg(verus_keep_ghost)]
use super::staged::ends_staged;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OperatorGraph;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::plugin::links::Links;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{
    fed_one_edge, input_edge_apart, links_ok, load_edge_apart, weights_loaded,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{kept_named::reads_pages, only_reads_pages::only_reads_pages};
use coral_plan_dataflow::only_reads_pages::decide_only_reads_pages;
#[cfg(verus_keep_ghost)]
use coral_plan_units::window_stages::{may_follow, output_stage, rule_stage, token_stage};
use coral_plan_units::key_plans::KeyForms;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::aux_inputs::aux_input_edge;
use coral_spec::serving::links::LinksV;
use vstd::prelude::*;

verus! {

/// Plan `p` reads the pages and writes nowhere in them. What it states at its exit of the values
/// there is what earlier records left.
// verus-lint: allow(no-new-open-spec): two opaque facts of the plans
pub open spec fn only_reads(d: DeploymentData, p: int) -> bool {
    reads_pages(d, p) && only_reads_pages(d, p)
}

/// **Beside a plan that only reads the pages** the rule's rounds go on beside the input
/// (`rounds_apart`), and no plan copies; and that plan runs no step of the input.
#[verifier::opaque]
pub open spec fn readers_serve<U>(
    d: DeploymentData,
    ps: Seq<PlanOpened<U>>,
    f: KeyForms,
    l: LinksV,
) -> bool {
    forall|p: int|
        0 <= p < d.plans@.len() && #[trigger] only_reads(d, p) ==> {
            &&& rounds_apart(l) && p < f.plans@.len() && !serves_at(
                f.plans@[p].stages@,
                l.input_stage,
                Use::BatchToken,
            )
            &&& forall|q: int|
                0 <= q < ps.len() ==> !((#[trigger] ps[q]).spec_plan_invocation_kind() is Copies)
        }
}

/// Whether some opened plan copies.
fn check_none_copies<U>(o: &OpenedPlans<U>, n: usize) -> (r: bool)
    requires
        n == o.spec_plans().len(),
    ensures
        r ==> forall|q: int|
            0 <= q < n ==> !((#[trigger] o.spec_plans()[q]).spec_plan_invocation_kind() is Copies),
{
    let mut q: usize = 0;
    while q < n
        invariant
            q <= n == o.spec_plans().len(),
            forall|x: int|
                0 <= x < q ==> !((
                #[trigger] o.spec_plans()[x]).spec_plan_invocation_kind() is Copies),
        decreases n - q,
    {
        if matches!(o.plan(q).plan_invocation_kind(), InvocationKind::Copies) {
            return false;
        }
        q += 1;
    }
    true
}

/// Decides `readers_serve`. Refused: the first plan that only reads the pages and may run a step
/// that another record reads there, or that names a buffer to write which it does not have.
pub fn check_readers<U>(d: &DeploymentData, o: &OpenedPlans<U>, f: &KeyForms, l: &Links) -> (r:
    Result<(), PlanRefused>)
    requires
        d.plans@.len() == o.spec_plans().len(),
    ensures
        r is Ok ==> readers_serve(*d, o.spec_plans(), *f, l@),
{
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len() == o.spec_plans().len(),
            forall|x: int|
                0 <= x < p && #[trigger] only_reads(*d, x) ==> {
                    &&& rounds_apart(l@) && x < f.plans@.len() && !serves_at(
                        f.plans@[x].stages@,
                        l@.input_stage,
                        Use::BatchToken,
                    )
                    &&& forall|q: int|
                        0 <= q < o.spec_plans().len() ==> !((
                        #[trigger] o.spec_plans()[q]).spec_plan_invocation_kind() is Copies)
                },
        decreases d.plans@.len() - p,
    {
        let only = if reads_pages_at(d, p) {
            decide_only_reads_pages(d, p)
        } else {
            Some(false)
        };
        if !matches!(only, Some(false)) {
            let runs_input = p >= f.plans.len() || l.input_stage >= f.plans[p].stages.len() as u64
                || f.plans[p].stages[l.input_stage as usize].batch_token;
            let copies = !check_none_copies(o, d.plans.len());
            if only.is_none() || runs_input || copies || !check_rounds_apart(l) {
                return Err(
                    PlanRefused {
                        plan: p,
                        why: StageRefused { stage: l.input_stage, why: UseFault::Reader },
                    },
                );
            }
        }
        p += 1;
    }
    proof {
        reveal(readers_serve);
    }
    Ok(())
}

/// **Each step that a record of such a plan runs is an output step.**
pub proof fn lemma_reader_steps(
    step_graph: StepGraph,
    l: LinksV,
    bt: Batch,
    p: Seq<StageUses>,
    s: int,
    j: int,
)
    requires
        batch_staged(step_graph, l, bt) && bt.wf(),
        rows_fit(p, l, SubmittedAs::Tokens(bt)) && !serves_at(p, l.input_stage, Use::BatchToken),
        0 <= s < bt.den().len(),
        bt.den()[s].chain.len() - bt.den()[s].count <= j < bt.den()[s].chain.len(),
    ensures
        in_step_graph(step_graph, bt.den()[s].chain[j]),
        output_stage(l, stage_of(step_graph, bt.den()[s].chain[j])),
{
    let b = bt.den();
    bt.lemma_batch();
    assert(b[s].wf());
    reveal(BatchedRequest::wf);
    let i = j - (b[s].chain.len() - b[s].count);
    lemma_steps_all_give(bt, s);
    assert(gives(bt, s, i));
    lemma_output_runs(bt, s, i);
    assert(b[s].chain[b[s].chain.len() - b[s].count + i] == StepId((b[s].first + i) as nat));
    assert(b[s].chain[j] == output_step(bt, s, i));
    reveal(batch_staged);
}

/// **A step that stands before another on the input edge is a step of the input**, under a rule
/// that goes on from the whole input.
pub(super) proof fn lemma_older_input(step_graph: StepGraph, l: LinksV, c: Seq<StepId>, j: int)
    requires
        steps_follow(step_graph, l),
        chained(step_graph, l.input_edge, c),
        !l.input_first && input_edge_apart(l) && fed_one_edge(l) && l.feed is None,
        l.input_edge != l.load_edge && !aux_input_edge(l, l.input_edge),
        0 <= j < c.len() - 1,
        in_step_graph(step_graph, c.last()) && rule_stage(l, stage_of(step_graph, c.last())),
    ensures
        in_step_graph(step_graph, c[j]),
        stage_of(step_graph, c[j]) == l.input_stage,
{
    lemma_chain_staged(step_graph, l, c, j);
    lemma_chain_staged(step_graph, l, c, j + 1);
    reveal(steps_follow);
    reveal(may_follow);
    assert(parent(step_graph, c[j + 1], l.input_edge) == Some(c[j]));
}

/// **What the run's step graph is for the names of any record of it**: its steps follow the rule's
/// links `l`, and the load step stands at its beginning.
#[verifier::opaque]
pub open spec fn graph_of_rule(step_graph: StepGraph, g: StepSchema, l: LinksV) -> bool {
    &&& steps_follow(step_graph, l) && links_of(g, l) && load_edge_apart(l) && input_edge(g)
        == Some(l.input_edge)
    &&& in_step_graph(step_graph, StepId(0)) && stage_of(step_graph, StepId(0)) == l.load_stage
    &&& !aux_input_edge(l, l.input_edge) && !aux_input_edge(l, l.across)
}

/// It is, for a run whose steps are the first ones of the session's lineage.
pub proof fn lemma_graph_of_rule(
    steps: &Lineage,
    g: OperatorGraph,
    step_graph: StepGraph,
    l: LinksV,
)
    requires
        steps.inv() && step_graph.steps.is_prefix_of(steps.step_graph().steps)
            && step_graph.steps.len() >= 1,
        links_of(steps.schema(), l) && links_ok(g, l),
    ensures
        graph_of_rule(step_graph, steps.schema(), l),
{
    steps.lemma_schema();
    super::edges::lemma_session_edges(steps.schema(), l);
    steps.lemma_steps_follow(l);
    lemma_follow_prefix(step_graph, steps.step_graph(), l);
    steps.lemma_load(StepId(0));
    assert(step_graph.steps[0] == steps.step_graph().steps[0]);
    lemma_step_graph_links(l);
    assert(stage_of(step_graph, StepId(0)) == l.load_stage) by {
        reveal(schema_links);
        reveal(links_of);
    }
    assert(load_edge_apart(l)) by {
        reveal(links_ok);
        reveal(weights_loaded);
    }
    super::staged::lemma_rule_edges(g, l);
    reveal(graph_of_rule);
}

/// **The step at position `y` of batched request `s` of a record of tokens, by its name**: where
/// the record's plan serves no batch token of the input stage and the record runs that step, it is
/// of an output stage; where the record runs a later step of the request, it is of the input stage.
pub proof fn lemma_named_stage(
    on: (StepGraph, StepSchema, LinksV),
    sub: SubmittedInvocation,
    q: int,
    bt: Batch,
    prev: Seq<StepId>,
    p: Seq<StageUses>,
    at: (int, int),
)
    requires
        graph_of_rule(on.0, on.1, on.2),
        named_as(sub, q, SubmittedAs::Tokens(bt), prev) && batched_requests_in_step_graph(
            on.0,
            on.1,
            SubmittedAs::Tokens(bt),
        ),
        ends_staged(on.0, on.2, SubmittedAs::Tokens(bt)) && rows_run(SubmittedAs::Tokens(bt)),
        rows_fit(p, on.2, SubmittedAs::Tokens(bt)),
        0 <= at.0 < bt.den().len() && 0 <= at.1 < bt.den()[at.0].chain.len(),
    ensures
        ({
            let (key, r) = (ItemKey { group: at.0, index: at.1 }, bt.den()[at.0]);
            let st = stage_of(on.0, sub.names[key]);
            &&& sub.names.contains_key(key) && sub.names[key] == r.chain[at.1]
            &&& r.chain.len() - r.count <= at.1 && !serves_at(p, on.2.input_stage, Use::BatchToken)
                ==> output_stage(on.2, st)
            &&& at.1 < r.chain.len() - r.count && !on.2.input_first ==> st == on.2.input_stage
        }),
{
    let ((d, g, l), kind, (s, y)) = (on, SubmittedAs::Tokens(bt), at);
    let c = bt.den()[s].chain;
    lemma_named_lines(sub, q, kind, prev);
    lemma_tokens_named(sub, q, bt, prev);
    bt.lemma_batch();
    assert(bt.den()[s].wf());
    lemma_position_names_step(bt.den(), StepId(0), s, y);
    lemma_rows_named(sub.names, bt.den(), ItemKey { group: s, index: y });
    reveal(graph_of_rule);
    super::staged::lemma_batched_requests_staged(d, g, l, kind);
    if c.len() - bt.den()[s].count <= y && !serves_at(p, l.input_stage, Use::BatchToken) {
        lemma_reader_steps(d, l, bt, p, s, y);
    }
    if y < c.len() - bt.den()[s].count && !l.input_first {
        reveal(rows_run);
        lemma_batched_requests_lines(d, g, kind);
        coral_runtime_session_tables::lineage::lemma_chained(d, c.last(), l.input_edge, c);
        assert(in_step_graph(d, c.last()) && rule_stage(l, stage_of(d, c.last()))) by {
            reveal(ends_staged);
        }
        reveal(links_of);
        lemma_older_input(d, l, c, y);
    }
}

/// Control: a plan that only reads the pages and serves the input stage's batch tokens is refused.
proof fn control_reader_of_the_input<U>(
    d: DeploymentData,
    ps: Seq<PlanOpened<U>>,
    f: KeyForms,
    l: LinksV,
    p: int,
)
    requires
        0 <= p < d.plans@.len() && only_reads(d, p),
        p < f.plans@.len() && serves_at(f.plans@[p].stages@, l.input_stage, Use::BatchToken),
    ensures
        !readers_serve(d, ps, f, l),
{
    reveal(readers_serve);
}

} // verus!
