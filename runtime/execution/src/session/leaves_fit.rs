//! **A rule's value at a leaf has the leaf's length** (`lemma_leaf_value_fits`), at every step and
//! for every admitted request: the rule gives the shape of its values (`StepRule::leaf_shape`), and
//! the session compared it with the graph once, when it opened (`leaves_fit`). This is not about a
//! run, so it holds before the first record and also after a failed one.
//!
//! It does not say that a run took such a value in, that the value is the right one, or that a
//! device holds it. Another check covers the number format in which a plan stores the leaf: at
//! startup every client leaf's entry fact is one integer word that its format decodes
//! (`staged_facts::opened::open_plan`), and the record check compares the decoded words with the
//! values.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use super::opened::{leaf_shapes, leaves_fit};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpList;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::request_map::{rule_place, rule_request};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{ReqSpec, Served, steps_before_on_edges, leaf_value};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::StepRule;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::ValueId;
use vstd::prelude::*;

verus! {

/// **The rule's value of leaf `id`, for request `q`, has as many elements as the leaf.**
/// `token_shape`: the form of a request's input tokens, which verified startup also checked.
pub proof fn lemma_leaf_value_fits<O: OpList, R: StepRule<O>>(
    w: Served,
    rule: R,
    token_shape: Seq<nat>,
    q: ReqSpec,
    id: ValueId,
)
    requires
        leaves_fit(w.d, R::links(rule.words()), leaf_shapes::<O, R>(rule, token_shape)),
        R::links(rule.words()).names(id.node),
        id.node != R::links(rule.words()).input_node,
        rule.admits_ok(q.input),
    ensures
        leaf_value(
            w,
            R::links(rule.words()),
            rule_place::<O, R>(rule),
            rule_request::<O, R>(rule),
            q,
            id.step,
            id.node,
        ).meaning(w.sem.codecs) matches Some(t) && t.len() == (optimized_graph(w.d).lens)(id),
{
    reveal(leaves_fit);
    rule.lemma_leaf_named(
        q.input,
        q.resolved_seed,
        steps_before_on_edges(optimized_graph(w.d), w.r.step_graph, id.step),
        id.node,
    );
}

} // verus!
