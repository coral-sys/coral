//! **Who may read the input leaf where a step takes its token on the device.** Such a step has no
//! token of its request in the leaf, and the claim does not say what stands there. So `graph_fits`
//! asks that each node which reads the leaf reads the output of the step before beside it
//! (`leaf_read_with_output`). Here is a model whose embedding reads the leaf alone, which is
//! refused, and one that joins the two tokens first, which passes.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::optimized_graph;
use coral_spec::execution::plan_verifier::Deployment;
use coral_spec::model::graph::{DepWindow, EdgeId, OperatorGraph, GraphNode, GraphNodeId, Input, OpId};
use coral_spec::optimization::rewrite::Pick;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::links::leaf_read_with_output;
use coral_spec::serving::links::{DeviceFeedLink, LinksV};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::graph_fits;
use vstd::prelude::*;

verus! {

/// Node `n`.
pub open spec fn node(n: nat) -> GraphNodeId {
    GraphNodeId { base: n, sub: 0 }
}

/// The input leaf.
pub open spec fn leaf() -> GraphNodeId {
    node(0)
}

/// The node that takes the token in.
pub open spec fn takes() -> GraphNodeId {
    node(1)
}

/// The output, computed from it.
pub open spec fn output() -> GraphNodeId {
    node(2)
}

/// The edge over which a step reads the output of the step before.
pub open spec fn feed_edge() -> EdgeId {
    EdgeId(3)
}

/// Node `n` at the reader's own step.
pub open spec fn now(n: GraphNodeId) -> Input {
    Input { source: n, window: DepWindow { edge: EdgeId(0), lo: 0, hi: Some(1), pick: Pick::Each } }
}

/// The output of the step before.
pub open spec fn before() -> Input {
    Input {
        source: output(),
        window: DepWindow { edge: feed_edge(), lo: 1, hi: Some(2), pick: Pick::Each },
    }
}

/// The three nodes in graph `g`, where the one that takes the token in reads `ins`.
pub open spec fn model(g: OperatorGraph, ins: Seq<Input>) -> OperatorGraph {
    OperatorGraph {
        nodes: IMap::new(
            |n: GraphNodeId| n == leaf() || n == takes() || n == output(),
            |n: GraphNodeId|
                if n == leaf() {
                    GraphNode { op: OpId(0), inputs: seq![] }
                } else if n == takes() {
                    GraphNode { op: OpId(1), inputs: ins }
                } else {
                    GraphNode { op: OpId(2), inputs: seq![now(takes())] }
                },
        ),
        ..g
    }
}

/// A rule whose steps may take their token on the device.
pub open spec fn rule(l: LinksV) -> LinksV {
    LinksV {
        input_node: leaf(),
        output: output(),
        fed: true,
        feed: Some(DeviceFeedLink { edge: feed_edge(), join: takes(), from: output() }),
        ..l
    }
}

/// Control: **the embedding reads the leaf alone.** A step that took its token on the device then
/// computes from whatever stands in the leaf, and no word of the claim would name that. No
/// deployment that runs this graph fits, whatever else is true of it.
pub proof fn control_embedding_reads_the_leaf_alone(d: Deployment, g: OperatorGraph, l: LinksV)
    requires
        optimized_graph(d) == model(g, seq![now(leaf())]),
    ensures
        !leaf_read_with_output(optimized_graph(d), rule(l)),
        !graph_fits(d, rule(l)),
{
    let x = model(g, seq![now(leaf())]);
    assert(x.nodes.contains_key(takes()) && x.nodes[takes()].inputs[0].source == leaf());
    reveal(leaf_read_with_output);
}

/// Control: **the two tokens in the other order**, so an operator that takes its second input when
/// it is given one would take the leaf.
pub proof fn control_leaf_after_the_output(g: OperatorGraph, l: LinksV)
    ensures
        !leaf_read_with_output(model(g, seq![before(), now(leaf())]), rule(l)),
{
    let x = model(g, seq![before(), now(leaf())]);
    assert(x.nodes.contains_key(takes()) && x.nodes[takes()].inputs[1].source == leaf());
    reveal(leaf_read_with_output);
}

/// **A model that joins the two tokens passes**, and so does the first one under a rule by which
/// the host feeds each step.
pub proof fn honest_models_pass(g: OperatorGraph, l: LinksV)
    ensures
        leaf_read_with_output(model(g, seq![now(leaf()), before()]), rule(l)),
        leaf_read_with_output(model(g, seq![now(leaf())]), LinksV { feed: None, ..rule(l) }),
{
    reveal(leaf_read_with_output);
}

} // verus!
