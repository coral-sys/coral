//! **A row that gave no token spoils its own logits and token alone**, said of the graph: the nodes
//! of a set that nothing else reads, and that each reads at its own step (`read_alone`), may hold
//! no numbers at some steps, and the values outside them stay closed under taking inputs
//! (`lemma_lost_closed`). Both the session and the deployment's check read it.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use vstd::prelude::*;

verus! {

/// The values at nodes of the graph that are not in `lost`.
pub closed spec fn kept_values(g: EvaluationContext, lost: ISet<ValueId>) -> ISet<ValueId> {
    ISet::new(|v: ValueId| g.operator_graph.nodes.contains_key(v.node) && !lost.contains(v))
}

/// A window of the reader's own step alone.
pub closed spec fn own_step(w: DepWindow) -> bool {
    w.lo == 0 && w.hi == Some(1nat) && w.pick is Each
}

/// Each reader of a node of `last` among the inputs of node `n` makes `n` one of `last`, and reads
/// at its own step.
#[verifier::opaque]
pub open spec fn readers_inside(
    g: IMap<GraphNodeId, GraphNode>,
    last: Seq<GraphNodeId>,
    n: GraphNodeId,
) -> bool {
    forall|k: int|
        #![trigger g[n].inputs[k]]
        0 <= k < g[n].inputs.len() ==> g.contains_key(g[n].inputs[k].source) && (last.contains(
            g[n].inputs[k].source,
        ) ==> last.contains(n) && own_step(g[n].inputs[k].window))
}

/// **Nothing but the nodes of `last` reads one of them, and each at its own step**; and each input
/// names a node of the graph.
#[verifier::opaque]
pub open spec fn read_alone(g: IMap<GraphNodeId, GraphNode>, last: Seq<GraphNodeId>) -> bool {
    forall|n: GraphNodeId| #[trigger] g.contains_key(n) ==> readers_inside(g, last, n)
}

/// The values at nodes of `last` at the steps of `steps`.
pub closed spec fn lost_at(last: Seq<GraphNodeId>, steps: ISet<StepId>) -> ISet<ValueId> {
    ISet::new(|v: ValueId| last.contains(v.node) && steps.contains(v.step))
}

/// A window of the reader's own step takes that step alone.
pub proof fn lemma_own_window(d: StepGraph, s: StepId, w: DepWindow)
    requires
        own_step(w),
    ensures
        window_steps(d, s, w) =~= seq![s],
{
    assert(window_top(d, s, w) == 1);
    assert(ancestor(d, s, w.edge, 0) == Some(s));
}

/// **The values of the graph outside those at nodes of `last` at the steps of `steps` are closed
/// under taking inputs**, for any set of steps: the nodes of `last` are read by none but each
/// other, at their own step, and each input names a node of the graph.
pub proof fn lemma_lost_closed(w: EvaluationContext, last: Seq<GraphNodeId>, steps: ISet<StepId>)
    requires
        read_alone(w.operator_graph.nodes, last),
    ensures
        ancestor_closed(w, kept_values(w, lost_at(last, steps))),
{
    reveal(read_alone);
    reveal(readers_inside);
    let (g, d, kept) = (w.operator_graph, w.step_graph, kept_values(w, lost_at(last, steps)));
    assert forall|x: ValueId, i: int, j: int|
        kept.contains(x) && 0 <= i < input_ids(g, d, x).len() && 0 <= j < input_ids(
            g,
            d,
            x,
        )[i].len() implies kept.contains(#[trigger] input_ids(g, d, x)[i][j]) by {
        let inp = g.nodes[x.node].inputs[i];
        let y = input_ids(g, d, x)[i][j];
        assert(y == (ValueId { step: window_steps(d, x.step, inp.window)[j], node: inp.source }));
        assert(readers_inside(g.nodes, last, x.node));
        assert(g.nodes.contains_key(inp.source));
        if last.contains(inp.source) {
            assert(last.contains(x.node) && own_step(inp.window));
            lemma_own_window(d, x.step, inp.window);
            assert(y.step == x.step);
        }
    }
}

} // verus!
