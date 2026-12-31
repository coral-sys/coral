//! Where a decode rule meets the graph, in the core's terms: the edges its steps follow one another
//! on, the node its outputs are read from, and the leaves its steps take in.
use crate::serving::aux_inputs::GhostAuxiliaryInputKind;
#[cfg(verus_keep_ghost)]
use crate::serving::aux_inputs::aux_input_edge;
#[cfg(verus_keep_ghost)]
use crate::optimization::preservation::is_cur;
#[cfg(verus_keep_ghost)]
use crate::model::graph::{OperatorGraph, Input, looks_back, stage_looks_back};
use crate::model::graph::{EdgeId, GraphNodeId, StageId};
use vstd::prelude::*;

verus! {

/// `FeedLink` in the core's terms.
pub ghost struct DeviceFeedLink {
    /// The edge.
    pub edge: EdgeId,
    /// The node that joins the two tokens.
    pub join: GraphNodeId,
    /// The node read at the step before.
    pub from: GraphNodeId,
}

/// What the value of a leaf depends on. It decides which requests may share a step that has it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LeafDependence {
    /// The step's place on its chains alone, such as a position: the same for every request that
    /// shares the step.
    ByPlace,
    /// The request, such as a sampling setting. It reaches nothing that a later step reads except
    /// the output itself, so two requests may share a step and differ in it.
    ByRequestLocal,
}

/// `Links` in the core's terms.
pub ghost struct LinksV {
    /// The edge between invocations.
    pub across: EdgeId,
    /// The edge inside an invocation.
    pub within: EdgeId,
    /// The edges on which a step keeps its predecessor's parent.
    pub kept: Seq<EdgeId>,
    /// The edge between input steps.
    pub input_edge: EdgeId,
    /// The leaf that takes in input tokens.
    pub input_node: GraphNodeId,
    /// The first output step takes in the last input token.
    pub input_first: bool,
    /// The stage of an input step before the first output step.
    pub input_stage: StageId,
    /// The stage of the first output step.
    pub first_stage: StageId,
    /// The stage of a step that goes on from an output.
    pub stage: StageId,
    /// Such a step takes the output in at `input_node`.
    pub fed: bool,
    /// The edge over which a step may read the output in its place.
    pub feed: Option<DeviceFeedLink>,
    /// The output node.
    pub output: GraphNodeId,
    /// The other leaves, each with its mark.
    pub leaves: Seq<(GraphNodeId, LeafDependence)>,
    /// The edge to the load step.
    pub load_edge: EdgeId,
    /// The stage of the load step.
    pub load_stage: StageId,
    /// The kinds of auxiliary input that a request may have. A step that holds one is no step of an
    /// input token, and its leaf is none of `leaves`.
    pub aux_input_kinds: Seq<GhostAuxiliaryInputKind>,
}

impl LinksV {
    /// `n` is one of the leaves the rule gives a value.
    // verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
    #[verifier::opaque]
    pub open spec fn names(self, n: GraphNodeId) -> bool {
        exists|k: int| 0 <= k < self.leaves.len() && (#[trigger] self.leaves[k]).0 == n
    }

    /// `n` is one of them, with mark `m`.
    // verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
    pub open spec fn marks(self, n: GraphNodeId, m: LeafDependence) -> bool {
        self.leaves.contains((n, m))
    }
}

/// No window on an earlier step reads a member of `t`, except those that read the output before.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn no_lookback_reads(g: OperatorGraph, l: LinksV, t: ISet<GraphNodeId>) -> bool {
    forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() && looks_back(
            g.nodes[n].inputs[i],
        ) && t.contains(g.nodes[n].inputs[i].source) ==> reads_parent(g.nodes[n].inputs[i], l)
            || reads_feed(g.nodes[n].inputs[i], l)
}

/// `t` holds every leaf marked `ByRequestLocal` and everything a step computes from a member at
/// that same step.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn closed_over_request_local(
    g: OperatorGraph,
    l: LinksV,
    t: ISet<GraphNodeId>,
) -> bool {
    &&& forall|k: int|
        0 <= k < l.leaves.len() && (#[trigger] l.leaves[k]).1 is ByRequestLocal ==> t.contains(
            l.leaves[k].0,
        )
    &&& forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
            && g.nodes[n].inputs[i].window.lo == 0 && t.contains(g.nodes[n].inputs[i].source)
            ==> t.contains(n)
}

/// The input reads the output of the step before over the feed edge. A step without a parent there
/// reads nothing by it.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn reads_feed(i: Input, l: LinksV) -> bool {
    l.feed matches Some(f) && i.source == f.from && f.edge == i.window.edge && i.window.lo == 1
        && i.window.hi == Some(2nat) && i.window.pick is Each
}

/// **Under a rule with a feed edge, no node takes its token from the input leaf alone.** Each node
/// that reads the leaf has two inputs: the leaf at its own step, then the rule's output at the step
/// before, over the feed edge. A step that took its token on the device has no token of the request
/// in the leaf, and nothing else in the claim says what stands there. That the operator of such a
/// node looks at the output, if it is given one, is said by that operator and not here.
#[verifier::opaque]
pub open spec fn leaf_read_with_output(g: OperatorGraph, l: LinksV) -> bool {
    l.feed matches Some(f) ==> f.from == l.output && forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() && g.nodes[n].inputs[i].source
            == l.input_node ==> {
            &&& g.nodes[n].inputs.len() == 2
            &&& g.nodes[n].inputs[0].source == l.input_node && is_cur(g.nodes[n].inputs[0].window)
            &&& reads_feed(g.nodes[n].inputs[1], l)
        }
}

/// The input reads the output of the step before and of no other, on the edge between invocations
/// or on the one inside an invocation.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn reads_parent(i: Input, l: LinksV) -> bool {
    &&& i.source == l.output && (i.window.edge == l.across || i.window.edge == l.within)
    &&& i.window.lo == 1 && i.window.hi == Some(2nat) && i.window.pick is Each
}

/// A step that takes in an input token may look back along edge `e`: the edge between input steps,
/// the load step's, the feed edge, one that the graph pads, or the edge of a kind of value.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn input_token_edge(g: OperatorGraph, l: LinksV, e: EdgeId) -> bool {
    e == l.input_edge || e == l.load_edge || g.padding.padded.contains_key(e) || (
    l.feed matches Some(f) && f.edge == e) || aux_input_edge(l, e)
}

/// **A step that takes in an input token looks back over those edges alone.** Such a step is an
/// input step, the first output step if it takes the last input token in, or a step that goes on
/// from a token that it takes in. On another edge of the rule a step of a prompt may have a parent,
/// and which one depends on how the prompt was cut into invocations: a value that was read over it
/// would hang on that cut, and not on the request alone.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
#[verifier::opaque]
pub open spec fn input_token_look_back_confined(g: OperatorGraph, l: LinksV) -> bool {
    forall|st: StageId, e: EdgeId|
        (st == l.input_stage || l.input_first && st == l.first_stage || l.fed && st == l.stage)
            && #[trigger] stage_looks_back(g, st, e) ==> input_token_edge(g, l, e)
}

/// The output node is an operator's, no input from outside and no weight.
// verus-lint: allow(no-new-open-spec): what a decode rule's place in the graph means; the check and the rules read it as stated
pub open spec fn output_computed(g: OperatorGraph, l: LinksV) -> bool {
    let op = g.nodes[l.output].op;
    g.nodes.contains_key(l.output) && g.kinds.contains_key(op) && !(g.kinds[op] is ClientInput)
        && !(g.kinds[op] is Weight)
}

} // verus!
