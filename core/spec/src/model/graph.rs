//! Dataflow graphs and the rewrites that the core knows.
//!
//! The reference model graph and the optimized graph that the plans compute have one type,
//! `OperatorGraph`. A value is one evaluation of one graph node in one step:
//! `ValueId { step, node }`. Steps form an append-only `StepGraph`; a node input reaches across
//! steps with a `DepWindow` (an ancestor-distance range along one parent edge). The optimized graph
//! is derived, never hand-written: `derive(g1, cert)`.
//!
//! Why the types are as they are:
//! - Spec maps are vstd `IMap` (possibly infinite) and sets are `ISet`. vstd's finite `Map` needs a
//!   finiteness proof at every construction, which buys nothing in spec code. Ordered lists are
//!   `Seq`.
//! - `GraphNodeId { base, sub }`: reference-graph nodes have `sub == 0`. `derive` keeps every
//!   reference-graph node id as the optimized-graph node that holds that node's full value (so the
//!   image of `n` is `n` itself), and gives the nodes a rewrite adds (partition parts, slices,
//!   replica copies, law-internal nodes) the same `base` and a `sub >= 1`.
//! - A layer whose stages compute it in different forms (latent attention in prefill and in decode)
//!   is one optimized-graph node for all of them: a later layer reads one node, whichever stage
//!   gave the value. The contract of the kernel states the form that a stage uses.
//!   `OperatorGraph::stages` selects which nodes a step of each stage instantiates.
use vstd::prelude::*;
use crate::optimization::rewrite::{PartitionAxis, Pick};

verus! {

// ---------------------------------------------------------------- Identifiers (typed newtypes)
/// A graph node: `base` is its reference-graph node, `sub` is 0 for that node and `>= 1` for a node
/// a rewrite added.
pub struct GraphNodeId {
    /// The reference-graph node this node belongs to.
    pub base: nat,
    /// 0 for the reference-graph node itself; `>= 1` for a node a rewrite added at that base.
    pub sub: nat,
}

/// A step: its index in the step graph's `steps`.
pub struct StepId(pub nat);

/// A stage (for example prefill or decode); it selects which nodes a step instantiates.
pub struct StageId(pub nat);

/// A kind of parent link between steps (for example the previous position).
pub struct EdgeId(pub nat);

/// An operator, interpreted by the external policy.
pub struct OpId(pub nat);

/// An entry of the external law environment.
pub struct LawId(pub nat);

/// One evaluation of one graph node in one step. No token, slice or occurrence field: two runs of
/// the same token prefix are two steps, and a slice of a value is a coordinate of it, never a key.
pub struct ValueId {
    /// The step that evaluates the node.
    pub step: StepId,
    /// The node evaluated.
    pub node: GraphNodeId,
}

/// The reference-graph node id `n` stands for (sub 0). The image of a reference-graph node in the
/// optimized graph is the same id.
pub open spec fn base_id(n: GraphNodeId) -> GraphNodeId {
    GraphNodeId { base: n.base, sub: 0 }
}

// ---------------------------------------------------------------- Graph
/// The operator kinds the core distinguishes. Leaves compute nothing: a value comes from the client
/// or is a weight. Discrete operators (router, sampler, acceptance, unmasking) may never be
/// replicated; everything else is continuous.
pub enum OpKind {
    /// A leaf whose value arrives from the client (for example token ids).
    ClientInput,
    /// A leaf whose value is a model weight loaded at startup.
    Weight,
    /// A computed operator that may be replicated or partitioned.
    Continuous,
    /// A computed operator that may not be replicated (router, sampler, acceptance, unmasking).
    Discrete,
}

/// The cross-step reach of one input: the ancestors of the consuming step along parent edge `edge`
/// at distances `lo <= d < hi` (`hi == None`: back to the root). `0..1` = the current step,
/// `1..2` = the previous step's recurrent or latent state, `0..None` = the causal prefix,
/// `0..Some(W)` = a sliding window of W steps.
///
/// With `Pick::Group` it also holds every step of the consuming step's own group, those after it
/// too (`window_steps`).
pub struct DepWindow {
    /// The parent edge the window walks back along.
    pub edge: EdgeId,
    /// The nearest ancestor distance included (0 is the consuming step itself).
    pub lo: nat,
    /// The first ancestor distance excluded; `None` reaches back to the root.
    pub hi: Option<nat>,
    /// Which steps of the chain the window holds.
    pub pick: Pick,
}

/// A window is well formed: one that holds the reader's group holds the reader, and blocks have at
/// least one step.
pub open spec fn window_wf(w: DepWindow) -> bool {
    match w.pick {
        Pick::Each => true,
        Pick::Group => w.lo == 0,
        Pick::Ends(k) => k >= 1,
    }
}

/// One input of a node: which node it reads and over which earlier steps.
pub struct Input {
    /// The node whose values are read.
    pub source: GraphNodeId,
    /// The steps whose values of `source` are read.
    pub window: DepWindow,
}

/// One node of the graph: its operator and its ordered inputs.
pub struct GraphNode {
    /// The operator the node applies.
    pub op: OpId,
    /// The operator's inputs, in argument order.
    pub inputs: Seq<Input>,
}

/// What a law returns for one node: the new nodes (all at the node's base) with a length rule per
/// internal node, or `None` if the law does not apply.
pub type LawResult = Option<(IMap<GraphNodeId, GraphNode>, IMap<GraphNodeId, LenRule>)>;

/// The externally supplied law environment. `apply(law, nodes, n)`: what a `ProvedLaw(law)` rewrite
/// replaces the reference graph node `n` with: the new nodes, all with `n`'s base, including `n`
/// itself holding the full value, or `None` if the law does not apply. A law may look at the whole
/// node map, but a law node reads only the replaced node's own inputs (same source and window) or
/// the law's own nodes (`law_shape_ok`). `apply` also returns a length rule for each internal node
/// (sub >= 1). `partition(op, axis, extent, parts)`: the operators of a partition, or `None`. A
/// partitioned op id is shape-specific: `partition_law_ok` speaks of every input tuple where
/// `exact(op, ..)` is defined, so one op id shared by two shapes makes every partition of it
/// unlawful. The core never matches on a law or op id; `law_env_ok` and `partition_law_ok` check
/// the environment against the policy.
pub struct LawEnv {
    /// What a `ProvedLaw` rewrite replaces a node with.
    pub apply: LawApply,
    /// The operators of a partition of an op.
    pub partition: PartitionFn,
}

/// The type of `LawEnv::apply`.
pub type LawApply = spec_fn(LawId, IMap<GraphNodeId, GraphNode>, GraphNodeId) -> LawResult;

/// The type of `LawEnv::partition`.
pub type PartitionFn = spec_fn(OpId, PartitionAxis, nat, Seq<ISet<nat>>) -> Option<PartitionOps>;

/// The length of a law's internal node `m` at step `t`:
/// `konst + coeff * lens(value of node of at step t)`, where `of` is the rewritten node itself or
/// the source of one of its inputs (first-order data that the plan verifier can print).
pub struct LenRule {
    /// The constant term of the length.
    pub konst: nat,
    /// The factor applied to the length of `of`'s value.
    pub coeff: nat,
    /// The node whose value's length the rule scales.
    pub of: GraphNodeId,
}

/// The operators of one partition of `op` along `axis` over `0..extent` into index sets `parts`:
/// the op computing each part (it depends on the index set, not only on the extent), the combine op
/// rebuilding the full value; per input index of `op`, the axis along which a part reads that input
/// sliced (`None`: it reads the whole input); per input, `None` for the whole input or the slice
/// ops (one per part, reindexing only) when it is read sliced; and, for an `Output`-split partition
/// only, the slice ops of the output (part k is slice k of the whole output). A slice node lives at
/// its SOURCE's base (sub = rewrite_sub_count + 1 + offset, where rewrite_sub_count is the copies
/// of a Replicate, the parts of a Partition, the nodes a ProvedLaw adds, 0 for Identity), reads the
/// source's full value at the current step (one input) and is shared by every consumer of the same
/// slice op (a tied weight is uploaded once); the consumer's part reads it with the reference
/// graph's window, so a weight's slice sits in the load step and an activation's in its serving
/// step. Chaining (consumer input i reading the producer's part k) requires
/// `producer.out_slices == consumer.in_slices[i]`, both Some; a partial-sum producer (`out_slices`
/// None: `Reduction` or `Expert`) is refused statically.
pub struct PartitionOps {
    /// The op computing each part, one per index set.
    pub parts: Seq<OpId>,
    /// The op that rebuilds the full value from the parts.
    pub combine: OpId,
    /// Per input of the op, the axis a part reads it sliced along, or `None` for the whole input.
    pub in_axes: Seq<Option<PartitionAxis>>,
    /// Per input of the op, the slice op of each part when it is read sliced, or `None`.
    pub in_slices: Seq<Option<Seq<OpId>>>,
    /// For an `Output` split, the slice op giving part k of the whole output; `None` otherwise.
    pub out_slices: Option<Seq<OpId>>,
}

/// A padded edge: along it a step's history is its history along `base`, and before the request's
/// first step it is padding, `steps` steps deep. `base` is the edge from a position to the position
/// before it. A graph whose chain is split over two edges (a block edge and an edge inside the
/// block) has no such edge and cannot pad until it declares one.
pub struct PadEdge {
    /// The edge from a position to the position before it, whose history the padded edge extends.
    pub base: EdgeId,
    /// How many padding steps precede the request's first step along this edge.
    pub steps: nat,
}

/// The padding the reference graph declares (the optimized graph inherits it). `pad` is the stage
/// of the padding steps: at such a step every value is the zero tensor of its length, by definition
/// (`model::eval::node_ok`), so a window that reaches before a request's first step reads zeros and
/// not fewer values (a causal convolution). Only a window on an edge of `padded` can reach a
/// padding step; a window on any other edge stays short at the start (attention).
pub struct PaddingSpec {
    /// The stage of the padding steps, or `None` when nothing is padded.
    pub pad: Option<StageId>,
    /// The edges along which a window may reach padding steps.
    pub padded: IMap<EdgeId, PadEdge>,
}

/// A typed SSA dataflow graph with the environments it is read against (the reference graph and the
/// optimized graph share this type).
pub struct OperatorGraph {
    /// The nodes, by id.
    pub nodes: IMap<GraphNodeId, GraphNode>,
    /// The operator environment's kinds (part of the reference graph; the optimized graph inherits
    /// it). The core distinguishes only the four `OpKind`s; what an op computes lives in the
    /// external policy (`eval.rs`).
    pub kinds: IMap<OpId, OpKind>,
    /// The law environment (part of the reference graph; the optimized graph inherits it).
    pub laws: LawEnv,
    /// The nodes a step of each stage instantiates.
    pub stages: IMap<StageId, ISet<GraphNodeId>>,
    /// The nodes a step of each stage emits.
    pub outputs: IMap<StageId, Seq<GraphNodeId>>,
    /// The element count of each value (part of the reference graph, never untrusted plan data; it
    /// may depend on the step, for example a growing prefix). In the reference graph it covers
    /// sub-0 nodes; `derive` computes the lengths of the nodes it adds.
    pub lens: spec_fn(ValueId) -> nat,
    /// The padding (part of the reference graph; the optimized graph inherits it).
    pub padding: PaddingSpec,
}

/// The kind of operator `op`, if the graph gives one.
pub open spec fn kind_of(g: OperatorGraph, op: OpId) -> Option<OpKind> {
    if g.kinds.contains_key(op) {
        Some(g.kinds[op])
    } else {
        None
    }
}

/// Dependencies inside a group of steps are acyclic: some rank strictly increases along every input
/// that can read the reader's own step or another of its group (`in_group`). With `step_graph_wf`,
/// no value then depends on itself: that is why the exact values are the only ones and why a
/// `clean` value is `Ok`.
pub open spec fn same_step_acyclic(g: OperatorGraph) -> bool {
    exists|rank: spec_fn(GraphNodeId) -> nat| #[trigger] ranked_by(g, rank)
}

/// Some input of `g` reads all of its step's group along edge `e`.
#[verifier::opaque]
pub open spec fn reads_group(g: OperatorGraph, e: EdgeId) -> bool {
    exists|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
            && g.nodes[n].inputs[i].window.pick is Group && g.nodes[n].inputs[i].window.edge == e
}

/// A read through `w` can land inside the reader's own group: it includes the current step, or it
/// goes back along an edge that some input of `g` reads whole groups on. In a graph where no input
/// does that is `lo == 0` alone.
pub open spec fn in_group(g: OperatorGraph, w: DepWindow) -> bool {
    w.lo == 0 || reads_group(g, w.edge)
}

/// `order` strictly increases along every input of `g` that can land inside the reader's own group.
pub open spec fn ranked_by(g: OperatorGraph, order: spec_fn(GraphNodeId) -> nat) -> bool {
    forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() && in_group(
            g,
            g.nodes[n].inputs[i].window,
        ) ==> order(g.nodes[n].inputs[i].source) < order(n)
}

/// A stage instantiates every source its nodes read in the current step. (The padding stage
/// computes nothing: its values are zero by definition.)
pub open spec fn stage_closed(g: OperatorGraph) -> bool {
    forall|s: StageId, n: GraphNodeId, i: int|
        #![trigger g.stages[s].contains(n), g.nodes[n].inputs[i]]
        g.stages.contains_key(s) && g.padding.pad != Some(s) && g.stages[s].contains(n)
            && g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
            && g.nodes[n].inputs[i].window.lo == 0 ==> g.stages[s].contains(
            g.nodes[n].inputs[i].source,
        )
}

/// Input `inp` looks back along its edge (a window of the current step alone names an edge but does
/// not use it; one that asks whether the step ends a block counts the steps after it there).
pub open spec fn looks_back(inp: Input) -> bool {
    !(inp.window.pick is Each) || inp.window.hi != Some(1nat)
}

/// The padding is well formed: with no padding stage no edge is padded; the padding stage
/// instantiates no leaf and emits nothing; no padded edge's base is itself padded; and an input
/// that looks back along a padded edge has a bounded window no longer than the padding, and reads a
/// node the padding stage instantiates.
pub open spec fn padding_ok(g: OperatorGraph) -> bool {
    &&& g.padding.pad is None ==> forall|e: EdgeId| !#[trigger] g.padding.padded.contains_key(e)
    &&& forall|st: StageId| #[trigger] pad_stage_ok(g, st)
    &&& forall|e: EdgeId| #[trigger]
        g.padding.padded.contains_key(e) ==> !g.padding.padded.contains_key(
            g.padding.padded[e].base,
        )
    &&& forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len() ==> pad_input_ok(
            g,
            g.nodes[n].inputs[i],
        )
}

/// A padding stage exists, has no outputs, and holds no client input and no weight.
pub open spec fn pad_stage_ok(g: OperatorGraph, st: StageId) -> bool {
    g.padding.pad == Some(st) ==> {
        &&& g.stages.contains_key(st)
        &&& !g.outputs.contains_key(st)
        &&& forall|n: GraphNodeId| #[trigger]
            g.stages[st].contains(n) ==> g.nodes.contains_key(n) && !(
            g.kinds[g.nodes[n].op] is ClientInput) && !(g.kinds[g.nodes[n].op] is Weight)
    }
}

/// An input that looks back along a padded edge has a bounded window that the padding steps cover,
/// and its source has padding values.
pub open spec fn pad_input_ok(g: OperatorGraph, inp: Input) -> bool {
    looks_back(inp) && g.padding.padded.contains_key(inp.window.edge) ==> {
        &&& g.padding.pad is Some
        // Padding stands before the first step and would shift where a block ends.
        &&& inp.window.hi is Some && inp.window.pick is Each
        &&& inp.window.hi->Some_0 <= g.padding.padded[inp.window.edge].steps + 1
        &&& g.stages[g.padding.pad->Some_0].contains(inp.source)
    }
}

/// The shape every graph (the reference graph or the optimized graph) needs: kinds, inputs, leaves,
/// stages and outputs well formed, same-step acyclic, stage closed, padding well formed.
pub open spec fn operator_graph_shape_ok(g: OperatorGraph) -> bool {
    &&& operator_graph_nodes_ok(g)
    &&& same_step_acyclic(g)
    &&& stage_closed(g)
    &&& padding_ok(g)
}

/// The reference graph is well formed: its shape, every node id is a base id (`sub == 0`), and only
/// continuous nodes are padded.
pub open spec fn operator_graph_wf(g: OperatorGraph) -> bool {
    &&& operator_graph_shape_ok(g)
    &&& forall|st: StageId, n: GraphNodeId|
        g.padding.pad == Some(st) && #[trigger] g.stages[st].contains(n)
            ==> g.kinds[g.nodes[n].op] is Continuous
    &&& forall|n: GraphNodeId| #[trigger] g.nodes.contains_key(n) ==> n.sub == 0
}

/// Every node's op has a kind, every input names a node, leaves have no inputs, every stage set and
/// output list names nodes, and every output is instantiated by its stage.
pub open spec fn operator_graph_nodes_ok(g: OperatorGraph) -> bool {
    &&& forall|n: GraphNodeId| #[trigger]
        g.nodes.contains_key(n) ==> {
            &&& g.kinds.contains_key(g.nodes[n].op)
            &&& forall|i: int|
                0 <= i < g.nodes[n].inputs.len() ==> g.nodes.contains_key(
                    #[trigger] g.nodes[n].inputs[i].source,
                )
            &&& forall|i: int|
                0 <= i < g.nodes[n].inputs.len() ==> window_wf(
                    #[trigger] g.nodes[n].inputs[i].window,
                )
            &&& (g.kinds[g.nodes[n].op] is ClientInput || g.kinds[g.nodes[n].op] is Weight)
                ==> g.nodes[n].inputs.len() == 0
        }
    &&& forall|s: StageId, n: GraphNodeId|
        g.stages.contains_key(s) && #[trigger] g.stages[s].contains(n) ==> g.nodes.contains_key(n)
    &&& forall|s: StageId, i: int|
        g.outputs.contains_key(s) && 0 <= i < g.outputs[s].len() ==> g.stages.contains_key(s)
            && g.stages[s].contains(#[trigger] g.outputs[s][i])
}

// ---------------------------------------------------------------- Step graph
/// One step of the step graph: its stage and its parent step per edge.
pub struct Step {
    /// The stage this step runs.
    pub stage: StageId,
    /// The parent step along each edge the step has.
    pub parents: IMap<EdgeId, StepId>,
    /// The last step of its group, which is computed together; itself, for a step alone.
    pub last: StepId,
}

/// Append-only: `StepId(i)` is `steps[i]`, and every parent precedes its child. Multi-parent edges
/// (`cond` and `uncond`, `text` and `vision`) are distinct edge ids.
pub struct StepGraph {
    /// The steps in creation order; `StepId(i)` is `steps[i]`.
    pub steps: Seq<Step>,
    /// The edge along which the steps of a group follow each other: the step rule's input edge.
    pub group: EdgeId,
}

/// Every parent comes before its child, and every group is whole.
pub open spec fn step_graph_wf(d: StepGraph) -> bool {
    &&& forall|i: int, e: EdgeId|
        0 <= i < d.steps.len() && #[trigger] d.steps[i].parents.contains_key(e)
            ==> d.steps[i].parents[e].0 < i
    &&& forall|s: StepId| s.0 < d.steps.len() ==> #[trigger] group_whole(d, s)
}

/// **From step `s` on, its group is whole**: every step up to the group's last one follows the step
/// before it along the groups' edge and has the same last step, and no step of them has a parent in
/// the group along another edge. That one invocation computes all of a group is a fact of the run.
#[verifier::opaque]
pub open spec fn group_whole(d: StepGraph, s: StepId) -> bool {
    let z = d.steps[s.0 as int].last;
    &&& s.0 <= z.0 < d.steps.len()
    &&& forall|t: int|
        s.0 < t <= z.0 ==> (#[trigger] d.steps[t]).last == z && parent(d, StepId(t as nat), d.group)
            == Some(StepId((t - 1) as nat))
    &&& forall|t: StepId, e: EdgeId|
        s.0 <= t.0 <= z.0 && e != d.group ==> ((#[trigger] parent(d, t, e)) matches Some(p)
            ==> d.steps[p.0 as int].last != z)
}

/// The last step of the group of `s`; `s` itself where the group is not whole, as `parent` gives
/// none that is not earlier. So a read of a whole group goes down in order in any graph of steps,
/// and `step_graph_wf` says that nothing is left out.
pub open spec fn group_end(d: StepGraph, s: StepId) -> StepId {
    if s.0 < d.steps.len() && group_whole(d, s) {
        d.steps[s.0 as int].last
    } else {
        s
    }
}

/// The parent of step `s` along edge `e`, if it has one.
pub open spec fn parent(d: StepGraph, s: StepId, e: EdgeId) -> Option<StepId> {
    if s.0 < d.steps.len() && d.steps[s.0 as int].parents.contains_key(e)
        && d.steps[s.0 as int].parents[e].0 < s.0 {
        Some(d.steps[s.0 as int].parents[e])
    } else {
        None
    }
}

/// The ancestor of `s` at distance `k` along edge `e` (distance 0 is `s`).
pub open spec fn ancestor(d: StepGraph, s: StepId, e: EdgeId, k: nat) -> Option<StepId>
    decreases k,
{
    if k == 0 {
        Some(s)
    } else {
        match ancestor(d, s, e, (k - 1) as nat) {
            Some(p) => parent(d, p, e),
            None => None,
        }
    }
}

/// The number of ancestors of `s` along edge `e`.
pub open spec fn depth(d: StepGraph, s: StepId, e: EdgeId) -> nat
    decreases s.0,
{
    match parent(d, s, e) {
        Some(p) => if p.0 < s.0 {
            1 + depth(d, p, e)
        } else {
            0
        },
        None => 0,
    }
}

/// The steps one input window holds from step `s`, oldest first. With `Pick::Group` that is every
/// step on the chain up to the end of the reader's group that the window reaches from `s` or that
/// is in the group. It counts only along the groups' edge: along another, the order of a graph
/// would not bind the reads that lead back.
pub open spec fn window_steps(d: StepGraph, s: StepId, w: DepWindow) -> Seq<StepId> {
    if holds_group(d, w) {
        chain_steps(d, group_end(d, s), w.edge).filter(taken(d, s, w))
    } else if let Pick::Ends(k) = w.pick {
        end_steps(d, s, w, k)
    } else {
        past_steps(d, s, w)
    }
}

/// Window `w` holds all of the reader's group.
pub open spec fn holds_group(d: StepGraph, w: DepWindow) -> bool {
    w.pick is Group && w.edge == d.group
}

/// Step `s` and all its ancestors along `e`, oldest first.
pub open spec fn chain_steps(d: StepGraph, s: StepId, e: EdgeId) -> Seq<StepId> {
    past_steps(d, s, DepWindow { edge: e, lo: 0, hi: None, pick: Pick::Each })
}

/// What a window with the reader's group takes of the chain: the steps that it reaches from `s`,
/// and those of the group.
pub open spec fn taken(d: StepGraph, s: StepId, w: DepWindow) -> spec_fn(StepId) -> bool {
    |a: StepId| near(d, s, w, a) || group_end(d, a) == group_end(d, s)
}

/// Step `a` of the chain is as far back from `s` as the window asks.
pub open spec fn near(d: StepGraph, s: StepId, w: DepWindow, a: StepId) -> bool {
    let back = depth(d, s, w.edge) - depth(d, a, w.edge);
    w.lo <= back && (w.hi matches Some(h) ==> back < h)
}

/// The first distance back from `s` that the window leaves out: its `hi`, or the chain's length.
pub open spec fn window_top(d: StepGraph, s: StepId, w: DepWindow) -> nat {
    let reach = depth(d, s, w.edge) + 1;
    match w.hi {
        Some(h) => if h < reach {
            h
        } else {
            reach
        },
        None => reach,
    }
}

/// Of the ancestors that the range reaches from `s`, those that end a block of `k` steps, oldest
/// first: the steps at places `k - 1`, `2 k - 1` and so on, counted from the root. Of the chain's
/// first `n` steps `n / k` end a block: `first` of them lie before the range, `last` before its
/// end.
pub open spec fn end_steps(d: StepGraph, s: StepId, w: DepWindow, k: nat) -> Seq<StepId> {
    let (reach, top) = (depth(d, s, w.edge) + 1, window_top(d, s, w));
    let (first, last) = ((reach - top) / k as int, (reach - w.lo) / k as int);
    if k == 0 || w.lo >= top || first >= last {
        Seq::empty()
    } else {
        Seq::new(
            (last - first) as nat,
            |j: int| ancestor(d, s, w.edge, (reach - k * (first + j + 1)) as nat).unwrap(),
        )
    }
}

/// The ancestors that the range reaches from `s`, oldest first.
pub open spec fn past_steps(d: StepGraph, s: StepId, w: DepWindow) -> Seq<StepId> {
    let top = window_top(d, s, w);
    if w.lo >= top {
        Seq::empty()
    } else {
        Seq::new(
            (top - w.lo) as nat,
            |k: int| ancestor(d, s, w.edge, (top - 1 - k) as nat).unwrap(),
        )
    }
}

/// The value `id` is an instance of a node its step's stage instantiates.
pub open spec fn instantiated(g: OperatorGraph, d: StepGraph, id: ValueId) -> bool {
    &&& id.step.0 < d.steps.len()
    &&& g.stages.contains_key(d.steps[id.step.0 as int].stage)
    &&& g.stages[d.steps[id.step.0 as int].stage].contains(id.node)
    &&& g.nodes.contains_key(id.node)
}

/// Step `s` is a padding step.
pub open spec fn is_pad(g: OperatorGraph, d: StepGraph, s: StepId) -> bool {
    s.0 < d.steps.len() && g.padding.pad == Some(d.steps[s.0 as int].stage)
}

/// A node of stage `st` looks back along edge `e`.
pub open spec fn stage_looks_back(g: OperatorGraph, st: StageId, e: EdgeId) -> bool {
    exists|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.stages.contains_key(st) && g.stages[st].contains(n) && g.nodes.contains_key(n) && 0 <= i
            < g.nodes[n].inputs.len() && looks_back(g.nodes[n].inputs[i])
            && g.nodes[n].inputs[i].window.edge == e
}

/// Step `s`'s parent on padded edge `e` is its real parent on the base edge if it has one, else a
/// padding step with the whole padding before it.
pub open spec fn pad_parent_ok(g: OperatorGraph, d: StepGraph, s: StepId, e: EdgeId) -> bool {
    let pe = g.padding.padded[e];
    match parent(d, s, pe.base) {
        Some(p) => !is_pad(g, d, p) && parent(d, s, e) == Some(p),
        None => match parent(d, s, e) {
            Some(q) => is_pad(g, d, q) && depth(d, q, e) + 1 >= pe.steps,
            None => false,
        },
    }
}

/// **The step graph pads only where the reference graph says, and never over a real step** (an
/// obligation of the scheduler that builds the step graph: a run whose padded edge skips a real
/// earlier step would zero that request's history in the reference as well, so no theorem would
/// notice). A step that looks back along a padded edge, or has a parent on it, has the right parent
/// there: so every step a window passes through does. A real step has no padding parent on any
/// other edge, and padding steps have only padding parents. One chain of padding steps serves every
/// request.
pub open spec fn step_graph_pads_ok(g: OperatorGraph, d: StepGraph) -> bool {
    forall|s: StepId, e: EdgeId|
        #![trigger parent(d, s, e)]
        s.0 < d.steps.len() ==> step_pads_ok(g, d, s, e)
}

/// The padding rule for step `s` along edge `e`: a padding step has only padding parents, and a
/// real step has one only along a padded edge.
pub open spec fn step_pads_ok(g: OperatorGraph, d: StepGraph, s: StepId, e: EdgeId) -> bool {
    if is_pad(g, d, s) {
        match parent(d, s, e) {
            Some(q) => is_pad(g, d, q),
            None => true,
        }
    } else if g.padding.padded.contains_key(e) {
        stage_looks_back(g, d.steps[s.0 as int].stage, e) || parent(d, s, e) is Some
            ==> pad_parent_ok(g, d, s, e)
    } else {
        match parent(d, s, e) {
            Some(q) => !is_pad(g, d, q),
            None => true,
        }
    }
}

/// The input values of `id`, per graph input, per window member (oldest first).
pub open spec fn input_ids(g: OperatorGraph, d: StepGraph, id: ValueId) -> Seq<Seq<ValueId>> {
    g.nodes[id.node].inputs.map_values(
        |inp: Input|
            window_steps(d, id.step, inp.window).map_values(
                |s: StepId| ValueId { step: s, node: inp.source },
            ),
    )
}

} // verus!
