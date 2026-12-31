//! The two-rank optimized graph of one step: `s = W * norm(x)`, with the norm copied to each rank
//! and the sum over the hidden index split in two.
//!
//! Node ids follow `derive`'s convention: `sub == 0` is the node of the reference graph itself (its
//! full value); the nodes a rewrite adds keep the base and take a `sub >= 1`. A part of the sum
//! reads its own rank's copy of the norm and its own slice of the weight, never the whole weight: a
//! port must cover every element of the value it names, and no rank holds all of `W`.
//!
//! The weight and its slices belong to a load stage: one load step instantiates them, and every
//! other step reaches that step along the load edge. So the one upload defines the one slice value
//! every step reads; with a slice per step, no unit would define the later steps' slices.
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// The client input `x`.
pub open spec fn n_x() -> GraphNodeId {
    nid(0, 0)
}

/// The weight `W`.
pub open spec fn n_w() -> GraphNodeId {
    nid(1, 0)
}

/// Rank `r`'s copy of the norm (`r` is 0 or 1). The optimized graph also keeps the norm's own node,
/// `(2, 0)`; no unit computes it, and no node reads it.
pub open spec fn n_norm(r: nat) -> GraphNodeId {
    nid(2, r + 1)
}

/// The full sum.
pub open spec fn n_sum() -> GraphNodeId {
    nid(3, 0)
}

/// Rank `r`'s part of the sum.
pub open spec fn n_part(r: nat) -> GraphNodeId {
    nid(3, r + 1)
}

/// Rank `r`'s slice of the weight: a node that reads the whole weight (the host's shard-and-upload
/// copy binds it). A slice sits at its source's base, and its sub names the slice op, so two
/// readers of one slice share it.
pub open spec fn n_slice(r: nat) -> GraphNodeId {
    nid(1, 1 + op_slice(r).0)
}

pub open spec fn op_x() -> OpId {
    OpId(0)
}

pub open spec fn op_w() -> OpId {
    OpId(1)
}

pub open spec fn op_norm() -> OpId {
    OpId(2)
}

/// The op of rank `r`'s part: it names the part's index set, so the two parts have different ops.
pub open spec fn op_part(r: nat) -> OpId {
    OpId(3 + r)
}

pub open spec fn op_slice(r: nat) -> OpId {
    OpId(5 + r)
}

/// The reduction: elementwise sum of the parts.
pub open spec fn op_add() -> OpId {
    OpId(7)
}

/// The edge from a serving step to its load step.
pub open spec fn load_edge() -> EdgeId {
    EdgeId(1)
}

/// The load step's value of `n`.
pub open spec fn loaded(n: GraphNodeId) -> Input {
    Input {
        source: n,
        window: DepWindow { edge: load_edge(), lo: 1, hi: Some(2), pick: Pick::Each },
    }
}

/// The reference graph's sum, before it is split.
pub open spec fn op_sum() -> OpId {
    OpId(14)
}

/// The current step's value of `n`.
pub open spec fn cur(n: GraphNodeId) -> Input {
    Input { source: n, window: DepWindow { edge: EdgeId(0), lo: 0, hi: Some(1), pick: Pick::Each } }
}

pub open spec fn node(op: OpId, inputs: Seq<Input>) -> GraphNode {
    GraphNode { op, inputs }
}

pub open spec fn is_split_node(n: GraphNodeId) -> bool {
    ||| n == n_x()
    ||| n == n_w()
    ||| n == nid(2, 0)
    ||| n == n_norm(0)
    ||| n == n_norm(1)
    ||| n == n_sum()
    ||| n == n_part(0)
    ||| n == n_part(1)
    ||| n == n_slice(0)
    ||| n == n_slice(1)
}

pub open spec fn split_node(n: GraphNodeId) -> GraphNode {
    if n == n_x() {
        node(op_x(), seq![])
    } else if n == n_w() {
        node(op_w(), seq![])
    } else if n == nid(2, 0) || n == n_norm(0) || n == n_norm(1) {
        node(op_norm(), seq![cur(n_x())])
    } else if n == n_part(0) {
        node(op_part(0), seq![loaded(n_slice(0)), cur(n_norm(0))])
    } else if n == n_part(1) {
        node(op_part(1), seq![loaded(n_slice(1)), cur(n_norm(1))])
    } else if n == n_slice(0) {
        node(op_slice(0), seq![cur(n_w())])
    } else if n == n_slice(1) {
        node(op_slice(1), seq![cur(n_w())])
    } else {
        node(op_add(), seq![cur(n_part(0)), cur(n_part(1))])
    }
}

pub open spec fn split_kinds() -> IMap<OpId, OpKind> {
    IMap::new(
        |o: OpId| o.0 < 8 || o == op_sum(),
        |o: OpId|
            if o == op_x() {
                OpKind::ClientInput
            } else if o == op_w() {
                OpKind::Weight
            } else {
                OpKind::Continuous
            },
    )
}

/// The serving stage: every step instantiates every node but the weight and its slices, and emits
/// the sum.
pub open spec fn split_stage() -> StageId {
    StageId(0)
}

/// The load stage: the weight and its slices.
pub open spec fn load_stage() -> StageId {
    StageId(1)
}

pub open spec fn is_load_node(n: GraphNodeId) -> bool {
    n == n_w() || n == n_slice(0) || n == n_slice(1)
}

/// `g` holds the body: its nodes as written, their ops' kinds, the weight and slices in the load
/// stage and the rest in the serving stage. It says nothing of `g`'s other nodes. Opaque: the
/// `lemma_*_node` facts below state what each unit reads of it.
#[verifier::opaque]
pub open spec fn is_split(g: OperatorGraph) -> bool {
    &&& g.padding.pad is None
    &&& forall|n: GraphNodeId| #[trigger]
        is_split_node(n) ==> g.nodes.contains_key(n) && g.nodes[n] == split_node(n)
    &&& forall|o: OpId| #[trigger]
        split_kinds().contains_key(o) ==> g.kinds.contains_key(o) && g.kinds[o] == split_kinds()[o]
    &&& g.stages.contains_key(load_stage()) && g.stages.contains_key(split_stage())
    &&& forall|n: GraphNodeId| #[trigger]
        is_split_node(n) && is_load_node(n) ==> g.stages[load_stage()].contains(n)
    &&& forall|n: GraphNodeId| #[trigger]
        is_split_node(n) && !is_load_node(n) ==> g.stages[split_stage()].contains(n)
}

/// A same-step order of the optimized graph: leaves, then slices, norms, parts and the sum.
pub open spec fn split_rank(n: GraphNodeId) -> nat {
    if n == n_w() {
        0
    } else if n == n_sum() {
        4
    } else {
        n.base
    }
}

/// The sum in the optimized graph: the reduction of the two ranks' parts, continuous, instantiated
/// by every step.
pub proof fn lemma_sum_node(g: OperatorGraph)
    requires
        is_split(g),
    ensures
        g.padding.pad is None,
        g.nodes.contains_key(n_sum()),
        g.nodes[n_sum()].op == op_add(),
        g.nodes[n_sum()].inputs.len() == 2,
        g.nodes[n_sum()].inputs[0] == cur(n_part(0)),
        g.nodes[n_sum()].inputs[1] == cur(n_part(1)),
        g.kinds.contains_key(op_add()),
        g.kinds[op_add()] is Continuous,
        g.stages.contains_key(split_stage()),
        g.stages[split_stage()].contains(n_sum()),
{
    reveal(is_split);
    assert(is_split_node(n_sum()));
    assert(split_kinds().contains_key(op_add()));
}

/// Rank `r`'s copy of the norm in the optimized graph.
pub proof fn lemma_norm_node(g: OperatorGraph, r: nat)
    requires
        is_split(g),
        r < 2,
    ensures
        g.padding.pad is None,
        g.nodes.contains_key(n_norm(r)),
        g.nodes[n_norm(r)] == node(op_norm(), seq![cur(n_x())]),
        g.kinds.contains_key(op_norm()),
        g.kinds[op_norm()] is Continuous,
        g.stages.contains_key(split_stage()),
        g.stages[split_stage()].contains(n_norm(r)),
{
    reveal(is_split);
    assert(is_split_node(n_norm(r)));
    assert(split_kinds().contains_key(op_norm()));
}

/// Rank `r`'s part of the sum in the optimized graph: it reads the rank's slice, from the load
/// step, and the rank's copy of the norm.
pub proof fn lemma_part_node(g: OperatorGraph, r: nat)
    requires
        is_split(g),
        r < 2,
    ensures
        g.padding.pad is None,
        g.nodes.contains_key(n_part(r)),
        g.nodes[n_part(r)] == node(op_part(r), seq![loaded(n_slice(r)), cur(n_norm(r))]),
        g.kinds.contains_key(op_part(r)),
        g.kinds[op_part(r)] is Continuous,
        g.stages.contains_key(split_stage()),
        g.stages[split_stage()].contains(n_part(r)),
{
    reveal(is_split);
    assert(is_split_node(n_part(r)));
    assert(split_kinds().contains_key(op_part(r)));
}

/// Rank `r`'s slice in the optimized graph: a checked value that reads the whole weight in the load
/// step.
pub proof fn lemma_slice_node(g: OperatorGraph, r: nat)
    requires
        is_split(g),
        r < 2,
    ensures
        g.padding.pad is None,
        g.nodes.contains_key(n_slice(r)),
        g.nodes[n_slice(r)] == node(op_slice(r), seq![cur(n_w())]),
        g.kinds.contains_key(op_slice(r)),
        g.kinds[op_slice(r)] is Continuous,
        g.stages.contains_key(load_stage()),
        g.stages[load_stage()].contains(n_slice(r)),
{
    reveal(is_split);
    assert(is_split_node(n_slice(r)));
    assert(split_kinds().contains_key(op_slice(r)));
}

/// `s0` is the load step of step `s`: its parent along the load edge. (The window a unit reads,
/// `[1, 2)` along the load edge, is that parent alone, whatever `s0`'s own parents;
/// `invocation_names_ok` gives exactly this.)
pub open spec fn loads_from(d: StepGraph, s: StepId, s0: StepId) -> bool {
    parent(d, s, load_edge()) == Some(s0)
}

/// Every step reads its load step's one value.
pub proof fn lemma_load_window(d: StepGraph, s: StepId, s0: StepId, n: GraphNodeId)
    requires
        loads_from(d, s, s0),
    ensures
        window_steps(d, s, loaded(n).window) =~= seq![s0],
{
    reveal_with_fuel(ancestor, 2);
    reveal_with_fuel(depth, 1);
    assert(depth(d, s, load_edge()) >= 1);
}

/// The current step's window is the step itself.
pub proof fn lemma_now_window(d: StepGraph, s: StepId, n: GraphNodeId)
    ensures
        window_steps(d, s, cur(n).window) =~= seq![s],
{
    reveal_with_fuel(ancestor, 1);
}

/// The reduction's relation: `out` is the exact elementwise sum of the two parts.
pub open spec fn add_ok(ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    &&& ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1
    &&& ins[0][0].len() == out.len() && ins[1][0].len() == out.len()
    &&& forall|e: int| 0 <= e < out.len() ==> #[trigger] out[e] == ins[0][0][e] + ins[1][0][e]
}

} // verus!
