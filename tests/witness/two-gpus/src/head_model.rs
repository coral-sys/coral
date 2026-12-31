//! The split LM head in the optimized graph: `logits = Wh * s`, the head weight split by vocabulary
//! rows over the two ranks.
//!
//! - The load stage holds the head weight `Wh` and its two row slices (one per rank), as for the
//!   sum's weight (`model.rs`): a slice sits at its source's base, and its sub names the slice op.
//! - Each serving step, rank `r` first normalizes the sum (the all-reduce leaves it on both ranks):
//!   its copy of the final norm, `n_fnorm(r)`, the RMS norm before the head. The reference graph
//!   has one final norm, `(9, 0)`; the certificate copies it to both ranks, as it copies the body's
//!   norm. The optimized graph keeps `(9, 0)`; no unit computes it, and no node reads it.
//! - Rank `r` then computes its share of the logits (`V/2` of them) from its slice, read through
//!   the load edge, and its copy of the final norm.
//! - The joint all-gather computes the whole logits `(5, 0)`: one body node, `concat`, the rebuild
//!   of the vocabulary partition (the two shares side by side, in rank order), stored on each rank
//!   rank-major (`head_units::rm_view`).
//! - On each rank the permute copies the logits into row-major order: a copy, so no node of its
//!   own.
//! - Sampling is discrete, so the certificate leaves the sampler one node. Its kernel runs on both
//!   ranks, each on its rank's copy of the logits, and both copies name that one value (`sampler`).
use crate::model::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

/// The head weight `Wh`.
pub open spec fn n_hw() -> GraphNodeId {
    nid(4, 0)
}

/// Rank `r`'s row slice of the head weight.
pub open spec fn n_hslice(r: nat) -> GraphNodeId {
    nid(4, 1 + op_hslice(r).0)
}

/// Rank `r`'s share of the logits (vocabulary rows `r * V/2 .. (r + 1) * V/2`).
pub open spec fn n_hpart(r: nat) -> GraphNodeId {
    nid(5, r + 1)
}

/// The reference graph's final norm (the RMS norm before the head): the node the certificate
/// copies.
pub open spec fn g1_final_norm() -> GraphNodeId {
    nid(9, 0)
}

/// Rank `r`'s copy of the final norm.
pub open spec fn n_fnorm(r: nat) -> GraphNodeId {
    nid(9, r + 1)
}

/// The whole logits: `derive` keeps the id of the reference graph's node for the node holding its
/// full value.
pub open spec fn n_logits() -> GraphNodeId {
    nid(5, 0)
}

pub open spec fn op_hw() -> OpId {
    OpId(8)
}

pub open spec fn op_hslice(r: nat) -> OpId {
    OpId(9 + r)
}

/// The op of rank `r`'s share: it names the share's vocabulary rows, so the two shares have
/// different ops.
pub open spec fn op_hpart(r: nat) -> OpId {
    OpId(11 + r)
}

/// The rebuild of the vocabulary partition: the shares side by side, in rank order.
pub open spec fn op_concat() -> OpId {
    OpId(13)
}

/// The final norm: the RMS norm of the sum before the head.
pub open spec fn op_fnorm() -> OpId {
    OpId(21)
}

pub open spec fn is_head_node(n: GraphNodeId) -> bool {
    ||| n == n_hw()
    ||| n == n_hslice(0)
    ||| n == n_hslice(1)
    ||| n == n_hpart(0)
    ||| n == n_hpart(1)
    ||| n == n_logits()
    ||| n == g1_final_norm()
    ||| n == n_fnorm(0)
    ||| n == n_fnorm(1)
}

pub open spec fn is_head_load_node(n: GraphNodeId) -> bool {
    n == n_hw() || n == n_hslice(0) || n == n_hslice(1)
}

pub open spec fn head_node(n: GraphNodeId) -> GraphNode {
    if n == n_hw() {
        node(op_hw(), seq![])
    } else if n == n_hslice(0) {
        node(op_hslice(0), seq![cur(n_hw())])
    } else if n == n_hslice(1) {
        node(op_hslice(1), seq![cur(n_hw())])
    } else if n == n_hpart(0) {
        node(op_hpart(0), seq![loaded(n_hslice(0)), cur(n_fnorm(0))])
    } else if n == n_hpart(1) {
        node(op_hpart(1), seq![loaded(n_hslice(1)), cur(n_fnorm(1))])
    } else if n == g1_final_norm() || n == n_fnorm(0) || n == n_fnorm(1) {
        node(op_fnorm(), seq![cur(n_sum())])
    } else {
        node(op_concat(), seq![cur(n_hpart(0)), cur(n_hpart(1))])
    }
}

pub open spec fn head_kind(o: OpId) -> OpKind {
    if o == op_hw() {
        OpKind::Weight
    } else {
        OpKind::Continuous
    }
}

pub open spec fn is_head_op(o: OpId) -> bool {
    8 <= o.0 < 14 || o == op_fnorm()
}

/// `g` holds the head: its nine nodes as written, their ops' kinds, the weight and slices in the
/// load stage, the final norms, the shares and the logits in the serving stage. It says nothing of
/// `g`'s other nodes (the norm, the sum: `is_split`). Opaque: the `lemma_*_node` facts below state
/// what each unit reads of it.
#[verifier::opaque]
pub open spec fn is_split_head(g: OperatorGraph) -> bool {
    &&& g.padding.pad is None
    &&& forall|n: GraphNodeId| #[trigger]
        is_head_node(n) ==> g.nodes.contains_key(n) && g.nodes[n] == head_node(n)
    &&& forall|o: OpId| #[trigger]
        is_head_op(o) ==> g.kinds.contains_key(o) && g.kinds[o] == head_kind(o)
    &&& g.stages.contains_key(load_stage()) && g.stages.contains_key(split_stage())
    &&& forall|n: GraphNodeId| #[trigger]
        is_head_node(n) && is_head_load_node(n) ==> g.stages[load_stage()].contains(n)
    &&& forall|n: GraphNodeId| #[trigger]
        is_head_node(n) && !is_head_load_node(n) ==> g.stages[split_stage()].contains(n)
}

/// Rank `r`'s head slice: a checked value that reads the whole head weight in the load step.
pub proof fn lemma_hslice_node(g: OperatorGraph, r: nat)
    requires
        is_split_head(g),
        r < 2,
    ensures
        g.padding.pad is None,
        g.nodes.contains_key(n_hslice(r)),
        g.nodes[n_hslice(r)] == node(op_hslice(r), seq![cur(n_hw())]),
        g.kinds.contains_key(op_hslice(r)),
        g.kinds[op_hslice(r)] is Continuous,
        g.stages.contains_key(load_stage()),
        g.stages[load_stage()].contains(n_hslice(r)),
{
    reveal(is_split_head);
    assert(is_head_node(n_hslice(r)) && is_head_load_node(n_hslice(r)));
    assert(is_head_op(op_hslice(r)));
}

/// Rank `r`'s copy of the final norm: it reads the sum, from the current step.
pub proof fn lemma_fnorm_node(g: OperatorGraph, r: nat)
    requires
        is_split_head(g),
        r < 2,
    ensures
        g.padding.pad is None,
        g.nodes.contains_key(n_fnorm(r)),
        g.nodes[n_fnorm(r)] == node(op_fnorm(), seq![cur(n_sum())]),
        g.kinds.contains_key(op_fnorm()),
        g.kinds[op_fnorm()] is Continuous,
        g.stages.contains_key(split_stage()),
        g.stages[split_stage()].contains(n_fnorm(r)),
{
    reveal(is_split_head);
    assert(is_head_node(n_fnorm(r)) && !is_head_load_node(n_fnorm(r)));
    assert(is_head_op(op_fnorm()));
}

/// Rank `r`'s share: its slice, from the load step, times its copy of the final norm, from the
/// current step.
pub proof fn lemma_hpart_node(g: OperatorGraph, r: nat)
    requires
        is_split_head(g),
        r < 2,
    ensures
        g.padding.pad is None,
        g.nodes.contains_key(n_hpart(r)),
        g.nodes[n_hpart(r)] == node(op_hpart(r), seq![loaded(n_hslice(r)), cur(n_fnorm(r))]),
        g.kinds.contains_key(op_hpart(r)),
        g.kinds[op_hpart(r)] is Continuous,
        g.stages.contains_key(split_stage()),
        g.stages[split_stage()].contains(n_hpart(r)),
{
    reveal(is_split_head);
    assert(is_head_node(n_hpart(r)) && !is_head_load_node(n_hpart(r)));
    assert(is_head_op(op_hpart(r)));
}

/// The logits: the two shares side by side, from the current step.
pub proof fn lemma_logits_node(g: OperatorGraph)
    requires
        is_split_head(g),
    ensures
        g.padding.pad is None,
        g.nodes.contains_key(n_logits()),
        g.nodes[n_logits()] == node(op_concat(), seq![cur(n_hpart(0)), cur(n_hpart(1))]),
        g.kinds.contains_key(op_concat()),
        g.kinds[op_concat()] is Continuous,
        g.stages.contains_key(split_stage()),
        g.stages[split_stage()].contains(n_logits()),
{
    reveal(is_split_head);
    assert(is_head_node(n_logits()) && !is_head_load_node(n_logits()));
    assert(is_head_op(op_concat()));
}

/// The concat's relation: `out` is the two shares side by side, in rank order, exactly.
pub open spec fn concat_ok(ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
    &&& ins.len() == 2 && ins[0].len() == 1 && ins[1].len() == 1
    &&& out == ins[0][0] + ins[1][0]
}

} // verus!
