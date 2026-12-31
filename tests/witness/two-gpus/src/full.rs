//! The whole model: `s = W * norm(x)`, `logits = Wh * fnorm(s)`, `token = sample(logits, words,
//! pos)`, with both weights in the load step and the sampler's words and position client inputs of
//! each serving step. The certificate copies the norm and the final norm to both ranks, splits the
//! sum over the hidden index and the logits over the vocabulary, and leaves the sampler alone (it
//! is discrete). `lemma_full_derived`: `derive` of the two is the whole optimized graph
//! (`is_full`), which holds the body (`is_split`), the head (`is_split_head`) and the sampler
//! (`is_split_sampler`). Its premise is what `expand` returns for the reference graph's ten nodes
//! (`expands_full`), proved from the core's `expand` in `expansion`.
use crate::head_model::*;
use crate::model::*;
use crate::token::*;
#[cfg(verus_keep_ghost)]
use crate::sampler::{n_pos, n_words, op_pos, op_words, token_node};
#[cfg(verus_keep_ghost)]
use crate::sampler_bind::is_split_sampler;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The optimized graph
/// The reference graph's logits, before they are split.
pub open spec fn op_head() -> OpId {
    OpId(16)
}

/// Rank `r`'s rows of the whole logits: what a share is, said of the output.
pub open spec fn op_vslice(r: nat) -> OpId {
    OpId(17 + r)
}

pub open spec fn is_full_node(n: GraphNodeId) -> bool {
    is_split_node(n) || is_head_node(n) || n == n_token() || n == n_words() || n == n_pos()
}

pub open spec fn full_node(n: GraphNodeId) -> GraphNode {
    if is_split_node(n) {
        split_node(n)
    } else if is_head_node(n) {
        head_node(n)
    } else if n == n_words() {
        node(op_words(), seq![])
    } else if n == n_pos() {
        node(op_pos(), seq![])
    } else {
        token_node()
    }
}

/// The nodes the load step instantiates: both weights and their slices.
pub open spec fn is_full_load(n: GraphNodeId) -> bool {
    is_load_node(n) || is_head_load_node(n)
}

pub open spec fn full_kinds() -> IMap<OpId, OpKind> {
    IMap::new(
        |o: OpId| o.0 < 19 || o == op_words() || o == op_pos() || o == op_fnorm(),
        |o: OpId|
            if o == op_x() || o == op_words() || o == op_pos() {
                OpKind::ClientInput
            } else if o == op_w() || o == op_hw() {
                OpKind::Weight
            } else if o == op_sample() {
                OpKind::Discrete
            } else {
                OpKind::Continuous
            },
    )
}

/// `g` is the whole optimized graph; every serving step emits its token. Opaque: `lemma_full_parts`
/// and `lemma_full_wf` state what is used of it.
#[verifier::opaque]
pub open spec fn is_full(g: OperatorGraph) -> bool {
    &&& g.padding == no_padding()
    &&& g.nodes == IMap::new(|n: GraphNodeId| is_full_node(n), |n: GraphNodeId| full_node(n))
    &&& g.kinds == full_kinds()
    &&& g.stages == IMap::new(
        |s: StageId| s == split_stage() || s == load_stage(),
        |s: StageId|
            ISet::new(|n: GraphNodeId| is_full_node(n) && (is_full_load(n) <==> s == load_stage())),
    )
    &&& g.outputs == IMap::new(|s: StageId| s == split_stage(), |s: StageId| seq![n_token()])
}

/// The body, the head and the sampler share no node.
proof fn lemma_full_apart(n: GraphNodeId)
    ensures
        is_split_node(n) ==> n.base < 4,
        is_head_node(n) ==> 4 <= n.base < 6 || n.base == 9,
        n == n_token() ==> n.base == 6,
        n == n_words() ==> n.base == 7,
        n == n_pos() ==> n.base == 8,
        is_full_load(n) ==> is_full_node(n),
{
}

/// The whole optimized graph holds the body, the head and the sampler, as their units read them.
pub proof fn lemma_full_parts(g: OperatorGraph)
    requires
        is_full(g),
    ensures
        is_split(g),
        is_split_head(g),
        is_split_sampler(g),
{
    reveal(is_full);
    assert(is_split(g)) by {
        reveal(is_split);
        assert forall|n: GraphNodeId| #[trigger] is_split_node(n) implies g.nodes.contains_key(n)
            && g.nodes[n] == split_node(n) by {
            lemma_full_apart(n);
        }
        assert forall|n: GraphNodeId| #[trigger]
            is_split_node(n) && is_load_node(n) implies g.stages[load_stage()].contains(n) by {
            lemma_full_apart(n);
        }
        assert forall|n: GraphNodeId| #[trigger]
            is_split_node(n) && !is_load_node(n) implies g.stages[split_stage()].contains(n) by {
            lemma_full_apart(n);
        }
    }
    assert(is_split_head(g)) by {
        reveal(is_split_head);
        assert forall|n: GraphNodeId| #[trigger] is_head_node(n) implies g.nodes.contains_key(n)
            && g.nodes[n] == head_node(n) by {
            lemma_full_apart(n);
        }
        assert forall|n: GraphNodeId| #[trigger]
            is_head_node(n) && is_head_load_node(n) implies g.stages[load_stage()].contains(n) by {
            lemma_full_apart(n);
        }
        assert forall|n: GraphNodeId| #[trigger]
            is_head_node(n) && !is_head_load_node(n) implies g.stages[split_stage()].contains(
            n,
        ) by {
            lemma_full_apart(n);
        }
    }
    assert(is_split_sampler(g)) by {
        reveal(is_split_sampler);
        lemma_full_apart(n_token());
    }
}

/// A same-step order: weights and inputs, slices, norms, parts, the sum, final norms, shares, the
/// logits, the token.
pub open spec fn full_rank(n: GraphNodeId) -> nat {
    if n == n_words() || n == n_pos() {
        0
    } else if n.base < 4 {
        split_rank(n)
    } else if n == n_hw() {
        0
    } else if n.base == g1_final_norm().base {
        5
    } else if n == n_hpart(0) || n == n_hpart(1) {
        6
    } else if n == n_logits() {
        7
    } else if n == n_token() {
        8
    } else {
        5
    }
}

/// Every op has a kind, every input names a node, and stages and outputs name nodes.
proof fn lemma_full_nodes(g: OperatorGraph)
    requires
        is_full(g),
    ensures
        operator_graph_nodes_ok(g),
{
    reveal(is_full);
}

/// Same-step inputs go up the order.
proof fn lemma_full_acyclic(g: OperatorGraph)
    requires
        is_full(g),
    ensures
        same_step_acyclic(g),
{
    reveal(is_full);
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i
            < g.nodes[n].inputs.len() implies g.nodes[n].inputs[i].window.pick is Each && (
    g.nodes[n].inputs[i].window.lo == 0 ==> full_rank(g.nodes[n].inputs[i].source) < full_rank(
        n,
    )) by {
        if g.nodes[n].inputs[i].window.lo == 0 {
            lemma_full_node_input(n, i);
        }
    }
    coral_theorems::optimization::eval::lemma_ranked_each(g, |n: GraphNodeId| full_rank(n));
}

/// A same-step input of a node of the whole graph: a node of the whole graph, on the same side of
/// the load stage, and earlier in the order.
proof fn lemma_full_node_input(n: GraphNodeId, i: int)
    requires
        is_full_node(n),
        0 <= i < full_node(n).inputs.len(),
        full_node(n).inputs[i].window.lo == 0,
    ensures
        is_full_node(full_node(n).inputs[i].source),
        is_full_load(full_node(n).inputs[i].source) <==> is_full_load(n),
        full_rank(full_node(n).inputs[i].source) < full_rank(n),
{
}

/// Each stage holds what its nodes read in the same step.
proof fn lemma_full_closed(g: OperatorGraph)
    requires
        is_full(g),
    ensures
        stage_closed(g),
{
    reveal(is_full);
    assert forall|s: StageId, n: GraphNodeId, i: int|
        #![trigger g.stages[s].contains(n), g.nodes[n].inputs[i]]
        g.stages.contains_key(s) && g.stages[s].contains(n) && g.nodes.contains_key(n) && 0 <= i
            < g.nodes[n].inputs.len() && g.nodes[n].inputs[i].window.lo
            == 0 implies g.stages[s].contains(g.nodes[n].inputs[i].source) by {
        lemma_full_node_input(n, i);
    }
}

/// The whole optimized graph has the shape the core asks of a graph.
pub proof fn lemma_full_wf(g: OperatorGraph)
    requires
        is_full(g),
    ensures
        operator_graph_shape_ok(g),
{
    lemma_full_nodes(g);
    lemma_full_acyclic(g);
    lemma_full_closed(g);
    assert(g.padding == no_padding()) by {
        reveal(is_full);
    }
    lemma_no_padding(g);
}

// ---------------------------------------------------------------- The reference graph
/// The reference graph's own norm.
pub open spec fn f_norm() -> GraphNodeId {
    nid(2, 0)
}

pub open spec fn is_reference_graph_full(n: GraphNodeId) -> bool {
    ||| n == n_x() || n == n_w() || n == f_norm() || n == n_sum()
    ||| n == g1_final_norm() || n == n_hw() || n == n_logits() || n == n_token()
    ||| n == n_words() || n == n_pos()
}

pub open spec fn reference_graph_full(n: GraphNodeId) -> GraphNode {
    if n == n_x() {
        node(op_x(), seq![])
    } else if n == n_w() {
        node(op_w(), seq![])
    } else if n == f_norm() {
        node(op_norm(), seq![cur(n_x())])
    } else if n == n_sum() {
        node(op_sum(), seq![loaded(n_w()), cur(f_norm())])
    } else if n == g1_final_norm() {
        node(op_fnorm(), seq![cur(n_sum())])
    } else if n == n_hw() {
        node(op_hw(), seq![])
    } else if n == n_logits() {
        node(op_head(), seq![loaded(n_hw()), cur(g1_final_norm())])
    } else if n == n_words() {
        node(op_words(), seq![])
    } else if n == n_pos() {
        node(op_pos(), seq![])
    } else {
        token_node()
    }
}

/// Where the two index spaces are cut: the hidden index `0..extent` at `half`, the vocabulary
/// `0..vocab_extent` at `vocab_half`.
pub struct WeightCuts {
    pub half: nat,
    pub extent: nat,
    pub vocab_half: nat,
    pub vocab_extent: nat,
}

/// Both cuts are proper.
pub open spec fn split_ok(p: WeightCuts) -> bool {
    0 < p.extent && p.half <= p.extent && 0 < p.vocab_extent && p.vocab_half <= p.vocab_extent
}

/// The first `half` indices of `0..extent`, and the rest.
pub open spec fn cut(half: nat, extent: nat) -> Seq<ISet<nat>> {
    seq![ISet::new(|x: nat| x < half), ISet::new(|x: nat| half <= x < extent)]
}

/// The sum split over the hidden index: part `k` reads slice `k` of the weight and the whole norm
/// row; the combine adds.
pub open spec fn sum_ops() -> PartitionOps {
    PartitionOps {
        parts: seq![op_part(0), op_part(1)],
        combine: op_add(),
        in_axes: seq![Some(PartitionAxis::Reduction), None],
        in_slices: seq![Some(seq![op_slice(0), op_slice(1)]), None],
        out_slices: None,
    }
}

/// The logits split over the vocabulary: part `k` reads slice `k` of the head weight and the whole
/// sum; the combine puts the shares side by side, and share `k` is rows `k` of the whole logits.
pub open spec fn head_ops() -> PartitionOps {
    PartitionOps {
        parts: seq![op_hpart(0), op_hpart(1)],
        combine: op_concat(),
        in_axes: seq![Some(PartitionAxis::Output), None],
        in_slices: seq![Some(seq![op_hslice(0), op_hslice(1)]), None],
        out_slices: Some(seq![op_vslice(0), op_vslice(1)]),
    }
}

/// `g` is the model graph. A weight's length divides by the index its slices cut. Opaque:
/// `lemma_model_fields` states it.
#[verifier::opaque]
pub open spec fn is_model(g: OperatorGraph, p: WeightCuts) -> bool {
    &&& g.padding == no_padding()
    &&& g.nodes == IMap::new(
        |n: GraphNodeId| is_reference_graph_full(n),
        |n: GraphNodeId| reference_graph_full(n),
    )
    &&& g.kinds == full_kinds()
    &&& g.stages == IMap::new(
        |s: StageId| s == split_stage() || s == load_stage(),
        |s: StageId|
            ISet::new(
                |n: GraphNodeId|
                    is_reference_graph_full(n) && (is_full_load(n) <==> s == load_stage()),
            ),
    )
    &&& g.outputs == IMap::new(|s: StageId| s == split_stage(), |s: StageId| seq![n_token()])
    &&& forall|s: StepId| #[trigger] (g.lens)(ValueId { step: s, node: n_w() }) % p.extent == 0
    &&& forall|s: StepId| #[trigger]
        (g.lens)(ValueId { step: s, node: n_hw() }) % p.vocab_extent == 0
    &&& (g.laws.partition)(op_sum(), PartitionAxis::Reduction, p.extent, cut(p.half, p.extent))
        == Some(sum_ops())
    &&& (g.laws.partition)(
        op_head(),
        PartitionAxis::Output,
        p.vocab_extent,
        cut(p.vocab_half, p.vocab_extent),
    ) == Some(head_ops())
}

pub proof fn lemma_model_fields(g: OperatorGraph, p: WeightCuts)
    requires
        is_model(g, p),
    ensures
        forall|c: GraphNodeId| #[trigger] g.nodes.contains_key(c) <==> is_reference_graph_full(c),
        forall|c: GraphNodeId|
            is_reference_graph_full(c) ==> #[trigger] g.nodes[c] == reference_graph_full(c),
        g.kinds == full_kinds(),
        forall|s: StepId| #[trigger] (g.lens)(ValueId { step: s, node: n_w() }) % p.extent == 0,
        forall|s: StepId| #[trigger]
            (g.lens)(ValueId { step: s, node: n_hw() }) % p.vocab_extent == 0,
        (g.laws.partition)(op_sum(), PartitionAxis::Reduction, p.extent, cut(p.half, p.extent))
            == Some(sum_ops()),
        (g.laws.partition)(
            op_head(),
            PartitionAxis::Output,
            p.vocab_extent,
            cut(p.vocab_half, p.vocab_extent),
        ) == Some(head_ops()),
{
    reveal(is_model);
}

/// The model graph has the shape the core asks of a reference graph.
pub proof fn lemma_model_wf(g: OperatorGraph, p: WeightCuts)
    requires
        is_model(g, p),
    ensures
        operator_graph_wf(g),
{
    lemma_model_nodes_ok(g, p);
    lemma_model_acyclic(g, p);
    lemma_model_closed(g, p);
    reveal(is_model);
}

proof fn lemma_model_nodes_ok(g: OperatorGraph, p: WeightCuts)
    requires
        is_model(g, p),
    ensures
        operator_graph_nodes_ok(g),
{
    reveal(is_model);
}

proof fn lemma_model_acyclic(g: OperatorGraph, p: WeightCuts)
    requires
        is_model(g, p),
    ensures
        same_step_acyclic(g),
{
    reveal(is_model);
    coral_theorems::optimization::eval::lemma_ranked_each(g, |n: GraphNodeId| full_rank(n));
}

proof fn lemma_model_closed(g: OperatorGraph, p: WeightCuts)
    requires
        is_model(g, p),
    ensures
        stage_closed(g),
{
    reveal(is_model);
}

// ---------------------------------------------------------------- The certificate
/// Input 1 of node `c`: the edge to the norm.
pub open spec fn f_edge(c: GraphNodeId) -> ConsumerUse {
    ConsumerUse { consumer: c, input: 1 }
}

/// Copy `r` of the norm is read by part `r` of the sum. The reference graph's own edge names copy
/// 0, since a certificate wires every consumer edge of a copied node.
pub open spec fn norm_uses() -> IMap<ConsumerUse, nat> {
    IMap::new(
        |u: ConsumerUse| u == f_edge(n_sum()) || u == f_edge(n_part(0)) || u == f_edge(n_part(1)),
        |u: ConsumerUse|
            if u == f_edge(n_part(1)) {
                1
            } else {
                0
            },
    )
}

/// Copy `r` of the final norm is read by share `r` of the logits; the reference graph's own edge
/// (the logits') names copy 0.
pub open spec fn fnorm_uses() -> IMap<ConsumerUse, nat> {
    IMap::new(
        |u: ConsumerUse|
            u == f_edge(n_logits()) || u == f_edge(n_hpart(0)) || u == f_edge(n_hpart(1)),
        |u: ConsumerUse|
            if u == f_edge(n_hpart(1)) {
                1
            } else {
                0
            },
    )
}

/// Opaque: `lemma_full_cert` states its fields.
#[verifier::opaque]
pub open spec fn full_cert(p: WeightCuts) -> RewriteCert {
    RewriteCert {
        rewrites: IMap::new(
            |n: GraphNodeId| is_reference_graph_full(n),
            |n: GraphNodeId|
                if n == f_norm() {
                    Rewrite::Replicate { copies: 2, uses: norm_uses() }
                } else if n == g1_final_norm() {
                    Rewrite::Replicate { copies: 2, uses: fnorm_uses() }
                } else if n == n_sum() {
                    Rewrite::Partition {
                        axis: PartitionAxis::Reduction,
                        extent: p.extent,
                        parts: cut(p.half, p.extent),
                    }
                } else if n != n_logits() {
                    Rewrite::Identity
                } else {
                    Rewrite::Partition {
                        axis: PartitionAxis::Output,
                        extent: p.vocab_extent,
                        parts: cut(p.vocab_half, p.vocab_extent),
                    }
                },
        ),
    }
}

pub proof fn lemma_full_cert(p: WeightCuts)
    ensures
        forall|n: GraphNodeId| #[trigger]
            full_cert(p).rewrites.contains_key(n) <==> is_reference_graph_full(n),
        forall|n: GraphNodeId|
            is_reference_graph_full(n) && n != f_norm() && n != g1_final_norm() && n != n_sum() && n
                != n_logits() ==> #[trigger] full_cert(p).rewrites[n] == Rewrite::Identity,
        full_cert(p).rewrites[f_norm()] == (Rewrite::Replicate { copies: 2, uses: norm_uses() }),
        full_cert(p).rewrites[g1_final_norm()] == (Rewrite::Replicate {
            copies: 2,
            uses: fnorm_uses(),
        }),
        full_cert(p).rewrites[n_sum()] == (Rewrite::Partition {
            axis: PartitionAxis::Reduction,
            extent: p.extent,
            parts: cut(p.half, p.extent),
        }),
        full_cert(p).rewrites[n_logits()] == (Rewrite::Partition {
            axis: PartitionAxis::Output,
            extent: p.vocab_extent,
            parts: cut(p.vocab_half, p.vocab_extent),
        }),
{
    reveal(full_cert);
}

/// The final norm's copy: continuous, and its one consumer edge in the reference graph (the
/// logits') reads copy 0.
pub proof fn lemma_fnorm_rewrite_ok(g1: OperatorGraph, p: WeightCuts)
    requires
        is_model(g1, p),
    ensures
        rewrite_ok(g1, g1_final_norm(), full_cert(p).rewrites[g1_final_norm()]),
{
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    assert(is_reference_graph_full(g1_final_norm()) && is_reference_graph_full(n_logits()));
    assert(g1.kinds[op_fnorm()] is Continuous);
    let uses = fnorm_uses();
    assert forall|c: GraphNodeId, i: int|
        g1.nodes.contains_key(c) && 0 <= i < g1.nodes[c].inputs.len()
            && #[trigger] g1.nodes[c].inputs[i].source == g1_final_norm() implies {
        &&& uses.contains_key(ConsumerUse { consumer: c, input: i as nat })
        &&& uses[ConsumerUse { consumer: c, input: i as nat }] < 2
    } by {
        assert(is_reference_graph_full(c));
        assert(c == n_logits() && i == 1);
        assert(ConsumerUse { consumer: c, input: i as nat } == f_edge(n_logits()));
    }
}

/// A cut covers its index space: every index is in exactly one part.
pub proof fn lemma_cut_cover(half: nat, extent: nat)
    requires
        half <= extent,
    ensures
        coral_spec::optimization::preservation::parts_cover(extent, cut(half, extent)),
        coral_spec::optimization::preservation::parts_contiguous(cut(half, extent)),
{
    let ps = cut(half, extent);
    assert forall|x: nat|
        x < extent implies #[trigger] coral_spec::optimization::preservation::in_some_part(
        ps,
        x,
    ) by {
        if x < half {
            assert(ps[0].contains(x));
        } else {
            assert(ps[1].contains(x));
        }
    }
}

// ---------------------------------------------------------------- derive
/// The nodes of the optimized graph that come from node `n` of the reference graph: those on its
/// base.
#[verifier::opaque]
pub open spec fn full_expansion(n: GraphNodeId) -> IMap<GraphNodeId, GraphNode> {
    IMap::new(|m: GraphNodeId| m.base == n.base && is_full_node(m), |m: GraphNodeId| full_node(m))
}

/// `expand` gives each of the ten nodes of the reference graph its nodes of the optimized graph.
pub open spec fn expands_full(g1: OperatorGraph, cert: RewriteCert) -> bool {
    forall|n: GraphNodeId|
        is_reference_graph_full(n) ==> #[trigger] expand(g1, cert, n) == full_expansion(n)
}

/// A node of the optimized graph is on the base of one of the reference graph's nodes, and is one
/// of that node's expansion.
proof fn lemma_full_expansion(m: GraphNodeId)
    ensures
        is_full_node(m) ==> is_reference_graph_full(base_id(m)),
        is_reference_graph_full(base_id(m)) ==> (full_expansion(base_id(m)).contains_key(m)
            <==> is_full_node(m)),
        is_reference_graph_full(base_id(m)) && is_full_node(m) ==> full_expansion(base_id(m))[m]
            == full_node(m),
        is_full_node(m) ==> (is_full_load(base_id(m)) <==> is_full_load(m)),
{
    reveal(full_expansion);
}

/// Every node of `derive` is one of the optimized graph's, with its op and inputs.
proof fn lemma_full_node(g1: OperatorGraph, cert: RewriteCert, p: WeightCuts, m: GraphNodeId)
    requires
        is_model(g1, p),
        expands_full(g1, cert),
    ensures
        derive(g1, cert).nodes.contains_key(m) <==> is_full_node(m),
        is_full_node(m) ==> derive(g1, cert).nodes[m] == full_node(m),
{
    lemma_model_fields(g1, p);
    lemma_full_expansion(m);
    if is_reference_graph_full(base_id(m)) {
        assert(expand(g1, cert, base_id(m)) == full_expansion(base_id(m)));
    }
}

/// Every stage of `derive` instantiates the optimized graph's nodes of that stage.
proof fn lemma_full_stage(
    g1: OperatorGraph,
    cert: RewriteCert,
    p: WeightCuts,
    s: StageId,
    m: GraphNodeId,
)
    requires
        is_model(g1, p),
        expands_full(g1, cert),
        s == split_stage() || s == load_stage(),
    ensures
        derive(g1, cert).stages.contains_key(s),
        derive(g1, cert).stages[s].contains(m) <==> is_full_node(m) && (is_full_load(m) <==> s
            == load_stage()),
{
    lemma_full_node(g1, cert, p, m);
    lemma_full_expansion(m);
    reveal(is_model);
}

/// **The whole optimized graph is derived, not written by hand**: `derive` of the model graph and
/// the certificate is `is_full`.
pub proof fn lemma_full_derived(g1: OperatorGraph, cert: RewriteCert, p: WeightCuts)
    requires
        is_model(g1, p),
        expands_full(g1, cert),
    ensures
        is_full(derive(g1, cert)),
{
    let g = derive(g1, cert);
    let nodes = IMap::new(|n: GraphNodeId| is_full_node(n), |n: GraphNodeId| full_node(n));
    let stages = IMap::new(
        |s: StageId| s == split_stage() || s == load_stage(),
        |s: StageId|
            ISet::new(|n: GraphNodeId| is_full_node(n) && (is_full_load(n) <==> s == load_stage())),
    );
    assert(g.nodes =~= nodes) by {
        assert forall|m: GraphNodeId| #[trigger]
            g.nodes.contains_key(m) == nodes.contains_key(m) by {
            lemma_full_node(g1, cert, p, m);
        }
        assert forall|m: GraphNodeId| nodes.contains_key(m) implies #[trigger] g.nodes[m]
            == nodes[m] by {
            lemma_full_node(g1, cert, p, m);
        }
    }
    assert(g.stages =~= stages) by {
        assert(g.stages.dom() =~= stages.dom()) by {
            reveal(is_model);
        }
        assert forall|s: StageId| stages.contains_key(s) implies #[trigger] g.stages[s]
            == stages[s] by {
            assert forall|m: GraphNodeId| #[trigger]
                g.stages[s].contains(m) == stages[s].contains(m) by {
                lemma_full_stage(g1, cert, p, s, m);
            }
            assert(g.stages[s] =~= stages[s]);
        }
    }
    reveal(is_model);
    reveal(is_full);
}

} // verus!
