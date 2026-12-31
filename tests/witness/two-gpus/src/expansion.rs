//! **`expand` gives each of the ten nodes of the reference graph its nodes of the optimized graph**
//! (`expands_full`), from the core's definition of `expand`. The certificate copies the norm and
//! the final norm (two copies each), splits the sum and the logits into two parts and a combine,
//! and leaves the rest alone. Only the two partitioned nodes read an input through slices (input 0,
//! the weight), so the weight and the head weight each gain two slice nodes and no other node gains
//! any.
use crate::full::*;
use crate::head_model::*;
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::sampler::{n_pos, n_words};
use crate::token::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Which slices are read
/// Slice op `o` of node `s` is one a partitioned consumer reads: the weight's two or the head
/// weight's two.
pub open spec fn read_slice(s: GraphNodeId, o: OpId) -> bool {
    ||| s == n_w() && (o == op_slice(0) || o == op_slice(1))
    ||| s == n_hw() && (o == op_hslice(0) || o == op_hslice(1))
}

/// The certificate's partition operators: the sum's and the logits'; every other node has none.
proof fn lemma_ops_of(g1: OperatorGraph, p: WeightCuts, c: GraphNodeId)
    requires
        is_model(g1, p),
    ensures
        partition_ops_of(g1, full_cert(p), c) == if c == n_sum() {
            Some(sum_ops())
        } else if c == n_logits() {
            Some(head_ops())
        } else {
            None::<PartitionOps>
        },
{
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    assert(is_reference_graph_full(n_sum()) && is_reference_graph_full(n_logits()));
}

/// A consumer that reads slice op `o` of `s` reads a weight's slice.
proof fn lemma_slice_use(
    g1: OperatorGraph,
    p: WeightCuts,
    c: GraphNodeId,
    i: int,
    k: int,
    s: GraphNodeId,
    o: OpId,
)
    requires
        is_model(g1, p),
        slice_use(g1, full_cert(p), c, i, k, s, o),
    ensures
        read_slice(s, o),
{
    lemma_model_fields(g1, p);
    lemma_ops_of(g1, p, c);
    assert(is_reference_graph_full(c));
}

/// The sum reads the weight's slice `k` at its input 0, and the logits read the head weight's slice
/// `k`.
proof fn lemma_slice_read(g1: OperatorGraph, p: WeightCuts, k: int)
    requires
        is_model(g1, p),
        0 <= k < 2,
    ensures
        slice_use(g1, full_cert(p), n_sum(), 0, k, n_w(), op_slice(k as nat)),
        slice_use(g1, full_cert(p), n_logits(), 0, k, n_hw(), op_hslice(k as nat)),
{
    lemma_model_fields(g1, p);
    lemma_ops_of(g1, p, n_sum());
    lemma_ops_of(g1, p, n_logits());
    lemma_ops_of(g1, p, n_w());
    lemma_ops_of(g1, p, n_hw());
    assert(is_reference_graph_full(n_sum()) && is_reference_graph_full(n_logits()));
    assert(sum_ops().in_slices[0]->Some_0[k] == op_slice(k as nat));
    assert(head_ops().in_slices[0]->Some_0[k] == op_hslice(k as nat));
}

/// **The slices consumers read**: exactly the weight's two and the head weight's two.
pub proof fn lemma_slice_wanted(g1: OperatorGraph, p: WeightCuts, s: GraphNodeId, o: OpId)
    requires
        is_model(g1, p),
    ensures
        slice_wanted(g1, full_cert(p), s, o) <==> read_slice(s, o),
{
    let cert = full_cert(p);
    if slice_wanted(g1, cert, s, o) {
        let (c, i, k) = choose|c: GraphNodeId, i: int, k: int| #[trigger]
            slice_use(g1, cert, c, i, k, s, o);
        lemma_slice_use(g1, p, c, i, k, s, o);
    }
    if read_slice(s, o) {
        lemma_slice_read(g1, p, 0);
        lemma_slice_read(g1, p, 1);
        if s == n_w() {
            if o == op_slice(0) {
                assert(slice_use(g1, cert, n_sum(), 0, 0, s, o));
            } else {
                assert(slice_use(g1, cert, n_sum(), 0, 1, s, o));
            }
        } else {
            if o == op_hslice(0) {
                assert(slice_use(g1, cert, n_logits(), 0, 0, s, o));
            } else {
                assert(slice_use(g1, cert, n_logits(), 0, 1, s, o));
            }
        }
    }
}

/// The slice nodes of a node that no partitioned consumer reads sliced: none.
proof fn lemma_no_slices(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n != n_w() && n != n_hw(),
    ensures
        forall|m: GraphNodeId| !#[trigger] is_slice_node(g1, full_cert(p), n, m),
{
    assert forall|m: GraphNodeId| !#[trigger] is_slice_node(g1, full_cert(p), n, m) by {
        lemma_slice_wanted(g1, p, n, slice_op_of(full_cert(p), n, m));
    }
}

// ---------------------------------------------------------------- Each kind of node
/// A node no partitioned consumer reads sliced expands to its own rewrite's nodes alone.
proof fn lemma_expand_unsliced(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n != n_w() && n != n_hw(),
    ensures
        expand(g1, full_cert(p), n) == expand_base(g1, full_cert(p), n),
{
    let cert = full_cert(p);
    lemma_no_slices(g1, p, n);
    reveal(expand);
    assert(expand(g1, cert, n) =~= expand_base(g1, cert, n));
}

/// The inputs, the sampler: kept as they are (the sampler reads the whole logits).
proof fn lemma_expand_kept(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_x() || n == n_words() || n == n_pos() || n == n_token(),
    ensures
        expand(g1, full_cert(p), n) == full_expansion(n),
{
    lemma_expand_unsliced(g1, p, n);
    lemma_base_kept(g1, p, n);
}

/// The own rewrite of an input or the sampler: the node itself, rewired to read the current step.
proof fn lemma_base_kept(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_x() || n == n_words() || n == n_pos() || n == n_token(),
    ensures
        expand_base(g1, full_cert(p), n) == full_expansion(n),
{
    if n == n_x() || n == n_words() {
        lemma_base_rows_words(g1, p, n);
    } else {
        lemma_base_pos_token(g1, p, n);
    }
}

/// The own rewrite of an input or the sampler: the node itself, rewired to read the current step.
proof fn lemma_base_rows_words(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_x() || n == n_words(),
    ensures
        expand_base(g1, full_cert(p), n) == full_expansion(n),
{
    let cert = full_cert(p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    reveal(expand_base);
    reveal(full_expansion);
    let e = expand_base(g1, cert, n);
    let node = rewire(cert, n, n, g1.nodes[n]);
    assert(node.inputs =~= full_node(n).inputs);
    assert(e =~= full_expansion(n)) by {
        assert forall|m: GraphNodeId| #[trigger]
            e.contains_key(m) <==> full_expansion(n).contains_key(m) by {}
    }
}

/// The own rewrite of an input or the sampler: the node itself, rewired to read the current step.
proof fn lemma_base_pos_token(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_pos() || n == n_token(),
    ensures
        expand_base(g1, full_cert(p), n) == full_expansion(n),
{
    if n == n_pos() {
        lemma_base_pos(g1, p, n);
    } else {
        lemma_base_token(g1, p, n);
    }
}

/// The own rewrite of an input or the sampler: the node itself, rewired to read the current step.
proof fn lemma_base_pos(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_pos(),
    ensures
        expand_base(g1, full_cert(p), n) == full_expansion(n),
{
    let cert = full_cert(p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    reveal(expand_base);
    reveal(full_expansion);
    let e = expand_base(g1, cert, n);
    let node = rewire(cert, n, n, g1.nodes[n]);
    assert(node.inputs =~= full_node(n).inputs);
    assert(e =~= full_expansion(n)) by {
        assert forall|m: GraphNodeId| #[trigger]
            e.contains_key(m) <==> full_expansion(n).contains_key(m) by {}
    }
}

/// The own rewrite of an input or the sampler: the node itself, rewired to read the current step.
proof fn lemma_base_token(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_token(),
    ensures
        expand_base(g1, full_cert(p), n) == full_expansion(n),
{
    let cert = full_cert(p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    reveal(expand_base);
    reveal(full_expansion);
    let e = expand_base(g1, cert, n);
    let node = rewire(cert, n, n, g1.nodes[n]);
    assert(node.inputs =~= full_node(n).inputs);
    assert(e =~= full_expansion(n)) by {
        assert forall|m: GraphNodeId| #[trigger]
            e.contains_key(m) <==> full_expansion(n).contains_key(m) by {}
    }
}

/// The weights: the node itself, and the two slices its partitioned consumer reads.
proof fn lemma_expand_weight(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_w() || n == n_hw(),
    ensures
        expand(g1, full_cert(p), n) == full_expansion(n),
{
    if n == n_w() {
        lemma_expand_w(g1, p, n);
    } else {
        lemma_expand_hw(g1, p, n);
    }
}

/// The weights: the node itself, and the two slices its partitioned consumer reads.
proof fn lemma_expand_w(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_w(),
    ensures
        expand(g1, full_cert(p), n) == full_expansion(n),
{
    let cert = full_cert(p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    lemma_base_weight(g1, p, n);
    reveal(expand);
    reveal(full_expansion);
    let e = expand(g1, cert, n);
    assert forall|m: GraphNodeId| #[trigger]
        e.contains_key(m) <==> full_expansion(n).contains_key(m) by {
        lemma_slice_wanted(g1, p, n, slice_op_of(cert, n, m));
    }
    assert forall|m: GraphNodeId| e.contains_key(m) implies #[trigger] e[m] == full_expansion(
        n,
    )[m] by {
        lemma_slice_wanted(g1, p, n, slice_op_of(cert, n, m));
        if m != n {
            assert(slice_node(n, slice_op_of(cert, n, m)).inputs =~= full_node(m).inputs);
        }
    }
    assert(e =~= full_expansion(n));
}

/// The weights: the node itself, and the two slices its partitioned consumer reads.
proof fn lemma_expand_hw(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_hw(),
    ensures
        expand(g1, full_cert(p), n) == full_expansion(n),
{
    let cert = full_cert(p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    lemma_base_weight(g1, p, n);
    reveal(expand);
    reveal(full_expansion);
    let e = expand(g1, cert, n);
    assert forall|m: GraphNodeId| #[trigger]
        e.contains_key(m) <==> full_expansion(n).contains_key(m) by {
        lemma_slice_wanted(g1, p, n, slice_op_of(cert, n, m));
    }
    assert forall|m: GraphNodeId| e.contains_key(m) implies #[trigger] e[m] == full_expansion(
        n,
    )[m] by {
        lemma_slice_wanted(g1, p, n, slice_op_of(cert, n, m));
        if m != n {
            assert(slice_node(n, slice_op_of(cert, n, m)).inputs =~= full_node(m).inputs);
        }
    }
    assert(e =~= full_expansion(n));
}

/// A weight's own rewrite: the node itself, as the optimized graph has it.
proof fn lemma_base_weight(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_w() || n == n_hw(),
    ensures
        forall|m: GraphNodeId| #[trigger]
            expand_base(g1, full_cert(p), n).contains_key(m) <==> m == n,
        expand_base(g1, full_cert(p), n)[n] == full_node(n),
{
    let cert = full_cert(p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    reveal(expand_base);
    assert(rewire(cert, n, n, g1.nodes[n]).inputs =~= full_node(n).inputs);
}

/// The norms: three nodes, each reading the current step's value of what the reference graph's norm
/// reads.
proof fn lemma_expand_copied(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == f_norm() || n == g1_final_norm(),
    ensures
        expand(g1, full_cert(p), n) == full_expansion(n),
{
    lemma_expand_unsliced(g1, p, n);
    lemma_base_copied(g1, p, n);
}

/// A norm's own rewrite: its two copies and itself.
proof fn lemma_base_copied(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == f_norm() || n == g1_final_norm(),
    ensures
        expand_base(g1, full_cert(p), n) == full_expansion(n),
{
    if n == f_norm() {
        lemma_base_norm(g1, p, n);
    } else {
        lemma_base_fnorm(g1, p, n);
    }
}

/// A norm's own rewrite: its two copies and itself.
proof fn lemma_base_norm(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == f_norm(),
    ensures
        expand_base(g1, full_cert(p), n) == full_expansion(n),
{
    let cert = full_cert(p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    reveal(expand_base);
    reveal(full_expansion);
    let e = expand_base(g1, cert, n);
    assert forall|m: GraphNodeId| #[trigger]
        e.contains_key(m) <==> full_expansion(n).contains_key(m) by {}
    assert forall|m: GraphNodeId| e.contains_key(m) implies #[trigger] e[m] == full_expansion(
        n,
    )[m] by {
        assert(rewire(cert, n, m, g1.nodes[n]).inputs =~= full_node(m).inputs);
    }
    assert(e =~= full_expansion(n));
}

/// A norm's own rewrite: its two copies and itself.
proof fn lemma_base_fnorm(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == g1_final_norm(),
    ensures
        expand_base(g1, full_cert(p), n) == full_expansion(n),
{
    let cert = full_cert(p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    reveal(expand_base);
    reveal(full_expansion);
    let e = expand_base(g1, cert, n);
    assert forall|m: GraphNodeId| #[trigger]
        e.contains_key(m) <==> full_expansion(n).contains_key(m) by {}
    assert forall|m: GraphNodeId| e.contains_key(m) implies #[trigger] e[m] == full_expansion(
        n,
    )[m] by {
        assert(rewire(cert, n, m, g1.nodes[n]).inputs =~= full_node(m).inputs);
    }
    assert(e =~= full_expansion(n));
}

/// Part `k` of the sum reads the weight's slice `k` and copy `k` of the norm; part `k` of the
/// logits reads the head weight's slice `k` and copy `k` of the final norm.
proof fn lemma_part_inputs(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId, k: nat)
    requires
        is_model(g1, p),
        n == n_sum() || n == n_logits(),
        k < 2,
    ensures
        part_node(g1, full_cert(p), n, partition_ops_of(g1, full_cert(p), n)->Some_0, k)
            == full_node(nid(n.base, k + 1)),
{
    if n == n_sum() {
        lemma_part_inputs_sum(g1, p, k);
    } else {
        lemma_part_inputs_logits(g1, p, k);
    }
}

/// Part `k` of the sum.
proof fn lemma_part_inputs_sum(g1: OperatorGraph, p: WeightCuts, k: nat)
    requires
        is_model(g1, p),
        k < 2,
    ensures
        part_node(g1, full_cert(p), n_sum(), partition_ops_of(g1, full_cert(p), n_sum())->Some_0, k)
            == full_node(nid(n_sum().base, k + 1)),
{
    let (cert, n) = (full_cert(p), n_sum());
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    lemma_ops_of(g1, p, n);
    lemma_ops_of(g1, p, n_w());
    assert(is_reference_graph_full(n));
    let part = part_node(g1, cert, n, partition_ops_of(g1, cert, n)->Some_0, k);
    assert(norm_uses().contains_key(f_edge(n_part(k))) && norm_uses()[f_edge(n_part(k))] == k);
    assert(part.inputs[0] == loaded(n_slice(k)));
    assert(part.inputs[1] == cur(n_norm(k)));
    assert(part.inputs =~= full_node(nid(n.base, k + 1)).inputs);
}

/// Part `k` of the logits.
proof fn lemma_part_inputs_logits(g1: OperatorGraph, p: WeightCuts, k: nat)
    requires
        is_model(g1, p),
        k < 2,
    ensures
        part_node(
            g1,
            full_cert(p),
            n_logits(),
            partition_ops_of(g1, full_cert(p), n_logits())->Some_0,
            k,
        ) == full_node(nid(n_logits().base, k + 1)),
{
    let (cert, n) = (full_cert(p), n_logits());
    lemma_logits_part_in(g1, p, k);
    let part = part_node(g1, cert, n, partition_ops_of(g1, cert, n)->Some_0, k);
    assert(part.inputs =~= full_node(nid(n.base, k + 1)).inputs);
}

/// Part `k` of the logits reads the head weight's slice `k` and copy `k` of the final norm.
proof fn lemma_logits_part_in(g1: OperatorGraph, p: WeightCuts, k: nat)
    requires
        is_model(g1, p),
        k < 2,
    ensures
        ({
            let part = part_node(
                g1,
                full_cert(p),
                n_logits(),
                partition_ops_of(g1, full_cert(p), n_logits())->Some_0,
                k,
            );
            &&& part.op == op_hpart(k)
            &&& part.inputs.len() == 2
            &&& part.inputs[0] == loaded(n_hslice(k))
            &&& part.inputs[1] == cur(n_fnorm(k))
        }),
{
    let (cert, n) = (full_cert(p), n_logits());
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    lemma_ops_of(g1, p, n);
    lemma_ops_of(g1, p, n_hw());
    assert(is_reference_graph_full(n));
    let part = part_node(g1, cert, n, partition_ops_of(g1, cert, n)->Some_0, k);
    assert(fnorm_uses().contains_key(f_edge(n_hpart(k))) && fnorm_uses()[f_edge(n_hpart(k))] == k);
    assert(part.inputs[0] == loaded(n_hslice(k)));
    assert(part.inputs[1] == cur(n_fnorm(k)));
}

/// The sum and the logits: the combine over the two parts, and the two parts.
proof fn lemma_expand_split(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_sum() || n == n_logits(),
    ensures
        expand(g1, full_cert(p), n) == full_expansion(n),
{
    lemma_expand_unsliced(g1, p, n);
    lemma_base_split(g1, p, n);
}

/// A partitioned node's own rewrite: the combine and its two parts.
proof fn lemma_base_split(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_sum() || n == n_logits(),
    ensures
        expand_base(g1, full_cert(p), n) == full_expansion(n),
{
    if n == n_sum() {
        lemma_base_sum(g1, p, n);
    } else {
        lemma_base_logits(g1, p, n);
    }
}

/// A partitioned node's own rewrite: the combine and its two parts.
proof fn lemma_base_sum(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_sum(),
    ensures
        expand_base(g1, full_cert(p), n) == full_expansion(n),
{
    let e = expand_base(g1, full_cert(p), n);
    lemma_base_sum_dom(g1, p, n);
    lemma_base_sum_val(g1, p, n);
    assert(e =~= full_expansion(n));
}

/// The partitioned node's own rewrite has the nodes of its expansion.
proof fn lemma_base_sum_dom(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_sum(),
    ensures
        forall|m: GraphNodeId| #[trigger]
            expand_base(g1, full_cert(p), n).contains_key(m) <==> full_expansion(n).contains_key(m),
{
    let cert = full_cert(p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    lemma_ops_of(g1, p, n);
    assert(is_reference_graph_full(n));
    reveal(expand_base);
    reveal(full_expansion);
    let e = expand_base(g1, cert, n);
    assert forall|m: GraphNodeId| #[trigger]
        e.contains_key(m) <==> full_expansion(n).contains_key(m) by {}
}

/// The partitioned node's own rewrite gives each node of its expansion the optimized graph's node:
/// the combine, then the parts.
proof fn lemma_base_sum_val(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_sum(),
    ensures
        forall|m: GraphNodeId| #[trigger]
            expand_base(g1, full_cert(p), n).contains_key(m) ==> expand_base(g1, full_cert(p), n)[m]
                == full_expansion(n)[m],
{
    lemma_part_inputs(g1, p, n, 0);
    lemma_part_inputs(g1, p, n, 1);
    let cert = full_cert(p);
    lemma_full_cert(p);
    lemma_ops_of(g1, p, n);
    assert(is_reference_graph_full(n));
    reveal(expand_base);
    reveal(full_expansion);
    let e = expand_base(g1, cert, n);
    let po = partition_ops_of(g1, cert, n)->Some_0;
    assert(combine_node(n.base, po.combine, 2).inputs =~= full_node(n).inputs);
    assert forall|m: GraphNodeId| e.contains_key(m) implies #[trigger] e[m] == full_expansion(
        n,
    )[m] by {
        if m.sub != 0 {
            assert(m == nid(n.base, ((m.sub - 1) as nat) + 1));
        }
    }
}

/// A partitioned node's own rewrite: the combine and its two parts.
proof fn lemma_base_logits(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_logits(),
    ensures
        expand_base(g1, full_cert(p), n) == full_expansion(n),
{
    let e = expand_base(g1, full_cert(p), n);
    lemma_base_logits_dom(g1, p, n);
    lemma_base_logits_val(g1, p, n);
    assert(e =~= full_expansion(n));
}

/// The partitioned node's own rewrite has the nodes of its expansion.
proof fn lemma_base_logits_dom(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_logits(),
    ensures
        forall|m: GraphNodeId| #[trigger]
            expand_base(g1, full_cert(p), n).contains_key(m) <==> full_expansion(n).contains_key(m),
{
    let cert = full_cert(p);
    lemma_model_fields(g1, p);
    lemma_full_cert(p);
    lemma_ops_of(g1, p, n);
    assert(is_reference_graph_full(n));
    reveal(expand_base);
    reveal(full_expansion);
    let e = expand_base(g1, cert, n);
    assert forall|m: GraphNodeId| #[trigger]
        e.contains_key(m) <==> full_expansion(n).contains_key(m) by {}
}

/// The partitioned node's own rewrite gives each node of its expansion the optimized graph's node:
/// the combine, then the parts.
proof fn lemma_base_logits_val(g1: OperatorGraph, p: WeightCuts, n: GraphNodeId)
    requires
        is_model(g1, p),
        n == n_logits(),
    ensures
        forall|m: GraphNodeId| #[trigger]
            expand_base(g1, full_cert(p), n).contains_key(m) ==> expand_base(g1, full_cert(p), n)[m]
                == full_expansion(n)[m],
{
    lemma_part_inputs(g1, p, n, 0);
    lemma_part_inputs(g1, p, n, 1);
    let cert = full_cert(p);
    lemma_full_cert(p);
    lemma_ops_of(g1, p, n);
    assert(is_reference_graph_full(n));
    reveal(expand_base);
    reveal(full_expansion);
    let e = expand_base(g1, cert, n);
    let po = partition_ops_of(g1, cert, n)->Some_0;
    assert(combine_node(n.base, po.combine, 2).inputs =~= full_node(n).inputs);
    assert forall|m: GraphNodeId| e.contains_key(m) implies #[trigger] e[m] == full_expansion(
        n,
    )[m] by {
        if m.sub != 0 {
            assert(m == nid(n.base, ((m.sub - 1) as nat) + 1));
        }
    }
}

/// **`expand` gives each of the ten nodes of the reference graph its nodes of the optimized
/// graph.**
pub proof fn lemma_split_expands(g1: OperatorGraph, p: WeightCuts)
    requires
        is_model(g1, p),
    ensures
        expands_full(g1, full_cert(p)),
{
    assert forall|n: GraphNodeId| is_reference_graph_full(n) implies #[trigger] expand(
        g1,
        full_cert(p),
        n,
    ) == full_expansion(n) by {
        if n == n_x() || n == n_words() || n == n_pos() || n == n_token() {
            lemma_expand_kept(g1, p, n);
        } else if n == n_w() || n == n_hw() {
            lemma_expand_weight(g1, p, n);
        } else if n == f_norm() || n == g1_final_norm() {
            lemma_expand_copied(g1, p, n);
        } else {
            lemma_expand_split(g1, p, n);
        }
    }
}

} // verus!
