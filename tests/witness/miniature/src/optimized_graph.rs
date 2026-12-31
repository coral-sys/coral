//! The optimized graph (`derive` of the reference graph and the certificate) as a table, and the
//! proof that core's `expand` yields it. `b1_optimized_graph_shape(g)` says `g` holds exactly the
//! nodes of the miniature's optimized graph (`b1_optimized_graph_id`, each
//! `b1_optimized_graph_node`), the reference graph's kinds and stages; `lemma_b1_expand_facts`
//! proves, against core's `expand` / `derive`, that every node of the reference graph expands to
//! `b1_expansion` and that the optimized graph's lengths are the reference graph's
//! (`b1_expand_facts`), so `derive(b1_reference_graph(), b1_cert())` has that shape. Nothing about
//! the rewritten graph is assumed.
use coral_spec::execution::plan_verifier::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::expand_lemmas::lemmas::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use crate::deployment::*;
use crate::model::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The optimized graph as a table
/// The nodes of the optimized graph: every node of the reference graph, the norm's two copies (base
/// 2) and `mlp`'s two parts (base 11).
pub open spec fn b1_optimized_graph_id(m: GraphNodeId) -> bool {
    ||| m.sub == 0 && m.base < b1_n_nodes()
    ||| (m.base == 2 || m.base == 11) && 1 <= m.sub <= 2
}

/// Each node of the optimized graph: `kv` reads norm copy 0 and `q` copy 1; `mlp` is the sum of its
/// two parts, each of which reads its inputs whole; a copy, and every other node, is its node of
/// the reference graph.
#[verifier::opaque]
pub open spec fn b1_optimized_graph_node(m: GraphNodeId) -> GraphNode {
    if m.base == 4 {
        b1_binary_node(b1_op_matvec(), b1_cur(b1_n2_norm(0)), b1_load(b1_n_w_attn()))
    } else if m.base == 6 {
        b1_binary_node(b1_op_mul(), b1_cur(b1_n2_norm(1)), b1_load(b1_n_table()))
    } else if m.base == 11 && m.sub == 0 {
        b1_binary_node(b1_op_add(), b1_cur(b1_n2_mlp(0)), b1_cur(b1_n2_mlp(1)))
    } else if m.base == 11 {
        b1_binary_node(
            b1_op_mlp_part((m.sub - 1) as nat),
            b1_cur(b1_n_act()),
            b1_load(b1_n_w_mlp()),
        )
    } else {
        b1_node_of(m.base)
    }
}

/// The optimized graph holds the table's nodes, the reference graph's kinds, and instantiates in
/// each stage the nodes derived from that stage's nodes of the reference graph.
#[verifier::opaque]
pub open spec fn b1_optimized_graph_shape(g: OperatorGraph) -> bool {
    &&& forall|m: GraphNodeId|
        #![trigger g.nodes.contains_key(m)]
        #![trigger b1_optimized_graph_node(m)]
        b1_optimized_graph_id(m) ==> g.nodes.contains_key(m) && g.nodes[m]
            == b1_optimized_graph_node(m)
    &&& forall|o: OpId| #[trigger] g.kinds.contains_key(o) == (o.0 < b1_n_ops())
    &&& forall|o: OpId| o.0 < b1_n_ops() ==> #[trigger] g.kinds[o] == b1_kind_of_op(o)
    &&& forall|s: StageId| #[trigger]
        g.stages.contains_key(s) == (s == b1_stage_prefill() || s == b1_stage_decode() || s
            == b1_stage_load())
    &&& forall|m: GraphNodeId|
        b1_optimized_graph_id(m) ==> #[trigger] g.stages[b1_stage_load()].contains(m) == b1_in_load(
            m.base,
        )
    &&& forall|m: GraphNodeId|
        b1_optimized_graph_id(m) ==> #[trigger] g.stages[b1_stage_prefill()].contains(m)
            == b1_in_prefill(m.base)
    &&& forall|m: GraphNodeId|
        b1_optimized_graph_id(m) ==> #[trigger] g.stages[b1_stage_decode()].contains(m)
            == b1_in_decode(m.base)
}

/// One node of an optimized graph of that shape.
pub proof fn lemma_b1_optimized_graph_at(g: OperatorGraph, m: GraphNodeId)
    requires
        b1_optimized_graph_shape(g),
        b1_optimized_graph_id(m),
    ensures
        g.nodes.contains_key(m),
        g.nodes[m] == b1_optimized_graph_node(m),
{
    reveal(b1_optimized_graph_shape);
}

/// One op's kind.
pub proof fn lemma_b1_optimized_graph_kind(g: OperatorGraph, o: OpId)
    requires
        b1_optimized_graph_shape(g),
        o.0 < b1_n_ops(),
    ensures
        g.kinds.contains_key(o),
        g.kinds[o] == b1_kind_of_op(o),
{
    reveal(b1_optimized_graph_shape);
}

// ---------------------------------------------------------------- The shape from the expansion
/// What node `b` of the reference graph becomes: itself and two copies or parts for the norm and
/// `mlp`, else itself alone.
pub open spec fn b1_expansion(b: nat) -> IMap<GraphNodeId, GraphNode> {
    IMap::new(
        |m: GraphNodeId| m.base == b && (m.sub == 0 || (b == 2 || b == 11) && m.sub <= 2),
        |m: GraphNodeId| b1_optimized_graph_node(m),
    )
}

/// The optimized graph has the shape once each node of the reference graph expands as
/// `b1_expansion` says.
pub proof fn lemma_b1_optimized_graph_shape_from_expand()
    requires
        forall|b: nat|
            b < b1_n_nodes() ==> #[trigger] expand(b1_reference_graph(), b1_cert(), b1_nid(b))
                == b1_expansion(b),
    ensures
        b1_optimized_graph_shape(derive(b1_reference_graph(), b1_cert())),
{
    reveal(b1_optimized_graph_shape);
    let (g1, c) = (b1_reference_graph(), b1_cert());
    let g = derive(g1, c);
    assert forall|m: GraphNodeId| b1_optimized_graph_id(m) implies g.nodes.contains_key(m)
        && g.nodes[m] == b1_optimized_graph_node(m) by {
        assert(base_id(m) == b1_nid(m.base));
        lemma_b1_reference_graph_node(b1_nid(m.base));
        assert(expand(g1, c, b1_nid(m.base)) == b1_expansion(m.base));
    }
    assert forall|o: OpId| #[trigger] g.kinds.contains_key(o) == (o.0 < b1_n_ops()) by {
        lemma_b1_reference_graph_kind(o);
    }
    assert forall|o: OpId| o.0 < b1_n_ops() implies #[trigger] g.kinds[o] == b1_kind_of_op(o) by {
        lemma_b1_reference_graph_kind(o);
    }
    assert forall|s: StageId| #[trigger]
        g.stages.contains_key(s) == (s == b1_stage_prefill() || s == b1_stage_decode() || s
            == b1_stage_load()) by {
        lemma_b1_reference_graph_stage(s, b1_nid(0));
    }
    assert forall|m: GraphNodeId|
        b1_optimized_graph_id(m) implies #[trigger] g.stages[b1_stage_load()].contains(m)
        == b1_in_load(m.base) by {
        assert(base_id(m) == b1_nid(m.base));
        lemma_b1_reference_graph_stage(b1_stage_load(), b1_nid(m.base));
        assert(g.nodes.contains_key(m));
    }
    assert forall|m: GraphNodeId|
        b1_optimized_graph_id(m) implies #[trigger] g.stages[b1_stage_prefill()].contains(m)
        == b1_in_prefill(m.base) by {
        assert(base_id(m) == b1_nid(m.base));
        lemma_b1_reference_graph_stage(b1_stage_prefill(), b1_nid(m.base));
        assert(g.nodes.contains_key(m));
    }
    assert forall|m: GraphNodeId|
        b1_optimized_graph_id(m) implies #[trigger] g.stages[b1_stage_decode()].contains(m)
        == b1_in_decode(m.base) by {
        assert(base_id(m) == b1_nid(m.base));
        lemma_b1_reference_graph_stage(b1_stage_decode(), b1_nid(m.base));
        assert(g.nodes.contains_key(m));
    }
}

// ---------------------------------------------------------------- The expansion facts
/// What the certificate does to the miniature's graph: every node of the reference graph expands to
/// `b1_expansion`, and the optimized graph's lengths are the reference graph's.
#[verifier::opaque]
pub open spec fn b1_expand_facts() -> bool {
    &&& forall|b: nat|
        b < b1_n_nodes() ==> #[trigger] expand(b1_reference_graph(), b1_cert(), b1_nid(b))
            == b1_expansion(b)
    &&& optimized_graph(b1_deployment()).lens == b1_lens()
}

// ---------------------------------------------------------------- The certificate
/// Every node's rewrite: `norm` copied twice, `mlp` split in two, the rest unchanged.
pub proof fn lemma_b1x_rewrite(n: GraphNodeId)
    ensures
        n == b1_n_norm() ==> rewrite_of(b1_cert(), n) == (Rewrite::Replicate {
            copies: 2,
            uses: b1_norm_uses(),
        }),
        n == b1_n_mlp() ==> rewrite_of(b1_cert(), n) == (Rewrite::Partition {
            axis: PartitionAxis::Reduction,
            extent: b1_hid(),
            parts: b1_mlp_parts(),
        }),
        n != b1_n_norm() && n != b1_n_mlp() ==> rewrite_of(b1_cert(), n) == Rewrite::Identity,
{
    lemma_b1_cert_rewrites(n);
}

/// The only partitioned node is `mlp`, with the miniature's part operators.
pub proof fn lemma_b1x_ops(n: GraphNodeId)
    ensures
        partition_ops_of(b1_reference_graph(), b1_cert(), n) == if n == b1_n_mlp() {
            Some(b1_part_ops())
        } else {
            None
        },
{
    reveal(b1_node_of);
    lemma_b1x_rewrite(n);
    lemma_b1_reference_graph_node(b1_n_mlp());
    lemma_b1_reference_graph_laws(LawId(0), b1_reference_graph().nodes, n);
}

/// No consumer reads a slice.
pub proof fn lemma_b1x_no_slices(s: GraphNodeId, o: OpId)
    ensures
        !slice_wanted(b1_reference_graph(), b1_cert(), s, o),
{
    assert forall|c: GraphNodeId, i: int, k: int|
        !(#[trigger] slice_use(b1_reference_graph(), b1_cert(), c, i, k, s, o)) by {
        lemma_b1x_ops(c);
        let po = b1_part_ops();
        assert(po.in_slices.len() == 2 && po.in_slices[0] is None && po.in_slices[1] is None);
    }
}

// ---------------------------------------------------------------- Reads
/// What input `i` of node `me` of the optimized graph, for consumer `c`, reads of source `s`:
/// `norm`'s copy for `kv` and `q`, else `s`.
pub proof fn lemma_b1x_read(c: GraphNodeId, me: GraphNodeId, i: nat, s: GraphNodeId)
    requires
        s.sub == 0,
    ensures
        s != b1_n_norm() ==> read_of(b1_cert(), c, me, i, s) == s,
        s == b1_n_norm() && me == b1_n_kv() && i == 0 ==> read_of(b1_cert(), c, me, i, s)
            == b1_n2_norm(0),
        s == b1_n_norm() && me == b1_n_q() && i == 0 ==> read_of(b1_cert(), c, me, i, s)
            == b1_n2_norm(1),
{
    assert(base_id(s) == s);
    lemma_b1x_rewrite(s);
}

/// The inputs of a rewired node of the reference graph that is not `mlp`, as the miniature's
/// optimized graph has them.
pub proof fn lemma_b1x_rewire(b: nat, me: GraphNodeId)
    requires
        b < b1_n_nodes(),
        b != 11,
        me.base == b,
        me.sub == 0 || b == 2,
    ensures
        rewire(b1_cert(), b1_nid(b), me, b1_node_of(b)) == b1_optimized_graph_node(me),
{
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
    let (c, x) = (b1_nid(b), b1_node_of(b));
    let y = rewire(b1_cert(), c, me, x);
    let z = b1_optimized_graph_node(me);
    lemma_rewire(b1_cert(), c, me, x);
    assert(y.op == z.op && y.inputs.len() == z.inputs.len());
    assert forall|i: int| 0 <= i < y.inputs.len() implies y.inputs[i] == z.inputs[i] by {
        lemma_b1x_read(c, me, i as nat, x.inputs[i].source);
        assert(i == 0 || i == 1);
    }
    assert(y.inputs =~= z.inputs);
}

/// `mlp`'s combine and its two parts, as the miniature's optimized graph has them.
pub proof fn lemma_b1x_mlp(me: GraphNodeId)
    requires
        me.base == 11 && me.sub <= 2,
    ensures
        me.sub == 0 ==> combine_node(11, b1_op_add(), 2) == b1_optimized_graph_node(me),
        me.sub > 0 ==> part_node(
            b1_reference_graph(),
            b1_cert(),
            b1_n_mlp(),
            b1_part_ops(),
            (me.sub - 1) as nat,
        ) == b1_optimized_graph_node(me),
{
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
    let z = b1_optimized_graph_node(me);
    if me.sub == 0 {
        assert(combine_node(11, b1_op_add(), 2).inputs =~= z.inputs);
    } else {
        let k = (me.sub - 1) as nat;
        let po = b1_part_ops();
        lemma_b1_reference_graph_node(b1_n_mlp());
        let y = part_node(b1_reference_graph(), b1_cert(), b1_n_mlp(), po, k);
        assert(po.parts[k as int] == b1_op_mlp_part(k)) by {
            assert(k == 0 || k == 1);
        }
        assert(po.in_slices.len() == 2 && po.in_slices[0] is None && po.in_slices[1] is None);
        lemma_b1x_read(b1_n_mlp(), me, 0, b1_n_act());
        lemma_b1x_read(b1_n_mlp(), me, 1, b1_n_w_mlp());
        assert(y.inputs =~= z.inputs);
    }
}

// ---------------------------------------------------------------- The expansion
/// One id of one node's expansion.
pub proof fn lemma_b1x_expand_at(b: nat, m: GraphNodeId)
    requires
        b < b1_n_nodes(),
    ensures
        expand(b1_reference_graph(), b1_cert(), b1_nid(b)).contains_key(m) == b1_expansion(
            b,
        ).contains_key(m),
        b1_expansion(b).contains_key(m) ==> expand(b1_reference_graph(), b1_cert(), b1_nid(b))[m]
            == b1_optimized_graph_node(m),
{
    let (g, c, n) = (b1_reference_graph(), b1_cert(), b1_nid(b));
    lemma_b1_reference_graph_node(n);
    lemma_b1x_rewrite(n);
    lemma_expand(g, c, n, m);
    lemma_b1x_no_slices(n, slice_op_of(c, n, m));
    lemma_expand_cases(g, c, n, m);
    if b == 11 {
        assert(b1_node_of(11).op == b1_op_matvec()) by {
            reveal(b1_node_of);
        }
        lemma_b1_reference_graph_laws(LawId(0), g.nodes, n);
        assert(b1_mlp_parts().len() == 2);
        if m.base == 11 && m.sub <= 2 {
            lemma_b1x_mlp(m);
        }
    } else if b1_expansion(b).contains_key(m) {
        lemma_b1x_rewire(b, m);
    }
}

/// The optimized graph's length of a value is its base node's, whatever the sub.
pub proof fn lemma_b1x_len(id: ValueId)
    ensures
        (derive(b1_reference_graph(), b1_cert()).lens)(id) == b1_lens()(id),
{
    let (g, c, b) = (b1_reference_graph(), b1_cert(), base_id(id.node));
    lemma_derive_fields(g, c);
    lemma_b1_reference_graph_lens();
    lemma_b1x_rewrite(b);
    lemma_b1x_no_slices(b, slice_op_of(c, b, id.node));
    reveal(expand_len);
}

/// **The miniature's expansion facts hold**: nothing about the rewritten graph is assumed.
pub proof fn lemma_b1_expand_facts()
    ensures
        b1_expand_facts(),
{
    reveal(b1_expand_facts);
    lemma_b1_deployment();
    let (g, c) = (b1_reference_graph(), b1_cert());
    assert forall|b: nat| b < b1_n_nodes() implies #[trigger] expand(g, c, b1_nid(b))
        == b1_expansion(b) by {
        let (e, z) = (expand(g, c, b1_nid(b)), b1_expansion(b));
        assert forall|m: GraphNodeId| #[trigger] e.contains_key(m) == z.contains_key(m) by {
            lemma_b1x_expand_at(b, m);
        }
        assert forall|m: GraphNodeId| e.contains_key(m) implies #[trigger] e[m] == z[m] by {
            lemma_b1x_expand_at(b, m);
        }
        assert(e =~= z);
    }
    let (f, h) = (derive(g, c).lens, b1_lens());
    assert forall|id: ValueId| #[trigger] f(id) == h(id) by {
        lemma_b1x_len(id);
    }
    assert(f =~= h);
}

// ---------------------------------------------------------------- The optimized graph's nodes
/// The optimized graph holds only the table's nodes.
pub proof fn lemma_b1_optimized_graph_only(m: GraphNodeId)
    requires
        b1_expand_facts(),
        optimized_graph(b1_deployment()).nodes.contains_key(m),
    ensures
        b1_optimized_graph_id(m),
{
    reveal(b1_expand_facts);
    lemma_b1_deployment();
    let (g1, c) = (b1_reference_graph(), b1_cert());
    let bm = base_id(m);
    lemma_b1_reference_graph_node(bm);
    assert(g1.nodes.contains_key(bm) && expand(g1, c, bm).contains_key(m));
    assert(bm == b1_nid(m.base));
    assert(expand(g1, c, b1_nid(m.base)) == b1_expansion(m.base));
}

} // verus!
