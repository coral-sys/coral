//! What the startup check decides of the graph and its certificate. No node is rewritten, so the
//! derived graph has the nodes, the kinds and the stages of the reference graph
//! (`lemma_optimized_graph_same`), and the certificate passes the data check of a rewrite
//! (`lemma_admissible`).
use crate::model::*;
use crate::plans::*;
#[cfg(verus_keep_ghost)]
use coral_decode_rules::block::graph::node;
use coral_spec::execution::plan_verifier::*;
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

/// The derived graph of the deployment.
pub open spec fn block_optimized_graph() -> OperatorGraph {
    derive(block_reference_graph(), block_cert())
}

/// The certificate leaves every node as it is.
proof fn lemma_kept(n: GraphNodeId)
    ensures
        rewrite_of(block_cert(), n) is Identity,
{
}

/// No consumer reads a slice.
proof fn lemma_no_slice(n: GraphNodeId, m: GraphNodeId)
    ensures
        !is_slice_node(block_reference_graph(), block_cert(), n, m),
{
    assert forall|c: GraphNodeId, i: int, k: int, s: GraphNodeId, o: OpId|
        !#[trigger] slice_use(block_reference_graph(), block_cert(), c, i, k, s, o) by {
        lemma_kept(c);
    }
}

/// Node `n` becomes itself alone, and reads what it read.
proof fn lemma_expand_one(n: GraphNodeId)
    requires
        is_node(n),
    ensures
        forall|m: GraphNodeId| #[trigger]
            expand(block_reference_graph(), block_cert(), n).contains_key(m) <==> m == n,
        expand(block_reference_graph(), block_cert(), n)[n] == node_at(n.base),
{
    reveal(expand);
    reveal(expand_base);
    let (g, c) = (block_reference_graph(), block_cert());
    lemma_kept(n);
    let base = expand_base(g, c, n);
    assert forall|m: GraphNodeId| #[trigger] base.contains_key(m) <==> m == n by {}
    assert(base[n] == rewire(c, n, n, g.nodes[n]));
    assert forall|m: GraphNodeId| #[trigger] expand(g, c, n).contains_key(m) <==> m == n by {
        lemma_no_slice(n, m);
        assert(expand(g, c, n).contains_key(m) <==> base.contains_key(m) || is_slice_node(
            g,
            c,
            n,
            m,
        ));
    }
    assert(expand(g, c, n)[n] == base[n]);
    let (r, x) = (rewire(c, n, n, g.nodes[n]), node_at(n.base));
    assert(r.inputs =~= x.inputs) by {
        assert forall|i: int| 0 <= i < x.inputs.len() implies #[trigger] r.inputs[i]
            == x.inputs[i] by {
            lemma_kept(base_id(x.inputs[i].source));
            assert(x.inputs[i].source.sub == 0);
        }
    }
    assert(r == x);
}

/// **The derived graph has the reference graph's nodes, kinds and stages.**
pub proof fn lemma_optimized_graph_same()
    ensures
        block_optimized_graph() == optimized_graph(block_d()),
        block_optimized_graph().nodes == block_reference_graph().nodes,
        block_optimized_graph().kinds == block_reference_graph().kinds,
        block_optimized_graph().stages == block_reference_graph().stages,
        block_optimized_graph().outputs == block_reference_graph().outputs,
        block_optimized_graph().padding == no_padding(),
{
    lemma_block_deployment();
    let (g, h) = (block_reference_graph(), block_optimized_graph());
    assert forall|m: GraphNodeId| #[trigger] h.nodes.contains_key(m) <==> is_node(m) by {
        if is_node(base_id(m)) {
            lemma_expand_one(base_id(m));
        }
    }
    assert forall|m: GraphNodeId| is_node(m) implies #[trigger] h.nodes[m] == g.nodes[m] by {
        assert(base_id(m) == m);
        lemma_expand_one(m);
    }
    assert(h.nodes =~= g.nodes);
    assert forall|s: StageId| s.0 < 3 implies #[trigger] h.stages[s] == g.stages[s] by {
        assert(h.stages[s] =~= g.stages[s]) by {
            assert forall|m: GraphNodeId| #[trigger]
                h.stages[s].contains(m) <==> g.stages[s].contains(m) by {
                if is_node(m) {
                    assert(base_id(m) == m);
                }
            }
        }
    }
    assert(h.stages =~= g.stages);
}

/// A graph with the reference graph's tables has the shape that a step graph needs.
proof fn lemma_shape(g: OperatorGraph)
    requires
        g.nodes == block_reference_graph().nodes,
        g.kinds == block_reference_graph().kinds,
        g.stages == block_reference_graph().stages,
        g.outputs == block_reference_graph().outputs,
        g.padding == no_padding(),
    ensures
        operator_graph_shape_ok(g),
{
    lemma_no_padding(g);
    let rank = |n: GraphNodeId| n.base;
    coral_theorems::optimization::eval::lemma_ranked_each(g, rank);
}

/// **The certificate passes the data check of a rewrite** (`admissible_data`).
pub proof fn lemma_admissible()
    ensures
        admissible_data(block_reference_graph(), block_cert()),
{
    let (g, c) = (block_reference_graph(), block_cert());
    lemma_optimized_graph_same();
    lemma_shape(g);
    lemma_shape(block_optimized_graph());
    assert forall|n: GraphNodeId| rewrite_of(c, n) is Identity by {
        lemma_kept(n);
    }
    assert forall|c1: GraphNodeId, i: int, k: int, s: GraphNodeId, o: OpId|
        !#[trigger] slice_use(g, c, c1, i, k, s, o) by {
        lemma_kept(c1);
    }
    assert(laws_cover(g, c)) by {
        assert forall|b: GraphNodeId| law_of(g, c, b) is None by {
            lemma_kept(b);
        }
    }
}

} // verus!
