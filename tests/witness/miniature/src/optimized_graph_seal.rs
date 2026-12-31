//! The `seal_data` / `admissible_data` clauses that read the optimized graph: no unit binds a
//! client input or a weight as a body node (`bodies_not_leaves`: every body node is a table node of
//! the optimized graph computing a Continuous or Discrete op), and the optimized graph has the DAG
//! shape (`operator_graph_shape_ok`: well-formed nodes, same-step acyclic by
//! `b1_optimized_graph_rank` with `mlp`'s parts before their sum, stage-closed, and no padding
//! since the optimized graph has no history). The optimized graph's shape comes from
//! `optimized_graph::lemma_b1_expand_facts`.
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::*;
use crate::contracts_table_copy_head::*;
use crate::deployment::*;
use crate::optimized_graph::*;
use crate::admissible::*;
use crate::model::*;
use crate::plans::*;
use crate::seal::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- bodies_not_leaves
/// A body node is a table node of the optimized graph computing an op that is not a leaf.
#[verifier::opaque]
pub open spec fn b1_body_node_ok(n: GraphNodeId) -> bool {
    &&& b1_optimized_graph_id(n)
    &&& b1_optimized_graph_node(n).op.0 < b1_n_ops()
    &&& !(b1_kind_of_op(b1_optimized_graph_node(n).op) is ClientInput)
    &&& !(b1_kind_of_op(b1_optimized_graph_node(n).op) is Weight)
}

/// The load plan's body node (the table).
proof fn lemma_b1_body_load(bi: int)
    requires
        0 <= bi < b1_body_len(0),
    ensures
        b1_body_node_ok(b1_bind_table().body_nodes[bi]),
{
    reveal(b1_kind_of_op);
    reveal(b1_body_node_ok);
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
}

/// The prefill plan's body nodes.
proof fn lemma_b1_body_prefill(u: nat, bi: int)
    requires
        u < 3,
        0 <= bi < b1_body_len(b1_prefill_contract(u).0),
    ensures
        b1_body_node_ok(b1_prefill_binding(u).body_nodes[bi]),
{
    reveal(b1_kind_of_op);
    reveal(b1_body_node_ok);
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
}

/// The decode plan's body nodes, units 0 to 6.
proof fn lemma_b1_body_decode_lo(u: nat, bi: int)
    requires
        u < 7,
        0 <= bi < b1_body_len(b1_decode_contract(u).0),
    ensures
        b1_body_node_ok(b1_decode_binding(u).body_nodes[bi]),
{
    reveal(b1_kind_of_op);
    reveal(b1_body_node_ok);
    reveal(b1_decode_binding);
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
}

/// The decode plan's body nodes, units 7 to 13.
proof fn lemma_b1_body_decode_hi(u: nat, bi: int)
    requires
        7 <= u < 14,
        0 <= bi < b1_body_len(b1_decode_contract(u).0),
    ensures
        b1_body_node_ok(b1_decode_binding(u).body_nodes[bi]),
{
    reveal(b1_kind_of_op);
    reveal(b1_body_node_ok);
    reveal(b1_decode_binding);
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
}

/// The body nodes of unit `u` of plan `q`, as many as its contract has body ops, are table nodes of
/// the optimized graph computing an op that is not a leaf.
pub proof fn lemma_b1_unit_body(q: int, u: int, bi: int)
    requires
        0 <= q < b1_deployment().plans.len(),
        0 <= u < b1_deployment().plans[q].units.len(),
        0 <= bi < contract_of(b1_deployment(), q as nat, u).body.len(),
    ensures
        b1_body_node_ok(b1_deployment().plans[q].units[u].binding.body_nodes[bi]),
{
    lemma_b1_deployment();
    if q == 0 {
        lemma_b1_load_unit(u);
        lemma_b1_contract_shape(0);
        lemma_b1_body_load(bi);
    } else if q == 1 {
        lemma_b1_prefill_unit(u);
        lemma_b1_contract_shape(b1_prefill_contract(u as nat).0);
        lemma_b1_body_prefill(u as nat, bi);
    } else {
        lemma_b1_decode_unit(u);
        lemma_b1_contract_shape(b1_decode_contract(u as nat).0);
        if u < 7 {
            lemma_b1_body_decode_lo(u as nat, bi);
        } else if u < 14 {
            lemma_b1_body_decode_hi(u as nat, bi);
        }
    }
}

/// **`bodies_not_leaves` holds on the miniature.**
pub proof fn lemma_b1_bodies_not_leaves()
    ensures
        bodies_not_leaves(b1_deployment()),
{
    reveal(b1_body_node_ok);
    reveal(b1_expand_facts);
    lemma_b1_deployment();
    lemma_b1_expand_facts();
    lemma_b1_optimized_graph_shape_from_expand();
    let d = b1_deployment();
    assert(optimized_graph(d) == derive(b1_reference_graph(), b1_cert()));
    assert forall|q: int, u: int, bi: int|
        #![trigger d.plans[q].units[u].binding.body_nodes[bi]]
        0 <= q < d.plans.len() && 0 <= u < d.plans[q].units.len() && 0 <= bi < contract_of(
            d,
            q as nat,
            u,
        ).body.len() implies {
        let n = d.plans[q].units[u].binding.body_nodes[bi];
        &&& optimized_graph(d).nodes.contains_key(n)
        &&& optimized_graph(d).kinds.contains_key(optimized_graph(d).nodes[n].op)
        &&& !(optimized_graph(d).kinds[optimized_graph(d).nodes[n].op] is ClientInput)
        &&& !(optimized_graph(d).kinds[optimized_graph(d).nodes[n].op] is Weight)
    } by {
        let n = d.plans[q].units[u].binding.body_nodes[bi];
        lemma_b1_unit_body(q, u, bi);
        lemma_b1_optimized_graph_at(optimized_graph(d), n);
        lemma_b1_optimized_graph_kind(optimized_graph(d), b1_optimized_graph_node(n).op);
    }
}

// -------------------------------------------------- operator_graph_shape_ok of the optimized graph
/// A node's rank in the optimized graph: by base, and inside `mlp` (base 11) its two parts before
/// their sum.
pub open spec fn b1_optimized_graph_rank(m: GraphNodeId) -> nat {
    3 * m.base + if m.sub == 0 {
        2nat
    } else {
        (m.sub - 1) as nat
    }
}

/// One node of the optimized graph's table: its op has a kind, a leaf reads nothing, every input
/// names a table node, and a same-step input has a smaller rank and lies in every serving stage the
/// node lies in (load nodes read nothing in their own step).
pub proof fn lemma_b1_optimized_graph_node_wf(m: GraphNodeId)
    requires
        b1_optimized_graph_id(m),
    ensures
        b1_optimized_graph_node(m).op.0 < b1_n_ops(),
        (b1_kind_of_op(b1_optimized_graph_node(m).op) is ClientInput || b1_kind_of_op(
            b1_optimized_graph_node(m).op,
        ) is Weight) ==> b1_optimized_graph_node(m).inputs.len() == 0,
        forall|i: int|
            #![trigger b1_optimized_graph_node(m).inputs[i]]
            0 <= i < b1_optimized_graph_node(m).inputs.len() ==> b1_optimized_graph_id(
                b1_optimized_graph_node(m).inputs[i].source,
            ) && b1_optimized_graph_node(m).inputs[i].window.pick is Each,
        forall|i: int|
            #![trigger b1_optimized_graph_node(m).inputs[i]]
            0 <= i < b1_optimized_graph_node(m).inputs.len() && b1_optimized_graph_node(
                m,
            ).inputs[i].window.lo == 0 ==> {
                &&& b1_optimized_graph_rank(b1_optimized_graph_node(m).inputs[i].source)
                    < b1_optimized_graph_rank(m)
                &&& !b1_in_load(m.base)
                &&& (b1_in_prefill(m.base) ==> b1_in_prefill(
                    b1_optimized_graph_node(m).inputs[i].source.base,
                ))
                &&& (b1_in_decode(m.base) ==> b1_in_decode(
                    b1_optimized_graph_node(m).inputs[i].source.base,
                ))
            },
{
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    reveal(b1_optimized_graph_node);
}

/// The optimized graph's nodes, stages and outputs are well formed.
pub proof fn lemma_b1_optimized_graph_nodes_ok()
    ensures
        operator_graph_nodes_ok(derive(b1_reference_graph(), b1_cert())),
{
    reveal(b1_expand_facts);
    lemma_b1_deployment();
    lemma_b1_expand_facts();
    lemma_b1_optimized_graph_shape_from_expand();
    let g = derive(b1_reference_graph(), b1_cert());
    assert(optimized_graph(b1_deployment()) == g);
    assert forall|n: GraphNodeId| #[trigger] g.nodes.contains_key(n) implies {
        &&& g.kinds.contains_key(g.nodes[n].op)
        &&& forall|i: int|
            0 <= i < g.nodes[n].inputs.len() ==> g.nodes.contains_key(
                #[trigger] g.nodes[n].inputs[i].source,
            )
        &&& forall|i: int|
            0 <= i < g.nodes[n].inputs.len() ==> window_wf(#[trigger] g.nodes[n].inputs[i].window)
        &&& (g.kinds[g.nodes[n].op] is ClientInput || g.kinds[g.nodes[n].op] is Weight)
            ==> g.nodes[n].inputs.len() == 0
    } by {
        lemma_b1_optimized_graph_only(n);
        lemma_b1_optimized_graph_at(g, n);
        lemma_b1_optimized_graph_node_wf(n);
        lemma_b1_optimized_graph_kind(g, b1_optimized_graph_node(n).op);
        assert forall|i: int| 0 <= i < g.nodes[n].inputs.len() implies g.nodes.contains_key(
            #[trigger] g.nodes[n].inputs[i].source,
        ) by {
            assert(b1_optimized_graph_id(b1_optimized_graph_node(n).inputs[i].source));
            lemma_b1_optimized_graph_at(g, g.nodes[n].inputs[i].source);
        }
        assert forall|i: int| 0 <= i < g.nodes[n].inputs.len() implies window_wf(
            #[trigger] g.nodes[n].inputs[i].window,
        ) by {
            assert(b1_optimized_graph_node(n).inputs[i].window.pick is Each);
        }
    }
    assert forall|s: StageId, n: GraphNodeId|
        g.stages.contains_key(s) && #[trigger] g.stages[s].contains(n) implies g.nodes.contains_key(
        n,
    ) by {}
    assert forall|s: StageId| #[trigger] g.outputs.contains_key(s) implies g.stages.contains_key(
        s,
    ) by {
        lemma_b1_reference_graph_stage(s, b1_nid(0));
    }
    assert forall|s: StageId, i: int|
        #![trigger g.outputs[s][i]]
        g.outputs.contains_key(s) && 0 <= i < g.outputs[s].len() implies g.stages.contains_key(s)
        && g.stages[s].contains(g.outputs[s][i]) by {
        let o = g.outputs[s][i];
        assert(g.outputs == b1_reference_graph().outputs);
        lemma_b1_reference_graph_stage(s, o);
        assert(s == b1_stage_prefill() || s == b1_stage_decode());
        assert(o == b1_n_kv() || o == b1_n_next());
        assert(base_id(o) == o);
        assert(b1_reference_graph().stages[s].contains(o));
        assert(b1_optimized_graph_id(o));
        lemma_b1_optimized_graph_at(g, o);
        assert(g.nodes.contains_key(o));
        assert(g.stages.contains_key(s));
        assert(g.stages[s] == ISet::new(
            |m: GraphNodeId|
                b1_reference_graph().stages[s].contains(base_id(m)) && g.nodes.contains_key(m),
        ));
        assert(g.stages[s].contains(o));
    }
}

/// The optimized graph is same-step acyclic, ranked by `b1_optimized_graph_rank`.
pub proof fn lemma_b1_optimized_graph_acyclic()
    ensures
        same_step_acyclic(derive(b1_reference_graph(), b1_cert())),
{
    reveal(b1_expand_facts);
    lemma_b1_deployment();
    lemma_b1_expand_facts();
    lemma_b1_optimized_graph_shape_from_expand();
    let g = derive(b1_reference_graph(), b1_cert());
    assert(optimized_graph(b1_deployment()) == g);
    let rank = |m: GraphNodeId| b1_optimized_graph_rank(m);
    assert forall|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.nodes.contains_key(n) && 0 <= i
            < g.nodes[n].inputs.len() implies g.nodes[n].inputs[i].window.pick is Each && (
    g.nodes[n].inputs[i].window.lo == 0 ==> rank(g.nodes[n].inputs[i].source) < rank(n)) by {
        lemma_b1_optimized_graph_only(n);
        lemma_b1_optimized_graph_at(g, n);
        lemma_b1_optimized_graph_node_wf(n);
        assert(b1_optimized_graph_node(n).inputs[i].window.lo == 0 ==> b1_optimized_graph_rank(
            b1_optimized_graph_node(n).inputs[i].source,
        ) < b1_optimized_graph_rank(n));
    }
    coral_theorems::optimization::eval::lemma_ranked_each(g, rank);
}

/// Each stage of the optimized graph instantiates every source its nodes read in the current step.
pub proof fn lemma_b1_optimized_graph_stage_closed()
    ensures
        stage_closed(derive(b1_reference_graph(), b1_cert())),
{
    reveal(b1_expand_facts);
    lemma_b1_deployment();
    lemma_b1_expand_facts();
    lemma_b1_optimized_graph_shape_from_expand();
    let g = derive(b1_reference_graph(), b1_cert());
    assert(optimized_graph(b1_deployment()) == g);
    reveal(b1_optimized_graph_shape);
    assert forall|s: StageId, n: GraphNodeId, i: int|
        #![trigger g.stages[s].contains(n), g.nodes[n].inputs[i]]
        g.stages.contains_key(s) && g.stages[s].contains(n) && g.nodes.contains_key(n) && 0 <= i
            < g.nodes[n].inputs.len() && g.nodes[n].inputs[i].window.lo
            == 0 implies g.stages[s].contains(g.nodes[n].inputs[i].source) by {
        lemma_b1_optimized_graph_only(n);
        lemma_b1_optimized_graph_node_wf(n);
        let src = b1_optimized_graph_node(n).inputs[i].source;
        assert(g.nodes[n] == b1_optimized_graph_node(n));
        assert(b1_optimized_graph_id(src));
        assert(s == b1_stage_prefill() || s == b1_stage_decode() || s == b1_stage_load());
        assert(g.stages[s].contains(n));
    }
}

/// A graph with no history (no padding stage, no padded edge) is trivially padding-well-formed.
pub proof fn lemma_padding_ok_none(g: OperatorGraph)
    requires
        g.padding == no_padding(),
    ensures
        padding_ok(g),
{
}

/// The miniature's reference graph has no history, so neither has the optimized graph (`derive`
/// keeps it).
proof fn lemma_b1_optimized_graph_hist()
    ensures
        derive(b1_reference_graph(), b1_cert()).padding == no_padding(),
{
    reveal(b1_reference_graph);
}

/// **The optimized graph has the DAG shape** (`admissible_data`'s clause on `derive`).
pub proof fn lemma_b1_optimized_graph_dag_shape()
    ensures
        operator_graph_shape_ok(derive(b1_reference_graph(), b1_cert())),
{
    lemma_b1_optimized_graph_nodes_ok();
    lemma_b1_optimized_graph_acyclic();
    lemma_b1_optimized_graph_stage_closed();
    lemma_b1_optimized_graph_hist();
    lemma_padding_ok_none(derive(b1_reference_graph(), b1_cert()));
}

/// **The miniature's certificate is admissible**: every clause
/// (`certificate_admissible::lemma_b1_admissible_given_optimized_graph`) with the optimized graph's
/// shape.
pub proof fn lemma_b1_admissible()
    ensures
        admissible_data(b1_reference_graph(), b1_cert()),
{
    lemma_b1_optimized_graph_dag_shape();
    lemma_b1_admissible_given_optimized_graph();
}

} // verus!
