//! **The rule fits the graph** (`lemma_graph_fits`: `graph_fits`), as verified startup finds it of
//! a server: the kind "picture" has a stage, a leaf and an edge of its own, and a node reads whole
//! groups on the input edge alone. Of a token that a step takes on the GPU
//! (`leaf_read_with_output`) it says nothing here: the rule has no feed edge.
use crate::{data::*, run::*, session::*, steps::*};
use coral_spec::serving::aux_inputs::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::serving::links::*;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::response::graph_fits;
use vstd::prelude::*;

verus! {

/// A stage looks back over these edges alone.
proof fn lemma_looks_back(s: StageId, e: EdgeId)
    requires
        stage_looks_back(optimized_graph(deployment()), s, e),
    ensures
        s.0 < 4 && s.0 != 2 && (e == load() || s.0 < 2 && (e == next() || e == to_picture())),
{
    let g = optimized_graph(deployment());
    lemma_no_rewrite();
    let (n, i) = choose|n: GraphNodeId, i: int|
        #![trigger g.nodes[n].inputs[i]]
        g.stages.contains_key(s) && g.stages[s].contains(n) && g.nodes.contains_key(n) && 0 <= i
            < g.nodes[n].inputs.len() && looks_back(g.nodes[n].inputs[i])
            && g.nodes[n].inputs[i].window.edge == e;
}

/// **The graph has room for the picture**, as startup asks it.
proof fn lemma_kinds()
    ensures
        aux_input_kinds_ok(optimized_graph(deployment()), links()),
{
    let (g, l, b) = (optimized_graph(deployment()), links(), kind());
    lemma_no_rewrite();
    reveal(aux_input_kinds_ok);
    assert forall|e: EdgeId| #[trigger] stage_looks_back(g, b.stage, e) implies e
        == l.load_edge by {
        lemma_looks_back(b.stage, e);
    }
    assert(value_leaf_ok(g, l, b)) by {
        reveal(LinksV::names);
    }
    assert forall|e: EdgeId| #[trigger] reads_group(g, e) implies e == l.input_edge by {
        reveal(reads_group);
        let (n, i) = choose|n: GraphNodeId, i: int|
            #![trigger g.nodes[n].inputs[i]]
            g.nodes.contains_key(n) && 0 <= i < g.nodes[n].inputs.len()
                && g.nodes[n].inputs[i].window.pick is Group && g.nodes[n].inputs[i].window.edge
                == e;
    }
}

/// Without a rewrite there is nothing to ask of one, and the graph that the plans compute has the
/// model's shape.
proof fn lemma_admissible()
    ensures
        admissible_data(graph(), cert()),
{
    let (g, c) = (graph(), cert());
    lemma_graph();
    lemma_no_rewrite();
    assert forall|x: GraphNodeId, i: int, k: int, s: GraphNodeId, o: OpId|
        !#[trigger] slice_use(g, c, x, i, k, s, o) by {}
    let d = derive(g, c);
    assert(ranked_by(g, |n: GraphNodeId| n.base)) by {
        lemma_ranked();
    }
    assert forall|e: EdgeId| #[trigger] reads_group(d, e) == reads_group(g, e) by {
        reveal(reads_group);
    }
    assert(ranked_by(d, |n: GraphNodeId| n.base));
    assert(operator_graph_shape_ok(d));
}

/// **The rule fits the graph.**
pub proof fn lemma_graph_fits()
    ensures
        graph_fits(deployment(), links()),
{
    let (g, l) = (optimized_graph(deployment()), links());
    lemma_no_rewrite();
    lemma_admissible();
    lemma_kinds();
    assert(input_token_look_back_confined(g, l)) by {
        reveal(input_token_look_back_confined);
        assert forall|s: StageId, e: EdgeId| #[trigger]
            stage_looks_back(g, s, e) implies input_token_edge(g, l, e) by {
            lemma_looks_back(s, e);
            assert(l.aux_input_kinds[0].edge == to_picture());
        }
    }
    reveal(leaf_read_with_output);
}

} // verus!
