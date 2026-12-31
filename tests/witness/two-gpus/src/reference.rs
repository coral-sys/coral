//! The two shape facts of the reference link, on this model: every exact result has its node's
//! length (`exact_lens_all`), and slicing a padding step gives zeros of the slice's length
//! (`pad_slices_all`). With `seal_data` and `policy_env_ok` they are what `theorem_e2e` asks for
//! its statement that the reference graph names every value.
use crate::full::*;
use crate::head_model::*;
use crate::instance::*;
use crate::model::*;
use crate::sampler::*;
use crate::serve_run::*;
use crate::token::*;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::lemma_sample_one_word;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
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

/// The members an input of node `n` reads are values of the input's source.
proof fn lemma_input_node(step_graph: StepGraph, v: ValueId, i: int, j: int)
    requires
        run_reference_graph().nodes.contains_key(v.node),
        0 <= i < run_reference_graph().nodes[v.node].inputs.len(),
        0 <= j < input_ids(run_reference_graph(), step_graph, v)[i].len(),
    ensures
        input_ids(run_reference_graph(), step_graph, v).len()
            == run_reference_graph().nodes[v.node].inputs.len(),
        input_ids(run_reference_graph(), step_graph, v)[i][j].node
            == run_reference_graph().nodes[v.node].inputs[i].source,
{
}

/// An exact result of a computed node, on inputs of the lengths the graph gives, has the node's
/// length.
proof fn lemma_exact_len(n: GraphNodeId, ins: Seq<Seq<Tensor>>)
    requires
        is_reference_graph_full(n),
        n != n_x() && n != n_w() && n != n_hw() && n != n_words() && n != n_pos(),
        ins.len() == reference_graph_full(n).inputs.len(),
        forall|i: int, j: int|
            0 <= i < ins.len() && 0 <= j < ins[i].len() ==> (#[trigger] ins[i][j]).len() == run_len(
                reference_graph_full(n).inputs[i].source.base,
            ),
        (wit_policy().exact)(reference_graph_full(n).op, ins) is Some,
    ensures
        (wit_policy().exact)(reference_graph_full(n).op, ins)->Some_0.len() == run_len(n.base),
{
    let op = reference_graph_full(n).op;
    let t = (wit_policy().exact)(op, ins)->Some_0;
    lemma_exact(op, ins);
    if n == n_token() {
        lemma_sample_one_word(sample_words(), ins, t);
    }
    if n == n_sum() || n == n_logits() {
        lemma_halves_len(ins, t, n == n_logits());
    }
}

/// The sum and the logits, on a weight of two elements and one row of one: each half of the weight
/// gives one element.
proof fn lemma_halves_len(ins: Seq<Seq<Tensor>>, t: Tensor, whole: bool)
    requires
        ins.len() == 2,
        forall|j: int| 0 <= j < ins[0].len() ==> (#[trigger] ins[0][j]).len() == 2,
        forall|j: int| 0 <= j < ins[1].len() ==> (#[trigger] ins[1][j]).len() == 1,
        if whole {
            logits_ok(ins, t)
        } else {
            sum_ok(ins, t)
        },
    ensures
        t.len() == (if whole {
            2int
        } else {
            1int
        }),
{
    assert(are_whole_inputs(ins));
    assert(ins[0].len() == 1 && ins[1].len() == 1);
    assert forall|r: nat, a: Tensor| r < 2 && #[trigger] half_product(ins, r, a) implies a.len()
        == 1 by {
        let half = half_of(ins[0][0], r);
        let h = ins[0][0].len() / 2;
        assert(h == 1);
        coral_math::index::lemma_factor_one(h as int, r as int);
        coral_math::index::lemma_factor_one(h as int, (r + 1) as int);
        assert(half.len() == 1);
        assert(seq![seq![half], ins[1]][0][0] == half);
        assert(half.len() == a.len() * ins[1][0].len());
    }
    let (a, b) = choose|a: Tensor, b: Tensor| #[trigger]
        half_product(ins, 0, a) && #[trigger] half_product(ins, 1, b) && (if whole {
            concat_ok(seq![seq![a], seq![b]], t)
        } else {
            add_ok(seq![seq![a], seq![b]], t)
        });
    assert(a.len() == 1 && b.len() == 1);
    assert(seq![seq![a], seq![b]][0][0] == a && seq![seq![a], seq![b]][1][0] == b);
}

/// Exact results have the graph's lengths, on the step graph `step_graph`.
pub proof fn lemma_run_exact_lens_at(step_graph: StepGraph)
    ensures
        exact_lens_ok(wit_policy(), run_reference_graph(), step_graph),
{
    let (p, g1) = (wit_policy(), run_reference_graph());
    assert forall|v: ValueId, ins: Seq<Seq<Tensor>>|
        #![trigger inputs_have_graph_lengths(g1, step_graph, v, ins), (p.exact)(g1.nodes[v.node].op, ins)]
        g1.nodes.contains_key(v.node) && !is_leaf(g1, g1.nodes[v.node].op)
            && inputs_have_graph_lengths(g1, step_graph, v, ins) && (p.exact)(
            g1.nodes[v.node].op,
            ins,
        ) is Some implies (p.exact)(g1.nodes[v.node].op, ins)->Some_0.len() == (g1.lens)(v) by {
        let n = v.node;
        assert(g1.nodes[n] == reference_graph_full(n));
        let ids = input_ids(g1, step_graph, v);
        assert(ids.len() == reference_graph_full(n).inputs.len());
        assert forall|i: int, j: int| 0 <= i < ins.len() && 0 <= j < ins[i].len() implies (
        #[trigger] ins[i][j]).len() == run_len(reference_graph_full(n).inputs[i].source.base) by {
            assert(ins[i].len() == ids[i].len());
            lemma_input_node(step_graph, v, i, j);
            assert((g1.lens)(ids[i][j]) == run_len(ids[i][j].node.base));
        }
        lemma_exact_len(n, ins);
    }
}

/// **Exact results have the graph's lengths**, on every step graph.
pub proof fn lemma_run_exact_lens()
    ensures
        exact_lens_all(wit_policy(), run_reference_graph()),
{
    reveal(exact_lens_all);
    assert forall|step_graph: StepGraph| #[trigger] step_graph_wf(step_graph) implies exact_lens_ok(
        wit_policy(),
        run_reference_graph(),
        step_graph,
    ) by {
        lemma_run_exact_lens_at(step_graph);
    }
}

/// **The model pads nothing**, so nothing is asked of the slices of a padding step.
pub proof fn lemma_run_pad_slices()
    ensures
        pad_slices_all(wit_policy(), run_reference_graph(), full_cert(run_split())),
{
    reveal(pad_slices_all);
    assert(run_reference_graph().padding == no_padding());
    assert forall|step_graph: StepGraph, t: StepId|
        !#[trigger] is_pad(run_reference_graph(), step_graph, t) by {}
}

} // verus!
