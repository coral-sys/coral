//! The conditions inside `theorem_e2e`'s conclusions, on the miniature: `exact_lens_all` and
//! `pad_slices_all` for the miniature's policy, graph and certificate (with `e2e_reference`, the
//! reference names every value).
//! - `exact_lens_all`: at every well-formed step graph, the exact result of each non-leaf op of the
//!   reference graph on inputs shaped by the reference graph's lengths has its node's length. Every
//!   op's result is as long as its first input (mul, add, attn, relu), or is the table (2), the
//!   argmax (1), or a matvec of a width-2 input by a width-4 weight (2).
//! - `pad_slices_all`: vacuous, since the miniature's reference graph has no history (no step is a
//!   padding step) and the miniature slices nothing.
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::run::*;
use crate::deployment::*;
use crate::model::*;
use crate::run_with::*;
use crate::seal_t1::*;
use vstd::prelude::*;

verus! {

/// Input `i`'s first member, on inputs shaped by `g`'s lengths, has the length of the value it
/// stands for, whose node is the input's source (generic: core's `inputs_have_graph_lengths` and
/// `input_ids`).
pub proof fn lemma_ins_first_len(
    g: OperatorGraph,
    step_graph: StepGraph,
    v: ValueId,
    ins: Seq<Seq<Tensor>>,
    i: int,
)
    requires
        inputs_have_graph_lengths(g, step_graph, v, ins),
        0 <= i < ins.len(),
        ins[i].len() >= 1,
    ensures
        input_ids(g, step_graph, v)[i][0].node == g.nodes[v.node].inputs[i].source,
        ins[i][0].len() == (g.lens)(input_ids(g, step_graph, v)[i][0]),
{
    let ids = input_ids(g, step_graph, v);
    assert(ins[i].len() == ids[i].len());
}

/// The premise of one node's length lemma, over a set of bases.
pub open spec fn b1_len_pre(step_graph: StepGraph, v: ValueId, ins: Seq<Seq<Tensor>>) -> bool {
    &&& b1_reference_graph().nodes.contains_key(v.node)
    &&& inputs_have_graph_lengths(b1_reference_graph(), step_graph, v, ins)
    &&& b1_exact(b1_reference_graph().nodes[v.node].op, ins) is Some
}

/// mul and add (bases 2, 6, 8): the result is as long as the first input, a width-2 value.
pub proof fn lemma_b1_len_elementwise(step_graph: StepGraph, v: ValueId, ins: Seq<Seq<Tensor>>)
    requires
        b1_len_pre(step_graph, v, ins),
        v.node.base == 2 || v.node.base == 6 || v.node.base == 8,
    ensures
        b1_exact(b1_reference_graph().nodes[v.node].op, ins)->Some_0.len() == (
        b1_reference_graph().lens)(v),
{
    reveal(b1_node_of);
    reveal(b1_width_of);
    reveal(b1_exact);
    reveal(b1_single_members);
    lemma_b1_reference_graph_node(v.node);
    lemma_b1_reference_graph_lens();
    lemma_ins_first_len(b1_reference_graph(), step_graph, v, ins, 0);
}

/// attention and relu (bases 7, 9): the result is as long as the first input, a width-2 value.
pub proof fn lemma_b1_len_attn_relu(step_graph: StepGraph, v: ValueId, ins: Seq<Seq<Tensor>>)
    requires
        b1_len_pre(step_graph, v, ins),
        v.node.base == 7 || v.node.base == 9,
    ensures
        b1_exact(b1_reference_graph().nodes[v.node].op, ins)->Some_0.len() == (
        b1_reference_graph().lens)(v),
{
    reveal(b1_node_of);
    reveal(b1_width_of);
    reveal(b1_exact);
    reveal(b1_single_members);
    lemma_b1_reference_graph_node(v.node);
    lemma_b1_reference_graph_lens();
    lemma_ins_first_len(b1_reference_graph(), step_graph, v, ins, 0);
}

/// The three matvecs (bases 4, 11, 13): a width-2 input by a width-4 weight gives 2.
pub proof fn lemma_b1_len_matvec(step_graph: StepGraph, v: ValueId, ins: Seq<Seq<Tensor>>)
    requires
        b1_len_pre(step_graph, v, ins),
        v.node.base == 4 || v.node.base == 11 || v.node.base == 13,
    ensures
        b1_exact(b1_reference_graph().nodes[v.node].op, ins)->Some_0.len() == (
        b1_reference_graph().lens)(v),
{
    reveal(b1_node_of);
    reveal(b1_width_of);
    reveal(b1_exact);
    reveal(b1_single_members);
    lemma_b1_reference_graph_node(v.node);
    lemma_b1_reference_graph_lens();
    lemma_ins_first_len(b1_reference_graph(), step_graph, v, ins, 0);
    lemma_ins_first_len(b1_reference_graph(), step_graph, v, ins, 1);
}

/// The table (base 5, no input, 2) and the argmax (base 14, 1).
pub proof fn lemma_b1_len_table_argmax(step_graph: StepGraph, v: ValueId, ins: Seq<Seq<Tensor>>)
    requires
        b1_len_pre(step_graph, v, ins),
        v.node.base == 5 || v.node.base == 14,
    ensures
        b1_exact(b1_reference_graph().nodes[v.node].op, ins)->Some_0.len() == (
        b1_reference_graph().lens)(v),
{
    reveal(b1_node_of);
    reveal(b1_width_of);
    reveal(b1_exact);
    reveal(b1_single_members);
    lemma_b1_reference_graph_node(v.node);
    lemma_b1_reference_graph_lens();
}

/// **The exact result of one node of the reference graph has the node's length**, at any
/// well-formed step graph, on inputs shaped by the reference graph's lengths: by op family. The
/// leaves (the token and the weights) have no exact result to measure.
pub proof fn lemma_b1_exact_len_node(step_graph: StepGraph, v: ValueId, ins: Seq<Seq<Tensor>>)
    requires
        b1_reference_graph().nodes.contains_key(v.node),
        !is_leaf(b1_reference_graph(), b1_reference_graph().nodes[v.node].op),
        inputs_have_graph_lengths(b1_reference_graph(), step_graph, v, ins),
        b1_exact(b1_reference_graph().nodes[v.node].op, ins) is Some,
    ensures
        b1_exact(b1_reference_graph().nodes[v.node].op, ins)->Some_0.len() == (
        b1_reference_graph().lens)(v),
{
    reveal(b1_kind_of_op);
    reveal(b1_node_of);
    reveal(b1_exact);
    reveal(b1_single_members);
    lemma_b1_reference_graph_node(v.node);
    lemma_b1_reference_graph_kind(b1_reference_graph().nodes[v.node].op);
    let b = v.node.base;
    if b == 4 || b == 11 || b == 13 {
        lemma_b1_len_matvec(step_graph, v, ins);
    } else if b == 5 || b == 14 {
        lemma_b1_len_table_argmax(step_graph, v, ins);
    } else if b == 7 || b == 9 {
        lemma_b1_len_attn_relu(step_graph, v, ins);
    } else {
        assert(b == 2 || b == 6 || b == 8);
        lemma_b1_len_elementwise(step_graph, v, ins);
    }
}

/// **The miniature's exact functions keep the reference graph's lengths**, for the policy at any
/// tolerance (its exact part is `b1_exact` at every `eps`) and over any step graph.
pub proof fn lemma_b1_exact_lens_at(eps: real, step_graph: StepGraph)
    ensures
        exact_lens_ok(b1_policy_eps(eps), b1_reference_graph(), step_graph),
{
    lemma_b1_policy_fields(eps);
    let p = b1_policy_eps(eps);
    let g1 = b1_reference_graph();
    assert forall|v: ValueId, ins: Seq<Seq<Tensor>>|
        #![trigger inputs_have_graph_lengths(g1, step_graph, v, ins), (p.exact)(g1.nodes[v.node].op, ins)]
        g1.nodes.contains_key(v.node) && instantiated(g1, step_graph, v) && !is_pad(
            g1,
            step_graph,
            v.step,
        ) && !is_leaf(g1, g1.nodes[v.node].op) && inputs_have_graph_lengths(g1, step_graph, v, ins)
            && (p.exact)(g1.nodes[v.node].op, ins) is Some implies (p.exact)(
        g1.nodes[v.node].op,
        ins,
    )->Some_0.len() == (g1.lens)(v) by {
        lemma_b1_exact_len_node(step_graph, v, ins);
    }
}

/// The same for every well-formed step graph (`exact_lens_all`).
pub proof fn lemma_b1_exact_lens_all(eps: real)
    ensures
        exact_lens_all(b1_policy_eps(eps), b1_reference_graph()),
{
    reveal(exact_lens_all);
    assert forall|step_graph: StepGraph| #[trigger] step_graph_wf(step_graph) implies exact_lens_ok(
        b1_policy_eps(eps),
        b1_reference_graph(),
        step_graph,
    ) by {
        lemma_b1_exact_lens_at(eps, step_graph);
    }
}

/// **No padded slice to price**, over any step graph: the miniature's reference graph has no
/// history, so no step is a padding step.
pub proof fn lemma_b1_pad_slices_at(eps: real, step_graph: StepGraph)
    ensures
        pad_slices_ok(b1_policy_eps(eps), b1_reference_graph(), b1_cert(), step_graph),
{
    reveal(b1_reference_graph);
    let g1 = b1_reference_graph();
    assert forall|t: StepId| !is_pad(g1, step_graph, t) by {
        assert(g1.padding.pad is None);
    }
}

/// The same for every well-formed step graph (`pad_slices_all`).
pub proof fn lemma_b1_pad_slices_all(eps: real)
    ensures
        pad_slices_all(b1_policy_eps(eps), b1_reference_graph(), b1_cert()),
{
    reveal(pad_slices_all);
    assert forall|step_graph: StepGraph| #[trigger] step_graph_wf(step_graph) implies pad_slices_ok(
        b1_policy_eps(eps),
        b1_reference_graph(),
        b1_cert(),
        step_graph,
    ) by {
        lemma_b1_pad_slices_at(eps, step_graph);
    }
}

/// The reference conditions at `b1_pe(eps)`, read through the deployment's reference graph and
/// certificate.
pub proof fn lemma_b1_ref_conditions(eps: real)
    ensures
        exact_lens_all(b1_pe(eps).policy, b1_deployment().reference_graph),
        pad_slices_all(b1_pe(eps).policy, b1_deployment().reference_graph, b1_deployment().cert),
{
    lemma_b1_deployment();
    lemma_b1_exact_lens_all(eps);
    lemma_b1_pad_slices_all(eps);
}

/// **The conditions inside `theorem_e2e`'s conclusions hold on the miniature**: the miniature's
/// policy keeps the reference graph's lengths and prices no padded slice (`exact_lens_all`,
/// `pad_slices_all`), at tolerance `eps`.
pub proof fn witness_e2e_conclusions(eps: real)
    ensures
        exact_lens_all(b1_pe(eps).policy, b1_deployment().reference_graph),
        pad_slices_all(b1_pe(eps).policy, b1_deployment().reference_graph, b1_deployment().cert),
{
    lemma_b1_ref_conditions(eps);
}

} // verus!
