//! `binding_ok` and `coverage_ok` from their clauses, for any contract and binding.
//!
//! Each quantified clause is an opaque predicate, so a proof about one kernel shows one clause at a
//! time and carries no quantifier it does not use. `n` is the contract's item count.
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use vstd::prelude::*;

verus! {

// `binding_ok`'s quantified clauses, by name: a proof about one kernel then carries no quantifier
// it does not use.
#[verifier::opaque]
pub open spec fn clause_graph(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    n: int,
) -> bool {
    &&& forall|bi: int|
        0 <= bi < k.body.len() ==> {
            &&& w.operator_graph.nodes.contains_key(#[trigger] b.body_nodes[bi])
            &&& w.operator_graph.nodes[b.body_nodes[bi]].op == k.body[bi].op
            &&& w.operator_graph.kinds.contains_key(k.body[bi].op)
            &&& (w.operator_graph.kinds[k.body[bi].op] is Continuous
                || w.operator_graph.kinds[k.body[bi].op] is Discrete)
            &&& w.operator_graph.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len()
        }
    &&& forall|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> #[trigger] operand_follows(
            w.operator_graph,
            k,
            b,
            bi,
            a,
        )
    &&& forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] b.inputs[p].element == elem_affine()
    &&& forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] output_follows(k, b, o)
}

/// The clause from its parts: each is a condition of its own here, so a caller shows them one by
/// one.
pub proof fn lemma_clause_graph(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    n: int,
)
    requires
        forall|bi: int|
            0 <= bi < k.body.len() ==> {
                &&& w.operator_graph.nodes.contains_key(#[trigger] b.body_nodes[bi])
                &&& w.operator_graph.nodes[b.body_nodes[bi]].op == k.body[bi].op
                &&& w.operator_graph.kinds.contains_key(k.body[bi].op)
                &&& (w.operator_graph.kinds[k.body[bi].op] is Continuous
                    || w.operator_graph.kinds[k.body[bi].op] is Discrete)
                &&& w.operator_graph.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len()
            },
        forall|bi: int, a: int|
            0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> #[trigger] operand_follows(
                w.operator_graph,
                k,
                b,
                bi,
                a,
            ),
        forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] b.inputs[p].element == elem_affine(),
        forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] output_follows(k, b, o),
    ensures
        clause_graph(w, k, b, args, names, m, n),
{
    reveal(operand_follows);
    // Two of the five things said of a node name the contract's body alone: so either the node or
    // the body's entry has to lead to them.
    assert forall|bi: int|
        #![trigger b.body_nodes[bi]]
        #![trigger k.body[bi]]
        0 <= bi < k.body.len() implies {
        &&& w.operator_graph.nodes.contains_key(b.body_nodes[bi])
        &&& w.operator_graph.nodes[b.body_nodes[bi]].op == k.body[bi].op
        &&& w.operator_graph.kinds.contains_key(k.body[bi].op)
        &&& (w.operator_graph.kinds[k.body[bi].op] is Continuous
            || w.operator_graph.kinds[k.body[bi].op] is Discrete)
        &&& w.operator_graph.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len()
    } by {
        assert(w.operator_graph.nodes.contains_key(b.body_nodes[bi]));
    }
    reveal(clause_graph);
}

#[verifier::opaque]
pub open spec fn clause_members(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    n: int,
) -> bool {
    &&& forall|i: int, bi: int, a: int|
        0 <= i < n && 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
            ==> #[trigger] members_exact(w, k, b, args, names, m, i, bi, a)
}

#[verifier::opaque]
pub open spec fn clause_steps(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    n: int,
) -> bool {
    &&& forall|i: int, bi: int|
        #![trigger body_value_id(m, args, names, b, i, bi)]
        0 <= i < n && 0 <= bi < k.body.len() ==> match body_value_id(m, args, names, b, i, bi) {
            Some(id) => instantiated(w.operator_graph, w.step_graph, id) && !is_pad(
                w.operator_graph,
                w.step_graph,
                id.step,
            ),
            None => false,
        }
    &&& forall|i1: int, i2: int|
        0 <= i1 < n && 0 <= i2 < n && i1 != i2 ==> #[trigger] item_step(m, args, names, b, i1)
            != #[trigger] item_step(m, args, names, b, i2)
}

#[verifier::opaque]
pub open spec fn clause_outputs(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    n: int,
) -> bool {
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> view_injective(m, args, #[trigger] k.outputs[o].view)
            && view_defined(m, args, k.outputs[o].view)
    &&& forall|o1: int, o2: int|
        0 <= o1 < k.outputs.len() && 0 <= o2 < k.outputs.len() && o1 != o2 ==> views_separate(
            m,
            args,
            (#[trigger] k.outputs[o1]).view,
            (#[trigger] k.outputs[o2]).view,
        )
}

/// `binding_ok` from its clauses, for any contract and binding (`n` its item count).
pub proof fn lemma_binding_from_clauses(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    n: int,
)
    requires
        n == item_count(m, args, k),
        b.body_nodes.len() == k.body.len() && b.inputs.len() == k.inputs.len() && b.outputs.len()
            == k.outputs.len(),
        b.body_nodes.no_duplicates(),
        affine_dims_below(b.item_group, 1) && affine_dims_below(b.item_index, 1),
        coverage_ok(w, k, b, args, names, m),
        ports_used(k),
        mirrors_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, b),
        zero_points_ok(w, k, b, args, names, m),
        pins_ok(k, b, args, m),
        ports_single(k, args, m),
        clause_graph(w, k, b, args, names, m, n),
        clause_members(w, k, b, args, names, m, n),
        clause_steps(w, k, b, args, names, m, n),
        clause_outputs(w, k, b, args, names, m, n),
    ensures
        binding_ok(w, k, b, args, names, m),
{
    reveal(clause_graph);
    assert forall|bi: int|
        #![trigger b.body_nodes[bi]]
        #![trigger k.body[bi]]
        0 <= bi < k.body.len() implies {
        &&& w.operator_graph.nodes.contains_key(b.body_nodes[bi])
        &&& w.operator_graph.nodes[b.body_nodes[bi]].op == k.body[bi].op
        &&& w.operator_graph.kinds.contains_key(k.body[bi].op)
        &&& (w.operator_graph.kinds[k.body[bi].op] is Continuous
            || w.operator_graph.kinds[k.body[bi].op] is Discrete)
        &&& w.operator_graph.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len()
    } by {
        assert(w.operator_graph.nodes.contains_key(b.body_nodes[bi]));
    }
    reveal(clause_members);
    reveal(clause_steps);
    reveal(clause_outputs);
}

// ---------------------------------------------------------------- Coverage: `coverage_ok`'s
// clauses by name
#[verifier::opaque]
pub open spec fn coverage_port_points(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    n: int,
) -> bool {
    forall|i: int, p: int, j: int, e: int|
        0 <= i < n && 0 <= p < k.inputs.len() && 0 <= j < member_count(m, args, k.inputs[p], i) && 0
            <= e < member_len(args, k.inputs[p].view, i, j) ==> #[trigger] has_point(
            m,
            args,
            k.inputs[p].view,
            i,
            j,
            e,
        )
}

#[verifier::opaque]
pub open spec fn coverage_member_lens(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    n: int,
) -> bool {
    forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, b.inputs[p], i, j)]
        0 <= i < n && 0 <= p < k.inputs.len() && 0 <= j < member_count(m, args, k.inputs[p], i)
            ==> match member_id(m, args, names, b.inputs[p], i, j) {
            Some(id) => member_len(args, k.inputs[p].view, i, j) == (w.operator_graph.lens)(id)
                && member_len(args, k.inputs[p].view, i, j) > 0,
            None => false,
        }
}

} // verus!
