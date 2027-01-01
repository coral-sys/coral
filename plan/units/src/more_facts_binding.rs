//! The last step of `more_facts`: the clauses of `binding_ok` for the unit's own contract, put
//! together.
//!
//! It stands in a module of its own because Verus gives each query of a module the definitions of
//! all functions that the module reveals anywhere. `more_facts` reveals what a carry and an
//! extended operand's members are, and beside those the solver does not find that the clauses make
//! a `binding_ok`. **Reveal none of them here.**
#[cfg(verus_keep_ghost)]
use crate::more_facts::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{instantiated, is_pad};
use vstd::prelude::*;

verus! {

/// The clauses of a binding, put together for `k`: those that read an event or a fact are given for
/// it, and the others speak of what `k` and `k2` have in common.
proof fn lemma_clauses_back(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    at: (Args, Names, Mem),
)
    requires
        k2.body == k.body && k2.inputs == k.inputs && k2.outputs == k.outputs,
        item_count(at.2, at.0, k2) == item_count(at.2, at.0, k),
        binding_ok(w, k2, b, at.0, at.1, at.2),
        forall|bi: int, a: int|
            0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> #[trigger] operand_follows(
                w.operator_graph,
                k,
                b,
                bi,
                a,
            ),
        forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] output_follows(k, b, o),
        forall|i: int, bi: int, a: int|
            0 <= i < item_count(at.2, at.0, k) && 0 <= bi < k.body.len() && 0 <= a
                < k.body[bi].args.len() ==> #[trigger] members_exact(
                w,
                k,
                b,
                at.0,
                at.1,
                at.2,
                i,
                bi,
                a,
            ),
        zero_points_ok(w, k, b, at.0, at.1, at.2) && pins_ok(k, b, at.0, at.2),
        ports_single(k, at.0, at.2) && coverage_ok(w, k, b, at.0, at.1, at.2),
        ports_used(k) && mirrors_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, b),
    ensures
        binding_ok(w, k, b, at.0, at.1, at.2),
{
    hide(item_count);
    hide(members_exact);
    hide(zero_points_ok);
    hide(coverage_ok);
    hide(ports_used);
    hide(mirrors_ok);
    hide(output_follows);
    hide(item_step);
    hide(body_value_id);
    hide(view_injective);
    hide(view_defined);
    hide(views_separate);
    hide(instantiated);
    hide(is_pad);
    hide(affine_dims_below);
}

/// **The binding of the unit's own contract**, from that of the contract that asks for more. Its
/// pins are asked of the own contract: a fact that no event of the unit asks makes none of their
/// words known.
pub proof fn lemma_binding_back(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    at: (Args, Names, Mem),
)
    requires
        same_kernel(k, k2),
        binding_ok(w, k2, b, at.0, at.1, at.2),
        pins_ok(k, b, at.0, at.2),
    ensures
        binding_ok(w, k, b, at.0, at.1, at.2),
{
    reveal(same_kernel);
    let (args, names, m) = at;
    lemma_counts_same(k, k2);
    lemma_follows_same(k, k2, w.operator_graph, b);
    lemma_members_same(w, k, k2, b, at);
    lemma_mirrors_same(w.operator_graph.nodes, w.operator_graph.kinds, k, k2, b);
    lemma_used_same(k, k2);
    lemma_zeros_same(w, k, k2, b, at);
    lemma_coverage_same(w, k, k2, b, at);
    assert(ports_single(k, args, m)) by {
        reveal(ports_single);
    }
    assert forall|i: int, bi: int, a: int|
        0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= a
            < k.body[bi].args.len() implies #[trigger] members_exact(
        w,
        k,
        b,
        args,
        names,
        m,
        i,
        bi,
        a,
    ) by {
        assert(members_exact(w, k2, b, args, names, m, i, bi, a));
    }
    assert forall|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies #[trigger] operand_follows(
        w.operator_graph,
        k,
        b,
        bi,
        a,
    ) by {
        assert(operand_follows(w.operator_graph, k2, b, bi, a));
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] output_follows(k, b, o) by {
        assert(output_follows(k2, b, o));
    }
    lemma_clauses_back(w, k, k2, b, at);
}

} // verus!
