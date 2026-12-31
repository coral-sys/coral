//! The three steps of [`super`] meet every condition of a binding, whole: its parts, put together.
//! In a file of its own, because the proofs before it in a module make a proof cost more.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "specs and proofs, erased by plain cargo"
    )
)]
use crate::execution::kernel_contract::carry_controls::*;

verus! {

/// **Three steps in one launch meet every condition of a binding**: among them that each item reads
/// the state of the step before its own, from the item before it or from port 1, and that port 1 is
/// of the item's own past at every item.
proof fn lemma_three_steps(w: EvaluationContext, m: Mem)
    ensures
        binding_ok(
            on_chain(w),
            piece(right()),
            piece_bound(constant_affine(0)),
            piece_args(),
            piece_names(),
            m,
        ),
{
    hide(affine_dims_below);
    hide(constant_affine);
    hide(body_value_id);
    hide(coverage_ok);
    hide(elem_affine);
    hide(instantiated);
    hide(is_pad);
    hide(item_count);
    hide(item_step);
    hide(members_exact);
    hide(mirrors_ok);
    hide(operand_follows);
    hide(output_follows);
    hide(ports_used);
    hide(view_defined);
    hide(view_injective);
    hide(views_separate);
    hide(zero_points_ok);
    let (g, k, b) = (on_chain(w).operator_graph, piece(right()), piece_bound(constant_affine(0)));
    lemma_sizes();
    lemma_piece_nodes(w);
    lemma_piece_follows(w);
    lemma_piece_run(w, m);
    lemma_piece_zeros(w, m);
    lemma_piece_pins(m);
    lemma_piece_single(m);
    lemma_piece_copies();
    lemma_piece_covered(w, m);
    super::stores::lemma_piece_stores(m);
    assert forall|o: int| 0 <= o < k.outputs.len() implies view_injective(
        m,
        piece_args(),
        #[trigger] k.outputs[o].view,
    ) && view_defined(m, piece_args(), k.outputs[o].view) by {
        assert(o == 0);
    }
    assert(b.body_nodes.no_duplicates());
    assert forall|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies #[trigger] operand_follows(
        g,
        k,
        b,
        bi,
        a,
    ) by {}
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] output_follows(k, b, o) by {
        assert(o == 0);
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] b.inputs[p].element
        == elem_affine() by {}
    assert(affine_dims_below(b.item_group, 1) && affine_dims_below(b.item_index, 1));
    assert(b.body_nodes.len() == k.body.len() && b.inputs.len() == k.inputs.len() && b.outputs.len()
        == k.outputs.len());
    assert(ports_used(k) && mirrors_ok(g.nodes, g.kinds, k, b));
    assert(zero_points_ok(on_chain(w), k, b, piece_args(), piece_names(), m) && pins_ok(
        k,
        b,
        piece_args(),
        m,
    ) && ports_single(k, piece_args(), m));
    assert(coverage_ok(on_chain(w), k, b, piece_args(), piece_names(), m));
    let (w1, args, names) = (on_chain(w), piece_args(), piece_names());
    assert forall|i: int, bi: int, a: int|
        0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() && 0 <= a
            < k.body[bi].args.len() implies #[trigger] members_exact(
        w1,
        k,
        b,
        args,
        names,
        m,
        i,
        bi,
        a,
    ) by {
        lemma_three_items(m, right());
        lemma_piece_read(w, m, i, bi, a);
    }
    // The two conditions on an operator's kind, named by the body: the solver looks for a fact on a
    // node only where the node itself is asked for.
    assert forall|bi: int| 0 <= bi < k.body.len() implies g.kinds.contains_key(
        (#[trigger] k.body[bi]).op,
    ) && (g.kinds[k.body[bi].op] is Continuous || g.kinds[k.body[bi].op] is Discrete) by {
        assert(g.nodes.contains_key(b.body_nodes[bi]));
    }
}

} // verus!
