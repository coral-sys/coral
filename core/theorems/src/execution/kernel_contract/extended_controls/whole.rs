//! The three rows of [`super`] meet every condition of a binding, whole: its parts, put together.
//! In a file of its own, because the proofs before it in a module make a proof cost more.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        unused_imports,
        reason = "specs and proofs, erased by plain cargo"
    )
)]
use crate::execution::kernel_contract::extended_controls::*;

verus! {

/// **Two requests with three rows in one launch meet every condition of a binding**: among them
/// that each row's attention reads the keys of its own request, from port 1 and from the rows up to
/// its own.
proof fn lemma_two_requests(w: EvaluationContext, m: Mem)
    ensures
        binding_ok(on_rows(w), right_rows(), right_bound(), piece_args(), launch_names(), m),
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
    hide(output_follows);
    hide(ports_used);
    hide(view_defined);
    hide(view_injective);
    hide(views_separate);
    hide(zero_points_ok);
    let (w1, k, b, args, names) = (
        on_rows(w),
        right_rows(),
        right_bound(),
        piece_args(),
        launch_names(),
    );
    let g = w1.operator_graph;
    lemma_rows_sizes();
    lemma_three_rows(m, counted(), shown());
    lemma_rows_follow(w);
    lemma_rows_body(w, m);
    lemma_rows_plain(w, m);
    lemma_rows_covered(w, m);
    lemma_stored_apart(m);
    lemma_stored_defined(m);
    assert forall|o: int| 0 <= o < k.outputs.len() implies view_injective(
        m,
        args,
        #[trigger] k.outputs[o].view,
    ) && view_defined(m, args, k.outputs[o].view) by {
        assert(o == 0);
    }
    assert forall|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies #[trigger] operand_follows(
        g,
        k,
        b,
        bi,
        a,
    ) by {
        assert(a == 0);
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] output_follows(k, b, o) by {
        assert(o == 0);
    }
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
        lemma_row_reads(w, m, i, bi);
        assert(a == 0);
    }
    assert forall|i1: int, i2: int|
        0 <= i1 < 3 && 0 <= i2 < 3 && i1 != i2 implies #[trigger] item_step(m, args, names, b, i1)
        != #[trigger] item_step(m, args, names, b, i2) by {
        lemma_row(m, i1);
        lemma_row(m, i2);
    }
    assert forall|bi: int| 0 <= bi < k.body.len() implies {
        &&& g.nodes.contains_key(#[trigger] b.body_nodes[bi])
        &&& g.nodes[b.body_nodes[bi]].op == k.body[bi].op
        &&& g.kinds.contains_key(k.body[bi].op)
        &&& (g.kinds[k.body[bi].op] is Continuous || g.kinds[k.body[bi].op] is Discrete)
        &&& g.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len()
    } by {
        lemma_rows_node(w, bi);
    }
    // The two conditions on an operator's kind, named by the body: the solver looks for a fact on a
    // node only where the node itself is asked for.
    assert forall|bi: int| 0 <= bi < k.body.len() implies g.kinds.contains_key(
        (#[trigger] k.body[bi]).op,
    ) && (g.kinds[k.body[bi].op] is Continuous || g.kinds[k.body[bi].op] is Discrete) by {
        lemma_rows_node(w, bi);
    }
    assert(b.body_nodes.len() == k.body.len() && b.inputs.len() == k.inputs.len() && b.outputs.len()
        == k.outputs.len());
    assert(b.body_nodes.no_duplicates());
    assert(affine_dims_below(b.item_group, 1) && affine_dims_below(b.item_index, 1));
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] b.inputs[p].element
        == elem_affine() by {}
    assert forall|i: int, bi: int|
        #![trigger body_value_id(m, args, names, b, i, bi)]
        0 <= i < item_count(m, args, k) && 0 <= bi < k.body.len() implies match body_value_id(
        m,
        args,
        names,
        b,
        i,
        bi,
    ) {
        Some(id) => instantiated(w1.operator_graph, w1.step_graph, id) && !is_pad(
            w1.operator_graph,
            w1.step_graph,
            id.step,
        ),
        None => false,
    } by {}
    assert(ports_used(k) && mirrors_ok(g.nodes, g.kinds, k, b));
    assert(zero_points_ok(w1, k, b, args, names, m) && pins_ok(k, b, args, m) && ports_single(
        k,
        args,
        m,
    ));
    assert(coverage_ok(w1, k, b, args, names, m));
    assert(binding_ok(w1, k, b, args, names, m));
}

} // verus!
