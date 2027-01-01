//! A binding does not read a contract's events: two contracts with the same items, ports, body and
//! outputs bind alike. So a kernel launched once per rank binds as the one-event kernel with its
//! text does.
use crate::binding_clauses::*;
use crate::plain::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// `k2` has `k`'s items, ports, body and outputs, and `k` is plain: no port of it is a mirror, takes
// a pin or reads a zero-guard word, and its outputs are as `plain_outputs` says.
pub open spec fn same_text(k: KernelContract, k2: KernelContract) -> bool {
    &&& k2.items == k.items && k2.inputs == k.inputs && k2.body == k.body && k2.outputs == k.outputs
    &&& plain_ports(k)
    &&& forall|p: int| 0 <= p < k.inputs.len() ==> (#[trigger] k.inputs[p]).mirror is None
    &&& plain_outputs(k)
}

/// No output has a pin, and one that copies a port copies a port of the contract.
pub open spec fn plain_outputs(k: KernelContract) -> bool {
    forall|o: int|
        0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).pin.get() is None && (
        k.outputs[o].source matches Operand::Input(p) ==> p < k.inputs.len())
}

proof fn lemma_same_counts(
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        same_text(k, k2),
    ensures
        item_count(m, args, k2) == item_count(m, args, k),
        forall|i: int, bi: int| #[trigger]
            body_len(m, args, k2, i, bi) == body_len(m, args, k, i, bi),
        forall|o: int, i: int| #[trigger]
            output_member_ids(m, args, names, k2, b, o, i) == output_member_ids(
                m,
                args,
                names,
                k,
                b,
                o,
                i,
            ),
{
}

proof fn lemma_same_shapes(k: KernelContract, k2: KernelContract, args: Args, m: Mem)
    requires
        same_text(k, k2),
        views_shaped(k),
        live_shaped(k),
        counts_defined(k, args, m),
    ensures
        views_shaped(k2),
        live_shaped(k2),
        counts_defined(k2, args, m),
{
}

proof fn lemma_same_ports(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        same_text(k, k2),
        cover_ports(w, k, b, args, names, m),
    ensures
        cover_ports(w, k2, b, args, names, m),
{
    lemma_same_counts(k, k2, b, args, names, m);
}

proof fn lemma_same_body(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        same_text(k, k2),
        cover_body(w, k, b, args, names, m),
    ensures
        cover_body(w, k2, b, args, names, m),
{
    lemma_same_counts(k, k2, b, args, names, m);
}

proof fn lemma_same_outputs(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        same_text(k, k2),
        cover_outputs(w, k, b, args, names, m),
    ensures
        cover_outputs(w, k2, b, args, names, m),
{
    lemma_same_counts(k, k2, b, args, names, m);
}

proof fn lemma_same_used(k: KernelContract, k2: KernelContract, b: Binding)
    requires
        same_text(k, k2),
        ports_used(k),
    ensures
        ports_used(k2),
        forall|ns: IMap<GraphNodeId, GraphNode>, kinds: IMap<OpId, OpKind>| #[trigger]
            mirrors_ok(ns, kinds, k2, b),
{
    lemma_no_mirrors(k2, b);
    assert forall|p: int| 0 <= p < k2.inputs.len() implies #[trigger] port_used(k2, p) by {
        assert(port_used(k, p));
    }
}

/// No port or output has a pin, and both contracts have the same, so `pins_ok` carries over.
proof fn lemma_same_pins(k: KernelContract, k2: KernelContract, b: Binding, args: Args, m: Mem)
    requires
        same_text(k, k2),
        pins_ok(k, b, args, m),
    ensures
        pins_ok(k2, b, args, m),
{
    reveal(pins_ok);
    assert forall|p: int| 0 <= p < k2.inputs.len() implies (
    #[trigger] k2.inputs[p]).pin.get() is None && b.inputs[p].pin.get() is None by {
        assert(k.inputs[p].pin.get() is None);
    }
    assert forall|o: int| 0 <= o < k2.outputs.len() implies (
    #[trigger] k2.outputs[o]).pin.get() is None && b.outputs[o].pin.get() is None by {
        assert(k.outputs[o].pin.get() is None);
    }
    lemma_no_pins(k2, b, args, m);
}

/// The ports are the same, so their elements are one point each.
proof fn lemma_same_single(k: KernelContract, k2: KernelContract, args: Args, m: Mem)
    requires
        same_text(k, k2),
        ports_single(k, args, m),
    ensures
        ports_single(k2, args, m),
{
    reveal(ports_single);
    assert forall|p: int, pt1: Point, pt2: Point|
        #![trigger point_ok(m, args, k2.inputs[p].view, pt1), point_ok(m, args, k2.inputs[p].view, pt2)]
        0 <= p < k2.inputs.len() && point_ok(m, args, k2.inputs[p].view, pt1) && point_ok(
            m,
            args,
            k2.inputs[p].view,
            pt2,
        ) && same_element(pt1, pt2) implies pt1 == pt2 by {
        let v = k.inputs[p].view;
        assert(k2.inputs[p].view == v);
        assert(point_ok(m, args, v, pt1) && point_ok(m, args, v, pt2));
    }
}

/// `binding_ok`'s quantified clauses, one at a time: the graph's part of it by name.
proof fn lemma_graph_clause_of(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        binding_ok(w, k, b, args, names, m),
    ensures
        clause_graph(w, k, b, args, names, m, item_count(m, args, k)),
{
    reveal(clause_graph);
    // Two parts of the clause on the body nodes name the contract's body alone, so they need a fact
    // that `k.body[bi]` triggers.
    assert forall|bi: int| 0 <= bi < k.body.len() implies w.operator_graph.kinds.contains_key(
        (#[trigger] k.body[bi]).op,
    ) && (w.operator_graph.kinds[k.body[bi].op] is Continuous
        || w.operator_graph.kinds[k.body[bi].op] is Discrete) by {
        assert(w.operator_graph.nodes.contains_key(b.body_nodes[bi]));
    }
}

proof fn lemma_same_graph(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    n: int,
)
    requires
        same_text(k, k2),
        clause_graph(w, k, b, args, names, m, n),
    ensures
        clause_graph(w, k2, b, args, names, m, n),
{
    reveal(clause_graph);
    lemma_same_follows(w.operator_graph, k, k2, b);
    // Two parts of the clause on the body nodes name the contract's body alone, so they need a fact
    // that `k2.body[bi]` triggers.
    assert forall|bi: int| 0 <= bi < k2.body.len() implies w.operator_graph.kinds.contains_key(
        (#[trigger] k2.body[bi]).op,
    ) && (w.operator_graph.kinds[k2.body[bi].op] is Continuous
        || w.operator_graph.kinds[k2.body[bi].op] is Discrete) by {
        assert(w.operator_graph.nodes.contains_key(b.body_nodes[bi]));
    }
}

proof fn lemma_same_members(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        same_text(k, k2),
        binding_ok(w, k, b, args, names, m),
    ensures
        clause_members(w, k2, b, args, names, m, item_count(m, args, k)),
{
    reveal(clause_members);
    assert forall|i: int, bi: int, a: int|
        0 <= i < item_count(m, args, k) && 0 <= bi < k2.body.len() && 0 <= a
            < k2.body[bi].args.len() implies #[trigger] members_exact(
        w,
        k2,
        b,
        args,
        names,
        m,
        i,
        bi,
        a,
    ) by {
        assert(members_exact(w, k, b, args, names, m, i, bi, a));
        lemma_same_exact(w, k, k2, b, args, names, m, i, bi, a);
    }
}

proof fn lemma_same_steps(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        same_text(k, k2),
        binding_ok(w, k, b, args, names, m),
    ensures
        clause_steps(w, k2, b, args, names, m, item_count(m, args, k)),
        clause_outputs(w, k2, b, args, names, m, item_count(m, args, k)),
{
    reveal(clause_steps);
    reveal(clause_outputs);
}

/// `coverage_ok` reads neither events nor launches.
proof fn lemma_same_coverage(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        same_text(k, k2),
        coverage_ok(w, k, b, args, names, m),
    ensures
        coverage_ok(w, k2, b, args, names, m),
{
    lemma_same_counts(k, k2, b, args, names, m);
    lemma_same_shapes(k, k2, args, m);
    lemma_same_ports(w, k, k2, b, args, names, m);
    lemma_same_body(w, k, k2, b, args, names, m);
    lemma_same_outputs(w, k, k2, b, args, names, m);
}

proof fn lemma_same_follows(g: OperatorGraph, k: KernelContract, k2: KernelContract, b: Binding)
    requires
        same_text(k, k2),
        forall|bi: int, a: int|
            0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> #[trigger] operand_follows(
                g,
                k,
                b,
                bi,
                a,
            ),
        forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] output_follows(k, b, o),
    ensures
        forall|bi: int, a: int|
            0 <= bi < k2.body.len() && 0 <= a < k2.body[bi].args.len()
                ==> #[trigger] operand_follows(g, k2, b, bi, a),
        forall|o: int| 0 <= o < k2.outputs.len() ==> #[trigger] output_follows(k2, b, o),
{
    reveal(operand_follows);
    assert forall|bi: int, a: int|
        0 <= bi < k2.body.len() && 0 <= a
            < k2.body[bi].args.len() implies #[trigger] operand_follows(g, k2, b, bi, a) by {
        assert(operand_follows(g, k, b, bi, a) && !(k.body[bi].args[a] is Carry) && !(
        k.body[bi].args[a] is Extended));
    }
    assert forall|o: int| 0 <= o < k2.outputs.len() implies #[trigger] output_follows(k2, b, o) by {
        assert(output_follows(k, b, o));
    }
}

proof fn lemma_same_exact(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
    bi: int,
    a: int,
)
    requires
        same_text(k, k2),
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len(),
        members_exact(w, k, b, args, names, m, i, bi, a),
    ensures
        members_exact(w, k2, b, args, names, m, i, bi, a),
{
    assert(!(k.body[bi].args[a] is Carry) && !(k.body[bi].args[a] is Extended));
}

/// The rest of `binding_ok` that is not quantified over items.
proof fn lemma_same_rest(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        same_text(k, k2),
        binding_ok(w, k, b, args, names, m),
    ensures
        item_count(m, args, k) == item_count(m, args, k2),
        b.body_nodes.len() == k2.body.len() && b.inputs.len() == k2.inputs.len() && b.outputs.len()
            == k2.outputs.len(),
        b.body_nodes.no_duplicates(),
        affine_dims_below(b.item_group, 1) && affine_dims_below(b.item_index, 1),
        ports_used(k2),
        mirrors_ok(w.operator_graph.nodes, w.operator_graph.kinds, k2, b),
        zero_points_ok(w, k2, b, args, names, m),
        pins_ok(k2, b, args, m),
        ports_single(k2, args, m),
        coverage_ok(w, k, b, args, names, m),
{
    lemma_same_used(k, k2, b);
    lemma_same_pins(k, k2, b, args, m);
    lemma_same_single(k, k2, args, m);
    lemma_plain_points(w, k2, b, args, names, m);
}

/// **Two contracts with the same text bind alike.**
pub proof fn lemma_same_text_binds(
    w: EvaluationContext,
    k: KernelContract,
    k2: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        same_text(k, k2),
        binding_ok(w, k, b, args, names, m),
    ensures
        binding_ok(w, k2, b, args, names, m),
{
    hide(binding_ok);
    hide(coverage_ok);
    hide(item_count);
    lemma_same_rest(w, k, k2, b, args, names, m);
    lemma_graph_clause_of(w, k, b, args, names, m);
    lemma_same_graph(w, k, k2, b, args, names, m, item_count(m, args, k));
    lemma_same_members(w, k, k2, b, args, names, m);
    lemma_same_steps(w, k, k2, b, args, names, m);
    lemma_same_coverage(w, k, k2, b, args, names, m);
    lemma_binding_from_clauses(w, k2, b, args, names, m, item_count(m, args, k2));
}

} // verus!
