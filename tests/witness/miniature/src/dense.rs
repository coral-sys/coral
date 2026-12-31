//! Dense views: a vector of two-byte elements in a buffer of its own. `lemma_dense_bound` gives the
//! core's `binding_ok` and `words_stable` for a one-item unit (`unit`) whose views are all dense.
//! No fact here reads the arguments but that each buffer has a base address, so it holds for every
//! argument the frame admits.
#[cfg(verus_keep_ghost)]
use crate::unit::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// Two bytes at `2 * pt[2]`.
pub open spec fn elem_bytes() -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![(2int, Var::Dim(DimId(2)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// `v` stores element `pt[2]` at two bytes of one buffer, and loads no word.
#[verifier::opaque]
pub open spec fn dense(v: View) -> bool {
    &&& v.lane == konst(0)
    &&& v.cells.len() == 1 && v.cells[0].offset == elem_bytes()
    &&& v.write_units.len() == 1 && v.write_units[0].offset == elem_bytes()
        && v.write_units[0].dtype.width == 2
}

/// The buffers of `v` have base addresses.
#[verifier::opaque]
pub open spec fn based(args: Args, v: View) -> bool {
    &&& forall|c: int|
        0 <= c < v.cells.len() ==> args.base.contains_key((#[trigger] v.cells[c]).buffer)
    &&& forall|c: int|
        0 <= c < v.write_units.len() ==> args.base.contains_key(
            (#[trigger] v.write_units[c]).buffer,
        )
}

/// Element `pt[2]` lies at byte `2 * pt[2]`.
pub proof fn lemma_elem_bytes(m: Mem, args: Args, pt: Point)
    requires
        pt.len() == 3,
    ensures
        eval_affine(m, args, pt, elem_bytes()) == Some(2 * pt[2]),
{
    let l = elem_bytes().linear;
    assert(l.terms[0] == (2int, Var::Dim(DimId(2))));
    assert(var_val(args, pt, l.terms[0].1) == Some(pt[2]));
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + 2 * pt[2]));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
    assert(sum_words(m, args, pt, elem_bytes().words, 0) == Some(0int));
}

/// A dense view's offsets evaluate at every point.
pub proof fn lemma_dense_defined(m: Mem, args: Args, v: View, len: nat)
    requires
        boxed(v, konst(1), len),
        dense(v),
        based(args, v),
    ensures
        view_defined(m, args, v),
{
    reveal(based);
    lemma_konst(args, Seq::empty(), 1);
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies {
        &&& guards_defined(m, args, pt, v.guards)
        &&& eval_linear(args, pt, v.lane) is Some
        &&& forall|k: int|
            0 <= k < v.cells.len() ==> (#[trigger] cell_addr(m, args, pt, v.cells[k])) is Some
        &&& forall|k: int|
            0 <= k < v.write_units.len() ==> (#[trigger] cell_addr(
                m,
                args,
                pt,
                v.write_units[k],
            )) is Some
    } by {
        lemma_box(m, args, v, konst(1), len, pt);
        lemma_konst(args, pt, 0);
        lemma_elem_bytes(m, args, pt);
        reveal(dense);
        reveal(boxed);
    }
}

/// A point's two bytes in a dense view.
pub proof fn lemma_dense_bytes(m: Mem, args: Args, v: View, len: nat, pt: Point)
    requires
        boxed(v, konst(1), len),
        dense(v),
        based(args, v),
        point_ok(m, args, v, pt),
    ensures
        v.write_units.len() == 1,
        pt.len() == 3 && pt[0] == 0 && pt[1] == 0,
        cell_bytes(m, args, pt, v.write_units[0]) == byte_range(
            addr_plus(args.base[v.write_units[0].buffer], 2 * pt[2]),
            2,
        ),
{
    reveal(based);
    lemma_konst(args, Seq::empty(), 1);
    lemma_box(m, args, v, konst(1), len, pt);
    reveal(dense);
    lemma_elem_bytes(m, args, pt);
}

/// Two elements' bytes are apart.
pub proof fn lemma_bytes_apart(a: Addr, x: int, y: int)
    requires
        x != y,
    ensures
        byte_range(addr_plus(a, 2 * x), 2).disjoint(byte_range(addr_plus(a, 2 * y), 2)),
{
}

/// Two points of a dense view never share a byte.
// verus-lint: allow(spinoff-prover-cap): rlimit 598764 -> 299342 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
pub proof fn lemma_dense_injective(m: Mem, args: Args, v: View, len: nat)
    requires
        boxed(v, konst(1), len),
        dense(v),
        based(args, v),
    ensures
        view_injective(m, args, v),
{
    hide(byte_range);
    hide(addr_plus);
    hide(point_ok);
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v.write_units[k1]), cell_bytes(m, args, p2, v.write_units[k2])]
        point_ok(m, args, v, p1) && point_ok(m, args, v, p2) && (p1 != p2 || k1 != k2) && 0 <= k1
            < v.write_units.len() && 0 <= k2 < v.write_units.len() implies units_separate(
        m,
        args,
        v,
        p1,
        k1,
        v,
        p2,
        k2,
    ) by {
        lemma_dense_bytes(m, args, v, len, p1);
        lemma_dense_bytes(m, args, v, len, p2);
        if p1[2] == p2[2] {
            assert(p1 =~= p2);
        }
        lemma_bytes_apart(args.base[v.write_units[0].buffer], p1[2], p2[2]);
        assert(k1 == 0 && k2 == 0);
    }
}

/// A dense view loads no index word.
pub proof fn lemma_dense_words(args: Args, v: View, len: nat)
    requires
        boxed(v, konst(1), len),
        dense(v),
    ensures
        view_index_words(args, v) == ISet::<Addr>::empty(),
{
    reveal(boxed);
    reveal(dense);
    assert forall|x: Addr| !view_index_words(args, v).contains(x) by {
        assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies !(
        guards_reads(args, pt, v.guards).contains(x) || cells_reads(args, pt, v.cells).contains(x)
            || cells_reads(args, pt, v.write_units).contains(x)) by {
            assert(forall|c: int|
                0 <= c < v.cells.len() ==> (#[trigger] v.cells[c]).offset.words.len() == 0);
            assert(forall|c: int|
                0 <= c < v.write_units.len() ==> (#[trigger] v.write_units[c]).offset.words.len()
                    == 0);
        }
    }
    assert(view_index_words(args, v) =~= ISet::<Addr>::empty());
}

/// Every view of the unit is dense.
#[verifier::opaque]
pub open spec fn all_dense(k: KernelContract) -> bool {
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> dense((#[trigger] k.inputs[p]).view)
            && k.inputs[p].view.bounds[1] == konst(1)
    &&& forall|o: int| 0 <= o < k.outputs.len() ==> dense((#[trigger] k.outputs[o]).view)
}

/// Every output's buffer has a base address.
#[verifier::opaque]
pub open spec fn unit_based(args: Args, k: KernelContract) -> bool {
    forall|o: int| 0 <= o < k.outputs.len() ==> based(args, (#[trigger] k.outputs[o]).view)
}

/// A dense output's storage.
pub proof fn lemma_dense_stored(
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    args: Args,
    m: Mem,
)
    requires
        one_item(k, b, nl),
        all_dense(k),
        unit_based(args, k),
    ensures
        outs_stored(m, args, k),
        members_ok(args, k),
{
    reveal(boxed_out);
    reveal(members_ok);
    reveal(outs_stored);
    reveal(unit_based);
    lemma_konst(args, Seq::empty(), 1);
    assert forall|o: int| 0 <= o < k.outputs.len() implies view_injective(
        m,
        args,
        #[trigger] k.outputs[o].view,
    ) && view_defined(m, args, k.outputs[o].view) by {
        reveal(all_dense);
        lemma_out_at(k, b, nl, o);
        lemma_dense_injective(m, args, k.outputs[o].view, nl(b.outputs[o].node));
        lemma_dense_defined(m, args, k.outputs[o].view, nl(b.outputs[o].node));
    }
    assert(members_ok(args, k)) by {
        reveal(all_dense);
    }
}

/// A target that loads no word adds none to a view's.
pub proof fn lemma_plain_words(args: Args, v: View, t: TargetName)
    requires
        plain_target(t),
    ensures
        view_words(args, v, t) == view_index_words(args, v),
{
    assert forall|x: Addr, pt: Point| !(#[trigger] target_reads(args, pt, t).contains(x)) by {}
    assert(view_words(args, v, t) =~= view_index_words(args, v));
}

/// **`words_stable` for a dense unit**: it loads no index word, so there is none to keep.
pub proof fn lemma_dense_stable(
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    ev: UnitEvent,
)
    requires
        one_item(k, b, nl),
        all_dense(k),
    ensures
        words_stable(k, b, ev),
{
    reveal(boxed_out);
    lemma_unit_count_words(k, b, nl, ev.args, entry(ev));
    assert forall|p: int| 0 <= p < k.inputs.len() implies view_words(
        ev.args,
        (#[trigger] k.inputs[p]).view,
        b.inputs[p],
    ) == ISet::<Addr>::empty() by {
        reveal(all_dense);
        lemma_port_at(k, b, nl, p);
        lemma_dense_words(ev.args, k.inputs[p].view, nl(b.inputs[p].node));
        lemma_plain_words(ev.args, k.inputs[p].view, b.inputs[p]);
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies view_words(
        ev.args,
        (#[trigger] k.outputs[o]).view,
        b.outputs[o],
    ) == ISet::<Addr>::empty() by {
        reveal(all_dense);
        lemma_out_at(k, b, nl, o);
        lemma_dense_words(ev.args, k.outputs[o].view, nl(b.outputs[o].node));
        lemma_plain_words(ev.args, k.outputs[o].view, b.outputs[o]);
    }
}

/// **A dense unit is bound right at every valid record**: `bindings_static_ok`'s conclusion at unit
/// `u`.
pub proof fn lemma_dense_bound(
    w: EvaluationContext,
    d: Deployment,
    st: PlanInvocation,
    u: int,
    nl: spec_fn(GraphNodeId) -> nat,
)
    requires
        invocation_names_ok(w, d, st),
        invocation_shape_ok(d, st),
        0 <= u < st.units.len(),
        one_item(contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding, nl),
        all_dense(contract_of(d, st.plan, u)),
        graph_fits(w.operator_graph, contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding),
        lens_are(w.operator_graph, nl),
        unit_based(st.args, contract_of(d, st.plan, u)),
        outs_apart(entry(st.units[u]), st.args, contract_of(d, st.plan, u)),
    ensures
        binding_ok(
            w,
            contract_of(d, st.plan, u),
            plan_unit(d, st.plan, u).binding,
            st.args,
            st.names,
            entry(st.units[u]),
        ),
        words_stable(contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding, st.units[u]),
{
    let (k, b) = (contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding);
    lemma_names_fit(w, d, st, u);
    lemma_dense_stored(k, b, nl, st.args, entry(st.units[u]));
    lemma_unit_binding(w, k, b, nl, site_of(st, u));
    lemma_dense_stable(k, b, nl, st.units[u]);
}

} // verus!
