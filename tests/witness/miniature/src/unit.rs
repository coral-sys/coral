//! The bindings of a **one-item unit**, at every valid record: one item, and every port and output
//! a view over the box (item, member, element) without guards. `lemma_unit_binding` gives the
//! core's `binding_ok` from the four facts below, together with `members_ok` (every port's member
//! count evaluates) and `lens_are` (the graph's value lengths are `nl`'s):
//!
//! - `one_item`: the contract and the binding have that form (data, checked per unit kind);
//! - `graph_fits`: the body nodes are the derived graph's, with the contract's op and operands
//!   (data);
//! - `names_fit`: what a valid record says of the unit's names (`lemma_names_fit`, from
//!   `invocation_names_ok`);
//! - the outputs' storage (`outs_stored`, `outs_apart`), which depends on how the views address
//!   memory (`bind_dense`, `bind_paged`).
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::contracts::takes_no_other_item;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::{Args, Mem, Names};
use vstd::prelude::*;

verus! {

/// Where a unit runs: its arguments, its step's names, and memory at its entry.
pub struct UnitSite {
    /// The step's arguments.
    pub args: Args,
    /// The step's names.
    pub names: Names,
    /// Memory at the unit's entry.
    pub m: Mem,
}

/// The constant `c`.
pub open spec fn konst(c: int) -> Linear {
    Linear { constant: c, terms: Seq::empty(), stride_terms: Seq::empty() }
}

/// A term that loads no word.
pub open spec fn plain(l: Linear) -> Affine {
    Affine { linear: l, words: Seq::empty() }
}

/// `l` reads parameters only.
#[verifier::opaque]
pub open spec fn params_only(l: Linear) -> bool {
    l.stride_terms.len() == 0 && forall|t: int|
        0 <= t < l.terms.len() ==> (#[trigger] l.terms[t]).1 is Param
}

/// The value of a term that reads parameters only.
pub open spec fn value(args: Args, l: Linear) -> Option<int> {
    eval_linear(args, Seq::empty(), l)
}

/// The sum of the first `n` parameter terms is the same at every point.
proof fn lemma_terms_any(args: Args, p: Point, l: Linear, n: nat)
    requires
        params_only(l),
        n <= l.terms.len(),
    ensures
        sum_terms(args, p, l.terms, n) == sum_terms(args, Seq::empty(), l.terms, n),
    decreases n,
{
    reveal(params_only);
    if n > 0 {
        lemma_terms_any(args, p, l, (n - 1) as nat);
        assert(l.terms[n - 1].1 is Param);
    }
}

/// A term that reads parameters only has one value at every point.
pub proof fn lemma_value(m: Mem, args: Args, p: Point, l: Linear)
    requires
        params_only(l),
    ensures
        eval_linear(args, p, l) == value(args, l),
        eval_affine(m, args, p, plain(l)) == value(args, l),
{
    reveal(params_only);
    lemma_terms_any(args, p, l, l.terms.len());
    assert(sum_strides(args, p, l.stride_terms, 0) == Some(0int));
    assert(sum_strides(args, Seq::empty(), l.stride_terms, 0) == Some(0int));
    assert(sum_words(m, args, p, plain(l).words, 0) == Some(0int));
}

/// A constant evaluates to itself.
pub proof fn lemma_konst(args: Args, p: Point, c: int)
    ensures
        eval_linear(args, p, konst(c)) == Some(c),
        value(args, konst(c)) == Some(c),
        params_only(konst(c)),
{
    reveal(params_only);
    assert(sum_terms(args, p, konst(c).terms, 0) == Some(0int));
    assert(sum_strides(args, p, konst(c).stride_terms, 0) == Some(0int));
    assert(sum_terms(args, Seq::empty(), konst(c).terms, 0) == Some(0int));
    assert(sum_strides(args, Seq::empty(), konst(c).stride_terms, 0) == Some(0int));
}

/// `v`'s points are one item's members `0..l`, each of `len` elements.
#[verifier::opaque]
pub open spec fn boxed(v: View, l: Linear, len: nat) -> bool {
    v.rank == 3 && v.bounds == seq![konst(1), l, konst(len as int)] && v.guards.len() == 0
        && params_only(l)
}

/// The points of a boxed view with `c` members.
pub proof fn lemma_box(m: Mem, args: Args, v: View, l: Linear, len: nat, pt: Point)
    requires
        boxed(v, l, len),
        value(args, l) is Some,
    ensures
        in_box(args, pt, v.rank, v.bounds) <==> pt.len() == 3 && pt[0] == 0 && 0 <= pt[1] < value(
            args,
            l,
        )->Some_0 && 0 <= pt[2] < len,
        point_ok(m, args, v, pt) <==> in_box(args, pt, v.rank, v.bounds),
{
    reveal(boxed);
    lemma_konst(args, pt, 1);
    lemma_konst(args, pt, len as int);
    lemma_value(m, args, pt, l);
    assert(eval_linear(args, pt, v.bounds[0]) == Some(1int));
    assert(eval_linear(args, pt, v.bounds[1]) == value(args, l));
    assert(eval_linear(args, pt, v.bounds[2]) == Some(len as int));
}

/// Every element of a boxed view's members has a point, and every member the declared length.
pub proof fn lemma_box_points(m: Mem, args: Args, v: View, l: Linear, len: nat)
    requires
        boxed(v, l, len),
        value(args, l) is Some,
    ensures
        forall|j: int, e: int|
            0 <= j < value(args, l)->Some_0 && 0 <= e < len ==> #[trigger] has_point(
                m,
                args,
                v,
                0,
                j,
                e,
            ),
        forall|i: int, j: int| #[trigger]
            member_len_defined(args, v, i, j) && member_len(args, v, i, j) == len,
        v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0,
{
    assert forall|j: int, e: int|
        0 <= j < value(args, l)->Some_0 && 0 <= e < len implies #[trigger] has_point(
        m,
        args,
        v,
        0,
        j,
        e,
    ) by {
        let pt: Point = seq![0int, j, e];
        lemma_box(m, args, v, l, len, pt);
        assert(at_ije(m, args, v, 0, j, e, pt));
    }
    reveal(boxed);
    assert forall|i: int, j: int| #[trigger]
        member_len_defined(args, v, i, j) && member_len(args, v, i, j) == len by {
        lemma_konst(args, seq![i, j], len as int);
    }
}

// ---------------------------------------------------------------- One-item units
/// A target that loads no word and names one element a point.
pub open spec fn plain_target(t: TargetName) -> bool {
    &&& t.group.words.len() == 0 && t.index.words.len() == 0
    &&& t.element == elem_affine() && t.pin.get() is None
}

/// Port `p`: a boxed view, with as many members as its box says, each as long as the bound node's
/// value.
pub open spec fn boxed_port(
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    p: int,
) -> bool {
    let (x, t) = (k.inputs[p], b.inputs[p]);
    &&& x.members == plain(x.view.bounds[1]) && x.zero.len() == 0 && x.mirror is None
        && x.pin.get() is None
    &&& plain_target(t)
    &&& nl(t.node) > 0 && boxed(x.view, x.view.bounds[1], nl(t.node))
}

/// Output `o`: stored by every item, one member, as long as the bound node's value.
#[verifier::opaque]
pub open spec fn boxed_out(
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    o: int,
) -> bool {
    let (x, t) = (k.outputs[o], b.outputs[o]);
    &&& x.live.len() == 0 && x.pin.get() is None
    &&& plain_target(t) && output_follows(k, b, o)
    &&& boxed(x.view, konst(1), nl(t.node))
    &&& x.source matches Operand::Input(p) ==> k.inputs[p as int].view.bounds[1] == konst(1)
}

/// The unit has one item, one key per item that loads no word, and boxed ports and outputs. `nl`
/// gives each node's length.
#[verifier::opaque]
pub open spec fn one_item(k: KernelContract, b: Binding, nl: spec_fn(GraphNodeId) -> nat) -> bool {
    &&& k.items == plain(konst(1))
    &&& b.body_nodes.len() == k.body.len() && b.inputs.len() == k.inputs.len() && b.outputs.len()
        == k.outputs.len()
    &&& b.body_nodes.no_duplicates()
    &&& b.item_group.words.len() == 0 && b.item_index.words.len() == 0
    &&& affine_dims_below(b.item_group, 1) && affine_dims_below(b.item_index, 1)
    &&& forall|bi: int|
        0 <= bi < k.body.len() ==> (#[trigger] k.body[bi]).len == plain(
            konst(nl(b.body_nodes[bi]) as int),
        )
    &&& forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] boxed_port(k, b, nl, p)
    &&& forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] boxed_out(k, b, nl, o)
    &&& ports_used(k) && takes_no_other_item(k)
}

/// Port `p` of a one-item unit.
pub proof fn lemma_port_at(k: KernelContract, b: Binding, nl: spec_fn(GraphNodeId) -> nat, p: int)
    requires
        one_item(k, b, nl),
        0 <= p < k.inputs.len(),
    ensures
        boxed_port(k, b, nl, p),
{
    reveal(one_item);
}

/// Output `o` of a one-item unit.
pub proof fn lemma_out_at(k: KernelContract, b: Binding, nl: spec_fn(GraphNodeId) -> nat, o: int)
    requires
        one_item(k, b, nl),
        0 <= o < k.outputs.len(),
    ensures
        boxed_out(k, b, nl, o),
{
    reveal(one_item);
}

/// The body nodes are `g`'s, with the contract's op and operands.
#[verifier::opaque]
pub open spec fn graph_fits(g: OperatorGraph, k: KernelContract, b: Binding) -> bool {
    &&& forall|bi: int|
        0 <= bi < k.body.len() ==> {
            &&& g.nodes.contains_key(#[trigger] b.body_nodes[bi])
            &&& g.nodes[b.body_nodes[bi]].op == k.body[bi].op
            &&& g.kinds.contains_key(k.body[bi].op)
            &&& (g.kinds[k.body[bi].op] is Continuous || g.kinds[k.body[bi].op] is Discrete)
            &&& g.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len()
        }
    &&& forall|bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() ==> #[trigger] operand_follows(
            g,
            k,
            b,
            bi,
            a,
        )
}

/// What a valid record says of one unit's names.
#[verifier::opaque]
pub open spec fn names_fit(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    x: UnitSite,
) -> bool {
    let n = item_count(x.m, x.args, k);
    &&& forall|i: int, bi: int|
        #![trigger body_value_id(x.m, x.args, x.names, b, i, bi)]
        0 <= i < n && 0 <= bi < k.body.len() ==> match body_value_id(
            x.m,
            x.args,
            x.names,
            b,
            i,
            bi,
        ) {
            Some(id) => instantiated(w.operator_graph, w.step_graph, id) && !is_pad(
                w.operator_graph,
                w.step_graph,
                id.step,
            ),
            None => false,
        }
    &&& forall|i: int, bi: int, a: int|
        0 <= i < n && 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
            ==> #[trigger] members_exact(w, k, b, x.args, x.names, x.m, i, bi, a)
    &&& forall|i: int, p: int, j: int|
        #![trigger member_id(x.m, x.args, x.names, b.inputs[p], i, j)]
        0 <= i < n && 0 <= p < k.inputs.len() && 0 <= j < member_count(x.m, x.args, k.inputs[p], i)
            ==> member_id(x.m, x.args, x.names, b.inputs[p], i, j) is Some
}

/// Where unit `u` of a record runs.
pub open spec fn site_of(st: PlanInvocation, u: int) -> UnitSite {
    UnitSite { args: st.args, names: st.names, m: entry(st.units[u]) }
}

/// A valid record gives every unit's `names_fit`.
pub proof fn lemma_names_fit(w: EvaluationContext, d: Deployment, st: PlanInvocation, u: int)
    requires
        invocation_names_ok(w, d, st),
        0 <= u < st.units.len(),
    ensures
        names_fit(w, contract_of(d, st.plan, u), plan_unit(d, st.plan, u).binding, site_of(st, u)),
{
    reveal(names_fit);
}

/// Every port's member count evaluates.
#[verifier::opaque]
pub open spec fn members_ok(args: Args, k: KernelContract) -> bool {
    forall|p: int|
        0 <= p < k.inputs.len() ==> value(args, (#[trigger] k.inputs[p]).view.bounds[1]) is Some
            && value(args, k.inputs[p].view.bounds[1])->Some_0 >= 0
}

/// Every output's offsets evaluate, and no two of its points share storage.
#[verifier::opaque]
pub open spec fn outs_stored(m: Mem, args: Args, k: KernelContract) -> bool {
    forall|o: int|
        0 <= o < k.outputs.len() ==> view_injective(m, args, #[trigger] k.outputs[o].view)
            && view_defined(m, args, k.outputs[o].view)
}

/// The outputs of the unit are stored apart (vacuous for one output).
#[verifier::opaque]
pub open spec fn outs_apart(m: Mem, args: Args, k: KernelContract) -> bool {
    forall|o1: int, o2: int|
        0 <= o1 < k.outputs.len() && 0 <= o2 < k.outputs.len() && o1 != o2 ==> views_separate(
            m,
            args,
            (#[trigger] k.outputs[o1]).view,
            (#[trigger] k.outputs[o2]).view,
        )
}

/// One item, and one member a port.
proof fn lemma_unit_counts(
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    args: Args,
    m: Mem,
)
    requires
        one_item(k, b, nl),
        members_ok(args, k),
    ensures
        item_count(m, args, k) == 1,
        eval_affine(m, args, Seq::empty(), k.items) == Some(1int),
        forall|p: int, i: int|
            0 <= p < k.inputs.len() ==> #[trigger] member_count(m, args, k.inputs[p], i) == value(
                args,
                k.inputs[p].view.bounds[1],
            )->Some_0,
        forall|i: int, p: int|
            0 <= p < k.inputs.len() ==> #[trigger] members_defined(m, args, k.inputs[p], i),
{
    reveal(members_ok);
    lemma_konst(args, Seq::empty(), 1);
    lemma_value(m, args, Seq::empty(), konst(1));
    assert(k.items == plain(konst(1))) by {
        reveal(one_item);
    }
    assert forall|p: int, i: int| 0 <= p < k.inputs.len() implies #[trigger] member_count(
        m,
        args,
        k.inputs[p],
        i,
    ) == value(args, k.inputs[p].view.bounds[1])->Some_0 by {
        lemma_port_at(k, b, nl, p);
        reveal(boxed);
        lemma_value(m, args, seq![i], k.inputs[p].view.bounds[1]);
    }
    assert forall|i: int, p: int| 0 <= p < k.inputs.len() implies #[trigger] members_defined(
        m,
        args,
        k.inputs[p],
        i,
    ) by {
        lemma_port_at(k, b, nl, p);
        reveal(boxed);
        lemma_value(m, args, seq![i], k.inputs[p].view.bounds[1]);
    }
}

/// Every count of a one-item unit evaluates.
proof fn lemma_unit_counts_defined(
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    args: Args,
    m: Mem,
)
    requires
        one_item(k, b, nl),
        members_ok(args, k),
    ensures
        counts_defined(k, args, m),
{
    reveal(boxed_out);
    reveal(members_ok);
    lemma_unit_counts(k, b, nl, args, m);
    assert forall|i: int, p: int, j: int|
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies #[trigger] member_len_defined(args, k.inputs[p].view, i, j) by {
        lemma_port_at(k, b, nl, p);
        lemma_box_points(
            m,
            args,
            k.inputs[p].view,
            k.inputs[p].view.bounds[1],
            nl(b.inputs[p].node),
        );
    }
    assert forall|i: int, o: int, q: int|
        0 <= i < item_count(m, args, k) && 0 <= o < k.outputs.len() && 0 <= q
            < k.outputs[o].live.len() implies (#[trigger] live_eval(
        m,
        args,
        k.outputs[o],
        k.outputs[o].live[q],
        i,
    )) is Some by {
        lemma_out_at(k, b, nl, o);
    }
    assert(takes_no_other_item(k)) by {
        reveal(one_item);
    }
}

/// The graph's value lengths are `nl`'s, at every step.
#[verifier::opaque]
pub open spec fn lens_are(g: OperatorGraph, nl: spec_fn(GraphNodeId) -> nat) -> bool {
    forall|id: ValueId| #[trigger] (g.lens)(id) == nl(id.node)
}

/// Every element of every port and body value is covered.
proof fn lemma_unit_cover_in(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    x: UnitSite,
)
    requires
        one_item(k, b, nl),
        members_ok(x.args, k),
        lens_are(w.operator_graph, nl),
        names_fit(w, k, b, x),
    ensures
        cover_ports(w, k, b, x.args, x.names, x.m),
        cover_body(w, k, b, x.args, x.names, x.m),
{
    reveal(boxed_out);
    reveal(lens_are);
    reveal(members_ok);
    reveal(names_fit);
    lemma_unit_counts(k, b, nl, x.args, x.m);
    assert forall|i: int, p: int, j: int, e: int|
        0 <= i < item_count(x.m, x.args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            x.m,
            x.args,
            k.inputs[p],
            i,
        ) && 0 <= e < member_len(x.args, k.inputs[p].view, i, j) implies #[trigger] has_point(
        x.m,
        x.args,
        k.inputs[p].view,
        i,
        j,
        e,
    ) by {
        lemma_port_at(k, b, nl, p);
        lemma_box_points(
            x.m,
            x.args,
            k.inputs[p].view,
            k.inputs[p].view.bounds[1],
            nl(b.inputs[p].node),
        );
        assert(member_len_defined(x.args, k.inputs[p].view, i, j));
    }
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(x.m, x.args, x.names, b.inputs[p], i, j)]
        0 <= i < item_count(x.m, x.args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            x.m,
            x.args,
            k.inputs[p],
            i,
        ) implies match member_id(x.m, x.args, x.names, b.inputs[p], i, j) {
        Some(id) => member_len(x.args, k.inputs[p].view, i, j) == (w.operator_graph.lens)(id)
            && member_len(x.args, k.inputs[p].view, i, j) > 0,
        None => false,
    } by {
        lemma_port_at(k, b, nl, p);
        lemma_box_points(
            x.m,
            x.args,
            k.inputs[p].view,
            k.inputs[p].view.bounds[1],
            nl(b.inputs[p].node),
        );
        assert(member_len_defined(x.args, k.inputs[p].view, i, j));
    }
    assert forall|i: int, bi: int|
        #![trigger body_value_id(x.m, x.args, x.names, b, i, bi)]
        0 <= i < item_count(x.m, x.args, k) && 0 <= bi < k.body.len() implies match body_value_id(
        x.m,
        x.args,
        x.names,
        b,
        i,
        bi,
    ) {
        Some(id) => body_len(x.m, x.args, k, i, bi) == Some((w.operator_graph.lens)(id) as int),
        None => false,
    } by {
        reveal(one_item);
        lemma_konst(x.args, seq![i], nl(b.body_nodes[bi]) as int);
        lemma_value(x.m, x.args, seq![i], konst(nl(b.body_nodes[bi]) as int));
    }
}

/// A port reads each element at one point.
proof fn lemma_unit_single(
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    args: Args,
    m: Mem,
)
    requires
        one_item(k, b, nl),
        members_ok(args, k),
    ensures
        ports_single(k, args, m),
{
    reveal(members_ok);
    reveal(ports_single);
    assert forall|p: int, pt1: Point, pt2: Point|
        #![trigger point_ok(m, args, k.inputs[p].view, pt1), point_ok(m, args, k.inputs[p].view, pt2)]
        0 <= p < k.inputs.len() && point_ok(m, args, k.inputs[p].view, pt1) && point_ok(
            m,
            args,
            k.inputs[p].view,
            pt2,
        ) && same_element(pt1, pt2) implies pt1 == pt2 by {
        lemma_port_at(k, b, nl, p);
        lemma_box(m, args, k.inputs[p].view, k.inputs[p].view.bounds[1], nl(b.inputs[p].node), pt1);
        lemma_box(m, args, k.inputs[p].view, k.inputs[p].view.bounds[1], nl(b.inputs[p].node), pt2);
        assert(pt1 =~= pt2);
    }
}

/// The one value output `o` stores for the item: the bound node's, at a step.
proof fn lemma_unit_out_ids(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    x: UnitSite,
    o: int,
)
    requires
        one_item(k, b, nl),
        members_ok(x.args, k),
        names_fit(w, k, b, x),
        0 <= o < k.outputs.len(),
    ensures
        output_member_ids(x.m, x.args, x.names, k, b, o, 0).len() == 1,
        output_member_ids(x.m, x.args, x.names, k, b, o, 0)[0] matches Some(id) && id.node
            == b.outputs[o].node,
{
    reveal(boxed_out);
    reveal(names_fit);
    lemma_unit_counts(k, b, nl, x.args, x.m);
    reveal(one_item);
    assert(boxed_out(k, b, nl, o));
    lemma_konst(x.args, Seq::empty(), 1);
    match k.outputs[o].source {
        Operand::Body(bi) => {
            assert(body_value_id(x.m, x.args, x.names, b, 0, bi as int) is Some);
        },
        Operand::Input(p) => {
            assert(member_count(x.m, x.args, k.inputs[p as int], 0) == 1);
            assert(member_id(x.m, x.args, x.names, b.inputs[p as int], 0, 0) is Some);
        },
        Operand::Carry { .. } | Operand::Extended { .. } => {},
    }
}

/// What the coverage clauses need of output `o`: one value, as long as the view's one member.
#[verifier::opaque]
pub open spec fn out_ready(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    x: UnitSite,
    o: int,
) -> bool {
    let ids = output_member_ids(x.m, x.args, x.names, k, b, o, 0);
    &&& ids.len() == 1 && ids[0] is Some
    &&& member_len_defined(x.args, k.outputs[o].view, 0, 0) && member_len(
        x.args,
        k.outputs[o].view,
        0,
        0,
    ) == (w.operator_graph.lens)(ids[0]->Some_0)
    &&& forall|e: int|
        0 <= e < member_len(x.args, k.outputs[o].view, 0, 0) ==> #[trigger] has_point(
            x.m,
            x.args,
            k.outputs[o].view,
            0,
            0,
            e,
        )
    &&& forall|pt: Point| #[trigger]
        point_ok(x.m, x.args, k.outputs[o].view, pt) ==> pt.len() == 3 && pt[0] == 0 && pt[1] == 0
}

/// Every output of a one-item unit is ready.
proof fn lemma_unit_out_ready(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    x: UnitSite,
    o: int,
)
    requires
        one_item(k, b, nl),
        members_ok(x.args, k),
        lens_are(w.operator_graph, nl),
        names_fit(w, k, b, x),
        0 <= o < k.outputs.len(),
    ensures
        out_ready(w, k, b, x, o),
{
    reveal(boxed_out);
    reveal(lens_are);
    reveal(out_ready);
    let v = k.outputs[o].view;
    let len = nl(b.outputs[o].node);
    lemma_out_at(k, b, nl, o);
    lemma_unit_out_ids(w, k, b, nl, x, o);
    lemma_konst(x.args, Seq::empty(), 1);
    lemma_box_points(x.m, x.args, v, konst(1), len);
    assert(member_len_defined(x.args, v, 0, 0));
    assert forall|pt: Point| #[trigger] point_ok(x.m, x.args, v, pt) implies pt.len() == 3 && pt[0]
        == 0 && pt[1] == 0 by {
        lemma_box(x.m, x.args, v, konst(1), len, pt);
    }
}

/// The coverage clauses about outputs, from one fact an output.
// verus-lint: allow(spinoff-prover-cap): rlimit 535845 -> 228141 with the spinoff; the rest of its module raises its cost, and opaque definitions and hides did not lower it
#[verifier::spinoff_prover]
proof fn lemma_cover_out_join(w: EvaluationContext, k: KernelContract, b: Binding, x: UnitSite)
    requires
        item_count(x.m, x.args, k) == 1,
        forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] out_ready(w, k, b, x, o),
    ensures
        cover_outputs(w, k, b, x.args, x.names, x.m),
{
    hide(output_member_ids);
    hide(member_len);
    hide(member_len_defined);
    hide(has_point);
    hide(point_ok);
    hide(live_at);
    reveal(out_ready);
    assert(forall|o: int|
        #![trigger k.outputs[o]]
        0 <= o < k.outputs.len() ==> out_ready(w, k, b, x, o));
}

/// Every output is covered.
proof fn lemma_unit_cover_out(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    x: UnitSite,
)
    requires
        one_item(k, b, nl),
        members_ok(x.args, k),
        lens_are(w.operator_graph, nl),
        names_fit(w, k, b, x),
    ensures
        cover_outputs(w, k, b, x.args, x.names, x.m),
{
    lemma_unit_counts(k, b, nl, x.args, x.m);
    assert forall|o: int| 0 <= o < k.outputs.len() implies #[trigger] out_ready(w, k, b, x, o) by {
        lemma_unit_out_ready(w, k, b, nl, x, o);
    }
    lemma_cover_out_join(w, k, b, x);
}

/// The clauses of `binding_ok` that hold whatever the names and the memory are.
proof fn lemma_unit_shape(
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    w: EvaluationContext,
    x: UnitSite,
)
    requires
        one_item(k, b, nl),
        members_ok(x.args, k),
    ensures
        zero_points_ok(w, k, b, x.args, x.names, x.m),
        pins_ok(k, b, x.args, x.m),
        mirrors_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, b),
        views_shaped(k),
        live_shaped(k),
        forall|p: int| 0 <= p < k.inputs.len() ==> #[trigger] b.inputs[p].element == elem_affine(),
        forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] output_follows(k, b, o),
        b.body_nodes.len() == k.body.len() && b.inputs.len() == k.inputs.len() && b.outputs.len()
            == k.outputs.len(),
        b.body_nodes.no_duplicates(),
        affine_dims_below(b.item_group, 1) && affine_dims_below(b.item_index, 1),
        ports_used(k),
{
    reveal(boxed_out);
    reveal(members_ok);
    lemma_no_pin();
    reveal(pins_ok);
    reveal(one_item);
    assert forall|p: int| 0 <= p < k.inputs.len() implies {
        &&& (#[trigger] k.inputs[p]).zero.len() == 0 && k.inputs[p].pin.get() is None
            && k.inputs[p].mirror is None
        &&& b.inputs[p].pin.get() is None && b.inputs[p].element == elem_affine()
        &&& k.inputs[p].view.rank == 3 && k.inputs[p].view.bounds.len() == 3
    } by {
        assert(boxed_port(k, b, nl, p));
        lemma_box_points(
            x.m,
            x.args,
            k.inputs[p].view,
            k.inputs[p].view.bounds[1],
            nl(b.inputs[p].node),
        );
    }
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] b.inputs[p].element
        == elem_affine() by {
        assert(boxed_port(k, b, nl, p));
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies {
        &&& (#[trigger] k.outputs[o]).live.len() == 0 && k.outputs[o].pin.get() is None
            && b.outputs[o].pin.get() is None
        &&& output_follows(k, b, o)
        &&& k.outputs[o].view.rank == 3 && k.outputs[o].view.bounds.len() == 3
    } by {
        assert(boxed_out(k, b, nl, o));
        lemma_konst(x.args, Seq::empty(), 1);
        lemma_box_points(x.m, x.args, k.outputs[o].view, konst(1), nl(b.outputs[o].node));
    }
}

/// Coverage, from its parts.
proof fn lemma_unit_coverage(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    x: UnitSite,
)
    requires
        one_item(k, b, nl),
        members_ok(x.args, k),
        lens_are(w.operator_graph, nl),
        names_fit(w, k, b, x),
    ensures
        coverage_ok(w, k, b, x.args, x.names, x.m),
{
    lemma_unit_counts_defined(k, b, nl, x.args, x.m);
    lemma_unit_cover_in(w, k, b, nl, x);
    lemma_unit_cover_out(w, k, b, nl, x);
    lemma_unit_shape(k, b, nl, w, x);
}

/// The unit has one item.
proof fn lemma_one_item(
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    args: Args,
    m: Mem,
)
    requires
        one_item(k, b, nl),
    ensures
        item_count(m, args, k) == 1,
{
    reveal(one_item);
    lemma_konst(args, Seq::empty(), 1);
    lemma_value(m, args, Seq::empty(), konst(1));
}

/// The clauses about item keys: one item, so no two share a step.
proof fn lemma_unit_names(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    x: UnitSite,
)
    requires
        one_item(k, b, nl),
    ensures
        forall|i1: int, i2: int|
            0 <= i1 < item_count(x.m, x.args, k) && 0 <= i2 < item_count(x.m, x.args, k) && i1 != i2
                ==> #[trigger] item_step(x.m, x.args, x.names, b, i1) != #[trigger] item_step(
                x.m,
                x.args,
                x.names,
                b,
                i2,
            ),
{
    // Hidden: 425,684 with it, 492,672 without (dearest of four seeds).
    hide(item_count);
    hide(item_step);
    lemma_one_item(k, b, nl, x.args, x.m);
}

/// **`binding_ok` for a one-item unit**, once its outputs' storage is known.
pub proof fn lemma_unit_binding(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    x: UnitSite,
)
    requires
        one_item(k, b, nl),
        members_ok(x.args, k),
        graph_fits(w.operator_graph, k, b),
        lens_are(w.operator_graph, nl),
        names_fit(w, k, b, x),
        outs_stored(x.m, x.args, k),
        outs_apart(x.m, x.args, k),
    ensures
        binding_ok(w, k, b, x.args, x.names, x.m),
{
    reveal(graph_fits);
    reveal(names_fit);
    reveal(outs_apart);
    reveal(outs_stored);
    lemma_unit_names(w, k, b, nl, x);
    lemma_unit_coverage(w, k, b, nl, x);
    lemma_unit_single(k, b, nl, x.args, x.m);
    lemma_unit_shape(k, b, nl, w, x);
    // Two parts of the clause on the body nodes name the contract's body alone, so they need a fact
    // that `k.body[bi]` triggers.
    assert forall|bi: int| 0 <= bi < k.body.len() implies w.operator_graph.kinds.contains_key(
        (#[trigger] k.body[bi]).op,
    ) && (w.operator_graph.kinds[k.body[bi].op] is Continuous
        || w.operator_graph.kinds[k.body[bi].op] is Discrete) by {
        assert(w.operator_graph.nodes.contains_key(b.body_nodes[bi]));
    }
}

/// A one-item unit's counts and keys load no word.
pub proof fn lemma_unit_count_words(
    k: KernelContract,
    b: Binding,
    nl: spec_fn(GraphNodeId) -> nat,
    args: Args,
    m: Mem,
)
    requires
        one_item(k, b, nl),
    ensures
        unit_index_words(m, args, k, b) == ISet::<Addr>::empty(),
{
    reveal(operand_words);
    reveal(boxed_out);
    reveal(one_item);
    assert forall|p: int| 0 <= p < k.inputs.len() implies (#[trigger] k.inputs[p]).pin.get() is None
        && k.inputs[p].members.words.len() == 0 && k.inputs[p].zero.len() == 0 by {
        assert(boxed_port(k, b, nl, p));
    }
    assert forall|o: int| 0 <= o < k.outputs.len() implies (#[trigger] k.outputs[o]).live.len()
        == 0 by {
        assert(boxed_out(k, b, nl, o));
    }
    assert forall|i: int, bi: int, a: int|
        0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len() implies #[trigger] operand_words(
        args,
        k,
        k.body[bi].args[a],
        i,
    ) == ISet::<Addr>::empty() by {}
    assert(unit_index_words(m, args, k, b) =~= ISet::<Addr>::empty());
}

} // verus!
