//! A unit that only copies: one event, one port, no body node, one output that stores the port's
//! value elsewhere (the head's permute, a token sent to the other rank). `lemma_copy_binding`
//! proves its `binding_ok` once.
#[cfg(verus_keep_ghost)]
use crate::joint::{joint_owned, joint_stored};
use crate::local::*;
#[cfg(verus_keep_ghost)]
use crate::unit::{lemma_aff_without_words, lemma_lin_const};
#[cfg(verus_keep_ghost)]
use crate::plain::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

/// The kernel: `items` items, each copying one member from `src` to `dst`. Its event reads `read`
/// and writes `write`: those two views for a kernel, one flat block each (`block`) for a copy call,
/// whose bytes hold the members.
pub struct Copy {
    pub launch: Launch,
    pub items: Linear,
    pub src: View,
    pub dst: View,
    pub read: View,
    pub write: View,
}

/// Opaque: `lemma_copy_contract` states its fields.
#[verifier::opaque]
pub open spec fn copy_contract(c: Copy) -> KernelContract {
    KernelContract {
        events: seq![
            AtomicEvent {
                launches: seq![c.launch],
                preds: seq![],
                reads: seq![c.read],
                writes: seq![c.write],
                int_pre: seq![],
                int_post: seq![],
            },
        ],
        items: aff(c.items, seq![]),
        inputs: seq![port(c.src, one_member())],
        body: seq![],
        outputs: seq![out(c.dst, Operand::Input(0))],
    }
}

pub proof fn lemma_copy_contract(c: Copy)
    ensures
        copy_contract(c).events.len() == 1,
        copy_contract(c).events[0].reads == seq![c.read],
        copy_contract(c).events[0].writes == seq![c.write],
        copy_contract(c).events[0].int_pre.len() == 0,
        copy_contract(c).items == aff(c.items, seq![]),
        copy_contract(c).inputs.len() == 1,
        copy_contract(c).inputs[0].view == c.src,
        copy_contract(c).inputs[0].members == one_member(),
        copy_contract(c).inputs[0].mirror is None,
        plain_ports(copy_contract(c)),
        copy_contract(c).body.len() == 0,
        copy_contract(c).outputs.len() == 1,
        copy_contract(c).outputs[0].view == c.dst,
        copy_contract(c).outputs[0].source == Operand::Input(0),
        copy_contract(c).outputs[0].live.len() == 0,
        copy_contract(c).outputs[0].pin.get() is None,
{
    lemma_no_pin();
    reveal(copy_contract);
}

/// The value `t` names, read and stored. Opaque: `lemma_copy_bound` states its fields.
#[verifier::opaque]
pub open spec fn copy_binding(t: TargetName) -> Binding {
    Binding {
        body_nodes: seq![],
        item_group: t.group,
        item_index: t.index,
        inputs: seq![t],
        outputs: seq![t],
    }
}

pub proof fn lemma_copy_bound(t: TargetName)
    ensures
        copy_binding(t).body_nodes.len() == 0,
        copy_binding(t).item_group == t.group,
        copy_binding(t).item_index == t.index,
        copy_binding(t).inputs.len() == 1,
        copy_binding(t).inputs[0] == t,
        copy_binding(t).outputs.len() == 1,
        copy_binding(t).outputs[0] == t,
{
    reveal(copy_binding);
}

// ---------------------------------------------------------------- What an instance shows
/// Item `i` names a value, not empty, that both views hold whole.
#[verifier::opaque]
pub open spec fn copy_item(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
) -> bool {
    match member_id(m, args, names, t, i, 0) {
        Some(id) => 0 < (w.operator_graph.lens)(id) && joint_stored(
            args,
            m,
            c.src,
            i,
            (w.operator_graph.lens)(id),
        ) && joint_stored(args, m, c.dst, i, (w.operator_graph.lens)(id)),
        None => false,
    }
}

/// Everything `binding_ok` needs of a copy of `b` items. Opaque: `lemma_copy_intro` builds it.
#[verifier::opaque]
pub open spec fn copy_ok(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
) -> bool {
    &&& view_shaped(c.src) && view_shaped(c.dst) && view_single(c.src, args, m)
    &&& t.element == elem_affine() && t.pin.get() is None
    &&& affine_dims_below(t.group, 1) && affine_dims_below(t.index, 1)
    &&& eval_linear(args, Seq::empty(), c.items) == Some(b as int)
    &&& joint_owned(args, m, c.dst, b)
    &&& forall|i: int| 0 <= i < b ==> #[trigger] copy_item(w, c, t, args, names, m, i)
    &&& forall|i1: int, i2: int|
        0 <= i1 < b && 0 <= i2 < b && i1 != i2 ==> #[trigger] item_step(
            m,
            args,
            names,
            copy_binding(t),
            i1,
        ) != #[trigger] item_step(m, args, names, copy_binding(t), i2)
}

pub proof fn lemma_copy_intro(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        view_shaped(c.src),
        view_shaped(c.dst),
        view_single(c.src, args, m),
        t.element == elem_affine(),
        t.pin.get() is None,
        affine_dims_below(t.group, 1),
        affine_dims_below(t.index, 1),
        eval_linear(args, Seq::empty(), c.items) == Some(b as int),
        joint_owned(args, m, c.dst, b),
        forall|i: int| 0 <= i < b ==> #[trigger] copy_item(w, c, t, args, names, m, i),
        forall|i1: int, i2: int|
            0 <= i1 < b && 0 <= i2 < b && i1 != i2 ==> #[trigger] item_step(
                m,
                args,
                names,
                copy_binding(t),
                i1,
            ) != #[trigger] item_step(m, args, names, copy_binding(t), i2),
    ensures
        copy_ok(w, c, t, args, names, m, b),
{
    reveal(copy_ok);
}

/// The kernel runs `b` items and owns its output.
proof fn lemma_copy_parts(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        view_shaped(c.src),
        view_shaped(c.dst),
        view_single(c.src, args, m),
        t.element == elem_affine(),
        t.pin.get() is None,
        affine_dims_below(t.group, 1),
        affine_dims_below(t.index, 1),
        joint_owned(args, m, c.dst, b),
        item_count(m, args, copy_contract(c)) == b,
        eval_affine(m, args, Seq::empty(), copy_contract(c).items) == Some(b as int),
{
    reveal(copy_ok);
    lemma_copy_contract(c);
    lemma_aff_without_words(m, args, Seq::empty(), c.items);
}

proof fn lemma_copy_distinct(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    i1: int,
    i2: int,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
        0 <= i1 < b,
        0 <= i2 < b,
        i1 != i2,
    ensures
        item_step(m, args, names, copy_binding(t), i1) != item_step(
            m,
            args,
            names,
            copy_binding(t),
            i2,
        ),
{
    reveal(copy_ok);
}

/// Each item's port has one member.
proof fn lemma_copy_members(m: Mem, args: Args, c: Copy, i: int)
    ensures
        member_count(m, args, copy_contract(c).inputs[0], i) == 1,
        members_defined(m, args, copy_contract(c).inputs[0], i),
{
    lemma_copy_contract(c);
    lemma_lin_const(args, seq![i], 1);
    lemma_aff_without_words(m, args, seq![i], lin(1, seq![]));
}

/// Item `i`'s one value, in the contract's terms: read whole and stored whole.
proof fn lemma_copy_value(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    i: int,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
        0 <= i < b,
    ensures
        ({
            let (k, bd) = (copy_contract(c), copy_binding(t));
            let id = member_id(m, args, names, bd.inputs[0], i, 0).unwrap();
            &&& member_count(m, args, k.inputs[0], i) == 1
            &&& members_defined(m, args, k.inputs[0], i)
            &&& member_id(m, args, names, bd.inputs[0], i, 0) == Some(id)
            &&& member_len(args, k.inputs[0].view, i, 0) == (w.operator_graph.lens)(id)
            &&& 0 < (w.operator_graph.lens)(id)
            &&& member_len_defined(args, k.inputs[0].view, i, 0)
            &&& row_covered(m, args, k.inputs[0].view, i)
            &&& output_member_ids(m, args, names, k, bd, 0, i) == seq![Some(id)]
            &&& member_len(args, k.outputs[0].view, i, 0) == (w.operator_graph.lens)(id)
            &&& member_len_defined(args, k.outputs[0].view, i, 0)
        }),
{
    assert(copy_item(w, c, t, args, names, m, i)) by {
        reveal(copy_ok);
    }
    reveal(copy_item);
    lemma_copy_contract(c);
    lemma_copy_bound(t);
    lemma_copy_members(m, args, c, i);
    let (k, bd) = (copy_contract(c), copy_binding(t));
    assert(output_member_ids(m, args, names, k, bd, 0, i) =~= seq![
        member_id(m, args, names, t, i, 0),
    ]);
}

// ---------------------------------------------------------------- The binding
proof fn lemma_copy_static(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        ({
            let (k, bd) = (copy_contract(c), copy_binding(t));
            &&& bd.body_nodes.len() == k.body.len() && bd.inputs.len() == k.inputs.len()
                && bd.outputs.len() == k.outputs.len()
            &&& bd.body_nodes.no_duplicates()
            &&& affine_dims_below(bd.item_group, 1) && affine_dims_below(bd.item_index, 1)
            &&& bd.inputs[0].element == elem_affine()
            &&& output_follows(k, bd, 0)
            &&& views_shaped(k)
            &&& live_shaped(k)
            &&& ports_used(k)
        }),
{
    let k = copy_contract(c);
    lemma_copy_parts(w, c, t, args, names, m, b);
    lemma_copy_contract(c);
    lemma_copy_bound(t);
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_used(k, p) by {
        assert(k.outputs[0].source == Operand::Input(p as nat));
    }
}

/// Each item's one input member is defined.
proof fn lemma_copy_defined_members(m: Mem, args: Args, c: Copy, b: nat)
    ensures
        forall|i: int, p: int|
            0 <= i < b && 0 <= p < copy_contract(c).inputs.len() ==> #[trigger] members_defined(
                m,
                args,
                copy_contract(c).inputs[p],
                i,
            ),
{
    lemma_copy_contract(c);
    assert forall|i: int, p: int|
        0 <= i < b && 0 <= p < copy_contract(c).inputs.len() implies #[trigger] members_defined(
        m,
        args,
        copy_contract(c).inputs[p],
        i,
    ) by {
        lemma_copy_members(m, args, c, i);
    }
}

/// Item `i`'s one input member has a defined length.
proof fn lemma_copy_defined_len(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    i: int,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
        0 <= i < b,
    ensures
        member_len_defined(args, c.src, i, 0),
{
    assert(copy_item(w, c, t, args, names, m, i)) by {
        reveal(copy_ok);
    }
    reveal(copy_item);
}

proof fn lemma_copy_defined_lens(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        forall|i: int, p: int, j: int|
            0 <= i < b && 0 <= p < copy_contract(c).inputs.len() && 0 <= j < member_count(
                m,
                args,
                copy_contract(c).inputs[p],
                i,
            ) ==> #[trigger] member_len_defined(args, copy_contract(c).inputs[p].view, i, j),
{
    lemma_copy_contract(c);
    assert forall|i: int, p: int, j: int|
        0 <= i < b && 0 <= p < copy_contract(c).inputs.len() && 0 <= j < member_count(
            m,
            args,
            copy_contract(c).inputs[p],
            i,
        ) implies #[trigger] member_len_defined(args, copy_contract(c).inputs[p].view, i, j) by {
        lemma_copy_members(m, args, c, i);
        lemma_copy_defined_len(w, c, t, args, names, m, b, i);
    }
}

/// The copy's counts are defined: its item count, and each item's member and its length (no live
/// guards).
proof fn lemma_copy_defined(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        counts_defined(copy_contract(c), args, m),
{
    lemma_copy_contract(c);
    lemma_copy_parts(w, c, t, args, names, m, b);
    lemma_copy_defined_members(m, args, c, b);
    lemma_copy_defined_lens(w, c, t, args, names, m, b);
    lemma_counts_defined(copy_contract(c), args, m, b as int);
}

/// An output point is in the one member of one of the items.
proof fn lemma_copy_point(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    pt: Point,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
        point_ok(m, args, copy_contract(c).outputs[0].view, pt),
    ensures
        pt.len() >= 2,
        0 <= pt[0] < b,
        pt[1] == 0,
        output_member_ids(m, args, names, copy_contract(c), copy_binding(t), 0, pt[0]).len() == 1,
{
    lemma_copy_contract(c);
    lemma_copy_parts(w, c, t, args, names, m, b);
    assert(point_ok(m, args, c.dst, pt));
    lemma_copy_value(w, c, t, args, names, m, b, pt[0]);
}

/// Coverage, for the port.
/// Every element of each input member has a point.
proof fn lemma_copy_port_points(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        forall|i: int, p: int, j: int, e: int|
            0 <= i < b && 0 <= p < copy_contract(c).inputs.len() && 0 <= j < member_count(
                m,
                args,
                copy_contract(c).inputs[p],
                i,
            ) && 0 <= e < member_len(args, copy_contract(c).inputs[p].view, i, j)
                ==> #[trigger] has_point(m, args, copy_contract(c).inputs[p].view, i, j, e),
{
    hide(eval_linear);
    let k = copy_contract(c);
    lemma_copy_contract(c);
    assert forall|i: int, p: int, j: int, e: int|
        0 <= i < b && 0 <= p < k.inputs.len() && 0 <= j < member_count(m, args, k.inputs[p], i) && 0
            <= e < member_len(args, k.inputs[p].view, i, j) implies #[trigger] has_point(
        m,
        args,
        k.inputs[p].view,
        i,
        j,
        e,
    ) by {
        lemma_copy_value(w, c, t, args, names, m, b, i);
        assert(p == 0 && j == 0 && row_covered(m, args, c.src, i));
    }
}

/// Each input member's length is its value's.
proof fn lemma_copy_port_lens(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        forall|i: int, p: int, j: int|
            #![trigger member_id(m, args, names, copy_binding(t).inputs[p], i, j)]
            0 <= i < b && 0 <= p < copy_contract(c).inputs.len() && 0 <= j < member_count(
                m,
                args,
                copy_contract(c).inputs[p],
                i,
            ) ==> match member_id(m, args, names, copy_binding(t).inputs[p], i, j) {
                Some(id) => member_len(args, copy_contract(c).inputs[p].view, i, j) == (
                w.operator_graph.lens)(id) && member_len(
                    args,
                    copy_contract(c).inputs[p].view,
                    i,
                    j,
                ) > 0,
                None => false,
            },
{
    hide(member_id);
    let (k, bd) = (copy_contract(c), copy_binding(t));
    lemma_copy_contract(c);
    assert forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, bd.inputs[p], i, j)]
        0 <= i < b && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) implies match member_id(m, args, names, bd.inputs[p], i, j) {
        Some(id) => member_len(args, k.inputs[p].view, i, j) == (w.operator_graph.lens)(id)
            && member_len(args, k.inputs[p].view, i, j) > 0,
        None => false,
    } by {
        lemma_copy_value(w, c, t, args, names, m, b, i);
    }
}

/// The ports are covered: every element of every input member has a point, and its length is its
/// value's.
proof fn lemma_copy_cover_ports(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        cover_ports(w, copy_contract(c), copy_binding(t), args, names, m),
{
    lemma_copy_parts(w, c, t, args, names, m, b);
    lemma_copy_port_points(w, c, t, args, names, m, b);
    lemma_copy_port_lens(w, c, t, args, names, m, b);
}

/// Coverage, for the points the output has.
proof fn lemma_copy_cover_points(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        ({
            let (k, bd) = (copy_contract(c), copy_binding(t));
            forall|o: int, pt: Point|
                0 <= o < k.outputs.len() && #[trigger] point_ok(m, args, k.outputs[o].view, pt)
                    ==> pt.len() >= 2 && 0 <= pt[0] < item_count(m, args, k) && 0 <= pt[1]
                    < output_member_ids(m, args, names, k, bd, o, pt[0]).len()
        }),
{
    let (k, bd) = (copy_contract(c), copy_binding(t));
    lemma_copy_contract(c);
    lemma_copy_parts(w, c, t, args, names, m, b);
    assert forall|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(
            m,
            args,
            k.outputs[o].view,
            pt,
        ) implies pt.len() >= 2 && 0 <= pt[0] < b && 0 <= pt[1] < output_member_ids(
        m,
        args,
        names,
        k,
        bd,
        o,
        pt[0],
    ).len() by {
        lemma_copy_point(w, c, t, args, names, m, b, pt);
    }
}

/// Item `i`'s one output member: its value's id, length and defined length (the narrow part of
/// `lemma_copy_value` the output clauses read).
proof fn lemma_copy_out_member(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    i: int,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
        0 <= i < b,
    ensures
        ({
            let (k, bd) = (copy_contract(c), copy_binding(t));
            let id = member_id(m, args, names, bd.inputs[0], i, 0).unwrap();
            &&& output_member_ids(m, args, names, k, bd, 0, i) == seq![Some(id)]
            &&& member_len(args, k.outputs[0].view, i, 0) == (w.operator_graph.lens)(id)
            &&& member_len_defined(args, k.outputs[0].view, i, 0)
        }),
{
    lemma_copy_value(w, c, t, args, names, m, b, i);
}

/// The copy's output members, one item at a time.
proof fn lemma_copy_cover_len(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    o: int,
    i: int,
    j: int,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
        0 <= o < copy_contract(c).outputs.len(),
        0 <= i < b,
        0 <= j < output_member_ids(m, args, names, copy_contract(c), copy_binding(t), o, i).len(),
    ensures
        member_len_defined(args, copy_contract(c).outputs[o].view, i, j),
{
    lemma_copy_contract(c);
    assert(o == 0);
    lemma_copy_out_member(w, c, t, args, names, m, b, i);
}

proof fn lemma_copy_cover_lens(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        ({
            let (k, bd) = (copy_contract(c), copy_binding(t));
            forall|o: int, i: int, j: int|
                0 <= o < k.outputs.len() && 0 <= i < item_count(m, args, k) && 0 <= j
                    < output_member_ids(m, args, names, k, bd, o, i).len()
                    ==> #[trigger] member_len_defined(args, k.outputs[o].view, i, j)
        }),
{
    let (k, bd) = (copy_contract(c), copy_binding(t));
    lemma_copy_parts(w, c, t, args, names, m, b);
    assert forall|o: int, i: int, j: int|
        0 <= o < k.outputs.len() && 0 <= i < b && 0 <= j < output_member_ids(
            m,
            args,
            names,
            k,
            bd,
            o,
            i,
        ).len() implies #[trigger] member_len_defined(args, k.outputs[o].view, i, j) by {
        lemma_copy_cover_len(w, c, t, args, names, m, b, o, i, j);
    }
}

/// The output's one member of item `i` is a value of the member's length.
proof fn lemma_copy_cover_id(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
    i: int,
    j: int,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
        0 <= i < b,
        0 <= j < output_member_ids(m, args, names, copy_contract(c), copy_binding(t), 0, i).len(),
    ensures
        output_member_ids(m, args, names, copy_contract(c), copy_binding(t), 0, i)[j] is Some,
        member_len(args, copy_contract(c).outputs[0].view, i, j) == (w.operator_graph.lens)(
            output_member_ids(m, args, names, copy_contract(c), copy_binding(t), 0, i)[j].unwrap(),
        ),
{
    lemma_copy_out_member(w, c, t, args, names, m, b, i);
}

/// Coverage, for the output's members.
proof fn lemma_copy_cover_ids(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        ({
            let (k, bd) = (copy_contract(c), copy_binding(t));
            forall|o: int, i: int|
                #![trigger output_member_ids(m, args, names, k, bd, o, i)]
                0 <= o < k.outputs.len() && 0 <= i < item_count(m, args, k) ==> {
                    &&& forall|j: int|
                        #![trigger output_member_ids(m, args, names, k, bd, o, i)[j]]
                        0 <= j < output_member_ids(m, args, names, k, bd, o, i).len()
                            ==> match output_member_ids(m, args, names, k, bd, o, i)[j] {
                            Some(id) => member_len(args, k.outputs[o].view, i, j) == (
                            w.operator_graph.lens)(id),
                            None => false,
                        }
                }
        }),
{
    let (k, bd) = (copy_contract(c), copy_binding(t));
    lemma_copy_contract(c);
    lemma_copy_parts(w, c, t, args, names, m, b);
    assert forall|o: int, i: int|
        #![trigger output_member_ids(m, args, names, k, bd, o, i)]
        0 <= o < k.outputs.len() && 0 <= i < b implies {
        &&& forall|j: int|
            #![trigger output_member_ids(m, args, names, k, bd, o, i)[j]]
            0 <= j < output_member_ids(m, args, names, k, bd, o, i).len()
                ==> match output_member_ids(m, args, names, k, bd, o, i)[j] {
                Some(id) => member_len(args, k.outputs[o].view, i, j) == (w.operator_graph.lens)(
                    id,
                ),
                None => false,
            }
    } by {
        assert(o == 0);
        assert forall|j: int|
            #![trigger output_member_ids(m, args, names, k, bd, o, i)[j]]
            0 <= j < output_member_ids(
                m,
                args,
                names,
                k,
                bd,
                o,
                i,
            ).len() implies match output_member_ids(m, args, names, k, bd, o, i)[j] {
            Some(id) => member_len(args, k.outputs[o].view, i, j) == (w.operator_graph.lens)(id),
            None => false,
        } by {
            lemma_copy_cover_id(w, c, t, args, names, m, b, i, j);
        }
    }
}

/// Coverage, for the output (a copy claims only the points it stores).
proof fn lemma_copy_cover_outputs(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        cover_outputs(w, copy_contract(c), copy_binding(t), args, names, m),
{
    hide(output_member_ids);
    lemma_copy_contract(c);
    lemma_copy_cover_points(w, c, t, args, names, m, b);
    lemma_copy_cover_lens(w, c, t, args, names, m, b);
    lemma_copy_cover_ids(w, c, t, args, names, m, b);
}

proof fn lemma_copy_coverage(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        coverage_ok(w, copy_contract(c), copy_binding(t), args, names, m),
{
    lemma_copy_contract(c);
    lemma_copy_static(w, c, t, args, names, m, b);
    lemma_copy_defined(w, c, t, args, names, m, b);
    lemma_copy_cover_ports(w, c, t, args, names, m, b);
    lemma_copy_cover_outputs(w, c, t, args, names, m, b);
}

/// **A copy's binding is valid** when its views hold the named values whole.
pub proof fn lemma_copy_binding(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        binding_ok(w, copy_contract(c), copy_binding(t), args, names, m),
{
    lemma_copy_contract(c);
    lemma_copy_graph_clauses(w, c, t, args, names, m, b);
    lemma_copy_item_clauses(w, c, t, args, names, m, b);
    lemma_copy_output_clauses(w, c, t, args, names, m, b);
}

/// `binding_ok`'s clauses over the graph, as it states them. A copy has no body node, so the body
/// clauses hold vacuously.
proof fn lemma_copy_graph_clauses(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        ({
            let (k, bd) = (copy_contract(c), copy_binding(t));
            &&& bd.body_nodes.len() == k.body.len() && bd.inputs.len() == k.inputs.len()
                && bd.outputs.len() == k.outputs.len()
            &&& bd.body_nodes.no_duplicates()
            &&& affine_dims_below(bd.item_group, 1) && affine_dims_below(bd.item_index, 1)
            &&& forall|bi: int|
                0 <= bi < k.body.len() ==> {
                    &&& w.operator_graph.nodes.contains_key(#[trigger] bd.body_nodes[bi])
                    &&& w.operator_graph.nodes[bd.body_nodes[bi]].op == k.body[bi].op
                    &&& w.operator_graph.kinds.contains_key(k.body[bi].op)
                    &&& (w.operator_graph.kinds[k.body[bi].op] is Continuous
                        || w.operator_graph.kinds[k.body[bi].op] is Discrete)
                    &&& w.operator_graph.nodes[bd.body_nodes[bi]].inputs.len()
                        == k.body[bi].args.len()
                }
            &&& forall|bi: int, a: int|
                0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
                    ==> #[trigger] operand_follows(w.operator_graph, k, bd, bi, a)
            &&& forall|p: int|
                0 <= p < k.inputs.len() ==> #[trigger] bd.inputs[p].element == elem_affine()
            &&& forall|o: int| 0 <= o < k.outputs.len() ==> #[trigger] output_follows(k, bd, o)
            &&& mirrors_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, bd)
            &&& zero_points_ok(w, k, bd, args, names, m)
            &&& pins_ok(k, bd, args, m)
            &&& ports_single(k, args, m)
        }),
{
    reveal(operand_follows);
    let (k, bd) = (copy_contract(c), copy_binding(t));
    lemma_copy_static(w, c, t, args, names, m, b);
    lemma_copy_contract(c);
    lemma_copy_bound(t);
    lemma_no_mirrors(k, bd);
    lemma_plain_points(w, k, bd, args, names, m);
    lemma_copy_parts(w, c, t, args, names, m, b);
    lemma_no_pins(k, bd, args, m);
    lemma_ports_single_each(k, args, m);
}

/// `binding_ok`'s clauses over items, as it states them: no body node to name, and distinct items
/// are distinct steps.
proof fn lemma_copy_item_clauses(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        ({
            let (k, bd) = (copy_contract(c), copy_binding(t));
            let n = item_count(m, args, k);
            &&& forall|i: int, bi: int, a: int|
                0 <= i < n && 0 <= bi < k.body.len() && 0 <= a < k.body[bi].args.len()
                    ==> #[trigger] members_exact(w, k, bd, args, names, m, i, bi, a)
            &&& forall|i: int, bi: int|
                #![trigger body_value_id(m, args, names, bd, i, bi)]
                0 <= i < n && 0 <= bi < k.body.len() ==> match body_value_id(
                    m,
                    args,
                    names,
                    bd,
                    i,
                    bi,
                ) {
                    Some(id) => instantiated(w.operator_graph, w.step_graph, id),
                    None => false,
                }
            &&& forall|i1: int, i2: int|
                0 <= i1 < n && 0 <= i2 < n && i1 != i2 ==> #[trigger] item_step(
                    m,
                    args,
                    names,
                    bd,
                    i1,
                ) != #[trigger] item_step(m, args, names, bd, i2)
        }),
{
    lemma_copy_contract(c);
    lemma_copy_items_distinct(w, c, t, args, names, m, b);
}

/// Distinct items are distinct steps.
proof fn lemma_copy_items_distinct(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        forall|i1: int, i2: int|
            0 <= i1 < item_count(m, args, copy_contract(c)) && 0 <= i2 < item_count(
                m,
                args,
                copy_contract(c),
            ) && i1 != i2 ==> #[trigger] item_step(m, args, names, copy_binding(t), i1)
                != #[trigger] item_step(m, args, names, copy_binding(t), i2),
{
    lemma_copy_parts(w, c, t, args, names, m, b);
    assert forall|i1: int, i2: int|
        0 <= i1 < b && 0 <= i2 < b && i1 != i2 implies #[trigger] item_step(
        m,
        args,
        names,
        copy_binding(t),
        i1,
    ) != #[trigger] item_step(m, args, names, copy_binding(t), i2) by {
        lemma_copy_distinct(w, c, t, args, names, m, b, i1, i2);
    }
}

/// The one output owns its bytes (and there is no second output to be apart from).
proof fn lemma_copy_output_owned(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        ({
            let k = copy_contract(c);
            &&& forall|o: int|
                0 <= o < k.outputs.len() ==> view_injective(m, args, #[trigger] k.outputs[o].view)
                    && view_defined(m, args, k.outputs[o].view)
            &&& forall|o1: int, o2: int|
                0 <= o1 < k.outputs.len() && 0 <= o2 < k.outputs.len() && o1 != o2
                    ==> views_separate(
                    m,
                    args,
                    (#[trigger] k.outputs[o1]).view,
                    (#[trigger] k.outputs[o2]).view,
                )
        }),
{
    lemma_copy_parts(w, c, t, args, names, m, b);
    lemma_copy_contract(c);
    let k = copy_contract(c);
    assert(view_injective(m, args, c.dst) && view_defined(m, args, c.dst));
    assert forall|o: int| 0 <= o < k.outputs.len() implies view_injective(
        m,
        args,
        #[trigger] k.outputs[o].view,
    ) && view_defined(m, args, k.outputs[o].view) by {
        assert(k.outputs[o].view == c.dst);
    }
    assert forall|o1: int, o2: int|
        0 <= o1 < k.outputs.len() && 0 <= o2 < k.outputs.len() && o1 != o2 implies views_separate(
        m,
        args,
        (#[trigger] k.outputs[o1]).view,
        (#[trigger] k.outputs[o2]).view,
    ) by {
        assert(o1 == 0 && o2 == 0);
    }
}

/// `binding_ok`'s clauses over coverage and the one output, as it states them.
proof fn lemma_copy_output_clauses(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        ({
            let (k, bd) = (copy_contract(c), copy_binding(t));
            &&& coverage_ok(w, k, bd, args, names, m)
            &&& ports_used(k)
            &&& forall|o: int|
                0 <= o < k.outputs.len() ==> view_injective(m, args, #[trigger] k.outputs[o].view)
                    && view_defined(m, args, k.outputs[o].view)
            &&& forall|o1: int, o2: int|
                0 <= o1 < k.outputs.len() && 0 <= o2 < k.outputs.len() && o1 != o2
                    ==> views_separate(
                    m,
                    args,
                    (#[trigger] k.outputs[o1]).view,
                    (#[trigger] k.outputs[o2]).view,
                )
        }),
{
    lemma_copy_coverage(w, c, t, args, names, m, b);
    lemma_copy_wf_clauses(w, c, t, args, names, m, b);
    lemma_copy_output_owned(w, c, t, args, names, m, b);
}

/// Every port is used.
proof fn lemma_copy_wf_clauses(
    w: EvaluationContext,
    c: Copy,
    t: TargetName,
    args: Args,
    names: Names,
    m: Mem,
    b: nat,
)
    requires
        copy_ok(w, c, t, args, names, m, b),
    ensures
        ports_used(copy_contract(c)),
{
    lemma_copy_static(w, c, t, args, names, m, b);
}

// ---------------------------------------------------------------- The step
/// The copy evaluates no index word.
pub open spec fn copy_no_index_words(args: Args, c: Copy, t: TargetName) -> bool {
    &&& view_words(args, c.src, t) == ISet::<Addr>::empty()
    &&& view_words(args, c.dst, t) == ISet::<Addr>::empty()
    &&& target_no_index_words(t)
}

proof fn lemma_copy_count_words(m: Mem, args: Args, c: Copy, t: TargetName)
    requires
        target_no_index_words(t),
    ensures
        unit_index_words(m, args, copy_contract(c), copy_binding(t)) == ISet::<Addr>::empty(),
{
    let k = copy_contract(c);
    lemma_copy_contract(c);
    lemma_copy_bound(t);
    assert forall|p: int, i: int| 0 <= p < k.inputs.len() implies #[trigger] pin_reads(
        args,
        k.inputs[p].pin,
        i,
        k.inputs[p].members,
    ) == ISet::<Addr>::empty() by {
        assert(item_reads(args, one_member(), i) =~= ISet::empty());
    }
    lemma_plain_words(k, args);
    assert(unit_index_words(m, args, k, copy_binding(t)) =~= ISet::empty());
}

// verus-lint: allow(spinoff-prover-cap): rlimit 696k -> 183k with the spinoff; without its hides it costs 1109k
#[verifier::spinoff_prover]
pub proof fn lemma_copy_words(c: Copy, t: TargetName, ev: UnitEvent)
    requires
        copy_no_index_words(ev.args, c, t),
    ensures
        words_stable(copy_contract(c), copy_binding(t), ev),
{
    hide(view_words);
    hide(views_write_bytes);
    hide(unit_index_words);
    lemma_copy_contract(c);
    lemma_copy_bound(t);
    lemma_copy_count_words(entry(ev), ev.args, c, t);
}

} // verus!
