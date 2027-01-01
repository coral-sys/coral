//! Opaque wrappers over the premises of the unit step, and one elimination lemma per fact that it
//! reads, so each helper's query carries only the instances it uses. With `binding_ok` and
//! `meets_frame` open, every query would carry all of theirs.
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use super::evals::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- binding_ok
/// `binding_ok` under an opaque name, so a proof opens it only where it needs a clause.
#[verifier::opaque]
pub open spec fn binding_ok_opaque(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
) -> bool {
    binding_ok(w, k, b, args, names, m)
}

pub proof fn lemma_bok_sizes(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
    ensures
        b.body_nodes.len() == k.body.len(),
        b.inputs.len() == k.inputs.len(),
        b.outputs.len() == k.outputs.len(),
        b.body_nodes.no_duplicates(),
{
    reveal(binding_ok_opaque);
}

pub proof fn lemma_bok_body(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    bi: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= bi < k.body.len(),
    ensures
        w.operator_graph.nodes.contains_key(b.body_nodes[bi]),
        w.operator_graph.nodes[b.body_nodes[bi]].op == k.body[bi].op,
        w.operator_graph.kinds.contains_key(k.body[bi].op),
        w.operator_graph.kinds[k.body[bi].op] is Continuous
            || w.operator_graph.kinds[k.body[bi].op] is Discrete,
        w.operator_graph.nodes[b.body_nodes[bi]].inputs.len() == k.body[bi].args.len(),
{
    reveal(binding_ok_opaque);
}

pub proof fn lemma_bok_operand(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    bi: int,
    a: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= bi < k.body.len(),
        0 <= a < k.body[bi].args.len(),
    ensures
        operand_follows(w.operator_graph, k, b, bi, a),
{
    reveal(operand_follows);
    reveal(binding_ok_opaque);
}

pub proof fn lemma_bok_members(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
    bi: int,
    a: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= i < item_count(m, args, k),
        0 <= bi < k.body.len(),
        0 <= a < k.body[bi].args.len(),
    ensures
        members_exact(w, k, b, args, names, m, i, bi, a),
{
    reveal(binding_ok_opaque);
}

pub proof fn lemma_bok_inst(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
    bi: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= i < item_count(m, args, k),
        0 <= bi < k.body.len(),
    ensures
        body_value_id(m, args, names, b, i, bi) is Some,
        instantiated(
            w.operator_graph,
            w.step_graph,
            body_value_id(m, args, names, b, i, bi).unwrap(),
        ),
        !is_pad(
            w.operator_graph,
            w.step_graph,
            body_value_id(m, args, names, b, i, bi).unwrap().step,
        ),
{
    reveal(binding_ok_opaque);
}

/// An item with a body value has a step.
pub proof fn lemma_body_id_step(m: Mem, args: Args, names: Names, b: Binding, i: int, bi: int)
    requires
        body_value_id(m, args, names, b, i, bi) is Some,
    ensures
        item_step(m, args, names, b, i) is Some,
{
}

/// Makes a term present (relevant) in the query, so a quantifier triggered on it fires.
pub open spec fn mention<A>(a: A) -> bool {
    true
}

pub proof fn lemma_bok_distinct(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i1: int,
    i2: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= i1 < item_count(m, args, k),
        0 <= i2 < item_count(m, args, k),
        i1 != i2,
    ensures
        item_step(m, args, names, b, i1) != item_step(m, args, names, b, i2),
{
    reveal(binding_ok_opaque);
}

pub proof fn lemma_bok_in_elem(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= p < k.inputs.len(),
    ensures
        b.inputs[p].element == elem_affine(),
{
    reveal(binding_ok_opaque);
}

pub proof fn lemma_bok_out_follows(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    o: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= o < k.outputs.len(),
    ensures
        output_follows(k, b, o),
{
    reveal(binding_ok_opaque);
}

pub proof fn lemma_bok_len_defined(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
    p: int,
    j: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= i < item_count(m, args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(m, args, k.inputs[p], i),
    ensures
        member_len_defined(args, k.inputs[p].view, i, j),
{
    reveal(binding_ok_opaque);
    assert(coverage_ok(w, k, b, args, names, m));
    assert(counts_defined(k, args, m));
}

pub proof fn lemma_bok_cov_port(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
    p: int,
    j: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= i < item_count(m, args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(m, args, k.inputs[p], i),
    ensures
        member_id(m, args, names, b.inputs[p], i, j) is Some,
        member_len(args, k.inputs[p].view, i, j) == (w.operator_graph.lens)(
            member_id(m, args, names, b.inputs[p], i, j).unwrap(),
        ),
        member_len(args, k.inputs[p].view, i, j) > 0,
{
    reveal(binding_ok_opaque);
    assert(coverage_ok(w, k, b, args, names, m));
    assert(member_id(m, args, names, b.inputs[p], i, j) == member_id(
        m,
        args,
        names,
        b.inputs[p],
        i,
        j,
    ));
}

pub proof fn lemma_bok_out_point(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    o: int,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= o < k.outputs.len(),
        point_ok(m, args, k.outputs[o].view, pt),
    ensures
        pt.len() >= 2,
        0 <= pt[0] < item_count(m, args, k),
        0 <= pt[1] < output_member_ids(m, args, names, k, b, o, pt[0]).len(),
{
    reveal(binding_ok_opaque);
    assert(coverage_ok(w, k, b, args, names, m));
}

/// Every port's bounds are in order.
pub proof fn lemma_bok_ordered(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= p < k.inputs.len(),
    ensures
        bounds_in_order(k.inputs[p].view),
{
    reveal(binding_ok_opaque);
    assert(coverage_ok(w, k, b, args, names, m));
    assert(views_shaped(k));
    assert(k.inputs[p] == k.inputs[p]);
}

pub proof fn lemma_bok_shaped(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    o: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= o < k.outputs.len(),
    ensures
        k.outputs[o].view.rank >= 3,
        k.outputs[o].view.bounds.len() == k.outputs[o].view.rank,
{
    reveal(binding_ok_opaque);
    assert(coverage_ok(w, k, b, args, names, m));
    assert(views_shaped(k));
    assert(k.outputs[o] == k.outputs[o]);
}

pub proof fn lemma_bok_out_defined(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    o: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= o < k.outputs.len(),
    ensures
        view_defined(m, args, k.outputs[o].view),
{
    reveal(binding_ok_opaque);
}

pub proof fn lemma_bok_port_point(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
    p: int,
    j: int,
    e: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= i < item_count(m, args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(m, args, k.inputs[p], i),
        0 <= e < member_len(args, k.inputs[p].view, i, j),
    ensures
        has_point(m, args, k.inputs[p].view, i, j, e),
{
    reveal(binding_ok_opaque);
    assert(coverage_ok(w, k, b, args, names, m));
}

pub proof fn lemma_bok_body_len(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
    bi: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= i < item_count(m, args, k),
        0 <= bi < k.body.len(),
    ensures
        body_value_id(m, args, names, b, i, bi) is Some,
        body_len(m, args, k, i, bi) == Some(
            (w.operator_graph.lens)(body_value_id(m, args, names, b, i, bi).unwrap()) as int,
        ),
{
    reveal(binding_ok_opaque);
    assert(coverage_ok(w, k, b, args, names, m));
    assert(body_value_id(m, args, names, b, i, bi) == body_value_id(m, args, names, b, i, bi));
}

/// A mirror port copies an earlier port on which every body node rests (`body_reads`), or one that
/// names a leaf's value; it has that port's pin, since both have one target.
pub proof fn lemma_bok_mirror(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
    bi: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= p < k.inputs.len(),
        0 <= bi < k.body.len(),
        k.inputs[p].mirror is Some,
    ensures
        ({
            let q = k.inputs[p].mirror.unwrap();
            &&& q < p
            &&& k.inputs[q as int].members == k.inputs[p].members
            &&& k.inputs[q as int].pin == k.inputs[p].pin
            &&& b.inputs[q as int] == b.inputs[p]
            &&& body_reads(k, bi, q) || names_leaf(
                w.operator_graph.nodes,
                w.operator_graph.kinds,
                b.inputs[q as int],
            )
        }),
{
    reveal(binding_ok_opaque);
    assert(mirrors_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, b));
    assert(mirror_ok(w.operator_graph.nodes, w.operator_graph.kinds, k, b, p));
    assert(body_reads(k, bi, k.inputs[p].mirror.unwrap()) || names_leaf(
        w.operator_graph.nodes,
        w.operator_graph.kinds,
        b.inputs[p],
    ));
    assert(pins_ok(k, b, args, m));
    reveal(pins_ok);
    assert(b.inputs[p].pin == k.inputs[p].pin);
    let q = k.inputs[p].mirror.unwrap() as int;
    assert(b.inputs[q].pin == k.inputs[q].pin);
}

pub proof fn lemma_bok_members_defined(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    i: int,
    p: int,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= i < item_count(m, args, k),
        0 <= p < k.inputs.len(),
    ensures
        member_count(m, args, k.inputs[p], i) >= 0,
{
    reveal(binding_ok_opaque);
    assert(coverage_ok(w, k, b, args, names, m));
    assert(counts_defined(k, args, m));
    assert(members_defined(m, args, k.inputs[p], i));
}

// ---------------------------------------------------------------- meets
#[verifier::opaque]
pub open spec fn frame_met_opaque(k: KernelContract, sem: Sem, ev: UnitEvent) -> bool {
    meets_frame(k, sem.codecs, ev)
}

pub proof fn lemma_mok_events(k: KernelContract, sem: Sem, ev: UnitEvent)
    requires
        frame_met_opaque(k, sem, ev),
    ensures
        ev.events.len() == k.events.len(),
        forall|j: int|
            0 <= j < k.events.len() ==> event_ok(#[trigger] k.events[j], ev.args, ev.events[j]),
{
    reveal(meets_frame);
    reveal(frame_met_opaque);
}

pub proof fn lemma_mok_item(k: KernelContract, sem: Sem, ev: UnitEvent, i: int)
    requires
        !item_tainted(sem, k, ev, i),
        mirrors_agree(sem.codecs, k, ev, i),
    ensures
        item_ok(sem, k, ev, i),
{
    reveal(item_tainted);
}

pub proof fn lemma_mok_copies(k: KernelContract, sem: Sem, ev: UnitEvent, i: int)
    requires
        frame_met_opaque(k, sem, ev),
        all_int_pre(k, ev),
        0 <= i < item_count(entry(ev), ev.args, k),
    ensures
        copies_exact(sem.codecs, k, ev, i),
{
    reveal(meets_frame);
    reveal(frame_met_opaque);
}

// ---------------------------------------------------------------- inputs_hold
#[verifier::opaque]
pub open spec fn inputs_hold_opaque(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    k: KernelContract,
    b: Binding,
    env: Env,
) -> bool {
    inputs_hold(cx, m, args, names, k, b, env)
}

pub proof fn lemma_ih_member(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    k: KernelContract,
    b: Binding,
    env: Env,
    i: int,
    p: int,
    j: int,
)
    requires
        inputs_hold_opaque(cx, m, args, names, k, b, env),
        0 <= i < item_count(m, args, k),
        0 <= p < k.inputs.len(),
        0 <= j < member_count(m, args, k.inputs[p], i),
    ensures
        member_id(m, args, names, b.inputs[p], i, j) is Some,
        env.contains_key(member_id(m, args, names, b.inputs[p], i, j).unwrap()),
{
    reveal(inputs_hold_opaque);
    assert(member_id(m, args, names, b.inputs[p], i, j) == member_id(
        m,
        args,
        names,
        b.inputs[p],
        i,
        j,
    ));
}

/// A zero point of a port names a padding step.
pub proof fn lemma_bok_zero_point(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= p < k.inputs.len(),
        point_ok(m, args, k.inputs[p].view, pt),
        zero_at(m, args, k.inputs[p], pt),
    ensures
        target_id(m, args, names, b.inputs[p], pt) is Some,
        is_pad(
            w.operator_graph,
            w.step_graph,
            target_id(m, args, names, b.inputs[p], pt).unwrap().0.step,
        ),
{
    reveal(binding_ok_opaque);
    assert(port_zero_ok(w, k, k.inputs[p], b.inputs[p], args, names, m));
}

pub proof fn lemma_ih_point(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    k: KernelContract,
    b: Binding,
    env: Env,
    p: int,
    pt: Point,
)
    requires
        inputs_hold_opaque(cx, m, args, names, k, b, env),
        0 <= p < k.inputs.len(),
        point_ok(m, args, k.inputs[p].view, pt),
        !zero_at(m, args, k.inputs[p], pt),
    ensures
        stores_at(cx, m, args, names, k.inputs[p].view, b.inputs[p], env, pt),
{
    let v = k.inputs[p].view;
    assert(port_stored(cx, m, args, names, k.inputs[p], b.inputs[p], env)) by {
        reveal(inputs_hold_opaque);
    }
    if k.inputs[p].zero.len() == 0 {
        lemma_holds_stores(cx, m, args, names, v, b.inputs[p], env, pt);
    }
}

/// One point of a `Stores` assertion.
pub proof fn lemma_holds_stores(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    v: View,
    t: TargetName,
    env: Env,
    pt: Point,
)
    requires
        holds(cx, m, args, names, MemAssert::Stores { view: v, target: t }, env),
        point_ok(m, args, v, pt),
    ensures
        stores_at(cx, m, args, names, v, t, env, pt),
{
    let a = MemAssert::Stores { view: v, target: t };
    match a {
        MemAssert::Stores { view, target } => {
            assert(view == v && target == t);
            assert(in_box(args, pt, view.rank, view.bounds));
            assert(guards_hold(m, args, pt, view.guards));
        },
        _ => {},
    }
}

// ---------------------------------------------------------------- targets at a point
pub proof fn lemma_empty_prefix(pt: Point)
    ensures
        prefix_of(Seq::empty(), pt),
{
}

pub proof fn lemma_item_prefix(pt: Point)
    requires
        pt.len() >= 1,
    ensures
        prefix_of(seq![pt[0]], pt),
{
    let q = seq![pt[0]];
    assert forall|k: int| 0 <= k < q.len() implies #[trigger] q[k] == pt[k] by {
        assert(k == 0);
    }
}

pub proof fn lemma_item_member_prefix(pt: Point)
    requires
        pt.len() >= 2,
    ensures
        prefix_of(seq![pt[0], pt[1]], pt),
{
    let q = seq![pt[0], pt[1]];
    assert forall|k: int| 0 <= k < q.len() implies #[trigger] q[k] == pt[k] by {
        assert(k == 0 || k == 1);
    }
}

/// `pin`'s coordinate at point `pt` is the one the item is pinned to (if it is pinned to one).
pub open spec fn pin_here(m: Mem, args: Args, pin: PinRef, pt: Point) -> bool {
    pin.get() matches Some(p) ==> pt.len() > pin_dim() && (pinned_at(
        m,
        args,
        p,
        pt[0],
    ) matches Some(q) ==> q == pt[pin_dim() as int])
}

/// A port target at a view point names the member's value and the point's element.
pub proof fn lemma_target_member(m: Mem, args: Args, names: Names, t: TargetName, pt: Point)
    requires
        pt.len() >= 3,
        member_id(m, args, names, t, pt[0], pt[1]) is Some,
        t.element == elem_affine(),
        pin_here(m, args, t.pin, pt),
    ensures
        target_id(m, args, names, t, pt) == Some(
            (member_id(m, args, names, t, pt[0], pt[1]).unwrap(), pt[2]),
        ),
{
    lemma_elem_affine(m, args, pt);
    lemma_member_term(m, args, t.pin, pt, t.group);
    lemma_member_term(m, args, t.pin, pt, t.index);
}

/// A member term has the same value at the view point.
proof fn lemma_member_term(m: Mem, args: Args, pin: PinRef, pt: Point, a: Affine)
    requires
        pt.len() >= 3,
        pin_here(m, args, pin, pt),
        pin_eval(m, args, pin, seq![pt[0], pt[1]], a) is Some,
    ensures
        eval_affine(m, args, pt, a) == pin_eval(m, args, pin, seq![pt[0], pt[1]], a),
{
    let q = seq![pt[0], pt[1]];
    assert(q.len() == 2 && q[0] == pt[0] && q[1] == pt[1]);
    if pin.get() is None {
        lemma_item_member_prefix(pt);
        lemma_affine_prefix(m, args, q, pt, a);
    } else {
        lemma_pinned_term(m, args, pt, a, 2);
    }
}

/// The value at the item's own point is the value at the view point.
proof fn lemma_pinned_term(m: Mem, args: Args, pt: Point, a: Affine, lo: nat)
    requires
        pt.len() > pin_dim(),
        affine_pinned(a, lo),
        lo == 1 || lo == 2,
    ensures
        eval_affine(
            m,
            args,
            pin_point(
                pt[0],
                if lo == 2 {
                    pt[1]
                } else {
                    0
                },
                pt[pin_dim() as int],
            ),
            a,
        ) == eval_affine(m, args, pt, a),
{
    let r = pin_point(
        pt[0],
        if lo == 2 {
            pt[1]
        } else {
            0
        },
        pt[pin_dim() as int],
    );
    assert(r.len() == 4 && r[0] == pt[0] && r[3] == pt[3]);
    assert(same_pinned(r, pt, lo));
    lemma_affine_pinned(m, args, r, pt, a, lo);
}

/// The pin's guards hold at the item's own point when they hold at the view point.
proof fn lemma_pin_hit_at(m: Mem, args: Args, v: View, at: nat, p: Pin, pt: Point)
    requires
        pt.len() > pin_dim(),
        at + p.guards.len() <= v.guards.len(),
        forall|g: int|
            0 <= g < p.guards.len() ==> v.guards[at + g] == #[trigger] p.guards[g] && affine_pinned(
                p.guards[g],
                1,
            ),
        guards_hold(m, args, pt, v.guards),
    ensures
        pin_hit(m, args, p, pt[0], pt[pin_dim() as int]),
{
    let r = pin_point(pt[0], 0, pt[pin_dim() as int]);
    assert forall|g: int|
        #![trigger eval_affine(m, args, r, p.guards[g])]
        0 <= g < p.guards.len() implies (match eval_affine(m, args, r, p.guards[g]) {
        Some(y) => y >= 0,
        None => false,
    }) by {
        let a = p.guards[g];
        assert(v.guards[at + g] == p.guards[g]);
        lemma_pinned_term(m, args, pt, a, 1);
        lemma_guard_at(m, args, pt, v.guards, at + g);
    }
}

/// One guard of a list that holds.
proof fn lemma_guard_at(m: Mem, args: Args, pt: Point, gs: Seq<Affine>, g: int)
    requires
        guards_hold(m, args, pt, gs),
        0 <= g < gs.len(),
    ensures
        eval_affine(m, args, pt, gs[g]) is Some,
        eval_affine(m, args, pt, gs[g]).unwrap() >= 0,
{
    assert(eval_affine(m, args, pt, gs[g]) == eval_affine(m, args, pt, gs[g]));
}

/// The view's coordinate is in the pin's range.
proof fn lemma_pin_in_range(args: Args, v: View, p: Pin, pt: Point)
    requires
        v.rank > pin_dim() && v.bounds.len() == v.rank && v.bounds[pin_dim() as int] == p.count,
        in_box(args, pt, v.rank, v.bounds),
        pin_count(args, p) > 0,
    ensures
        0 <= pt[pin_dim() as int] < pin_count(args, p),
{
    lemma_empty_prefix(pt);
    lemma_linear_prefix(args, Seq::empty(), pt, p.count);
    assert(eval_linear(args, pt, v.bounds[pin_dim() as int]) is Some);
}

/// Guards whose values agree at two memories hold at one if they hold at the other.
pub proof fn lemma_guards_moved(m0: Mem, m1: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    requires
        guards_hold(m1, args, pt, gs),
        forall|g: int|
            0 <= g < gs.len() ==> #[trigger] eval_affine(m1, args, pt, gs[g]) == eval_affine(
                m0,
                args,
                pt,
                gs[g],
            ),
    ensures
        guards_hold(m0, args, pt, gs),
{
    assert forall|g: int| #![trigger eval_affine(m0, args, pt, gs[g])] 0 <= g < gs.len() implies (
    match eval_affine(m0, args, pt, gs[g]) {
        Some(y) => y >= 0,
        None => false,
    }) by {
        assert(eval_affine(m1, args, pt, gs[g]) == eval_affine(m0, args, pt, gs[g]));
    }
}

/// At a point of a view that binds pin `p`, the view's coordinate is the pinned one.
#[verifier::spinoff_prover]
pub proof fn lemma_pin_at_point(m: Mem, args: Args, v: View, at: nat, p: Pin, pt: Point)
    requires
        v.rank > pin_dim() && v.bounds.len() == v.rank && v.bounds[pin_dim() as int] == p.count,
        at + p.guards.len() <= v.guards.len(),
        forall|g: int|
            0 <= g < p.guards.len() ==> v.guards[at + g] == #[trigger] p.guards[g] && affine_pinned(
                p.guards[g],
                1,
            ),
        in_box(args, pt, v.rank, v.bounds),
        guards_hold(m, args, pt, v.guards),
    ensures
        forall|r: PinRef| r.get() == Some(p) ==> #[trigger] pin_here(m, args, r, pt),
{
    if let Some(q) = pinned_at(m, args, p, pt[0]) {
        lemma_pinned_at(m, args, p, pt[0], q);
        lemma_pin_in_range(args, v, p, pt);
        lemma_pin_hit_at(m, args, v, at, p, pt);
    }
}

/// At a point of input port `p`, the view's coordinate is the pinned one.
pub proof fn lemma_bok_pin_in(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= p < k.inputs.len(),
        point_ok(m, args, k.inputs[p].view, pt),
    ensures
        pin_here(m, args, b.inputs[p].pin, pt),
{
    assert(pins_ok(k, b, args, m)) by {
        reveal(binding_ok_opaque);
    }
    reveal(pins_ok);
    if k.inputs[p].pin.get() is Some {
        assert(pin_bound(k, k.inputs[p].view, 0, k.inputs[p].pin.get().unwrap(), args, m));
        lemma_pin_at_point(m, args, k.inputs[p].view, 0, k.inputs[p].pin.get().unwrap(), pt);
    }
}

/// At a point of an output that copies port `p`, the view's coordinate is the one that the port's
/// pin gives.
pub proof fn lemma_bok_pin_copy(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    o: int,
    p: nat,
    pt: Point,
)
    requires
        binding_ok_opaque(w, k, b, args, names, m),
        0 <= o < k.outputs.len(),
        p < k.inputs.len(),
        k.outputs[o].source == Operand::Input(p),
        in_box(args, pt, k.outputs[o].view.rank, k.outputs[o].view.bounds),
        guards_hold(m, args, pt, k.outputs[o].view.guards),
    ensures
        pin_here(m, args, b.inputs[p as int].pin, pt),
{
    assert(pins_ok(k, b, args, m)) by {
        reveal(binding_ok_opaque);
    }
    reveal(pins_ok);
    assert(b.inputs[p as int].pin == k.inputs[p as int].pin);
    if k.inputs[p as int].pin.get() is Some {
        let c = k.outputs[o].pin.get().unwrap();
        assert(k.outputs[o].pin == k.inputs[p as int].pin);
        assert(pin_bound(k, k.outputs[o].view, k.outputs[o].live.len(), c, args, m));
        lemma_pin_at_point(m, args, k.outputs[o].view, k.outputs[o].live.len(), c, pt);
    }
}

/// A body-output target at a view point names its item's body value and the point's element.
pub proof fn lemma_target_item(
    m: Mem,
    args: Args,
    names: Names,
    b: Binding,
    bi: int,
    t: TargetName,
    pt: Point,
)
    requires
        pt.len() >= 3,
        item_step(m, args, names, b, pt[0]) is Some,
        t.group == b.item_group,
        t.index == b.item_index,
        t.node == b.body_nodes[bi],
        t.element == elem_affine(),
    ensures
        target_id(m, args, names, t, pt) == Some(
            (body_value_id(m, args, names, b, pt[0], bi).unwrap(), pt[2]),
        ),
{
    lemma_item_prefix(pt);
    let q = seq![pt[0]];
    lemma_affine_prefix(m, args, q, pt, t.group);
    lemma_affine_prefix(m, args, q, pt, t.index);
    lemma_elem_affine(m, args, pt);
}

/// A target names the same value in two memories where its keys evaluate the same.
pub proof fn lemma_target_mems(m0: Mem, m1: Mem, args: Args, names: Names, t: TargetName, pt: Point)
    requires
        pt.len() >= 3,
        t.element == elem_affine(),
        eval_affine(m1, args, pt, t.group) == eval_affine(m0, args, pt, t.group),
        eval_affine(m1, args, pt, t.index) == eval_affine(m0, args, pt, t.index),
    ensures
        target_id(m1, args, names, t, pt) == target_id(m0, args, names, t, pt),
{
    lemma_elem_affine(m0, args, pt);
    lemma_elem_affine(m1, args, pt);
}

} // verus!
