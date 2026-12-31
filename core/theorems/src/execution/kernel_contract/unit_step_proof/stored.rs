//! What a readable miss left in memory, at each point of its outputs: the number that the valuation
//! has for it (`lemma_stored_point`). Nothing here reads the kernel's inner values.
#[cfg(verus_keep_ghost)]
use super::evals::*;
#[cfg(verus_keep_ghost)]
use super::facts::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use crate::execution::miss::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// What the coverage check says of an output with one member at item `i`: the member's length is
/// its value's.
proof fn lemma_cover_len(w: EvaluationContext, x: RanUnit, o: int, i: int)
    requires
        binding_ok_opaque(w, x.k, x.u.binding, x.ev.args, x.names, entry(x.ev)),
        0 <= o < x.k.outputs.len(),
        0 <= i < item_count(entry(x.ev), x.ev.args, x.k),
        output_member_ids(entry(x.ev), x.ev.args, x.names, x.k, x.u.binding, o, i).len() == 1,
    ensures
        member_len_defined(x.ev.args, x.k.outputs[o].view, i, 0),
        match output_member_ids(entry(x.ev), x.ev.args, x.names, x.k, x.u.binding, o, i)[0] {
            Some(id) => member_len(x.ev.args, x.k.outputs[o].view, i, 0) == (w.operator_graph.lens)(
                id,
            ),
            None => false,
        },
{
    let (k, b, ev, names) = (x.k, x.u.binding, x.ev, x.names);
    assert(cover_outputs(w, k, b, ev.args, names, entry(ev))) by {
        reveal(binding_ok_opaque);
        assert(coverage_ok(w, k, b, ev.args, names, entry(ev)));
    }
}

/// An output of a body value has, for each item, the value's length.
proof fn lemma_out_len(w: EvaluationContext, x: RanUnit, o: int, i: int, bi: nat)
    requires
        binding_ok_opaque(w, x.k, x.u.binding, x.ev.args, x.names, entry(x.ev)),
        0 <= o < x.k.outputs.len(),
        x.k.outputs[o].source == Operand::Body(bi),
        bi < x.k.body.len(),
        0 <= i < item_count(entry(x.ev), x.ev.args, x.k),
    ensures
        output_member_ids(entry(x.ev), x.ev.args, x.names, x.k, x.u.binding, o, i).len() == 1,
        member_len_defined(x.ev.args, x.k.outputs[o].view, i, 0),
        member_len(x.ev.args, x.k.outputs[o].view, i, 0) == value_len(
            x.k,
            seen(x.ev),
            i,
            bi as int,
        ),
{
    lemma_bok_body_len(w, x.k, x.u.binding, x.ev.args, x.names, entry(x.ev), i, bi as int);
    lemma_cover_len(w, x, o, i);
}

/// A point of a view with member 0 has an element below the member's length.
proof fn lemma_out_elem(m: Mem, args: Args, v: View, pt: Point)
    requires
        point_ok(m, args, v, pt),
        pt.len() >= 3,
        pt[1] == 0,
        member_len_defined(args, v, pt[0], 0),
    ensures
        0 <= pt[2] < member_len(args, v, pt[0], 0),
{
    lemma_item_member_prefix(pt);
    assert(seq![pt[0], pt[1]] == seq![pt[0], 0int]);
    lemma_linear_prefix(args, seq![pt[0], 0int], pt, v.bounds[2]);
    assert(eval_linear(args, pt, v.bounds[2]) is Some);
}

/// Every place that stores an element of a readable miss holds the number that the valuation has
/// for it.
proof fn lemma_stored_num(
    cx: CodecEnv,
    k: KernelContract,
    at: CallMemory,
    i: int,
    bi: int,
    e: int,
    z: (int, Point),
)
    requires
        one_number(cx, k, at, i),
        stored_here(k, at, i, bi, e, z),
    ensures
        stored_num(cx, k, at, i, bi, e) == stored_scalar(cx, k, at, z),
        stored_scalar(cx, k, at, z) matches Some(Scalar::Finite(_)),
{
    reveal(stored_some);
    reveal(one_number);
    assert(stored_some(k, at, i, bi, e));
    let y = choose|y: (int, Point)| #[trigger] stored_here(k, at, i, bi, e, y);
    assert(stored_here(k, at, i, bi, e, y));
}

/// Element `e` of the value that a readable miss leaves.
proof fn lemma_stored_elem(cx: CodecEnv, k: KernelContract, at: CallMemory, i: int, bi: int, e: int)
    requires
        0 <= e < value_len(k, at, i, bi),
    ensures
        stored_value(cx, k, at, i, bi).len() == value_len(k, at, i, bi),
        stored_value(cx, k, at, i, bi)[e] == finite_val(stored_num(cx, k, at, i, bi, e)),
{
    reveal(stored_value);
}

/// **The stored bytes alone give it**: at every point where an output stores body value `bi` of a
/// readable miss, the exit memory holds the kept value's element. No fact about `body_values` is
/// used.
pub proof fn lemma_stored_point(w: EvaluationContext, x: RanUnit, o: int, pt: Point, bi: nat)
    requires
        binding_ok_opaque(w, x.k, x.u.binding, x.ev.args, x.names, entry(x.ev)),
        0 <= o < x.k.outputs.len(),
        x.k.outputs[o].source == Operand::Body(bi),
        point_ok(exit(x.ev), x.ev.args, x.k.outputs[o].view, pt),
        pt.len() >= 3,
        0 <= pt[0] < item_count(entry(x.ev), x.ev.args, x.k),
        0 <= pt[1] < output_member_ids(
            entry(x.ev),
            x.ev.args,
            x.names,
            x.k,
            x.u.binding,
            o,
            pt[0],
        ).len(),
        item_readable_miss(sem_of(w), x.k, x.ev, pt[0]),
    ensures
        0 <= pt[2] < stored_value(w.codecs, x.k, seen(x.ev), pt[0], bi as int).len(),
        view_scalar(w.codecs, exit(x.ev), x.ev.args, x.k.outputs[o].view, pt) == Some(
            Scalar::Finite(stored_value(w.codecs, x.k, seen(x.ev), pt[0], bi as int)[pt[2]]),
        ),
{
    let (k, ev, at) = (x.k, x.ev, seen(x.ev));
    let (i, e) = (pt[0], pt[2]);
    lemma_bok_out_follows(w, k, x.u.binding, ev.args, x.names, entry(ev), o);
    // the element is one of the value's: the point is in the view's box, whose third bound is the
    // value's length
    lemma_out_len(w, x, o, i, bi);
    lemma_out_elem(exit(ev), ev.args, k.outputs[o].view, pt);
    // what the value takes at that element is what every point of the element holds
    let z = (o, pt);
    assert(stored_here(k, at, i, bi as int, e, z));
    assert(one_number(w.codecs, k, at, i)) by {
        reveal(item_readable_miss);
    }
    lemma_stored_num(w.codecs, k, at, i, bi as int, e, z);
    lemma_stored_elem(w.codecs, k, at, i, bi as int, e);
}

} // verus!
