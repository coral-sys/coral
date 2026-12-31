//! `coral_spec::execution::kernel_contract::elem_point` finds a point of the element, and finds one
//! whenever there is one.
//!
//! The search tries the coordinates after the element in order. It misses nothing because each
//! bound reads only earlier coordinates (`bounds_in_order`), so its value along the search is its
//! value at the whole point.
#[cfg(verus_keep_ghost)]
use super::unit_step_proof::evals::*;
#[cfg(verus_keep_ghost)]
use crate::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use vstd::prelude::*;

verus! {

/// A term that reads coordinates below `head.len()` only has a value at `head` when it has one at
/// `pt`.
proof fn lemma_term_down(args: Args, head: Point, pt: Point, l: Linear)
    requires
        prefix_of(head, pt),
        linear_dims_below(l, head.len()),
        eval_linear(args, pt, l) is Some,
    ensures
        eval_linear(args, head, l) == eval_linear(args, pt, l),
{
    lemma_terms_down(args, head, pt, l.terms, l.terms.len(), l);
    lemma_strides_down(args, head, pt, l.stride_terms, l.stride_terms.len(), l);
}

proof fn lemma_terms_down(
    args: Args,
    head: Point,
    pt: Point,
    ts: Seq<(int, Var)>,
    n: nat,
    l: Linear,
)
    requires
        prefix_of(head, pt),
        ts == l.terms && n <= ts.len(),
        linear_dims_below(l, head.len()),
        sum_terms(args, pt, ts, n) is Some,
    ensures
        sum_terms(args, head, ts, n) == sum_terms(args, pt, ts, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_down(args, head, pt, ts, (n - 1) as nat, l);
        assert(var_val(args, head, ts[n - 1].1) == var_val(args, pt, ts[n - 1].1)) by {
            assert(l.terms[n - 1] == ts[n - 1]);
        }
    }
}

proof fn lemma_strides_down(
    args: Args,
    head: Point,
    pt: Point,
    ss: Seq<(DimId, ParamId)>,
    n: nat,
    l: Linear,
)
    requires
        prefix_of(head, pt),
        ss == l.stride_terms && n <= ss.len(),
        linear_dims_below(l, head.len()),
        sum_strides(args, pt, ss, n) is Some,
    ensures
        sum_strides(args, head, ss, n) == sum_strides(args, pt, ss, n),
    decreases n,
{
    if n > 0 {
        lemma_strides_down(args, head, pt, ss, (n - 1) as nat, l);
        assert(l.stride_terms[n - 1].0.0 < head.len());
    }
}

/// What the search returns is a point that starts with `head`.
proof fn lemma_first_is(m: Mem, args: Args, v: View, head: Point)
    ensures
        first_point(m, args, v, head) matches Some(pt) ==> point_ok(m, args, v, pt) && prefix_of(
            head,
            pt,
        ),
    decreases v.rank - head.len(), 1nat, 0nat,
{
    if head.len() < v.rank {
        if let Some(n) = eval_linear(args, head, v.bounds[head.len() as int]) {
            lemma_below_is(
                m,
                args,
                v,
                head,
                if n > 0 {
                    n as nat
                } else {
                    0
                },
            );
        }
    }
}

proof fn lemma_below_is(m: Mem, args: Args, v: View, head: Point, n: nat)
    ensures
        first_below(m, args, v, head, n) matches Some(pt) ==> point_ok(m, args, v, pt) && prefix_of(
            head,
            pt,
        ),
    decreases v.rank - head.len(), 0nat, n,
{
    if n > 0 && head.len() < v.rank {
        lemma_below_is(m, args, v, head, (n - 1) as nat);
        lemma_first_is(m, args, v, head.push(n - 1));
        if let Some(pt) = first_point(m, args, v, head.push(n - 1)) {
            assert forall|x: int| 0 <= x < head.len() implies head[x] == pt[x] by {
                assert(head.push(n - 1)[x] == pt[x]);
            }
        }
    }
}

/// It returns one when `v` has a point that starts with `head`.
proof fn lemma_first_some(m: Mem, args: Args, v: View, head: Point, pt: Point)
    requires
        bounds_in_order(v),
        head.len() >= 3,
        prefix_of(head, pt),
        point_ok(m, args, v, pt),
    ensures
        first_point(m, args, v, head) is Some,
    decreases v.rank - head.len(), 1nat, 0nat,
{
    let d = head.len() as int;
    if head.len() < v.rank {
        assert(eval_linear(args, pt, v.bounds[d]) is Some);
        lemma_term_down(args, head, pt, v.bounds[d]);
        let n = eval_linear(args, head, v.bounds[d]).unwrap();
        assert(0 <= pt[d] < n);
        lemma_below_some(m, args, v, head, n as nat, pt);
    } else {
        assert(head =~= pt);
    }
}

proof fn lemma_below_some(m: Mem, args: Args, v: View, head: Point, n: nat, pt: Point)
    requires
        bounds_in_order(v),
        3 <= head.len() < v.rank,
        prefix_of(head, pt),
        point_ok(m, args, v, pt),
        0 <= pt[head.len() as int] < n,
    ensures
        first_below(m, args, v, head, n) is Some,
    decreases v.rank - head.len(), 0nat, n,
{
    if pt[head.len() as int] == n - 1 {
        assert(prefix_of(head.push(n - 1), pt));
        lemma_first_some(m, args, v, head.push(n - 1), pt);
    } else {
        lemma_below_some(m, args, v, head, (n - 1) as nat, pt);
    }
}

/// **The point read is a point of the element**, and there is one whenever the view has the
/// element.
pub proof fn lemma_elem_point(m: Mem, args: Args, v: View, i: int, j: int, e: int)
    ensures
        elem_point(m, args, v, i, j, e) matches Some(pt) ==> at_ije(m, args, v, i, j, e, pt),
        bounds_in_order(v) && has_point(m, args, v, i, j, e) ==> elem_point(
            m,
            args,
            v,
            i,
            j,
            e,
        ) is Some,
{
    reveal(elem_point);
    let head = seq![i, j, e];
    lemma_first_is(m, args, v, head);
    if let Some(pt) = first_point(m, args, v, head) {
        assert(head[0] == pt[0] && head[1] == pt[1] && head[2] == pt[2]);
    }
    if bounds_in_order(v) && has_point(m, args, v, i, j, e) {
        let pt = choose|pt: Point| #[trigger] at_ije(m, args, v, i, j, e, pt);
        assert(prefix_of(head, pt));
        lemma_first_some(m, args, v, head, pt);
    }
}

} // verus!
