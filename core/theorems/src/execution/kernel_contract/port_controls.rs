//! Controls of the two conditions that make an element of an input port one point (`ports_single`,
//! `bounds_in_order`): four ports they refuse, and a paged read they accept. No theorem reads this
//! file.
//!
//! - [`lemma_control_free_coordinate`]: a port whose fourth coordinate nothing fixes has two points
//!   for one element. Which of them `elem_at` would read is not determined, so no binding accepts
//!   the port.
//! - [`lemma_control_late_bound`]: a port whose bound of coordinate `d` reads coordinate `d` or a
//!   later one is refused: the search for an element's point
//!   (`coral_spec::execution::kernel_contract::first_point`) could miss it.
//! - [`lemma_control_item_without_pin`]: a pin does not make a port single by itself. An item whose
//!   guards two values meet has no pinned value and two points; such a port is refused.
//! - [`lemma_control_offset_not_fixed`]: a paged read that names the page by its member and leaves
//!   the offset in the page free (its one guard only stops at the request's length) is refused as
//!   soon as a page holds two positions.
//! - [`lemma_paged_single`]: the paged read (item, position, element, page, offset) meets the
//!   clause: two guards state `position == page_len * page + offset`, so the position fixes both.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "ghost structs, read only by specs and proofs, erased by plain cargo"
    )
)]
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use crate::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// `c + sum of a * coordinate`, no words.
spec fn lin(c: int, terms: Seq<(int, Var)>) -> Linear {
    Linear { constant: c, terms, stride_terms: Seq::empty() }
}

spec fn aff(l: Linear, words: Seq<(int, Word)>) -> Affine {
    Affine { linear: l, words }
}

spec fn dim(d: nat) -> Var {
    Var::Dim(DimId(d))
}

/// A binding under check, at port `p`.
ghost struct Checked {
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    args: Args,
    names: Names,
    m: Mem,
    p: int,
}

impl Checked {
    spec fn port(self) -> Port {
        self.k.inputs[self.p]
    }

    spec fn has(self, pt: Point) -> bool {
        point_ok(self.m, self.args, self.port().view, pt)
    }

    spec fn accepted(self) -> bool {
        binding_ok(self.w, self.k, self.b, self.args, self.names, self.m)
    }
}

/// **A free coordinate is refused**: the port has the points `(i, j, e, 0)` and `(i, j, e, 1)`.
proof fn lemma_control_free_coordinate(c: Checked, i: int, j: int, e: int)
    requires
        0 <= c.p < c.k.inputs.len(),
        c.has(seq![i, j, e, 0]),
        c.has(seq![i, j, e, 1]),
    ensures
        !ports_single(c.k, c.args, c.m),
        !c.accepted(),
{
    reveal(ports_single);
    let (x, y) = (seq![i, j, e, 0int], seq![i, j, e, 1int]);
    assert(x[3] != y[3]);
}

/// **A bound that reads its own or a later coordinate is refused.**
proof fn lemma_control_late_bound(c: Checked, d: int, t: int, coef: int, late: nat)
    requires
        0 <= c.p < c.k.inputs.len(),
        3 <= d < c.port().view.rank,
        0 <= t < c.port().view.bounds[d].terms.len(),
        c.port().view.bounds[d].terms[t] == (coef, dim(late)),
        d <= late,
    ensures
        !views_shaped(c.k),
        !c.accepted(),
{
    let v = c.port().view;
    assert(!linear_dims_below(v.bounds[d], d as nat)) by {
        assert(v.bounds[d].terms[t].1 == dim(late));
    }
    assert(!bounds_in_order(v));
}

/// **An item without a pinned value is refused**, although the port has a pin: two values of the
/// coordinate meet the guards.
proof fn lemma_control_item_without_pin(c: Checked, i: int, j: int, e: int, q1: int, q2: int)
    requires
        0 <= c.p < c.k.inputs.len(),
        c.port().pin.get() is Some,
        q1 != q2,
        0 <= q1 < pin_count(c.args, c.port().pin.get().unwrap()) && pin_hit(
            c.m,
            c.args,
            c.port().pin.get().unwrap(),
            i,
            q1,
        ),
        0 <= q2 < pin_count(c.args, c.port().pin.get().unwrap()) && pin_hit(
            c.m,
            c.args,
            c.port().pin.get().unwrap(),
            i,
            q2,
        ),
        c.has(seq![i, j, e, q1]),
        c.has(seq![i, j, e, q2]),
    ensures
        pinned_at(c.m, c.args, c.port().pin.get().unwrap(), i) is None,
        !ports_single(c.k, c.args, c.m),
        !c.accepted(),
{
    let pin = c.port().pin.get().unwrap();
    if let Some(q) = pinned_at(c.m, c.args, pin, i) {
        lemma_pinned_at(c.m, c.args, pin, i, q);
        assert(q1 == q && q2 == q);
    }
    reveal(ports_single);
    let (x, y) = (seq![i, j, e, q1], seq![i, j, e, q2]);
    assert(x[3] != y[3]);
}

/// The sizes of a paged read whose member is the page, and the word that holds the request's
/// length.
ghost struct PageRead {
    pages: int,
    ne: int,
    page_len: int,
    len: Word,
}

/// `len - page_len * page - offset - 1`, `len` the request's length word.
spec fn length_guard(page_len: int, len: Word) -> Affine {
    aff(lin(-1, seq![(-page_len, dim(1)), (-1int, dim(3))]), seq![(1int, len)])
}

/// The view of a paged read whose member is the page: (request, page, element, offset in the page).
spec fn page_member_view(v: View, x: PageRead) -> bool {
    &&& v.rank == 4
    &&& v.bounds == seq![
        lin(1, Seq::empty()),
        lin(x.pages, Seq::empty()),
        lin(x.ne, Seq::empty()),
        lin(x.page_len, Seq::empty()),
    ]
    &&& v.guards == seq![length_guard(x.page_len, x.len)]
}

proof fn lemma_bound(args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, lin(c, Seq::empty())) == Some(c),
{
    assert(sum_terms(args, pt, Seq::empty(), 0) == Some(0int));
    assert(sum_strides(args, pt, Seq::empty(), 0) == Some(0int));
}

/// The guard at offset `r` of the first page.
proof fn lemma_length_guard(m: Mem, args: Args, page_len: int, len: Word, n: int, r: int)
    requires
        word_value(m, args, seq![0, 0, 0, r], len) == Some(n),
    ensures
        eval_affine(m, args, seq![0, 0, 0, r], length_guard(page_len, len)) == Some(n - r - 1),
{
    let pt = seq![0, 0, 0, r];
    let ts = seq![(-page_len, dim(1)), (-1int, dim(3))];
    assert(ts[0] == (-page_len, dim(1)) && ts[1] == (-1int, dim(3)));
    assert(sum_terms(args, pt, ts, 0) == Some(0int));
    assert(sum_terms(args, pt, ts, 1) == Some(0 + (-page_len) * 0));
    assert(sum_terms(args, pt, ts, 2) == Some(0 + (-page_len) * 0 + (-1) * r));
    assert(sum_strides(args, pt, Seq::empty(), 0) == Some(0int));
    let ws = seq![(1int, len)];
    assert(ws[0] == (1int, len));
    assert(sum_words(m, args, pt, ws, 0) == Some(0int));
    assert(sum_words(m, args, pt, ws, 1) == Some(0 + 1 * n));
}

proof fn lemma_page_member_box(args: Args, v: View, x: PageRead, r: int)
    requires
        page_member_view(v, x),
        0 < x.pages && 0 < x.ne,
        0 <= r < x.page_len,
    ensures
        in_box(args, seq![0, 0, 0, r], v.rank, v.bounds),
{
    hide(eval_linear);
    let pt = seq![0, 0, 0, r];
    lemma_bound(args, pt, 1);
    lemma_bound(args, pt, x.pages);
    lemma_bound(args, pt, x.ne);
    lemma_bound(args, pt, x.page_len);
    assert(eval_linear(args, pt, v.bounds[0]) == Some(1int) && eval_linear(args, pt, v.bounds[1])
        == Some(x.pages));
    assert(eval_linear(args, pt, v.bounds[2]) == Some(x.ne) && eval_linear(args, pt, v.bounds[3])
        == Some(x.page_len));
}

// verus-lint: allow(spinoff-prover-cap): rlimit 431k -> 122k; the shared solver has every earlier lemma of the module
#[verifier::spinoff_prover]
proof fn lemma_page_member_point(m: Mem, args: Args, v: View, x: PageRead, n: int, r: int)
    requires
        page_member_view(v, x),
        0 < x.pages && 0 < x.ne,
        0 <= r < x.page_len,
        r < n,
        word_value(m, args, seq![0, 0, 0, r], x.len) == Some(n),
    ensures
        point_ok(m, args, v, seq![0, 0, 0, r]),
{
    hide(in_box);
    hide(eval_affine);
    lemma_page_member_box(args, v, x, r);
    lemma_length_guard(m, args, x.page_len, x.len, n, r);
    assert(v.guards[0] == length_guard(x.page_len, x.len));
}

/// **A paged read that leaves the offset free is refused** once the request has two positions: its
/// first page has two points for every element.
proof fn lemma_control_offset_not_fixed(c: Checked, x: PageRead, n: int)
    requires
        0 <= c.p < c.k.inputs.len(),
        page_member_view(c.port().view, x),
        0 < x.pages && 0 < x.ne && 2 <= x.page_len && 2 <= n,
        word_value(c.m, c.args, seq![0, 0, 0, 0], x.len) == Some(n),
        word_value(c.m, c.args, seq![0, 0, 0, 1], x.len) == Some(n),
    ensures
        !ports_single(c.k, c.args, c.m),
        !c.accepted(),
{
    lemma_page_member_point(c.m, c.args, c.port().view, x, n, 0);
    lemma_page_member_point(c.m, c.args, c.port().view, x, n, 1);
    lemma_control_free_coordinate(c, 0, 0, 0);
}

/// `position - page_len * page - offset`.
spec fn page_low(page_len: int) -> Affine {
    aff(lin(0, seq![(1int, dim(1)), (-page_len, dim(3)), (-1int, dim(4))]), Seq::empty())
}

/// `page_len * page + offset - position`.
spec fn page_high(page_len: int) -> Affine {
    aff(lin(0, seq![(-1int, dim(1)), (page_len, dim(3)), (1int, dim(4))]), Seq::empty())
}

/// `v` is a paged read: five coordinates, the offset below `page_len`, and the position split into
/// page and offset.
spec fn paged(v: View, page_len: int) -> bool {
    &&& v.rank == 5 && v.bounds.len() == 5 && v.bounds[4] == lin(page_len, Seq::empty())
    &&& v.guards.contains(page_low(page_len)) && v.guards.contains(page_high(page_len))
}

proof fn lemma_three_terms(m: Mem, args: Args, a: int, b: int, c: int, pt: Point)
    requires
        pt.len() == 5,
    ensures
        eval_affine(
            m,
            args,
            pt,
            aff(lin(0, seq![(a, dim(1)), (b, dim(3)), (c, dim(4))]), Seq::empty()),
        ) == Some(a * pt[1] + b * pt[3] + c * pt[4]),
{
    let ts = seq![(a, dim(1)), (b, dim(3)), (c, dim(4))];
    assert(ts[0] == (a, dim(1)) && ts[1] == (b, dim(3)) && ts[2] == (c, dim(4)));
    assert(sum_terms(args, pt, ts, 0) == Some(0int));
    assert(sum_terms(args, pt, ts, 1) == Some(0 + a * pt[1]));
    assert(sum_terms(args, pt, ts, 2) == Some(0 + a * pt[1] + b * pt[3]));
    assert(sum_terms(args, pt, ts, 3) == Some(0 + a * pt[1] + b * pt[3] + c * pt[4]));
    assert(sum_strides(args, pt, Seq::empty(), 0) == Some(0int));
    assert(sum_words(m, args, pt, Seq::empty(), 0) == Some(0int));
}

/// At a point the position is its page's first one plus the offset.
proof fn lemma_paged_point(m: Mem, args: Args, v: View, page_len: int, pt: Point)
    requires
        paged(v, page_len),
        point_ok(m, args, v, pt),
    ensures
        pt.len() == 5,
        pt[1] == pt[3] * page_len + pt[4],
        0 <= pt[4] < page_len,
{
    let (g0, g1) = (v.guards.index_of(page_low(page_len)), v.guards.index_of(page_high(page_len)));
    assert(v.guards[g0] == page_low(page_len) && v.guards[g1] == page_high(page_len));
    lemma_three_terms(m, args, 1, -page_len, -1, pt);
    lemma_three_terms(m, args, -1, page_len, 1, pt);
    assert(eval_affine(m, args, pt, v.guards[g0]) is Some && eval_affine(
        m,
        args,
        pt,
        v.guards[g1],
    ) is Some);
    vstd::arithmetic::mul::lemma_mul_unary_negation(page_len, pt[3]);
    vstd::arithmetic::mul::lemma_mul_is_commutative(page_len, pt[3]);
    lemma_bound(args, pt, page_len);
    assert(eval_linear(args, pt, v.bounds[4]) == Some(page_len));
}

/// **A paged read has one point an element.**
proof fn lemma_paged_single(k: KernelContract, args: Args, m: Mem, page_len: int)
    requires
        forall|p: int| 0 <= p < k.inputs.len() ==> paged((#[trigger] k.inputs[p]).view, page_len),
    ensures
        ports_single(k, args, m),
{
    reveal(ports_single);
    assert forall|p: int, pt1: Point, pt2: Point|
        #![trigger point_ok(m, args, k.inputs[p].view, pt1), point_ok(m, args, k.inputs[p].view, pt2)]
        0 <= p < k.inputs.len() && point_ok(m, args, k.inputs[p].view, pt1) && point_ok(
            m,
            args,
            k.inputs[p].view,
            pt2,
        ) && same_element(pt1, pt2) implies pt1 == pt2 by {
        lemma_paged_point(m, args, k.inputs[p].view, page_len, pt1);
        lemma_paged_point(m, args, k.inputs[p].view, page_len, pt2);
        lemma_two_digits(page_len, pt1[3], pt1[4], pt2[3], pt2[4]);
        assert(pt1 =~= pt2);
    }
}

} // verus!
