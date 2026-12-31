//! **A place lies inside a run of bytes, for every argument that a plan admits** (`within`,
//! `place_within`). One use is a copy, whose leaves must lie inside the bytes it moves. The copy
//! reads one flat block of its source buffer from byte `lo`, `scale` bytes a coordinate over `top`
//! coordinates, so it moves bytes `lo` to `lo + scale * top`; a leaf's cell at offset `l`, `w`
//! bytes wide, lies inside them when `lo <= l` and `l + w <= lo + scale * top` over the leaf's box,
//! at every argument in the plan's parameter ranges. The bound is computed as
//! `inside::check_range_in_buffer` computes a buffer's room, with the block's end in place of the
//! buffer's size. A word of `n` bytes at word index `l` is the place of step `n` (`place_within`).
use crate::bytes_apart::{Place, PlaceRef};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use crate::ranges::*;
use crate::room::*;
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_unary_negation;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Over the box `bs`, at every argument in `ps`, a cell at offset `l` of `w` bytes lies in bytes
/// `lo` to `lo + scale * top`.
#[verifier::opaque]
pub open spec fn within(
    ps: Seq<Ivl>,
    lo: Linear,
    top: Linear,
    scale: int,
    l: Linear,
    bs: Seq<Linear>,
    w: int,
) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l), at_box(args, pt, bs), params_in(args, ps)]
        params_in(args, ps) && at_box(args, pt, bs) ==> {
            &&& eval_linear(args, pt, l) is Some
            &&& eval_linear(args, pt, lo) is Some
            &&& eval_linear(args, pt, top) is Some
            &&& eval_linear(args, pt, lo)->Some_0 <= eval_linear(args, pt, l)->Some_0
            &&& eval_linear(args, pt, l)->Some_0 + w <= eval_linear(args, pt, lo)->Some_0 + scale
                * eval_linear(args, pt, top)->Some_0
        }
}

/// Over the box `p.bs`, at every argument in `ps`, the place `p` (the `p.w` bytes from byte
/// `p.k * p.l`) lies in bytes `lo` to `lo + scale * top`: a cell when `p.k` is 1, a word of `n`
/// bytes at word index `p.l` when `p.k` and `p.w` are `n`.
#[verifier::opaque]
pub open spec fn place_within(ps: Seq<Ivl>, lo: Linear, top: Linear, scale: int, p: Place) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, p.l), at_box(args, pt, p.bs), params_in(args, ps)]
        params_in(args, ps) && at_box(args, pt, p.bs) ==> {
            &&& eval_linear(args, pt, p.l) is Some
            &&& eval_linear(args, pt, lo) is Some
            &&& eval_linear(args, pt, top) is Some
            &&& eval_linear(args, pt, lo)->Some_0 <= p.k * eval_linear(args, pt, p.l)->Some_0
            &&& p.k * eval_linear(args, pt, p.l)->Some_0 + p.w <= eval_linear(args, pt, lo)->Some_0
                + scale * eval_linear(args, pt, top)->Some_0
        }
}

/// `place_within`, soundly: the block's `lo` and `top` must read only parameters, and `p.k` must be
/// positive.
pub fn check_offset_within_span(
    ps: &Vec<Ivl>,
    lo_l: &LinearData,
    top: &LinearData,
    scale: i64,
    p: PlaceRef<'_>,
) -> (ok: bool)
    ensures
        ok ==> place_within(ps@, lo_l.den(), top.den(), scale as int, p.den()),
{
    proof {
        reveal(room_in);
    }
    if p.w > i64::MAX as u64 || p.k < 1 {
        return false;
    }
    // hi = lo + scale * top - w - (the most k * l can be): never negative.

    let mut hi = zero_room(ps.len());
    let ghost h0 = hi;
    if !add_linear(&mut hi, lo_l, 1, ps) {
        return false;
    }
    let ghost hl = hi;
    if !add_linear(&mut hi, top, scale, ps) {
        return false;
    }
    let ghost h1 = hi;
    if !add_const(&mut hi, -(p.w as i64)) {
        return false;
    }
    let ghost h2 = hi;
    if !sub_max(&mut hi, p.l, p.bs, p.k, ps) || !room_left(&hi, ps) {
        return false;
    }
    // lo = -lo + (the least k * l can be): k * l is never below lo.

    let mut lo = zero_room(ps.len());
    let ghost lz = lo;
    if !add_linear(&mut lo, lo_l, -1, ps) {
        return false;
    }
    let ghost l0 = lo;
    if !sub_max(&mut lo, p.l, p.bs, -p.k, ps) || !room_left(&lo, ps) {
        return false;
    }
    proof {
        reveal(place_within);
        reveal(grown);
        reveal(below);
        let (q, t, a) = (p.den(), top.den(), lo_l.den());
        let (k, w) = (q.k, q.w as int);
        assert forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, q.l), at_box(args, pt, q.bs), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, pt, q.bs) implies {
            &&& eval_linear(args, pt, q.l) is Some
            &&& eval_linear(args, pt, a) is Some
            &&& eval_linear(args, pt, t) is Some
            &&& eval_linear(args, pt, a)->Some_0 <= k * eval_linear(args, pt, q.l)->Some_0
            &&& k * eval_linear(args, pt, q.l)->Some_0 + w <= eval_linear(args, pt, a)->Some_0
                + scale * eval_linear(args, pt, t)->Some_0
        } by {
            let o = eval_linear(args, pt, q.l)->Some_0;
            assert(eval_linear(args, pt, a) is Some && hl.val(args) == h0.val(args) + 1
                * eval_linear(args, pt, a)->Some_0);
            assert(eval_linear(args, pt, t) is Some && h1.val(args) == hl.val(args) + scale
                * eval_linear(args, pt, t)->Some_0);
            assert(h2.val(args) == h1.val(args) - w);
            assert(hi.val(args) <= h2.val(args) - k * o);
            assert(l0.val(args) == lz.val(args) + (-1) * eval_linear(args, pt, a)->Some_0);
            assert(lo.val(args) <= l0.val(args) - (-k) * o);
            lemma_mul_unary_negation(k, o);
        }
    }
    true
}

/// `within`, soundly: the block's `lo` and `top` must read only parameters. The cell is the place
/// of step 1.
pub fn check_cell_within_span(
    ps: &Vec<Ivl>,
    lo_l: &LinearData,
    top: &LinearData,
    scale: i64,
    l: &LinearData,
    bs: &Vec<LinearData>,
    w: u64,
) -> (ok: bool)
    ensures
        ok ==> within(
            ps@,
            lo_l.den(),
            top.den(),
            scale as int,
            l.den(),
            linears_den(bs@),
            w as int,
        ),
{
    let p = PlaceRef { buf: BufferIx(0), l, bs, k: 1, w };
    if !check_offset_within_span(ps, lo_l, top, scale, p) {
        return false;
    }
    proof {
        reveal(within);
        reveal(place_within);
        let (d, t, a, ds) = (l.den(), top.den(), lo_l.den(), linears_den(bs@));
        assert forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, d), at_box(args, pt, ds), params_in(args, ps@)]
            params_in(args, ps@) && at_box(args, pt, ds) implies {
            &&& eval_linear(args, pt, d) is Some
            &&& eval_linear(args, pt, a) is Some
            &&& eval_linear(args, pt, t) is Some
            &&& eval_linear(args, pt, a)->Some_0 <= eval_linear(args, pt, d)->Some_0
            &&& eval_linear(args, pt, d)->Some_0 + w <= eval_linear(args, pt, a)->Some_0 + scale
                * eval_linear(args, pt, t)->Some_0
        } by {
            assert(p.den().l == d && p.den().bs == ds && p.den().k == 1 && p.den().w == w);
        }
    }
    true
}

/// At every argument in `ps`, `l` evaluates and is not negative.
#[verifier::opaque]
pub open spec fn never_negative(ps: Seq<Ivl>, l: Linear) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l), params_in(args, ps)]
        params_in(args, ps) ==> eval_linear(args, pt, l) is Some && eval_linear(args, pt, l)->Some_0
            >= 0
}

/// `never_negative`, soundly: `l` must read only parameters.
pub fn check_never_negative(ps: &Vec<Ivl>, l: &LinearData) -> (ok: bool)
    ensures
        ok ==> never_negative(ps@, l.den()),
{
    proof {
        reveal(room_in);
    }
    let mut r = zero_room(ps.len());
    let ghost r0 = r;
    if !add_linear(&mut r, l, 1, ps) || !room_left(&r, ps) {
        return false;
    }
    proof {
        reveal(never_negative);
        reveal(grown);
        let d = l.den();
        assert forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, d), params_in(args, ps@)]
            params_in(args, ps@) implies eval_linear(args, pt, d) is Some && eval_linear(
            args,
            pt,
            d,
        )->Some_0 >= 0 by {
            assert(r.val(args) == r0.val(args) + 1 * eval_linear(args, pt, d)->Some_0);
        }
    }
    true
}

} // verus!
