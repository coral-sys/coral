//! The rank-major view's facts (`head_units::rm_view`): its points, its cell address, injective,
//! defined, every element covered, the two ranks' views separate, and no index word read.
//!
//! Point `(i, 0, e, k)` is a point exactly when `k` is `e`'s block (`k * S <= e < k * S + S`), and
//! its bytes are block `k`, row `i`, column `c = e - k * S`: offset
//! `elem_bytes() * (c + i * S + k * S * cap)`.
use crate::head_units::*;
use crate::local::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// `pt` is a point of the view: an item, member 0, an element and its block
/// (`k * S <= e < k * S + S`, written out per block so it stays linear).
pub open spec fn rm_point(b: nat, s: nat, pt: Point) -> bool {
    &&& pt.len() == 4
    &&& 0 <= pt[0] < b
    &&& pt[1] == 0
    &&& ((pt[3] == 0 && 0 <= pt[2] < s) || (pt[3] == 1 && s <= pt[2] < 2 * s))
}

/// The block of element `e`.
pub open spec fn block_of(s: nat, e: int) -> int {
    if e < s {
        0
    } else {
        1
    }
}

/// The point of element `e` of item `i`.
pub open spec fn rm_pt(s: nat, i: int, e: int) -> Point {
    seq![i, 0, e, block_of(s, e)]
}

proof fn lemma_rank_major_guards(m: Mem, args: Args, q: nat, b: nat, s: nat, cap: nat, pt: Point)
    requires
        rm_ok(args, q, b, s, cap),
        pt.len() == 4,
    ensures
        eval_affine(m, args, pt, rm_lo()) == Some(pt[2] - pt[3] * s),
        eval_affine(m, args, pt, rm_hi()) == Some(s - 1 - pt[2] + pt[3] * s),
{
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 2);
    let lo = rm_lo().linear;
    let hi = rm_hi().linear;
    assert(lo.terms[0] == (1int, dim(2)));
    assert(lo.stride_terms[0] == (DimId(3), p_nshare()));
    assert(sum_terms(args, pt, lo.terms, 1) == Some(0 + 1 * pt[2]));
    assert(sum_strides(args, pt, lo.stride_terms, 1) == Some(0 + pt[3] * (-(s as int))));
    lemma_mul_unary_negation(pt[3], s as int);
    lemma_aff_without_words(m, args, pt, lo);
    assert(hi.terms[0] == (1int, Var::Param(p_share())));
    assert(hi.terms[1] == (-1int, dim(2)));
    assert(hi.stride_terms[0] == (DimId(3), p_share()));
    assert(sum_terms(args, pt, hi.terms, 1) == Some(0 + 1 * (s as int)));
    assert(sum_terms(args, pt, hi.terms, 2) == Some(0 + 1 * (s as int) + (-1) * pt[2]));
    assert(sum_strides(args, pt, hi.stride_terms, 1) == Some(0 + pt[3] * (s as int)));
    lemma_aff_without_words(m, args, pt, hi);
}

/// The cell's address.
pub proof fn lemma_rank_major_cell(m: Mem, args: Args, q: nat, b: nat, s: nat, cap: nat, pt: Point)
    requires
        rm_ok(args, q, b, s, cap),
        pt.len() == 4,
    ensures
        cell_addr(m, args, pt, rm_cell(q)) == Some(
            addr_plus(
                args.base[b_gather(q)],
                elem_bytes() * pt[2] + pt[0] * (elem_bytes() * s) + pt[3] * (elem_bytes() * s * (cap
                    - 1)),
            ),
        ),
{
    let l = rm_cell(q).offset.linear;
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 3);
    assert(l.terms[0] == (elem_bytes() as int, dim(2)));
    assert(l.stride_terms[0] == (DimId(0), p_shrow()));
    assert(l.stride_terms[1] == (DimId(3), p_qstride()));
    assert(sum_terms(args, pt, l.terms, 1) == Some(0 + elem_bytes() * pt[2]));
    assert(sum_strides(args, pt, l.stride_terms, 1) == Some(0 + pt[0] * (elem_bytes() * s)));
    assert(sum_strides(args, pt, l.stride_terms, 2) == Some(
        0 + pt[0] * (elem_bytes() * s) + pt[3] * (elem_bytes() * s * (cap - 1)),
    ));
    lemma_aff_without_words(m, args, pt, l);
}

/// `k * s` for a block `k`.
proof fn lemma_block_times_s(k: int, s: int)
    requires
        0 <= k < 2,
    ensures
        k * s == if k == 0 {
            0
        } else {
            s
        },
{
    if k == 0 {
        lemma_mul_basics(s);
    } else {
        assert(k == 1);
        lemma_mul_basics(s);
    }
}

/// The points of a four-dimensional box whose bounds evaluate to `x0`, `x1`, `x2` and `x3`.
proof fn lemma_box4(args: Args, pt: Point, bounds: Seq<Linear>, x0: int, x1: int, x2: int, x3: int)
    requires
        bounds.len() == 4,
        eval_linear(args, pt, bounds[0]) == Some(x0),
        eval_linear(args, pt, bounds[1]) == Some(x1),
        eval_linear(args, pt, bounds[2]) == Some(x2),
        eval_linear(args, pt, bounds[3]) == Some(x3),
    ensures
        in_box(args, pt, 4, bounds) <==> (pt.len() == 4 && 0 <= pt[0] < x0 && 0 <= pt[1] < x1 && 0
            <= pt[2] < x2 && 0 <= pt[3] < x3),
{
    hide(eval_linear);
}

/// The box of the view.
proof fn lemma_rank_major_box(
    args: Args,
    q: nat,
    codec: CodecId,
    b: nat,
    s: nat,
    cap: nat,
    pt: Point,
)
    requires
        rm_ok(args, q, b, s, cap),
    ensures
        in_box(args, pt, rm_view(q, codec).rank, rm_view(q, codec).bounds) <==> (pt.len() == 4 && 0
            <= pt[0] < b && pt[1] == 0 && 0 <= pt[2] < 2 * s && 0 <= pt[3] < 2),
{
    // Hidden: 460,823 with it, 548,585 without (dearest of four seeds).
    hide(in_box);
    let v = rm_view(q, codec);
    lemma_rank_major_view(q, codec);
    lemma_lin_var(args, pt, Var::Param(p_b()), b as int);
    lemma_lin_const(args, pt, 1);
    lemma_lin_var(args, pt, Var::Param(p_v()), 2 * s as int);
    lemma_lin_var(args, pt, Var::Param(p_world()), 2);
    lemma_box4(args, pt, v.bounds, b as int, 1, 2 * s as int, 2);
}

/// Two guards hold and are defined exactly when each evaluates, non-negative.
proof fn lemma_two_guards(m: Mem, args: Args, pt: Point, g0: Affine, g1: Affine, x0: int, x1: int)
    requires
        eval_affine(m, args, pt, g0) == Some(x0),
        eval_affine(m, args, pt, g1) == Some(x1),
    ensures
        guards_defined(m, args, pt, seq![g0, g1]),
        guards_hold(m, args, pt, seq![g0, g1]) <==> (x0 >= 0 && x1 >= 0),
{
    hide(eval_affine);
    let gs = seq![g0, g1];
    assert(gs.len() == 2 && gs[0] == g0 && gs[1] == g1);
    assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
        m,
        args,
        pt,
        gs[k],
    )) is Some by {
        if k == 0 {
        } else {
        }
    }
    if x0 >= 0 && x1 >= 0 {
        assert forall|k: int|
            #![trigger eval_affine(m, args, pt, gs[k])]
            0 <= k < gs.len() implies match eval_affine(m, args, pt, gs[k]) {
            Some(g) => g >= 0,
            None => false,
        } by {
            if k == 0 {
            } else {
            }
        }
    } else if x0 < 0 {
        assert(eval_affine(m, args, pt, gs[0]) == Some(x0));
    } else {
        assert(eval_affine(m, args, pt, gs[1]) == Some(x1));
    }
}

/// The guards hold exactly at the element's block.
proof fn lemma_rank_major_hold(
    m: Mem,
    args: Args,
    q: nat,
    codec: CodecId,
    b: nat,
    s: nat,
    cap: nat,
    pt: Point,
)
    requires
        rm_ok(args, q, b, s, cap),
        pt.len() == 4,
        0 <= pt[3] < 2,
    ensures
        guards_defined(m, args, pt, rm_view(q, codec).guards),
        guards_hold(m, args, pt, rm_view(q, codec).guards) <==> ((pt[3] == 0 && 0 <= pt[2] < s) || (
        pt[3] == 1 && s <= pt[2] < 2 * s)),
{
    hide(guards_hold);
    hide(guards_defined);
    hide(eval_affine);
    lemma_rank_major_view(q, codec);
    lemma_rank_major_guards(m, args, q, b, s, cap, pt);
    lemma_block_times_s(pt[3], s as int);
    lemma_two_guards(m, args, pt, rm_lo(), rm_hi(), pt[2] - pt[3] * s, s - 1 - pt[2] + pt[3] * s);
}

/// The view's points are exactly `rm_point`'s.
pub proof fn lemma_rank_major_point(
    m: Mem,
    args: Args,
    q: nat,
    codec: CodecId,
    b: nat,
    s: nat,
    cap: nat,
    pt: Point,
)
    requires
        rm_ok(args, q, b, s, cap),
    ensures
        point_ok(m, args, rm_view(q, codec), pt) <==> rm_point(b, s, pt),
{
    lemma_rank_major_box(args, q, codec, b, s, cap, pt);
    if pt.len() == 4 && 0 <= pt[3] < 2 {
        lemma_rank_major_hold(m, args, q, codec, b, s, cap, pt);
    }
}

/// An element is one point: its block is fixed by the guards.
pub proof fn lemma_rank_major_single(
    m: Mem,
    args: Args,
    q: nat,
    codec: CodecId,
    b: nat,
    s: nat,
    cap: nat,
)
    requires
        rm_ok(args, q, b, s, cap),
    ensures
        view_single(rm_view(q, codec), args, m),
{
    lemma_rank_major_view(q, codec);
    assert forall|pt: Point| #[trigger] point_ok(m, args, rm_view(q, codec), pt) implies 0 <= pt[2]
        - pt[3] * (s as int) < s as int by {
        lemma_rank_major_point(m, args, q, codec, b, s, cap, pt);
    }
    lemma_view_single_block(rm_view(q, codec), args, m, s as int);
}

/// Element `e`'s point.
pub proof fn lemma_rank_major_pt(b: nat, s: nat, i: int, e: int)
    requires
        1 <= s,
        0 <= i < b,
        0 <= e < 2 * s,
    ensures
        rm_point(b, s, rm_pt(s, i, e)),
{
}

/// A row of a block ends inside the block: `elem_bytes() * c + i * (elem_bytes() * s) +
/// elem_bytes() <= elem_bytes() * s * cap` for column `c < s`, row `i < cap`.
proof fn lemma_row_end(s: int, cap: int, i: int, c: int)
    requires
        0 <= c < s,
        0 <= i < cap,
    ensures
        elem_bytes() * c + i * (elem_bytes() * s) + elem_bytes() <= elem_bytes() * s * (cap - 1)
            + elem_bytes() * s,
        0 <= i * (elem_bytes() * s),
{
    let r = elem_bytes() * s;
    lemma_mul_inequality(i, cap - 1, r);
    lemma_mul_is_commutative(r, cap - 1);
    lemma_mul_nonnegative(i, r);
}

/// Two different points own bytes at least an element apart: block 0's rows end before block 1
/// starts, and inside one block the rows and columns are a packed batch.
proof fn lemma_rank_major_apart(b: nat, s: nat, cap: nat, p1: Point, p2: Point)
    requires
        rm_point(b, s, p1),
        rm_point(b, s, p2),
        p1 != p2,
        b <= cap,
        1 <= s,
    ensures
        ({
            let a1 = elem_bytes() * p1[2] + p1[0] * (elem_bytes() * s) + p1[3] * (elem_bytes() * s
                * (cap - 1));
            let a2 = elem_bytes() * p2[2] + p2[0] * (elem_bytes() * s) + p2[3] * (elem_bytes() * s
                * (cap - 1));
            a1 + elem_bytes() <= a2 || a2 + elem_bytes() <= a1
        }),
{
    let (i1, e1, k1) = (p1[0], p1[2], p1[3]);
    let (i2, e2, k2) = (p2[0], p2[2], p2[3]);
    let qs = elem_bytes() * s * (cap - 1);
    assert(k1 * qs == if k1 == 0 {
        0
    } else {
        qs
    });
    assert(k2 * qs == if k2 == 0 {
        0
    } else {
        qs
    });
    let c1 = if k1 == 0 {
        e1
    } else {
        e1 - s
    };
    let c2 = if k2 == 0 {
        e2
    } else {
        e2 - s
    };
    lemma_row_end(s as int, cap as int, i1, c1);
    lemma_row_end(s as int, cap as int, i2, c2);
    if k1 == k2 {
        if i1 == i2 && e1 == e2 {
            assert(p1 =~= p2);
        }
        lemma_rows_apart(elem_bytes(), s as int, i1, c1, i2, c2);
    }
}

/// The view owns distinct bytes at distinct points.
pub proof fn lemma_rank_major_injective(
    m: Mem,
    args: Args,
    q: nat,
    codec: CodecId,
    b: nat,
    s: nat,
    cap: nat,
)
    requires
        rm_ok(args, q, b, s, cap),
    ensures
        view_injective(m, args, rm_view(q, codec)),
{
    let v = rm_view(q, codec);
    lemma_rank_major_view(q, codec);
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
        lemma_rank_major_point(m, args, q, codec, b, s, cap, p1);
        lemma_rank_major_point(m, args, q, codec, b, s, cap, p2);
        assert(k1 == 0 && k2 == 0);
        lemma_rank_major_cell(m, args, q, b, s, cap, p1);
        lemma_rank_major_cell(m, args, q, b, s, cap, p2);
        lemma_rank_major_apart(b, s, cap, p1, p2);
    }
}

proof fn lemma_rank_major_defined_at(
    m: Mem,
    args: Args,
    q: nat,
    codec: CodecId,
    b: nat,
    s: nat,
    cap: nat,
    pt: Point,
)
    requires
        rm_ok(args, q, b, s, cap),
        pt.len() == 4,
    ensures
        guards_defined(m, args, pt, rm_view(q, codec).guards),
        eval_linear(args, pt, rm_view(q, codec).lane) is Some,
        cell_addr(m, args, pt, rm_cell(q)) is Some,
{
    hide(eval_affine);
    lemma_rank_major_view(q, codec);
    lemma_rank_major_guards(m, args, q, b, s, cap, pt);
    assert(rm_view(q, codec).guards[0] == rm_lo() && rm_view(q, codec).guards[1] == rm_hi());
    lemma_lin_const(args, pt, 0);
    lemma_rank_major_cell(m, args, q, b, s, cap, pt);
}

/// Every index the view evaluates is defined over its whole box.
pub proof fn lemma_rank_major_defined(
    m: Mem,
    args: Args,
    q: nat,
    codec: CodecId,
    b: nat,
    s: nat,
    cap: nat,
)
    requires
        rm_ok(args, q, b, s, cap),
    ensures
        view_defined(m, args, rm_view(q, codec)),
{
    let v = rm_view(q, codec);
    lemma_rank_major_view(q, codec);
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
        lemma_rank_major_defined_at(m, args, q, codec, b, s, cap, pt);
    }
}

/// Item `i`'s one member is the `2 * s` logits, each element with a point.
pub proof fn lemma_rank_major_row(
    m: Mem,
    args: Args,
    q: nat,
    codec: CodecId,
    b: nat,
    s: nat,
    cap: nat,
    i: int,
)
    requires
        rm_ok(args, q, b, s, cap),
        0 <= i < b,
    ensures
        rm_view(q, codec).bounds.len() >= 3,
        eval_linear(args, seq![i], rm_view(q, codec).bounds[1]) == Some(1int),
        member_len(args, rm_view(q, codec), i, 0) == 2 * s,
        member_len_defined(args, rm_view(q, codec), i, 0),
        row_covered(m, args, rm_view(q, codec), i),
{
    let v = rm_view(q, codec);
    lemma_rank_major_view(q, codec);
    lemma_lin_const(args, seq![i], 1);
    lemma_lin_var(args, seq![i, 0], Var::Param(p_v()), 2 * s as int);
    assert forall|e: int| 0 <= e < 2 * s implies #[trigger] has_point(m, args, v, i, 0, e) by {
        lemma_rank_major_pt(b, s, i, e);
        lemma_rank_major_point(m, args, q, codec, b, s, cap, rm_pt(s, i, e));
        assert(at_ije(m, args, v, i, 0, e, rm_pt(s, i, e)));
    }
}

/// The two ranks' views, on different devices, share no byte.
pub proof fn lemma_rank_major_separate(m: Mem, args: Args, codec: CodecId, b: nat, s: nat, cap: nat)
    requires
        rm_ok(args, 0, b, s, cap),
        rm_ok(args, 1, b, s, cap),
        args.base[b_gather(0)].device != args.base[b_gather(1)].device,
    ensures
        views_separate(m, args, rm_view(0, codec), rm_view(1, codec)),
        views_separate(m, args, rm_view(1, codec), rm_view(0, codec)),
{
    lemma_rank_major_view(0, codec);
    lemma_rank_major_view(1, codec);
    let (v0, v1) = (rm_view(0, codec), rm_view(1, codec));
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v0.write_units[k1]), cell_bytes(m, args, p2, v1.write_units[k2])]
        point_ok(m, args, v0, p1) && point_ok(m, args, v1, p2) && 0 <= k1 < v0.write_units.len()
            && 0 <= k2 < v1.write_units.len() implies units_separate(
        m,
        args,
        v0,
        p1,
        k1,
        v1,
        p2,
        k2,
    ) by {
        lemma_rank_major_point(m, args, 0, codec, b, s, cap, p1);
        lemma_rank_major_point(m, args, 1, codec, b, s, cap, p2);
        lemma_rank_major_cell(m, args, 0, b, s, cap, p1);
        lemma_rank_major_cell(m, args, 1, b, s, cap, p2);
    }
    assert forall|p1: Point, p2: Point, k1: int, k2: int|
        #![trigger cell_bytes(m, args, p1, v1.write_units[k1]), cell_bytes(m, args, p2, v0.write_units[k2])]
        point_ok(m, args, v1, p1) && point_ok(m, args, v0, p2) && 0 <= k1 < v1.write_units.len()
            && 0 <= k2 < v0.write_units.len() implies units_separate(
        m,
        args,
        v1,
        p1,
        k1,
        v0,
        p2,
        k2,
    ) by {
        lemma_rank_major_point(m, args, 1, codec, b, s, cap, p1);
        lemma_rank_major_point(m, args, 0, codec, b, s, cap, p2);
        lemma_rank_major_cell(m, args, 1, b, s, cap, p1);
        lemma_rank_major_cell(m, args, 0, b, s, cap, p2);
    }
}

/// The view reads no index word (its guards and cell are word-free), so with a word-free name it
/// adds nothing to a unit's `words_stable` obligation.
pub proof fn lemma_rank_major_words(args: Args, q: nat, codec: CodecId, t: TargetName)
    requires
        target_no_index_words(t),
    ensures
        view_words(args, rm_view(q, codec), t) == ISet::<Addr>::empty(),
{
    lemma_rank_major_view(q, codec);
    let v = rm_view(q, codec);
    assert(v.guards[0].words.len() == 0 && v.guards[1].words.len() == 0);
    assert(view_words(args, v, t) =~= ISet::empty());
}

} // verus!
