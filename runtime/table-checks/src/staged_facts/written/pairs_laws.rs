//! **No two points have the same value** ([`GuardedDistinctLaw`]). This law backs a fact that a
//! table names nothing twice, over two coordinates, such as the units that the batched requests
//! write where each writes several. Points where a guard is below 0 do not count. Its points, its
//! guards and its line are those of a [`GuardedLaw`].
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::super::record_uploads::BlockUpload;
use super::guarded::{are_points, GuardedLaw};
#[cfg(verus_keep_ghost)]
use super::super::fact_in;
#[cfg(verus_keep_ghost)]
use super::guarded::{
    coord, guards_true, in_law, law_reads, law_rank, block_in_upload_memory, lemma_box_point,
    lemma_guards_read, lemma_reach_read, points_are, reach_value,
};
use coral_plan_ir::data::AssertData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{affines_den, linears_den, AffineData, LinearData};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    eval_affine, guards_defined, guards_hold, in_box, Args, Mem, MemAssert, Point,
};
use vstd::prelude::*;

verus! {

/// The law that `of.line` has different values at any two points of `of` where no guard is below 0.
pub struct GuardedDistinctLaw {
    /// The points, which of them count, and the value.
    pub of: GuardedLaw,
}

/// `(x, y)` is a point of the law, and no guard is below 0 there.
// verus-lint: allow(bytes, no-new-open-spec): the term that `pairs_hold` is matched on
pub open spec fn point_counts(b: Seq<u8>, params: Seq<i64>, l: GuardedLaw, x: int, y: int) -> bool {
    in_law(params, l, x, y) && guards_true(b, params, l, x, y)
}

/// **The law is true of block `b`** under `params`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn pairs_hold(b: Seq<u8>, params: Seq<i64>, l: GuardedDistinctLaw) -> bool {
    &&& law_reads(params, l.of)
    &&& forall|x: int, y: int, v: int, w: int| #[trigger]
        point_counts(b, params, l.of, x, y) && #[trigger] point_counts(b, params, l.of, v, w) && (x
            != v || y != w) ==> reach_value(b, params, l.of.line, x, y) != reach_value(
            b,
            params,
            l.of.line,
            v,
            w,
        )
}

/// **Fact `a` follows from law `l` by its form.**
#[verifier::opaque]
pub open spec fn pairs_by(a: AssertData, l: GuardedDistinctLaw, u: BlockUpload) -> bool {
    a matches AssertData::Distinct { rank, bounds, guards, value } && points_are(
        (rank, bounds@, guards@, value),
        l.of,
        u,
    ) && value.linear.constant == l.of.line.sum.c
}

/// Decides `pairs_by`.
pub fn is_pairs(a: &AssertData, l: &GuardedDistinctLaw, u: &BlockUpload) -> (r: bool)
    ensures
        r ==> pairs_by(*a, *l, *u),
{
    let AssertData::Distinct { rank, bounds, guards, value } = a else { return false };
    proof {
        reveal(pairs_by);
    }
    value.linear.constant == l.of.line.sum.c && are_points(*rank, (bounds, guards, value), &l.of, u)
}

/// Point `q` of the fact is one of the law's points and has its value. It counts there if the
/// fact's guards hold.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
spec fn pair_point(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    l: GuardedLaw,
    q: Point,
    f: (Seq<AffineData>, AffineData),
) -> bool {
    &&& q.len() == law_rank(l) && in_law(params, l, coord(q, 0), coord(q, 1)) && guards_defined(
        ma.0,
        ma.1,
        q,
        affines_den(f.0),
    )
    &&& guards_hold(ma.0, ma.1, q, affines_den(f.0)) ==> point_counts(
        b,
        params,
        l,
        coord(q, 0),
        coord(q, 1),
    )
    &&& eval_affine(ma.0, ma.1, q, f.1.den()) == Some(
        reach_value(b, params, l.line, coord(q, 0), coord(q, 1)),
    )
}

/// Every point of the fact's box is a `pair_point`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_pair_point(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    f: (u64, Seq<LinearData>, Seq<AffineData>, AffineData),
    l: GuardedLaw,
    q: Point,
)
    requires
        block_in_upload_memory(ma, b, params, u),
        points_are(f, l, u) && f.3.linear.constant == l.line.sum.c && law_reads(params, l)
            && in_box(ma.1, q, f.0 as nat, linears_den(f.1)),
    ensures
        pair_point(ma, b, params, l, q, (f.2, f.3)),
{
    lemma_box_point(ma.1, params, q, f, l, u);
    lemma_guards_read(ma, b, params, u, q, f, l);
    assert(super::guarded::reach_fits(params, l.line, coord(q, 0), coord(q, 1))) by {
        reveal(law_reads);
    }
    lemma_reach_read(ma, b, params, u, q, (f.3, l.line));
    reveal(pair_point);
}

/// Two different points that both count have different values.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_pair_apart(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    l: GuardedDistinctLaw,
    qx: (Point, Point),
    f: (Seq<AffineData>, AffineData),
)
    requires
        pairs_hold(b, params, l) && qx.0 != qx.1,
        pair_point(ma, b, params, l.of, qx.0, f) && pair_point(ma, b, params, l.of, qx.1, f),
        guards_hold(ma.0, ma.1, qx.0, affines_den(f.0)) && guards_hold(
            ma.0,
            ma.1,
            qx.1,
            affines_den(f.0),
        ),
    ensures
        eval_affine(ma.0, ma.1, qx.0, f.1.den()) != eval_affine(ma.0, ma.1, qx.1, f.1.den()),
{
    hide(guards_hold);
    hide(guards_defined);
    hide(eval_affine);
    reveal(pair_point);
    let (q, x) = qx;
    if coord(q, 0) == coord(x, 0) && coord(q, 1) == coord(x, 1) {
        assert(q =~= x);
    }
    assert(point_counts(b, params, l.of, coord(q, 0), coord(q, 1)) && point_counts(
        b,
        params,
        l.of,
        coord(x, 0),
        coord(x, 1),
    ));
    reveal(pairs_hold);
}

/// **If the law holds of the block, the fact holds in every memory that has the block where the
/// upload leaves it.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_pairs_by(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    a: AssertData,
    l: GuardedDistinctLaw,
)
    requires
        block_in_upload_memory(ma, b, params, u),
        pairs_by(a, l, u) && pairs_hold(b, params, l),
    ensures
        fact_in(ma.0, ma.1, a),
{
    reveal(pairs_by);
    if let AssertData::Distinct { rank, bounds, guards, value } = a {
        let (bs, gs, v) = (linears_den(bounds@), affines_den(guards@), value.den());
        let (f, y) = ((rank, bounds@, guards@, value), (guards@, value));
        assert(law_reads(params, l.of)) by {
            reveal(pairs_hold);
        }
        assert(a.den() == MemAssert::Distinct {
            rank: rank as nat,
            bounds: bs,
            guards: gs,
            value: v,
        }) by {
            reveal(AssertData::den);
        }
        assert forall|q: Point| #[trigger] in_box(ma.1, q, rank as nat, bs) implies guards_defined(
            ma.0,
            ma.1,
            q,
            gs,
        ) && eval_affine(ma.0, ma.1, q, v) is Some by {
            lemma_pair_point(ma, b, params, u, f, l.of, q);
            reveal(pair_point);
        }
        assert forall|q: Point, x: Point| #[trigger]
            in_box(ma.1, q, rank as nat, bs) && #[trigger] in_box(ma.1, x, rank as nat, bs) && q
                != x && guards_hold(ma.0, ma.1, q, gs) && guards_hold(
                ma.0,
                ma.1,
                x,
                gs,
            ) implies eval_affine(ma.0, ma.1, q, v) != eval_affine(ma.0, ma.1, x, v) by {
            lemma_pair_point(ma, b, params, u, f, l.of, q);
            lemma_pair_point(ma, b, params, u, f, l.of, x);
            lemma_pair_apart(ma, b, params, l, (q, x), y);
        }
        reveal(fact_in);
    }
}

} // verus!
