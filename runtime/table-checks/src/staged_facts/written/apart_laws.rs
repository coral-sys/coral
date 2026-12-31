//! **No value of one line is a value of another** ([`ApartLaw`]). This law backs a fact that two
//! families of numbers have none in common, such as the units that the batched requests write and
//! those that others read. In the second family only the rows whose guard is not below 0 count.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::laws::{is_affine, is_box, IndexedWordSum, IndexSum};
use super::super::record_uploads::BlockUpload;
#[cfg(verus_keep_ghost)]
use super::super::{
    eval::params_are,
    fact_in,
    record_check::{block_in, parts_inside},
    record_uploads::upload_ends,
};
#[cfg(verus_keep_ghost)]
use super::laws::{
    affine_is, box_is, names_param_of, lemma_box_item, lemma_line_read, line_fits, line_value,
    item_of, sum_value,
};
use coral_plan_ir::data::{AssertData, FamilyData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{affines_den, linears_den, AffineData};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Env};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    eval_affine, guards_defined, guards_hold, holds, in_box, Args, Family, Mem, MemAssert, Names,
    Point,
};
use vstd::prelude::*;

verus! {

/// The law that `left` at a row of `0 .. left_count` never equals `right` at a row of `0 ..
/// right_count` where `guard` is not below 0.
pub struct ApartLaw {
    /// How many rows the first family has.
    pub left_count: IndexSum,
    /// Its numbers.
    pub left: IndexedWordSum,
    /// How many rows the second family has.
    pub right_count: IndexSum,
    /// Which rows of the second family count: those where this is not below 0.
    pub guard: IndexedWordSum,
    /// Its numbers.
    pub right: IndexedWordSum,
}

/// The law is true of block `b` under `params`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn apart_holds(b: Seq<u8>, params: Seq<i64>, l: ApartLaw) -> bool {
    &&& names_param_of(params, l.left_count.by) && names_param_of(params, l.right_count.by)
    &&& forall|d: int|
        0 <= d < sum_value(l.left_count, params, 0) ==> #[trigger] line_fits(params, l.left, d)
    &&& forall|x: int|
        0 <= x < sum_value(l.right_count, params, 0) ==> #[trigger] line_fits(params, l.right, x)
            && line_fits(params, l.guard, x)
    &&& forall|d: int, x: int|
        0 <= d < sum_value(l.left_count, params, 0) && 0 <= x < sum_value(l.right_count, params, 0)
            && line_value(b, params, l.guard, x) >= 0 ==> #[trigger] line_value(
            b,
            params,
            l.left,
            d,
        ) != #[trigger] line_value(b, params, l.right, x)
}

/// Family `f` is the values of `line` over `rows`, or over those whose guard is not below 0.
#[verifier::opaque]
pub open spec fn family_is(
    f: FamilyData,
    counts: IndexSum,
    line: IndexedWordSum,
    guard: Option<IndexedWordSum>,
    u: BlockUpload,
) -> bool {
    &&& f.rank == 1 && box_is(f.bounds@, 1, counts) && f.value.linear.constant == line.sum.c
        && affine_is(f.value, 1, line, u)
    &&& match guard {
        Some(g) => f.guards@.len() == 1 && f.guards@[0].linear.constant == g.sum.c && affine_is(
            f.guards@[0],
            1,
            g,
            u,
        ),
        None => f.guards@.len() == 0,
    }
}

/// Decides `family_is`.
fn is_family(
    f: &FamilyData,
    counts: &IndexSum,
    line: &IndexedWordSum,
    guard: Option<&IndexedWordSum>,
    u: &BlockUpload,
) -> (r: bool)
    ensures
        r ==> family_is(
            *f,
            *counts,
            *line,
            match guard {
                Some(g) => Some(*g),
                None => None,
            },
            *u,
        ),
{
    if f.rank != 1 || !is_box(f.bounds.as_slice(), 1, counts) || f.value.linear.constant
        != line.sum.c || !is_affine(&f.value, 1, line, u) {
        return false;
    }
    proof {
        reveal(family_is);
    }
    match guard {
        Some(g) => f.guards.len() == 1 && f.guards[0].linear.constant == g.sum.c && is_affine(
            &f.guards[0],
            1,
            g,
            u,
        ),
        None => f.guards.is_empty(),
    }
}

/// The two families of a fact are the law's, the unguarded one first.
// verus-lint: allow(no-new-open-spec): two families
pub open spec fn families_are(
    left: FamilyData,
    right: FamilyData,
    l: ApartLaw,
    u: BlockUpload,
) -> bool {
    family_is(left, l.left_count, l.left, None, u) && family_is(
        right,
        l.right_count,
        l.right,
        Some(l.guard),
        u,
    )
}

/// **Fact `a` is law `l`**, whichever of its families comes first.
#[verifier::opaque]
pub open spec fn apart_by(a: AssertData, l: ApartLaw, u: BlockUpload) -> bool {
    a matches AssertData::Apart { left, right } && (families_are(left, right, l, u) || families_are(
        right,
        left,
        l,
        u,
    ))
}

/// Decides `apart_by`.
pub fn is_apart(a: &AssertData, l: &ApartLaw, u: &BlockUpload) -> (r: bool)
    ensures
        r ==> apart_by(*a, *l, *u),
{
    let AssertData::Apart { left, right } = a else { return false };
    proof {
        reveal(apart_by);
    }
    are_families(left, right, l, u) || are_families(right, left, l, u)
}

/// Decides `families_are`.
fn are_families(left: &FamilyData, right: &FamilyData, l: &ApartLaw, u: &BlockUpload) -> (r: bool)
    ensures
        r ==> families_are(*left, *right, *l, *u),
{
    is_family(left, &l.left_count, &l.left, None, u) && is_family(
        right,
        &l.right_count,
        &l.right,
        Some(&l.guard),
        u,
    )
}

/// Point `q` of a family is row `item_of(q)`. Its guards can be read, and where they hold, the
/// row's guard is not below 0. Its value is the row's.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
spec fn member(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    f: (Family, IndexSum, IndexedWordSum),
    guard: Option<IndexedWordSum>,
    q: Point,
) -> bool {
    &&& guards_defined(ma.0, ma.1, q, f.0.guards) && 0 <= item_of(q) < sum_value(f.1, params, 0)
    &&& guards_hold(ma.0, ma.1, q, f.0.guards) ==> (guard matches Some(g) ==> line_value(
        b,
        params,
        g,
        item_of(q),
    ) >= 0)
    &&& eval_affine(ma.0, ma.1, q, f.0.value) == Some(line_value(b, params, f.2, item_of(q)))
}

/// The guards of a family's fact are the one guard `guard`, or none if there is none.
#[verifier::opaque]
spec fn guards_are(gs: Seq<AffineData>, guard: Option<IndexedWordSum>, u: BlockUpload) -> bool {
    match guard {
        Some(g) => gs.len() == 1 && gs[0].linear.constant == g.sum.c && affine_is(gs[0], 1, g, u),
        None => gs.len() == 0,
    }
}

/// The guard can be read, and where it holds, the row's guard is not below 0.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_member_guard(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    x: (Seq<AffineData>, Option<IndexedWordSum>),
    q: Point,
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        guards_are(x.0, x.1, u) && q.len() == 1 && (x.1 matches Some(g) ==> line_fits(
            params,
            g,
            item_of(q),
        )),
    ensures
        guards_defined(ma.0, ma.1, q, affines_den(x.0)),
        guards_hold(ma.0, ma.1, q, affines_den(x.0)) ==> (x.1 matches Some(g) ==> line_value(
            b,
            params,
            g,
            item_of(q),
        ) >= 0),
{
    reveal(guards_are);
    let gs = affines_den(x.0);
    if let Some(g) = x.1 {
        lemma_line_read(ma, b, params, u, q, (x.0[0], g));
        assert(gs[0] == x.0[0].den() && gs.len() == 1);
    }
}

/// Each point of a family's box is a `member`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_member(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    x: (FamilyData, IndexSum, IndexedWordSum, Option<IndexedWordSum>),
    q: Point,
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        family_is(x.0, x.1, x.2, x.3, u) && names_param_of(params, x.1.by) && in_box(
            ma.1,
            q,
            x.0.den().rank,
            x.0.den().bounds,
        ),
        forall|d: int|
            0 <= d < sum_value(x.1, params, 0) ==> #[trigger] line_fits(params, x.2, d) && (
            x.3 matches Some(g) ==> line_fits(params, g, d)),
    ensures
        member(ma, b, params, (x.0.den(), x.1, x.2), x.3, q),
{
    let (f, counts, line, guard) = x;
    assert(f.rank == 1 && box_is(f.bounds@, 1, counts) && f.value.linear.constant == line.sum.c
        && affine_is(f.value, 1, line, u) && guards_are(f.guards@, guard, u)) by {
        reveal(family_is);
        reveal(guards_are);
    }
    lemma_box_item(ma.1, params, q, f.bounds@, 1, counts);
    assert(line_fits(params, line, item_of(q)));
    lemma_line_read(ma, b, params, u, q, (f.value, line));
    lemma_member_guard(ma, b, params, u, (f.guards@, guard), q);
    assert(member(ma, b, params, (f.den(), counts, line), guard, q)) by {
        reveal(member);
    }
}

/// **If the law holds of block `b`, the fact holds in every memory that has the block where the
/// upload leaves it.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_apart_by(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    a: AssertData,
    l: ApartLaw,
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        apart_by(a, l, u) && apart_holds(b, params, l),
    ensures
        fact_in(ma.0, ma.1, a),
{
    reveal(apart_by);
    if let AssertData::Apart { left: one, right: other } = a {
        let (left, right) = if families_are(one, other, l, u) {
            (one, other)
        } else {
            (other, one)
        };
        let (f, g) = (left.den(), right.den());
        assert(a.den() == MemAssert::Apart { left: f, right: g } || a.den() == MemAssert::Apart {
            left: g,
            right: f,
        }) by {
            reveal(AssertData::den);
        }
        assert forall|q: Point| #[trigger] in_box(ma.1, q, f.rank, f.bounds) implies member(
            ma,
            b,
            params,
            (f, l.left_count, l.left),
            None,
            q,
        ) by {
            reveal(apart_holds);
            lemma_member(ma, b, params, u, (left, l.left_count, l.left, None), q);
        }
        assert forall|q: Point| #[trigger] in_box(ma.1, q, g.rank, g.bounds) implies member(
            ma,
            b,
            params,
            (g, l.right_count, l.right),
            Some(l.guard),
            q,
        ) by {
            reveal(apart_holds);
            lemma_member(ma, b, params, u, (right, l.right_count, l.right, Some(l.guard)), q);
        }
        lemma_apart_in(ma, b, params, a, l, (f, g));
    }
}

/// Derives `fact_in` from the members of the two families.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_apart_in(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    a: AssertData,
    l: ApartLaw,
    fg: (Family, Family),
)
    requires
        apart_holds(b, params, l) && (a.den() == (MemAssert::Apart { left: fg.0, right: fg.1 })
            || a.den() == (MemAssert::Apart { left: fg.1, right: fg.0 })),
        forall|q: Point| #[trigger]
            in_box(ma.1, q, fg.0.rank, fg.0.bounds) ==> member(
                ma,
                b,
                params,
                (fg.0, l.left_count, l.left),
                None,
                q,
            ),
        forall|q: Point| #[trigger]
            in_box(ma.1, q, fg.1.rank, fg.1.bounds) ==> member(
                ma,
                b,
                params,
                (fg.1, l.right_count, l.right),
                Some(l.guard),
                q,
            ),
    ensures
        fact_in(ma.0, ma.1, a),
{
    let (f, g) = fg;
    assert forall|q: Point| #[trigger] in_box(ma.1, q, f.rank, f.bounds) implies guards_defined(
        ma.0,
        ma.1,
        q,
        f.guards,
    ) && eval_affine(ma.0, ma.1, q, f.value) is Some by {
        assert(member(ma, b, params, (f, l.left_count, l.left), None, q));
        reveal(member);
    }
    assert forall|q: Point| #[trigger] in_box(ma.1, q, g.rank, g.bounds) implies guards_defined(
        ma.0,
        ma.1,
        q,
        g.guards,
    ) && eval_affine(ma.0, ma.1, q, g.value) is Some by {
        assert(member(ma, b, params, (g, l.right_count, l.right), Some(l.guard), q));
        reveal(member);
    }
    assert forall|q: Point, x: Point| #[trigger]
        in_box(ma.1, q, f.rank, f.bounds) && #[trigger] in_box(ma.1, x, g.rank, g.bounds)
            && guards_hold(ma.0, ma.1, q, f.guards) && guards_hold(
            ma.0,
            ma.1,
            x,
            g.guards,
        ) implies eval_affine(ma.0, ma.1, q, f.value) != eval_affine(ma.0, ma.1, x, g.value) by {
        assert(member(ma, b, params, (f, l.left_count, l.left), None, q) && member(
            ma,
            b,
            params,
            (g, l.right_count, l.right),
            Some(l.guard),
            x,
        ));
        reveal(member);
        reveal(apart_holds);
        assert(line_value(b, params, l.left, item_of(q)) != line_value(
            b,
            params,
            l.right,
            item_of(x),
        ));
    }
    reveal(fact_in);
}

} // verus!
