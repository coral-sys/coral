//! Views whose elements lie in blocks: elements that share a cell with the others of their block,
//! as the codes of a block share a scale. The shared cell is found by the block's number, so the
//! view has coordinates for it, which the element fixes.
//!
//! **The form** (`blocked`). After (item, member, element) come pairs of coordinates
//! `(block, place)`. Two guards say that a pair splits an earlier coordinate `x`, the element or a
//! part of it: `x == size * block + place`, where `place` is below `size` and the blocks are enough
//! for every value of `x`. A pair may split a part again: a matrix kept as one value is split in
//! rows and columns, and its columns in blocks.
//!
//! **The points.** By division with rest each element has at most one point
//! (`lemma_blocked_single`).
//!
//! What the cells of such a view may be is the user's rule: the copy form in `coral-plan-devices`.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
use crate::coverage::*;
use crate::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::{linear_below, linear_eq};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_index_digits;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::view_single;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_two_digits;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements: the pairs
/// `x - size * block - place` for the coordinates `x` and `(block, place) = (at, at + 1)`, or the
/// same times -1.
// verus-lint: allow(no-new-open-spec): a term compared whole
pub open spec fn split_term(x: int, at: int, size: int, up: bool) -> Affine {
    let c = if up {
        (1int, -size, -1int)
    } else {
        (-1int, size, 1int)
    };
    let terms = seq![
        (c.0, Var::Dim(DimId(x as nat))),
        (c.1, Var::Dim(DimId(at as nat))),
        (c.2, Var::Dim(DimId((at + 1) as nat))),
    ];
    Affine {
        linear: Linear { constant: 0, terms, stride_terms: Seq::empty() },
        words: Seq::empty(),
    }
}

/// The view has a pair `k`: coordinates `3 + 2 * k` and `4 + 2 * k`.
// verus-lint: allow(no-new-open-spec): one range
pub open spec fn has_pair(v: View, k: int) -> bool {
    0 <= k && 5 + 2 * k <= v.rank
}

/// The coordinate that pair `k` splits, as its first guard names it.
// verus-lint: allow(no-new-open-spec): one field, which every rule about pairs reads
pub open spec fn split_of(v: View, k: int) -> int {
    match v.guards[2 * k].linear.terms[0].1 {
        Var::Dim(d) => d.0 as int,
        Var::Param(_) | Var::ItemDiv(_) | Var::ItemMod(_) => -1,
    }
}

/// Pair `k` splits an earlier coordinate from the element on, in blocks enough for every value it
/// has.
#[verifier::opaque]
pub open spec fn split_ok(v: View, k: int) -> bool {
    let (x, at) = (split_of(v, k), 3 + 2 * k);
    let (blocks, size) = (v.bounds[at].constant, v.bounds[at + 1].constant);
    &&& 2 <= x < at && 1 <= size
    &&& v.bounds[at] == lin_c(blocks) && v.bounds[at + 1] == lin_c(size) && v.bounds[x].constant
        <= size * blocks
    &&& v.guards[2 * k] == split_term(x, at, size, true) && v.guards[2 * k + 1] == split_term(
        x,
        at,
        size,
        false,
    )
}

/// The view's first three coordinates, without guards.
// verus-lint: allow(no-new-open-spec): three fields replaced
pub open spec fn whole(v: View) -> View {
    View { rank: 3, bounds: v.bounds.take(3), guards: Seq::empty(), ..v }
}

/// **View `v` is in blocks**: `items` items of `members` members of `len` elements, then pairs of
/// coordinates that split the element. It names no lane.
#[verifier::opaque]
pub open spec fn blocked(v: View, items: Affine, members: Affine, len: int) -> bool {
    &&& v.rank >= 5 && v.rank % 2 == 1 && v.bounds.len() == v.rank && v.guards.len() == v.rank - 3
    &&& plain(whole(v), items, members) && v.bounds[2] == lin_c(len) && v.lane == lin_c(0)
    &&& forall|k: int| has_pair(v, k) ==> #[trigger] split_ok(v, k)
}

// ---------------------------------------------------------------- The points of a pair
/// Pair `k` at point `pt`: the split coordinate is `size * block + place`, both in their bounds.
#[verifier::opaque]
pub open spec fn split_at(v: View, pt: Point, k: int) -> bool {
    let (x, at) = (split_of(v, k), 3 + 2 * k);
    let size = v.bounds[at + 1].constant;
    &&& at + 1 < pt.len() && 2 <= x < at
    &&& 0 <= pt[at] < v.bounds[at].constant && 0 <= pt[at + 1] < size && pt[x] == size * pt[at]
        + pt[at + 1]
}

/// The sum of three coordinates times their coefficients.
proof fn lemma_three_terms(args: Args, pt: Point, l: Linear, d: (int, int, int))
    requires
        0 <= d.0 < pt.len() && 0 <= d.1 < pt.len() && 0 <= d.2 < pt.len(),
        l.constant == 0 && l.stride_terms.len() == 0 && l.terms.len() == 3,
        l.terms[0].1 == Var::Dim(DimId(d.0 as nat)) && l.terms[1].1 == Var::Dim(DimId(d.1 as nat))
            && l.terms[2].1 == Var::Dim(DimId(d.2 as nat)),
    ensures
        eval_linear(args, pt, l) == Some(
            l.terms[0].0 * pt[d.0] + l.terms[1].0 * pt[d.1] + l.terms[2].0 * pt[d.2],
        ),
{
    reveal_with_fuel(sum_terms, 4);
    reveal_with_fuel(sum_strides, 1);
}

/// The value of a pair's guard.
proof fn lemma_split_term(m: Mem, args: Args, pt: Point, x: int, at: int, size: int, up: bool)
    requires
        0 <= x < pt.len() && 0 <= at && at + 1 < pt.len(),
    ensures
        eval_affine(m, args, pt, split_term(x, at, size, up)) == Some(
            if up {
                pt[x] - size * pt[at] - pt[at + 1]
            } else {
                size * pt[at] + pt[at + 1] - pt[x]
            },
        ),
{
    let a = split_term(x, at, size, up);
    lemma_three_terms(args, pt, a.linear, (x, at, at + 1));
    lemma_mul_unary_negation(size, pt[at]);
    lemma_mul_unary_negation(1, pt[x]);
    lemma_mul_unary_negation(1, pt[at + 1]);
    let ts = a.linear.terms;
    if up {
        assert(ts[0].0 == 1 && ts[0].0 * pt[x] == 1int * pt[x]);
        assert(ts[1].0 == -size && ts[1].0 * pt[at] == (-size) * pt[at]);
        assert(ts[2].0 == -1 && ts[2].0 * pt[at + 1] == (-1int) * pt[at + 1]);
    } else {
        assert(ts[0].0 == -1 && ts[0].0 * pt[x] == (-1int) * pt[x]);
        assert(ts[1].0 == size && ts[1].0 * pt[at] == size * pt[at]);
        assert(ts[2].0 == 1 && ts[2].0 * pt[at + 1] == 1int * pt[at + 1]);
    }
    assert(sum_words(m, args, pt, a.words, a.words.len()) == Some(0int));
}

/// `x` is below the value of `b` at `pt`, and not negative.
spec fn below_bound(args: Args, pt: Point, b: Linear, x: int) -> bool {
    eval_linear(args, pt, b) matches Some(n) && 0 <= x < n
}

/// `g` has a value at `pt`, and it is not negative.
spec fn guard_holds(m: Mem, args: Args, pt: Point, g: Affine) -> bool {
    eval_affine(m, args, pt, g) matches Some(y) && y >= 0
}

/// A pair at a point of the box where its guards hold, and the other way round.
proof fn lemma_split_at(m: Mem, args: Args, v: View, pt: Point, k: int)
    requires
        split_ok(v, k),
        has_pair(v, k),
        pt.len() == v.rank && v.bounds.len() == v.rank && v.guards.len() == v.rank - 3,
    ensures
        split_at(v, pt, k) <==> {
            &&& below_bound(args, pt, v.bounds[3 + 2 * k], pt[3 + 2 * k]) && below_bound(
                args,
                pt,
                v.bounds[4 + 2 * k],
                pt[4 + 2 * k],
            )
            &&& guard_holds(m, args, pt, v.guards[2 * k]) && guard_holds(
                m,
                args,
                pt,
                v.guards[2 * k + 1],
            )
        },
{
    reveal(split_ok);
    reveal(split_at);
    let (x, at) = (split_of(v, k), 3 + 2 * k);
    let size = v.bounds[at + 1].constant;
    lemma_const_at(args, pt, v.bounds[at].constant);
    lemma_const_at(args, pt, size);
    lemma_split_term(m, args, pt, x, at, size, true);
    lemma_split_term(m, args, pt, x, at, size, false);
}

/// The shape of a view in blocks, and pair `k` of it.
proof fn lemma_pair(v: View, items: Affine, members: Affine, len: int, k: int)
    requires
        blocked(v, items, members, len),
    ensures
        v.rank >= 5 && v.rank % 2 == 1 && v.bounds.len() == v.rank && v.guards.len() == v.rank - 3,
        has_pair(v, k) ==> split_ok(v, k),
{
    reveal(blocked);
}

/// Every guard of a view in blocks has a value at a point of its length.
pub proof fn lemma_guards_defined(m: Mem, args: Args, v: View, x: (Affine, Affine, int), pt: Point)
    requires
        blocked(v, x.0, x.1, x.2),
        pt.len() == v.rank,
    ensures
        guards_defined(m, args, pt, v.guards),
{
    assert forall|g: int| 0 <= g < v.guards.len() implies (#[trigger] eval_affine(
        m,
        args,
        pt,
        v.guards[g],
    )) is Some by {
        let k = g / 2;
        lemma_pair(v, x.0, x.1, x.2, k);
        assert(has_pair(v, k));
        reveal(split_ok);
        let (y, at, size) = (split_of(v, k), 3 + 2 * k, v.bounds[4 + 2 * k].constant);
        lemma_split_term(m, args, pt, y, at, size, true);
        lemma_split_term(m, args, pt, y, at, size, false);
        assert(g == 2 * k || g == 2 * k + 1);
    }
}

/// No guard of a view in blocks loads a word.
pub proof fn lemma_guard_words(v: View, x: (Affine, Affine, int), g: int)
    requires
        blocked(v, x.0, x.1, x.2),
        0 <= g < v.guards.len(),
    ensures
        v.guards[g].words.len() == 0,
{
    let k = g / 2;
    lemma_pair(v, x.0, x.1, x.2, k);
    assert(has_pair(v, k));
    reveal(split_ok);
    assert(g == 2 * k || g == 2 * k + 1);
}

/// The bounds of a view in blocks: the member count, a constant for the element, and constants
/// after it.
pub proof fn lemma_blocked_bounds(v: View, items: Affine, members: Affine, len: int)
    requires
        blocked(v, items, members, len),
    ensures
        v.rank >= 5 && v.bounds.len() == v.rank && bounds_in_order(v),
        members.words.len() == 0 && v.bounds[1] == members.linear && v.bounds[2] == lin_c(len),
{
    reveal(blocked);
    reveal(plain);
    assert(whole(v).bounds[1] == v.bounds[1]);
    assert forall|d: int| 3 <= d < v.rank implies linear_dims_below(
        #[trigger] v.bounds[d],
        d as nat,
    ) by {
        let k = (d - 3) / 2;
        assert(has_pair(v, k) && split_ok(v, k));
        reveal(split_ok);
        assert(d == 3 + 2 * k || d == 4 + 2 * k);
    }
}

/// At a point of the view, pair `k` splits its coordinate.
pub proof fn lemma_point_splits(
    m: Mem,
    args: Args,
    v: View,
    x: (Affine, Affine, int),
    pt: Point,
    k: int,
)
    requires
        blocked(v, x.0, x.1, x.2),
        point_ok(m, args, v, pt),
        has_pair(v, k),
    ensures
        split_at(v, pt, k),
{
    lemma_pair(v, x.0, x.1, x.2, k);
    lemma_split_at(m, args, v, pt, k);
    assert(eval_linear(args, pt, v.bounds[3 + 2 * k]) is Some && eval_linear(
        args,
        pt,
        v.bounds[4 + 2 * k],
    ) is Some);
    assert(eval_affine(m, args, pt, v.guards[2 * k]) is Some && eval_affine(
        m,
        args,
        pt,
        v.guards[2 * k + 1],
    ) is Some);
}

/// Two points that a pair splits alike agree on it.
proof fn lemma_split_same(v: View, a: Point, b: Point, k: int)
    requires
        split_at(v, a, k) && split_at(v, b, k),
        a[split_of(v, k)] == b[split_of(v, k)],
    ensures
        a[3 + 2 * k] == b[3 + 2 * k] && a[4 + 2 * k] == b[4 + 2 * k],
{
    reveal(split_at);
    let (at, size) = (3 + 2 * k, v.bounds[4 + 2 * k].constant);
    lemma_mul_is_commutative(size, a[at]);
    lemma_mul_is_commutative(size, b[at]);
    lemma_two_digits(size, a[at], a[at + 1], b[at], b[at + 1]);
}

/// Points of one item, member and element agree on the coordinates of the first `n` pairs.
proof fn lemma_same_upto(v: View, a: Point, b: Point, n: nat)
    requires
        same_element(a, b),
        n > 0 ==> has_pair(v, n - 1),
        forall|k: int| has_pair(v, k) ==> #[trigger] split_at(v, a, k) && split_at(v, b, k),
    ensures
        forall|d: int| 0 <= d < 3 + 2 * n ==> a[d] == b[d],
    decreases n,
{
    if n > 0 {
        let k = n - 1;
        assert(has_pair(v, k));
        lemma_same_upto(v, a, b, k as nat);
        assert(split_at(v, a, k));
        assert(split_at(v, b, k));
        assert(2 <= split_of(v, k) < 3 + 2 * k) by {
            reveal(split_at);
        }
        lemma_split_same(v, a, b, k);
    }
}

/// Two points of one item, member and element are one point.
pub proof fn lemma_two_points(
    m: Mem,
    args: Args,
    v: View,
    x: (Affine, Affine, int),
    a: Point,
    b: Point,
)
    requires
        blocked(v, x.0, x.1, x.2),
        point_ok(m, args, v, a) && point_ok(m, args, v, b),
        same_element(a, b),
    ensures
        a == b,
{
    lemma_pair(v, x.0, x.1, x.2, 0);
    assert forall|k: int| has_pair(v, k) implies #[trigger] split_at(v, a, k) && split_at(
        v,
        b,
        k,
    ) by {
        lemma_point_splits(m, args, v, x, a, k);
        lemma_point_splits(m, args, v, x, b, k);
    }
    lemma_same_upto(v, a, b, ((v.rank - 3) / 2) as nat);
    assert(a =~= b);
}

/// **An element has one point.**
pub proof fn lemma_blocked_single(
    m: Mem,
    args: Args,
    v: View,
    items: Affine,
    members: Affine,
    len: int,
)
    requires
        blocked(v, items, members, len),
    ensures
        view_single(v, args, m),
{
    reveal(view_single);
    assert forall|a: Point, b: Point|
        #![trigger point_ok(m, args, v, a), point_ok(m, args, v, b)]
        point_ok(m, args, v, a) && point_ok(m, args, v, b) && same_element(a, b) implies a == b by {
        lemma_two_points(m, args, v, (items, members, len), a, b);
    }
}

// ---------------------------------------------------------------- Executable
/// The coordinates after the element are not pairs that split it.
pub const BLOCK_SHAPE: &'static str =
    "a view in blocks does not split its element by pairs of guards `x == size * block + place`, in constant bounds";

/// Some element has no block.
pub const BLOCK_SHORT: &'static str = "a view in blocks has fewer blocks than its elements need";

/// A lane of a byte.
pub const BLOCK_LANE: &'static str =
    "a view in blocks names a lane of a byte, and no format says how many it has";

/// The guard is `split_term(x, at, size, up)`.
fn check_split_term(a: &AffineData, x: u64, at: u64, size: i64, up: bool) -> (ok: bool)
    requires
        at < u64::MAX && size >= 1,
    ensures
        ok ==> a.den() == split_term(x as int, at as int, size as int, up),
{
    let l = &a.linear;
    if !a.words.is_empty() || !l.stride_terms.is_empty() || l.constant != 0 || l.terms.len() != 3 {
        return false;
    }
    let c = if up {
        (1i64, -size, -1i64)
    } else {
        (-1i64, size, 1i64)
    };
    let ok = match (&l.terms[0].1, &l.terms[1].1, &l.terms[2].1) {
        (VarData::Dim(p), VarData::Dim(q), VarData::Dim(r)) => *p == x && *q == at && *r == at + 1,
        _ => false,
    };
    if !ok || l.terms[0].0 != c.0 || l.terms[1].0 != c.1 || l.terms[2].0 != c.2 {
        return false;
    }
    proof {
        let want = split_term(x as int, at as int, size as int, up);
        assert(a.den().linear.terms =~= want.linear.terms);
        assert(a.den().linear.stride_terms =~= want.linear.stride_terms);
        assert(a.den().words =~= want.words);
    }
    true
}

/// The view data in the core's terms, field by field.
pub proof fn lemma_view_den(v: ViewData)
    ensures
        v.den().rank == v.rank && v.den().bounds == linears_den(v.bounds@) && v.den().guards
            == affines_den(v.guards@),
        v.den().cells == cells_den(v.cells@) && v.den().write_units == cells_den(v.write_units@)
            && v.den().lane == v.lane.den(),
{
    reveal(ViewData::den);
}

/// `split_ok` at pair `k`, or why not; the coordinate it splits.
fn find_split_coordinate(v: &ViewData, k: usize) -> (r: Result<usize, &'static str>)
    requires
        has_pair(v.den(), k as int),
        v.rank == v.bounds@.len() && v.guards@.len() == v.rank - 3,
    ensures
        r matches Ok(x) ==> split_ok(v.den(), k as int) && x == split_of(v.den(), k as int) && 2
            <= x < 3 + 2 * k,
{
    proof {
        lemma_view_den(*v);
        reveal(split_ok);
    }
    let ranked = v.bounds.len();
    assert(5 + 2 * k <= ranked);
    let at = 3 + 2 * k;
    let g = &v.guards[2 * k];
    if g.linear.terms.is_empty() {
        return Err(BLOCK_SHAPE);
    }
    let x = match g.linear.terms[0].1 {
        VarData::Dim(x) => x,
        _ => return Err(BLOCK_SHAPE),
    };
    if x < 2 || x >= at as u64 {
        return Err(BLOCK_SHAPE);
    }
    let (blocks, size) = (v.bounds[at].constant, v.bounds[at + 1].constant);
    if size < 1 || !check_is_constant_linear(&v.bounds[at], blocks as i128)
        || !check_is_constant_linear(&v.bounds[at + 1], size as i128) {
        return Err(BLOCK_SHAPE);
    }
    if !check_split_term(g, x, at as u64, size, true) || !check_split_term(
        &v.guards[2 * k + 1],
        x,
        at as u64,
        size,
        false,
    ) {
        return Err(BLOCK_SHAPE);
    }
    {
        let room = match size.checked_mul(blocks) {
            Some(room) => room,
            None => return Err(BLOCK_SHORT),
        };
        if v.bounds[x as usize].constant > room {
            return Err(BLOCK_SHORT);
        }
    }
    proof {
        let d = v.den();
        assert(d.guards[2 * k as int] == g.den() && g.den().linear.terms[0].1
            == g.linear.terms@[0].1.den());
        assert(d.bounds[at as int] == v.bounds@[at as int].den() && d.bounds[at + 1] == v.bounds@[at
            + 1].den() && d.bounds[x as int] == v.bounds@[x as int].den());
        assert(d.guards[2 * k + 1] == v.guards@[2 * k + 1].den());
    }
    Ok(x as usize)
}

/// The first three coordinates are plain.
fn check_whole_view_plain(v: &ViewData, items: &AffineData, members: &AffineData) -> (ok: bool)
    requires
        v.bounds@.len() >= 3,
    ensures
        ok ==> plain(whole(v.den()), items.den(), members.den()),
{
    if !items.words.is_empty() || !members.words.is_empty() {
        return false;
    }
    proof {
        lemma_view_den(*v);
        reveal(plain);
        let w = whole(v.den());
        assert(w.bounds[0] == v.bounds@[0].den() && w.bounds[1] == v.bounds@[1].den() && w.bounds[2]
            == v.bounds@[2].den());
        assert(items.den().words.len() == items.words@.len() && members.den().words.len()
            == members.words@.len());
    }
    linear_eq(&v.bounds[0], &items.linear) && linear_eq(&v.bounds[1], &members.linear)
        && linear_below(&v.bounds[0], 0) && linear_below(&v.bounds[1], 1) && linear_below(
        &v.bounds[2],
        2,
    )
}

/// `blocked`, or why not; the coordinate each pair splits.
pub fn find_block_splits(
    v: &ViewData,
    items: &AffineData,
    members: &AffineData,
    len: u64,
    steps: &mut u64,
) -> (r: Result<Vec<usize>, &'static str>)
    ensures
        r matches Ok(xs) ==> {
            &&& blocked(v.den(), items.den(), members.den(), len as int) && v.rank
                == v.bounds@.len() && v.rank == 3 + 2 * xs@.len()
            &&& v.rank <= usize::MAX
            &&& forall|k: int|
                0 <= k < xs@.len() ==> #[trigger] xs@[k] == split_of(v.den(), k) && 2 <= xs@[k] < 3
                    + 2 * k
        },
{
    let r = v.bounds.len();
    if r < 5 || r % 2 != 1 || r as u64 != v.rank || v.guards.len() != r - 3
        || !check_is_constant_linear(&v.bounds[2], len as i128) || !check_whole_view_plain(
        v,
        items,
        members,
    ) {
        return Err(BLOCK_SHAPE);
    }
    if !check_is_constant_linear(&v.lane, 0) {
        return Err(BLOCK_LANE);
    }
    proof {
        lemma_view_den(*v);
    }
    let n = (r - 3) / 2;
    let mut xs: Vec<usize> = Vec::new();
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n,
            v.den().rank == v.rank && v.rank == v.bounds@.len() && v.rank == 3 + 2 * n
                && v.guards@.len() == v.rank - 3,
            xs@.len() == k,
            forall|j: int| 0 <= j < k ==> #[trigger] split_ok(v.den(), j),
            forall|j: int|
                0 <= j < k ==> #[trigger] xs@[j] == split_of(v.den(), j) && 2 <= xs@[j] < 3 + 2 * j,
        decreases n - k,
    {
        *steps = steps.saturating_add(1);
        let x = find_split_coordinate(v, k)?;
        xs.push(x);
        k += 1;
    }
    proof {
        reveal(blocked);
        assert(v.den().bounds[2] == v.bounds@[2].den());
        assert forall|j: int| has_pair(v.den(), j) implies #[trigger] split_ok(v.den(), j) by {
            assert(0 <= j < n);
        }
    }
    Ok(xs)
}

} // verus!
