//! Codes that share a scale: an element is one number, the code times its scale, and has two cells.
//! Which scale belongs to which code is one of three laws:
//!
//! | Word | The scale of element `k` of row `t` |
//! |---|---|
//! | [`by_row`] | `scales[t][k / group]` |
//! | [`by_group`] | `scales[k / group][t]` |
//! | [`by_blocks`], [`flat_by_blocks`] | `scales[t / rows][k / group]` |
use crate::boxes::{bounds, Bounds, CellAt, ViewOf};
#[cfg(verus_keep_ghost)]
use crate::buffer::element_at;
use crate::buffer::{size, Buf};
#[cfg(verus_keep_ghost)]
use crate::num::always;
use crate::num::{add, first, mul, refused, Coord, IntoNum, Num};
#[cfg(verus_keep_ghost)]
use crate::split::{bound_is, ties_parts};
use coral_plan_ir::data::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_associative, lemma_mul_is_distributive_add};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

impl ViewOf {
    /// An element is the number that its code and `scale` hold together: the code times the scale.
    /// A store of it writes the code alone. Refused: a pair of formats that no number format is
    /// made of.
    pub fn scaled(mut self, scale: CellAt) -> (r: ViewOf)
        ensures
            r.ok() ==> self.ok() && scale.ok() && self.view(false).cells.len() == 1 && r.lives()
                == self.lives() && self.of_codes(scale) is Some && forall|w: bool| #[trigger]
                r.view(w) == (View {
                    cells: self.view(w).cells.push(scale.cell()),
                    codec: CodecId(self.of_codes(scale)->Some_0 as nat),
                    ..self.view(w)
                }),
    {
        let ghost before = self;
        let both = match self.of.format.scaled {
            Some((with, both)) if with == scale.format.codec && self.codec
                == self.of.format.codec => Some(both),
            _ => None,
        };
        match (both, scale.offset.data()) {
            (Some(both), Ok(offset)) if self.cells.len() == 1 => {
                self.cells.push(
                    CellData { buffer: scale.buffer.ix, offset, width: scale.format.bits / 8 },
                );
                self.codec = both;
                assert(cells_den(self.cells@) =~= cells_den(before.cells@).push(scale.cell()));
                assert(self.cells@[0] == before.cells@[0]);
            },
            _ => {
                self.refused = first(
                    self.refused,
                    Some("no number is made of these codes and scales"),
                );
            },
        }
        self
    }

    /// The number of the format that an element of this view and `scale` have together.
    pub closed spec fn of_codes(self, scale: CellAt) -> Option<u64> {
        match self.of.format.scaled {
            Some((with, both)) if with == scale.format.codec && self.codec
                == self.of.format.codec => Some(both),
            _ => None,
        }
    }
}

/// The elements of a row; 1 where a row has one element.
fn row(x: Buf) -> (r: usize)
    ensures
        r == x.len.unwrap_or(1),
{
    x.len.unwrap_or(1)
}

/// [`element_at`] of a row and a place that both have a value.
spec fn byte_of(x: Buf, t: Option<int>, e: Option<int>) -> Option<int> {
    match (t, e) {
        (Some(t), Some(e)) => Some(element_at(x, t, e)),
        _ => None,
    }
}

/// Element `e` of row `t`.
fn at<T: IntoNum, E: IntoNum>(x: Buf, t: T, e: E) -> (r: CellAt)
    ensures
        r.ok() ==> r.cell().buffer == BufferId(x.ix.0 as nat) && forall|
            m: Mem,
            args: Args,
            pt: Point,
        | #[trigger]
            eval_affine(m, args, pt, r.cell().offset) == byte_of(
                x,
                t.val(m, args, pt),
                e.val(m, args, pt),
            ),
{
    proof {
        reveal(always::<usize>);
    }
    let width = size(x.format);
    let apart = mul(width.again(), x.stride);
    let before = mul(apart, t);
    let own = mul(width, e);
    let sum = add(before, own);
    let r = x.byte(sum);
    proof {
        if r.ok() {
            let (w, s) = ((x.format.bits / 8) as int, x.stride as int);
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                eval_affine(m, args, pt, r.cell().offset) == byte_of(
                    x,
                    t.val(m, args, pt),
                    e.val(m, args, pt),
                ) by {
                assert(width.val(m, args, pt) == Some(w));
                assert(apart.says(m, args, pt) == apart.val(m, args, pt));
                assert(before.says(m, args, pt) == before.val(m, args, pt));
                assert(own.says(m, args, pt) == own.val(m, args, pt));
                assert(sum.says(m, args, pt) == sum.val(m, args, pt));
                if let (Some(a), Some(b)) = (t.val(m, args, pt), e.val(m, args, pt)) {
                    lemma_mul_is_associative(w, s, a);
                    lemma_mul_is_distributive_add(w, s * a, b);
                }
            }
        }
    }
    r
}

/// The view `v` shows at each of its points one number: the element of `codes` in the row and at
/// the place that `code` says of the point, times the element of `scales` in the row and at the
/// place that `scale` says.
// verus-lint: allow(no-new-open-spec): which scale belongs to which code, which a reader of a contract reads
#[verifier::opaque]
pub open spec fn shows_scaled(
    v: View,
    codes: Buf,
    scales: Buf,
    code: spec_fn(Point) -> (int, int),
    scale: spec_fn(Point) -> (int, int),
) -> bool {
    &&& v.cells.len() == 2 && v.cells[0].buffer == BufferId(codes.ix.0 as nat) && v.cells[1].buffer
        == BufferId(scales.ix.0 as nat)
    &&& forall|m: Mem, args: Args, pt: Point| #[trigger]
        point_ok(m, args, v, pt) ==> eval_affine(m, args, pt, v.cells[0].offset) == Some(
            element_at(codes, code(pt).0, code(pt).1),
        ) && eval_affine(m, args, pt, v.cells[1].offset) == Some(
            element_at(scales, scale(pt).0, scale(pt).1),
        )
}

/// In a box with these bounds and ties the coordinate `x` is split by `by` into `p` and the one
/// behind it.
spec fn splits(bounds: Seq<Linear>, ties: Seq<Affine>, x: Coord, by: usize, p: Coord) -> bool {
    &&& by > 0 && x.place < bounds.len() && p.place + 1 < bounds.len()
    &&& bound_is(bounds[p.place + 1], by)
    &&& forall|m: Mem, args: Args, pt: Point|
        #![trigger guards_hold(m, args, pt, ties)]
        guards_hold(m, args, pt, ties) && pt.len() >= bounds.len() ==> pt[x.place as int] == by
            * pt[p.place as int] + pt[p.place + 1]
}

/// The conditions of two lists hold where those of the two in one do.
proof fn lemma_both(m: Mem, args: Args, pt: Point, a: Seq<Affine>, b: Seq<Affine>)
    requires
        guards_hold(m, args, pt, a + b),
    ensures
        guards_hold(m, args, pt, a),
        guards_hold(m, args, pt, b),
{
    assert forall|k: int|
        #![trigger eval_affine(m, args, pt, a[k])]
        0 <= k < a.len() implies match eval_affine(m, args, pt, a[k]) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert((a + b)[k] == a[k]);
        assert(eval_affine(m, args, pt, (a + b)[k]) is Some);
    }
    assert forall|k: int|
        #![trigger eval_affine(m, args, pt, b[k])]
        0 <= k < b.len() implies match eval_affine(m, args, pt, b[k]) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert((a + b)[a.len() + k] == b[k]);
        assert(eval_affine(m, args, pt, (a + b)[a.len() + k]) is Some);
    }
}

/// `new` is `old` with a coordinate split.
spec fn one_split(old: Bounds, new: Bounds, x: Coord, by: usize, r: (Coord, Coord)) -> bool {
    &&& by > 0 && r.0.place == old.bounds().len() && r.1.place == old.bounds().len() + 1 && x.place
        < old.bounds().len()
    &&& exists|b: Linear, c: Linear, ties: Seq<Affine>|
        {
            &&& new.bounds() == #[trigger] old.bounds().push(b).push(c)
            &&& bound_is(c, by)
            &&& new.ties() == #[trigger] (old.ties() + ties)
            &&& ties_parts(ties, x, by as int, r.0, r.1)
        }
}

/// What a split says of the box behind it.
proof fn lemma_split(old: Bounds, new: Bounds, x: Coord, by: usize, r: (Coord, Coord))
    requires
        one_split(old, new, x, by, r),
    ensures
        splits(new.bounds(), new.ties(), x, by, r.0),
{
    reveal(bound_is::<usize>);
    reveal(ties_parts::<usize>);
    let (b, c, ties) = choose|b: Linear, c: Linear, ties: Seq<Affine>|
        {
            &&& new.bounds() == #[trigger] old.bounds().push(b).push(c)
            &&& bound_is(c, by)
            &&& new.ties() == #[trigger] (old.ties() + ties)
            &&& ties_parts(ties, x, by as int, r.0, r.1)
        };
    let bounds = new.bounds();
    assert(bounds[r.0.place + 1] == c);
    assert forall|m: Mem, args: Args, pt: Point|
        #![trigger guards_hold(m, args, pt, new.ties())]
        guards_hold(m, args, pt, new.ties()) && pt.len() >= bounds.len() implies pt[x.place as int]
        == by * pt[r.0.place as int] + pt[r.0.place + 1] by {
        lemma_both(m, args, pt, old.ties(), ties);
        assert(guards_hold(m, args, pt, ties));
        assert(x.val(m, args, pt) == Some(pt[x.place as int]));
        assert(r.0.val(m, args, pt) == Some(pt[r.0.place as int]));
        assert(r.1.val(m, args, pt) == Some(pt[r.1.place as int]));
    }
}

/// The split `was`, of a coordinate by a number into parts of which it has the first, stays when
/// another one stands behind it.
proof fn lemma_stays(
    old: Bounds,
    new: Bounds,
    was: (Coord, usize, Coord),
    y: Coord,
    other: usize,
    r: (Coord, Coord),
)
    requires
        splits(old.bounds(), old.ties(), was.0, was.1, was.2),
        one_split(old, new, y, other, r),
    ensures
        splits(new.bounds(), new.ties(), was.0, was.1, was.2),
{
    let (x, by, p) = was;
    let (b, c, ties) = choose|b: Linear, c: Linear, ties: Seq<Affine>|
        {
            &&& new.bounds() == #[trigger] old.bounds().push(b).push(c)
            &&& bound_is(c, other)
            &&& new.ties() == #[trigger] (old.ties() + ties)
            &&& ties_parts(ties, y, other as int, r.0, r.1)
        };
    assert(new.bounds()[p.place + 1] == old.bounds()[p.place + 1]);
    assert forall|m: Mem, args: Args, pt: Point|
        #![trigger guards_hold(m, args, pt, new.ties())]
        guards_hold(m, args, pt, new.ties()) && pt.len()
            >= new.bounds().len() implies pt[x.place as int] == by * pt[p.place as int] + pt[p.place
        + 1] by {
        lemma_both(m, args, pt, old.ties(), ties);
    }
}

/// At a point of the box the first part is `x / by` and the second `x % by`.
proof fn lemma_parts(m: Mem, args: Args, pt: Point, q: Bounds, x: Coord, by: usize, p: Coord)
    requires
        in_box(args, pt, q.bounds().len(), q.bounds()),
        guards_hold(m, args, pt, q.ties()),
        splits(q.bounds(), q.ties(), x, by, p),
    ensures
        pt[x.place as int] / (by as int) == pt[p.place as int],
        pt[x.place as int] % (by as int) == pt[p.place + 1],
{
    reveal(bound_is::<usize>);
    let i = p.place + 1;
    assert(by.val(m, args, pt) == eval_linear(args, pt, q.bounds()[i]));
    assert(0 <= pt[i] < by);
    lemma_fundamental_div_mod_converse(pt[x.place as int], by as int, pt[p.place as int], pt[i]);
}

/// Element `k` of row `t` of `codes` at `[t, 0, k, ..]`, over `n` rows; its scale is
/// `scales[t][k / group]`.
pub fn by_row<N: IntoNum>(codes: Buf, scales: Buf, n: N, group: usize) -> (r: ViewOf)
    ensures
        r.ok() ==> shows_scaled(
            r.view(false),
            codes,
            scales,
            |pt: Point| (pt[0], pt[2]),
            |pt: Point| (pt[0], pt[2] / (group as int)),
        ),
{
    proof {
        reveal(shows_scaled);
    }
    let mut q = bounds();
    let t = q.below(n);
    let _ = q.below(1i32);
    let k = q.below(row(codes));
    let ghost b0 = q;
    let s = q.split(k, group);
    let ghost b1 = q;
    let (code, scale) = (at(codes, t, k), at(scales, t, s.0));
    let r = q.view(code).scaled(scale).members(1i32);
    proof {
        if r.ok() {
            let v = r.view(false);
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                point_ok(m, args, v, pt) implies eval_affine(m, args, pt, v.cells[0].offset)
                == Some(element_at(codes, pt[0], pt[2])) && eval_affine(
                m,
                args,
                pt,
                v.cells[1].offset,
            ) == Some(element_at(scales, pt[0], pt[2] / (group as int))) by {
                lemma_split(b0, b1, k, group, s);
                lemma_parts(m, args, pt, b1, k, group, s.0);
                assert(t.val(m, args, pt) == Some(pt[0]) && k.val(m, args, pt) == Some(pt[2]));
                assert(s.0.val(m, args, pt) == Some(pt[3]));
            }
        }
    }
    r
}

/// [`by_row`] with the scales group by group: the scale is `scales[k / group][t]`.
pub fn by_group<N: IntoNum>(codes: Buf, scales: Buf, n: N, group: usize) -> (r: ViewOf)
    ensures
        r.ok() ==> shows_scaled(
            r.view(false),
            codes,
            scales,
            |pt: Point| (pt[0], pt[2]),
            |pt: Point| (pt[2] / (group as int), pt[0]),
        ),
{
    proof {
        reveal(shows_scaled);
    }
    let mut q = bounds();
    let t = q.below(n);
    let _ = q.below(1i32);
    let k = q.below(row(codes));
    let ghost b0 = q;
    let s = q.split(k, group);
    let ghost b1 = q;
    let (code, scale) = (at(codes, t, k), at(scales, s.0, t));
    let r = q.view(code).scaled(scale).members(1i32);
    proof {
        if r.ok() {
            let v = r.view(false);
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                point_ok(m, args, v, pt) implies eval_affine(m, args, pt, v.cells[0].offset)
                == Some(element_at(codes, pt[0], pt[2])) && eval_affine(
                m,
                args,
                pt,
                v.cells[1].offset,
            ) == Some(element_at(scales, pt[2] / (group as int), pt[0])) by {
                lemma_split(b0, b1, k, group, s);
                lemma_parts(m, args, pt, b1, k, group, s.0);
                assert(t.val(m, args, pt) == Some(pt[0]) && k.val(m, args, pt) == Some(pt[2]));
                assert(s.0.val(m, args, pt) == Some(pt[3]));
            }
        }
    }
    r
}

/// Element `k` of row `o` of a weight at `[o, 0, k, ..]`; its scale is
/// `scales[o / rows][k / group]`.
pub fn by_blocks(codes: Buf, scales: Buf, rows: usize, group: usize) -> (r: ViewOf)
    ensures
        r.ok() ==> shows_scaled(
            r.view(false),
            codes,
            scales,
            |pt: Point| (pt[0], pt[2]),
            |pt: Point| (pt[0] / (rows as int), pt[2] / (group as int)),
        ),
{
    proof {
        reveal(shows_scaled);
    }
    let mut q = bounds();
    let o = q.below(codes.rows.most());
    let _ = q.below(1i32);
    let k = q.below(row(codes));
    let ghost b0 = q;
    let a = q.split(o, rows);
    let ghost b1 = q;
    let s = q.split(k, group);
    let ghost b2 = q;
    let (code, scale) = (at(codes, o, k), at(scales, a.0, s.0));
    let r = q.view(code).scaled(scale).members(1i32);
    proof {
        if r.ok() {
            let v = r.view(false);
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                point_ok(m, args, v, pt) implies eval_affine(m, args, pt, v.cells[0].offset)
                == Some(element_at(codes, pt[0], pt[2])) && eval_affine(
                m,
                args,
                pt,
                v.cells[1].offset,
            ) == Some(element_at(scales, pt[0] / (rows as int), pt[2] / (group as int))) by {
                lemma_split(b0, b1, o, rows, a);
                lemma_stays(b1, b2, (o, rows, a.0), k, group, s);
                lemma_split(b1, b2, k, group, s);
                lemma_parts(m, args, pt, b2, o, rows, a.0);
                lemma_parts(m, args, pt, b2, k, group, s.0);
                assert(o.val(m, args, pt) == Some(pt[0]) && k.val(m, args, pt) == Some(pt[2]));
                assert(a.0.val(m, args, pt) == Some(pt[3]) && s.0.val(m, args, pt) == Some(pt[5]));
            }
        }
    }
    r
}

/// A coordinate that is split, and then both of its parts: all three splits stand in the last box.
proof fn lemma_split_twice_more(
    b: [Bounds; 4],
    (e, len, w): (Coord, usize, (Coord, Coord)),
    (rows, a): (usize, (Coord, Coord)),
    (group, s): (usize, (Coord, Coord)),
)
    requires
        one_split(b[0], b[1], e, len, w),
        one_split(b[1], b[2], w.0, rows, a),
        one_split(b[2], b[3], w.1, group, s),
    ensures
        splits(b[3].bounds(), b[3].ties(), e, len, w.0),
        splits(b[3].bounds(), b[3].ties(), w.0, rows, a.0),
        splits(b[3].bounds(), b[3].ties(), w.1, group, s.0),
{
    lemma_split(b[0], b[1], e, len, w);
    lemma_stays(b[1], b[2], (e, len, w.0), w.0, rows, a);
    lemma_split(b[1], b[2], w.0, rows, a);
    lemma_stays(b[2], b[3], (e, len, w.0), w.1, group, s);
    lemma_stays(b[2], b[3], (w.0, rows, a.0), w.1, group, s);
    lemma_split(b[2], b[3], w.1, group, s);
}

/// [`lemma_parts`] of a coordinate and of both of its parts.
proof fn lemma_parts_of_parts(
    m: Mem,
    args: Args,
    pt: Point,
    b: Bounds,
    (e, len, w): (Coord, usize, (Coord, Coord)),
    (rows, a): (usize, Coord),
    (group, s): (usize, Coord),
)
    requires
        in_box(args, pt, b.bounds().len(), b.bounds()),
        guards_hold(m, args, pt, b.ties()),
        splits(b.bounds(), b.ties(), e, len, w.0),
        splits(b.bounds(), b.ties(), w.0, rows, a),
        splits(b.bounds(), b.ties(), w.1, group, s),
        w.1.place == w.0.place + 1,
    ensures
        ({
            let x = pt[e.place as int];
            pt[a.place as int] == x / (len as int) / (rows as int) && pt[s.place as int] == x % (
            len as int) / (group as int)
        }),
{
    lemma_parts(m, args, pt, b, e, len, w.0);
    lemma_parts(m, args, pt, b, w.0, rows, a);
    lemma_parts(m, args, pt, b, w.1, group, s);
}

/// A box of `n` items with one member of `all` elements each, whose element `e` is split into
/// `e / len` and `e % len`, and these by `rows` and by `group`: the box, `e`, its two parts, and
/// the first part of each of them.
fn box_split_twice_more<N: IntoNum>(n: N, all: Num, len: usize, rows: usize, group: usize) -> (r: (
    Bounds,
    Coord,
    (Coord, Coord),
    Coord,
    Coord,
))
    ensures
        r.0.ok() ==> ({
            let (q, e, w, a, s) = r;
            &&& q.bounds().len() == 9
            &&& e.place == 2 && w.0.place == 3 && w.1.place == 4 && a.place == 5 && s.place == 7
            &&& splits(q.bounds(), q.ties(), e, len, w.0)
            &&& splits(q.bounds(), q.ties(), w.0, rows, a)
            &&& splits(q.bounds(), q.ties(), w.1, group, s)
        }),
{
    let mut q = bounds();
    let _ = q.below(n);
    let _ = q.below(1i32);
    let e = q.below(all);
    let ghost b0 = q;
    let w = q.split(e, len);
    let ghost b1 = q;
    let a = q.split(w.0, rows);
    let ghost b2 = q;
    let s = q.split(w.1, group);
    proof {
        if q.ok() {
            lemma_split_twice_more([b0, b1, b2, q], (e, len, w), (rows, a), (group, s));
        }
    }
    (q, e, w, a.0, s.0)
}

/// The weight of [`by_blocks`] whole for each of `n` items: element `e` is element `e % K` of row
/// `e / K`, a row of `K` elements. Refused: rows that do not lie one behind the other.
pub fn flat_by_blocks<N: IntoNum>(codes: Buf, scales: Buf, n: N, rows: usize, group: usize) -> (r:
    ViewOf)
    ensures
        r.ok() ==> ({
            let len = codes.len.unwrap_or(1) as int;
            shows_scaled(
                r.view(false),
                codes,
                scales,
                |pt: Point| (pt[2] / len, pt[2] % len),
                |pt: Point| (pt[2] / len / (rows as int), pt[2] % len / (group as int)),
            )
        }),
{
    proof {
        reveal(always::<usize>);
        reveal(shows_scaled);
    }
    let len = row(codes);
    let (q, e, w, a, s) = box_split_twice_more(n, mul(codes.rows.most(), len), len, rows, group);
    let ghost b = q;
    let width = size(codes.format);
    let own = mul(width, e);
    let place = if codes.stride == len {
        own
    } else {
        refused("the rows of a weight that is shown whole lie one behind the other")
    };
    let (code, scale) = (codes.byte(place), at(scales, a, s));
    let r = q.view(code).scaled(scale).members(1i32);
    proof {
        if r.ok() {
            let v = r.view(false);
            let (l, wide) = (len as int, (codes.format.bits / 8) as int);
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                point_ok(m, args, v, pt) implies eval_affine(m, args, pt, v.cells[0].offset)
                == Some(element_at(codes, pt[2] / l, pt[2] % l)) && eval_affine(
                m,
                args,
                pt,
                v.cells[1].offset,
            ) == Some(
                element_at(scales, pt[2] / l / (rows as int), pt[2] % l / (group as int)),
            ) by {
                lemma_parts_of_parts(m, args, pt, b, (e, len, w), (rows, a), (group, s));
                assert(e.val(m, args, pt) == Some(pt[2]));
                assert(a.val(m, args, pt) == Some(pt[5]) && s.val(m, args, pt) == Some(pt[7]));
                assert(width.val(m, args, pt) == Some(wide));
                assert(own.says(m, args, pt) == own.val(m, args, pt));
                lemma_fundamental_div_mod(pt[2], l);
            }
        }
    }
    r
}

} // verus!
