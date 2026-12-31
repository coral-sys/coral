//! **What `slots_of` says of the numbers in memory.** They are the facts that every store of a
//! step's rows asks of the pool rows that it writes (`contract-parts/src/paged.rs`). As in
//! `pool_rows`, whose words stand here too, a function for each fact, and each promise says when
//! the facts hold.
pub(crate) use crate::proved::pool_rows::*;
use crate::boxes::*;
use crate::buffer::*;
use crate::contract::Builder;
use crate::num::*;
use crate::num::{add, mul, sub};
use coral_plan_ir::data::*;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::{CodecEnv, Env};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// `pt` has a coordinate for each of `tops`, from 0 on below it.
spec fn is_inside(pt: Point, tops: Seq<int>) -> bool {
    pt.len() == tops.len() && forall|k: int| 0 <= k < tops.len() ==> 0 <= #[trigger] pt[k] < tops[k]
}

/// The points of a box whose bounds are `tops`.
proof fn lemma_box(args: Args, bounds: Seq<Linear>, tops: Seq<int>)
    requires
        bounds.len() == tops.len(),
        forall|k: int, pt: Point|
            0 <= k < tops.len() ==> #[trigger] eval_linear(args, pt, bounds[k]) == Some(tops[k]),
    ensures
        forall|pt: Point| #[trigger] in_box(args, pt, bounds.len(), bounds) == is_inside(pt, tops),
{
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, bounds.len(), bounds) == is_inside(pt, tops) by {
        if in_box(args, pt, bounds.len(), bounds) {
            assert forall|k: int| 0 <= k < tops.len() implies 0 <= #[trigger] pt[k] < tops[k] by {
                assert(eval_linear(args, pt, bounds[k]) == Some(tops[k]));
            }
        }
        if is_inside(pt, tops) {
            assert forall|k: int|
                #![trigger eval_linear(args, pt, bounds[k])]
                0 <= k < bounds.len() implies (eval_linear(args, pt, bounds[k]) matches Some(b) && 0
                <= pt[k] < b) by {
                assert(0 <= pt[k] < tops[k]);
            }
        }
    }
}

/// `|r < s, p < TABLE_ROW, i < PAGE|`, behind the coordinates that `box_` has: they lie below
/// `front`, where the plan gives what `known` asks.
fn pages_box(
    box_: &mut Bounds,
    s: LiveCount,
    table_row: usize,
    page: usize,
    Ghost(front): Ghost<spec_fn(Args) -> Seq<int>>,
    Ghost(known): Ghost<spec_fn(Args) -> bool>,
) -> (r: (Coord, Coord, Coord))
    requires
        old(box_).ok() ==> forall|args: Args|
            (#[trigger] front(args)).len() == old(box_).bounds().len(),
        old(box_).ok() ==> forall|args: Args, k: int, pt: Point|
            known(args) && 0 <= k < old(box_).bounds().len() ==> #[trigger] eval_linear(
                args,
                pt,
                old(box_).bounds()[k],
            ) == Some(#[trigger] front(args)[k]),
    ensures
        final(box_).ok() ==> {
            let at = old(box_).bounds().len();
            &&& old(box_).ok() && final(box_).ties() == old(box_).ties()
            &&& final(box_).bounds().len() == at + 3
            &&& r.0.place == at && r.1.place == at + 1 && r.2.place == at + 2
        },
        final(box_).ok() ==> forall|args: Args, k: int, pt: Point|
            known(args) && is_known(s, args) && 0 <= k < final(box_).bounds().len()
                ==> #[trigger] eval_linear(args, pt, final(box_).bounds()[k]) == Some(
                (front(args) + seq![count(s, args), table_row as int, page as int])[k],
            ),
{
    let ghost was = box_.bounds();
    let ghost fine = box_.ok();
    let r = box_.below(s);
    let ghost one = box_.bounds();
    let p = box_.below(table_row);
    let ghost two = box_.bounds();
    let i = box_.below(page);
    proof {
        if box_.ok() {
            let (all, at) = (box_.bounds(), was.len() as int);
            assert(fine);
            assert forall|args: Args, k: int, pt: Point|
                known(args) && is_known(s, args) && 0 <= k
                    < all.len() implies #[trigger] eval_linear(args, pt, all[k]) == Some(
                (front(args) + seq![count(s, args), table_row as int, page as int])[k],
            ) by {
                let m = arbitrary::<Mem>();
                assert(front(args).len() == at);
                if k < at {
                    assert(all[k] == was[k]);
                    assert(eval_linear(args, pt, was[k]) == Some(front(args)[k]));
                } else if k == at {
                    assert(all[k] == one[at]);
                    assert(s.val(m, args, pt) == Some(count(s, args)));
                } else if k == at + 1 {
                    assert(all[k] == two[at + 1]);
                    assert(table_row.val(m, args, pt) == Some(table_row as int));
                } else {
                    assert(page.val(m, args, pt) == Some(page as int));
                }
            }
        }
    }
    (r, p, i)
}

/// The tables of a step, as `slots_of` reads them.
#[derive(Clone, Copy)]
pub(crate) struct StepTables {
    /// The pool row that each row of the step is stored in.
    pub slots: Buf,
    /// The pages of each request.
    pub table: Buf,
    /// The length of each request, with the rows of the step.
    pub lens: Buf,
    /// Where the rows of each request begin in the step.
    pub starts: Buf,
}

/// The tables with the sizes that they go by.
pub(crate) ghost struct PagedTables {
    /// The buffers.
    pub x: StepTables,
    /// Pages a request.
    pub table_row: int,
    /// Positions a page.
    pub page: int,
}

/// The tables `x` with pages of `page` positions, `table_row` a request.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
pub(crate) open spec fn paged(x: StepTables, table_row: usize, page: usize) -> PagedTables {
    PagedTables { x, table_row: table_row as int, page: page as int }
}

/// The position in request `r` that row `t` of the step has, if it is one of its rows; none where a
/// word is not there.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
pub(crate) open spec fn position(m: Mem, args: Args, x: StepTables, t: int, r: int) -> Option<int> {
    match (word_in(x.lens, m, args, r), word_in(x.starts, m, args, r + 1)) {
        (Some(len), Some(end)) => Some(len - end + t),
        _ => None,
    }
}

/// How many positions request `r` has from earlier steps: the position of its first row in this
/// one.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
pub(crate) open spec fn stored(m: Mem, args: Args, x: StepTables, r: int) -> Option<int> {
    match word_in(x.starts, m, args, r) {
        Some(from) => position(m, args, x, from, r),
        None => None,
    }
}

/// The pool row of place `i` on page `p` of request `r`; none where the table has no word there.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn pool_row(
    m: Mem,
    args: Args,
    q: PagedTables,
    r: int,
    p: int,
    i: int,
) -> Option<int> {
    match word_in(q.x.table, m, args, r * q.table_row + p) {
        Some(at) => Some(q.page * at + i),
        None => None,
    }
}

/// The word of `x` at coordinate `r`.
fn at_coord(x: Buf, r: Coord) -> (v: Num)
    ensures
        v.ok() ==> forall|m: Mem, args: Args, pt: Point|
            r.place < pt.len() ==> #[trigger] v.says(m, args, pt) == word_in(
                x,
                m,
                args,
                pt[r.place as int],
            ),
{
    proof {
        reveal(word_in);
    }
    let v = x.at(r);
    proof {
        if v.ok() {
            assert forall|m: Mem, args: Args, pt: Point|
                r.place < pt.len() implies #[trigger] v.says(m, args, pt) == word_in(
                x,
                m,
                args,
                pt[r.place as int],
            ) by {
                assert(r.val(m, args, pt) == Some(pt[r.place as int]));
            }
        }
    }
    v
}

/// The word of `x` behind the one at coordinate `r`.
fn behind_coord(x: Buf, r: Coord) -> (v: Num)
    ensures
        v.ok() ==> forall|m: Mem, args: Args, pt: Point|
            r.place < pt.len() ==> #[trigger] v.says(m, args, pt) == word_in(
                x,
                m,
                args,
                pt[r.place as int] + 1,
            ),
{
    proof {
        reveal(word_in);
    }
    let next = add(r, 1i32);
    let ghost e = next;
    let v = x.at(next);
    proof {
        if v.ok() {
            assert forall|m: Mem, args: Args, pt: Point|
                r.place < pt.len() implies #[trigger] v.says(m, args, pt) == word_in(
                x,
                m,
                args,
                pt[r.place as int] + 1,
            ) by {
                assert(r.val(m, args, pt) == Some(pt[r.place as int]));
                assert(e.val(m, args, pt) == e.says(m, args, pt));
            }
        }
    }
    v
}

/// `lens[r] - starts[r + 1]`
fn before_step(x: StepTables, r: Coord) -> (v: Num)
    ensures
        v.ok() ==> forall|m: Mem, args: Args, pt: Point|
            r.place < pt.len() ==> #[trigger] v.says(m, args, pt) == plus(
                word_in(x.lens, m, args, pt[r.place as int]),
                times(word_in(x.starts, m, args, pt[r.place as int] + 1), -1),
            ),
{
    let (len, end) = (at_coord(x.lens, r), behind_coord(x.starts, r));
    let ghost (a, b) = (len, end);
    let v = sub(len, end);
    proof {
        if v.ok() {
            assert forall|m: Mem, args: Args, pt: Point|
                r.place < pt.len() implies #[trigger] v.says(m, args, pt) == plus(
                word_in(x.lens, m, args, pt[r.place as int]),
                times(word_in(x.starts, m, args, pt[r.place as int] + 1), -1),
            ) by {
                assert(a.val(m, args, pt) == a.says(m, args, pt));
                assert(b.val(m, args, pt) == b.says(m, args, pt));
            }
        }
    }
    v
}

/// `lens[r] - starts[r + 1] + t`
fn last(x: StepTables, t: Num, r: Coord) -> (v: Num)
    ensures
        v.ok() ==> t.ok() && forall|m: Mem, args: Args, pt: Point|
            r.place < pt.len() ==> #[trigger] v.says(m, args, pt) == (match t.says(m, args, pt) {
                Some(at) => position(m, args, x, at, pt[r.place as int]),
                None => None,
            }),
{
    let less = before_step(x, r);
    let ghost (l, u) = (less, t);
    let v = add(less, t);
    proof {
        if v.ok() {
            assert forall|m: Mem, args: Args, pt: Point|
                r.place < pt.len() implies #[trigger] v.says(m, args, pt) == (match u.says(
                m,
                args,
                pt,
            ) {
                Some(at) => position(m, args, x, at, pt[r.place as int]),
                None => None,
            }) by {
                assert(l.val(m, args, pt) == l.says(m, args, pt));
                assert(u.val(m, args, pt) == u.says(m, args, pt));
            }
        }
    }
    v
}

/// `PAGE * p + i`
fn place(page: usize, p: Coord, i: Coord) -> (v: Num)
    ensures
        v.ok() ==> forall|m: Mem, args: Args, pt: Point|
            p.place < pt.len() && i.place < pt.len() ==> #[trigger] v.says(m, args, pt) == Some(
                page * pt[p.place as int] + pt[i.place as int],
            ),
{
    let whole = mul(page, p);
    let ghost w = whole;
    let v = add(whole, i);
    proof {
        if v.ok() {
            assert forall|m: Mem, args: Args, pt: Point|
                p.place < pt.len() && i.place < pt.len() implies #[trigger] v.says(m, args, pt)
                == Some(page * pt[p.place as int] + pt[i.place as int]) by {
                assert(p.val(m, args, pt) == Some(pt[p.place as int]));
                assert(i.val(m, args, pt) == Some(pt[i.place as int]));
                assert(page.val(m, args, pt) == Some(page as int));
                assert(w.val(m, args, pt) == w.says(m, args, pt));
            }
        }
    }
    v
}

/// `PAGE * table[r * TABLE_ROW + p] + i`
fn row_of(x: StepTables, table_row: usize, page: usize, r: Coord, p: Coord, i: Coord) -> (v: Num)
    ensures
        v.ok() ==> forall|m: Mem, args: Args, pt: Point|
            r.place < pt.len() && p.place < pt.len() && i.place < pt.len() ==> #[trigger] v.says(
                m,
                args,
                pt,
            ) == pool_row(
                m,
                args,
                paged(x, table_row, page),
                pt[r.place as int],
                pt[p.place as int],
                pt[i.place as int],
            ),
{
    proof {
        reveal(word_in);
        reveal(pool_row);
    }
    let row = mul(r, table_row);
    let ghost g_row = row;
    let at = add(row, p);
    let ghost g_at = at;
    let word = x.table.at(at);
    let ghost g_word = word;
    let first = mul(page, word);
    let ghost g_first = first;
    let v = add(first, i);
    proof {
        if v.ok() {
            assert forall|m: Mem, args: Args, pt: Point|
                r.place < pt.len() && p.place < pt.len() && i.place
                    < pt.len() implies #[trigger] v.says(m, args, pt) == pool_row(
                m,
                args,
                paged(x, table_row, page),
                pt[r.place as int],
                pt[p.place as int],
                pt[i.place as int],
            ) by {
                assert(r.val(m, args, pt) == Some(pt[r.place as int]));
                assert(p.val(m, args, pt) == Some(pt[p.place as int]));
                assert(i.val(m, args, pt) == Some(pt[i.place as int]));
                assert(table_row.val(m, args, pt) == Some(table_row as int));
                assert(page.val(m, args, pt) == Some(page as int));
                assert(g_row.val(m, args, pt) == g_row.says(m, args, pt));
                assert(g_at.val(m, args, pt) == g_at.says(m, args, pt));
                assert(g_word.val(m, args, pt) == g_word.says(m, args, pt));
                assert(g_first.val(m, args, pt) == g_first.says(m, args, pt));
            }
        }
    }
    v
}

/// If row `t` of the step is one of request `r` and its position is place `i` on page `p`, it is
/// stored in the pool row of that place.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn is_placed(
    m: Mem,
    args: Args,
    q: PagedTables,
    t: int,
    r: int,
    p: int,
    i: int,
) -> bool {
    match (
        word_in(q.x.starts, m, args, r),
        word_in(q.x.starts, m, args, r + 1),
        position(m, args, q.x, t, r),
    ) {
        (Some(from), Some(end), Some(at)) => from <= t < end && at == q.page * p + i ==> word_in(
            q.x.slots,
            m,
            args,
            t,
        ) is Some && word_in(q.x.slots, m, args, t) == pool_row(m, args, q, r, p, i),
        _ => false,
    }
}

/// Each row of the step is stored where the table of its request says.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn all_placed(m: Mem, args: Args, q: PagedTables, n: int, s: int) -> bool {
    forall|t: int, r: int, p: int, i: int|
        0 <= t < n && 0 <= r < s && 0 <= p < q.table_row && 0 <= i < q.page
            ==> #[trigger] is_placed(m, args, q, t, r, p, i)
}

/// `starts[r] <= t && t < starts[r + 1]`
fn in_request(x: StepTables, t: Coord, r: Coord) -> (v: Cond)
    ensures
        v.ok() ==> v.guards().len() == 0 && forall|m: Mem, args: Args, pt: Point|
            t.place < pt.len() && r.place < pt.len() ==> {
                let (from, end) = (
                    word_in(x.starts, m, args, pt[r.place as int]),
                    word_in(x.starts, m, args, pt[r.place as int] + 1),
                );
                &&& #[trigger] v.defined(m, args, pt) == (from is Some && end is Some)
                &&& v.holds(m, args, pt) == (from matches Some(a) && end matches Some(b) && a
                    <= pt[t.place as int] < b)
            },
{
    let (from, to) = (le(at_coord(x.starts, r), t), lt(t, behind_coord(x.starts, r)));
    let ghost (a, b) = (from, to);
    let v = and(from, to);
    proof {
        if v.ok() {
            assert forall|m: Mem, args: Args, pt: Point|
                t.place < pt.len() && r.place < pt.len() implies {
                let (from, end) = (
                    word_in(x.starts, m, args, pt[r.place as int]),
                    word_in(x.starts, m, args, pt[r.place as int] + 1),
                );
                &&& #[trigger] v.defined(m, args, pt) == (from is Some && end is Some)
                &&& v.holds(m, args, pt) == (from matches Some(a) && end matches Some(b) && a
                    <= pt[t.place as int] < b)
            } by {
                assert(t.val(m, args, pt) == Some(pt[t.place as int]));
                assert(a.defined(m, args, pt) == (word_in(
                    x.starts,
                    m,
                    args,
                    pt[r.place as int],
                ) is Some));
                assert(b.defined(m, args, pt) == (word_in(
                    x.starts,
                    m,
                    args,
                    pt[r.place as int] + 1,
                ) is Some));
                assert(a.holds(m, args, pt) == (word_in(
                    x.starts,
                    m,
                    args,
                    pt[r.place as int],
                ) matches Some(k) && k <= pt[t.place as int]));
                assert(b.holds(m, args, pt) == (word_in(
                    x.starts,
                    m,
                    args,
                    pt[r.place as int] + 1,
                ) matches Some(k) && pt[t.place as int] < k));
            }
        }
    }
    v
}

/// `last(t, r) <= PAGE * p + i`, and the other way.
fn at_place(page: usize, x: StepTables, (t, r, p, i): (Coord, Coord, Coord, Coord)) -> (v: (
    Cond,
    Cond,
))
    ensures
        v.0.ok() && v.1.ok() ==> v.0.guards().len() == 0 && v.1.guards().len() == 0 && forall|
            m: Mem,
            args: Args,
            pt: Point,
        |
            t.place < pt.len() && r.place < pt.len() && p.place < pt.len() && i.place < pt.len()
                ==> {
                let at = position(m, args, x, pt[t.place as int], pt[r.place as int]);
                let here = page * pt[p.place as int] + pt[i.place as int];
                &&& #[trigger] v.0.defined(m, args, pt) == (at is Some) && v.1.defined(m, args, pt)
                    == (at is Some)
                &&& v.0.holds(m, args, pt) == (at matches Some(k) && k <= here)
                &&& v.1.holds(m, args, pt) == (at matches Some(k) && here <= k)
            },
{
    let low = le(last(x, t.num(), r), place(page, p, i));
    let high = le(place(page, p, i), last(x, t.num(), r));
    proof {
        if low.ok() && high.ok() {
            assert forall|m: Mem, args: Args, pt: Point|
                t.place < pt.len() && r.place < pt.len() && p.place < pt.len() && i.place
                    < pt.len() implies {
                let at = position(m, args, x, pt[t.place as int], pt[r.place as int]);
                let here = page * pt[p.place as int] + pt[i.place as int];
                &&& #[trigger] low.defined(m, args, pt) == (at is Some) && high.defined(m, args, pt)
                    == (at is Some)
                &&& low.holds(m, args, pt) == (at matches Some(k) && k <= here)
                &&& high.holds(m, args, pt) == (at matches Some(k) && here <= k)
            } by {
                assert(t.val(m, args, pt) == Some(pt[t.place as int]));
            }
        }
    }
    (low, high)
}

/// `PAGE * table[r * TABLE_ROW + p] + i <= slots[t] && slots[t] <= PAGE * table[r * TABLE_ROW +
/// p] + i`
fn is_row(
    page: usize,
    table_row: usize,
    x: StepTables,
    (t, r, p, i): (Coord, Coord, Coord, Coord),
) -> (v: Cond)
    ensures
        v.ok() ==> v.guards().len() == 0 && v.terms().len() > 0 && forall|
            m: Mem,
            args: Args,
            pt: Point,
        |
            t.place < pt.len() && r.place < pt.len() && p.place < pt.len() && i.place < pt.len()
                ==> {
                let slot = word_in(x.slots, m, args, pt[t.place as int]);
                #[trigger] v.holds(m, args, pt) == (slot is Some && slot == pool_row(
                    m,
                    args,
                    paged(x, table_row, page),
                    pt[r.place as int],
                    pt[p.place as int],
                    pt[i.place as int],
                ))
            },
{
    let above = le(row_of(x, table_row, page, r, p, i), at_coord(x.slots, t));
    let below = le(at_coord(x.slots, t), row_of(x, table_row, page, r, p, i));
    let ghost (a, b) = (above, below);
    let v = and(above, below);
    proof {
        if v.ok() {
            assert forall|m: Mem, args: Args, pt: Point|
                t.place < pt.len() && r.place < pt.len() && p.place < pt.len() && i.place
                    < pt.len() implies {
                let slot = word_in(x.slots, m, args, pt[t.place as int]);
                #[trigger] v.holds(m, args, pt) == (slot is Some && slot == pool_row(
                    m,
                    args,
                    paged(x, table_row, page),
                    pt[r.place as int],
                    pt[p.place as int],
                    pt[i.place as int],
                ))
            } by {
                let slot = word_in(x.slots, m, args, pt[t.place as int]);
                let row = pool_row(
                    m,
                    args,
                    paged(x, table_row, page),
                    pt[r.place as int],
                    pt[p.place as int],
                    pt[i.place as int],
                );
                assert(a.holds(m, args, pt) == (row matches Some(k) && slot matches Some(w) && k
                    <= w));
                assert(b.holds(m, args, pt) == (row matches Some(k) && slot matches Some(w) && w
                    <= k));
            }
        }
    }
    v
}

/// What [`placed`] says at one point: the condition in front of `==>`, and the claim behind it.
fn placed_at(
    page: usize,
    table_row: usize,
    x: StepTables,
    (t, r, p, i): (Coord, Coord, Coord, Coord),
) -> (v: (Cond, Cond))
    ensures
        v.0.ok() ==> v.0.guards().len() == 0,
        v.1.ok() ==> v.1.guards().len() == 0 && v.1.terms().len() > 0,
        v.0.ok() && v.1.ok() ==> forall|m: Mem, args: Args, pt: Point|
            t.place < pt.len() && r.place < pt.len() && p.place < pt.len() && i.place < pt.len()
                ==> (#[trigger] v.0.defined(m, args, pt) && (v.0.holds(m, args, pt) ==> v.1.holds(
                m,
                args,
                pt,
            ))) == is_placed(
                m,
                args,
                paged(x, table_row, page),
                pt[t.place as int],
                pt[r.place as int],
                pt[p.place as int],
                pt[i.place as int],
            ),
{
    proof {
        reveal(is_placed);
    }
    let mine = in_request(x, t, r);
    let (low, high) = at_place(page, x, (t, r, p, i));
    let ghost (a, b, d) = (mine, low, high);
    let guard = and(and(mine, low), high);
    let claim = is_row(page, table_row, x, (t, r, p, i));
    proof {
        if guard.ok() && claim.ok() {
            assert forall|m: Mem, args: Args, pt: Point|
                t.place < pt.len() && r.place < pt.len() && p.place < pt.len() && i.place
                    < pt.len() implies (#[trigger] guard.defined(m, args, pt) && (guard.holds(
                m,
                args,
                pt,
            ) ==> claim.holds(m, args, pt))) == is_placed(
                m,
                args,
                paged(x, table_row, page),
                pt[t.place as int],
                pt[r.place as int],
                pt[p.place as int],
                pt[i.place as int],
            ) by {
                assert(guard.defined(m, args, pt) == (a.defined(m, args, pt) && b.defined(
                    m,
                    args,
                    pt,
                ) && d.defined(m, args, pt)));
                assert(guard.holds(m, args, pt) == (a.holds(m, args, pt) && b.holds(m, args, pt)
                    && d.holds(m, args, pt)));
            }
        }
    }
    (guard, claim)
}

/// The points of `o.bounds` are the rows of the step with the places of the requests, and
/// `o.g ==> o.c` says at each that it `is_placed`.
spec fn says_placed(m: Mem, args: Args, o: OverBox, q: PagedTables, n: int, s: int) -> bool {
    &&& o.bounds.len() == 4 && o.g.guards().len() == 0
    &&& forall|pt: Point| #[trigger]
        in_box(args, pt, 4, o.bounds) == is_inside(pt, seq![n, s, q.table_row, q.page])
    &&& forall|pt: Point|
        pt.len() == 4 ==> (#[trigger] o.g.defined(m, args, pt) && (o.g.holds(m, args, pt)
            ==> o.c.holds(m, args, pt))) == is_placed(m, args, q, pt[0], pt[1], pt[2], pt[3])
}

/// What it says at the point of row `t` and place `i` on page `p` of request `r`.
proof fn lemma_placed_there(
    m: Mem,
    args: Args,
    o: OverBox,
    q: PagedTables,
    n: int,
    s: int,
    (t, r, p, i): (int, int, int, int),
)
    requires
        says_placed(m, args, o, q, n, s),
        is_asked(m, args, o.bounds, o.g.terms(), o.c),
        0 <= t < n && 0 <= r < s && 0 <= p < q.table_row && 0 <= i < q.page,
    ensures
        is_placed(m, args, q, t, r, p, i),
{
    let pt = seq![t, r, p, i];
    assert(pt[0] == t && pt[1] == r && pt[2] == p && pt[3] == i);
    assert(is_inside(pt, seq![n, s, q.table_row, q.page]));
    assert(in_box(args, pt, 4, o.bounds));
    assert(o.g.defined(m, args, pt) == guards_defined(m, args, pt, o.g.terms()));
}

/// The other way: at a point of the box.
proof fn lemma_placed_here(
    m: Mem,
    args: Args,
    o: OverBox,
    q: PagedTables,
    n: int,
    s: int,
    pt: Point,
)
    requires
        says_placed(m, args, o, q, n, s),
        all_placed(m, args, q, n, s),
        in_box(args, pt, 4, o.bounds),
    ensures
        guards_defined(m, args, pt, o.g.terms()) && (guards_hold(m, args, pt, o.g.terms())
            ==> o.c.holds(m, args, pt)),
{
    reveal(all_placed);
    let tops = seq![n, s, q.table_row, q.page];
    assert(is_inside(pt, tops));
    assert(0 <= pt[0] < tops[0] && 0 <= pt[1] < tops[1] && 0 <= pt[2] < tops[2] && 0 <= pt[3]
        < tops[3]);
    assert(is_placed(m, args, q, pt[0], pt[1], pt[2], pt[3]));
    assert(o.g.defined(m, args, pt) == guards_defined(m, args, pt, o.g.terms()));
}

/// Said over the whole box, it says `all_placed`.
proof fn lemma_all_placed(m: Mem, args: Args, o: OverBox, q: PagedTables, n: int, s: int)
    requires
        says_placed(m, args, o, q, n, s),
    ensures
        is_asked(m, args, o.bounds, o.g.terms(), o.c) == all_placed(m, args, q, n, s),
{
    reveal(all_placed);
    if is_asked(m, args, o.bounds, o.g.terms(), o.c) {
        assert forall|t: int, r: int, p: int, i: int|
            0 <= t < n && 0 <= r < s && 0 <= p < q.table_row && 0 <= i
                < q.page implies #[trigger] is_placed(m, args, q, t, r, p, i) by {
            lemma_placed_there(m, args, o, q, n, s, (t, r, p, i));
        }
    }
    if all_placed(m, args, q, n, s) {
        assert forall|pt: Point| #[trigger] in_box(args, pt, 4, o.bounds) implies guards_defined(
            m,
            args,
            pt,
            o.g.terms(),
        ) && (guards_hold(m, args, pt, o.g.terms()) ==> o.c.holds(m, args, pt)) by {
            lemma_placed_here(m, args, o, q, n, s, pt);
        }
    }
}

/// `forall |t < n, r < s, p < TABLE_ROW, i < PAGE| starts[r] <= t && t < starts[r + 1] && last(t,
/// r) <= PAGE * p + i && PAGE * p + i <= last(t, r) ==> PAGE * table[r * TABLE_ROW + p] + i <=
/// slots[t] && slots[t] <= PAGE * table[r * TABLE_ROW + p] + i`
fn placed(page: usize, table_row: usize, n: LiveCount, s: LiveCount, x: StepTables) -> (f: Facts)
    ensures
        f.ok() ==> forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
            is_known(n, args) && is_known(s, args) ==> #[trigger] all_hold(
                cx,
                m,
                args,
                names,
                env,
                f.asserts(),
            ) == all_placed(m, args, paged(x, table_row, page), count(n, args), count(s, args)),
{
    let mut box_ = bounds();
    let t = box_.below(n);
    let ghost known = |args: Args| is_known(n, args);
    let ghost front = |args: Args| seq![count(n, args)];
    let ghost was = box_.bounds();
    proof {
        if box_.ok() {
            assert forall|args: Args, k: int, pt: Point|
                known(args) && 0 <= k < was.len() implies #[trigger] eval_linear(args, pt, was[k])
                == Some(#[trigger] front(args)[k]) by {
                assert(n.val(arbitrary::<Mem>(), args, pt) == Some(count(n, args)));
            }
        }
    }
    let (r, p, i) = pages_box(&mut box_, s, table_row, page, Ghost(front), Ghost(known));
    let (guard, claim) = placed_at(page, table_row, x, (t, r, p, i));
    let ghost (bs, g, c, open) = (box_.bounds(), guard, claim, box_.ties());
    let f = box_.forall(implies(guard, claim));
    proof {
        if f.ok() {
            assert(g.terms() + open =~= g.terms());
            assert forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
                is_known(n, args) && is_known(s, args) implies #[trigger] all_hold(
                cx,
                m,
                args,
                names,
                env,
                f.asserts(),
            ) == all_placed(m, args, paged(x, table_row, page), count(n, args), count(s, args)) by {
                let tops = seq![count(n, args), count(s, args), table_row as int, page as int];
                assert(front(args) + seq![count(s, args), table_row as int, page as int] =~= tops);
                assert(known(args));
                lemma_box(args, bs, tops);
                lemma_claims(World { cx, m, args, names, env }, bs, g.terms(), c);
                lemma_all_placed(
                    m,
                    args,
                    OverBox { bounds: bs, g, c },
                    paged(x, table_row, page),
                    count(n, args),
                    count(s, args),
                );
            }
        }
    }
    f
}

/// The place `i` on page `p` of request `r` is there, and where the request has that position from
/// an earlier step, the table says its pool row.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
pub(crate) open spec fn is_listed(
    m: Mem,
    args: Args,
    q: PagedTables,
    r: int,
    p: int,
    i: int,
) -> bool {
    stored(m, args, q.x, r) matches Some(have) && (q.page * p + i < have ==> pool_row(
        m,
        args,
        q,
        r,
        p,
        i,
    ) is Some)
}

/// Row `t` of the step stores nothing, or not in the pool row of place `i` on page `p` of request
/// `r`, if the request has that position from an earlier step.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
pub(crate) open spec fn is_kept(
    m: Mem,
    args: Args,
    q: PagedTables,
    t: int,
    r: int,
    p: int,
    i: int,
) -> bool {
    0 <= word_in(q.x.slots, m, args, t)->Some_0 && q.page * p + i < stored(m, args, q.x, r)->Some_0
        ==> word_in(q.x.slots, m, args, t) != pool_row(m, args, q, r, p, i)
}

/// No row of the step is stored over one that a request has from an earlier step.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn none_overwritten(
    m: Mem,
    args: Args,
    q: PagedTables,
    n: int,
    s: int,
) -> bool {
    &&& forall|t: int| 0 <= t < n ==> (#[trigger] word_in(q.x.slots, m, args, t)) is Some
    &&& forall|r: int, p: int, i: int|
        0 <= r < s && 0 <= p < q.table_row && 0 <= i < q.page ==> #[trigger] is_listed(
            m,
            args,
            q,
            r,
            p,
            i,
        )
    &&& forall|t: int, r: int, p: int, i: int|
        0 <= t < n && 0 <= r < s && 0 <= p < q.table_row && 0 <= i < q.page ==> #[trigger] is_kept(
            m,
            args,
            q,
            t,
            r,
            p,
            i,
        )
}

/// The bounds, the guards and the value of a family, for the proofs.
type CoreParts = Ghost<(Seq<Linear>, Seq<Affine>, Affine)>;

/// The words of a launch's rows, those of 0 or more: `|t < n| 0 <= slots[t] ==> slots[t]`.
fn stored_in(n: LiveCount, slots: Buf) -> (v: (ValuesOf, CoreParts))
    ensures
        v.0.ok() ==> {
            let (bs, gs, value) = v.1@;
            &&& bs.len() == 1 && v.0.family() == (Family { rank: 1, bounds: bs, guards: gs, value })
            &&& forall|args: Args, pt: Point|
                is_known(n, args) ==> #[trigger] eval_linear(args, pt, bs[0]) == Some(
                    count(n, args),
                )
            &&& forall|m: Mem, args: Args, pt: Point|
                pt.len() == 1 ==> #[trigger] guards_defined(m, args, pt, gs) == (word_in(
                    slots,
                    m,
                    args,
                    pt[0],
                ) is Some)
            &&& forall|m: Mem, args: Args, pt: Point|
                pt.len() == 1 ==> #[trigger] guards_hold(m, args, pt, gs) == (word_in(
                    slots,
                    m,
                    args,
                    pt[0],
                ) matches Some(w) && 0 <= w)
            &&& forall|m: Mem, args: Args, pt: Point|
                pt.len() == 1 ==> #[trigger] eval_affine(m, args, pt, value) == word_in(
                    slots,
                    m,
                    args,
                    pt[0],
                )
        },
{
    let mut box_ = bounds();
    let t = box_.below(n);
    let guard = le(0i32, at_coord(slots, t));
    let value = at_coord(slots, t);
    let ghost (bs, g, w, open) = (box_.bounds(), guard, value, box_.ties());
    let v = box_.term(implies(guard, value));
    proof {
        if v.ok() {
            assert(g.terms() + open =~= g.terms());
            assert forall|args: Args, pt: Point| is_known(n, args) implies #[trigger] eval_linear(
                args,
                pt,
                bs[0],
            ) == Some(count(n, args)) by {
                assert(n.val(arbitrary::<Mem>(), args, pt) == Some(count(n, args)));
            }
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 1 implies #[trigger] guards_defined(m, args, pt, g.terms()) == (word_in(
                slots,
                m,
                args,
                pt[0],
            ) is Some) by {
                assert(g.defined(m, args, pt) == guards_defined(m, args, pt, g.terms()));
            }
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 1 implies #[trigger] guards_hold(m, args, pt, g.terms()) == (word_in(
                slots,
                m,
                args,
                pt[0],
            ) matches Some(k) && 0 <= k) by {
                assert(g.holds(m, args, pt) == guards_hold(m, args, pt, g.terms()));
            }
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 1 implies #[trigger] eval_affine(m, args, pt, w.sum()) == word_in(
                slots,
                m,
                args,
                pt[0],
            ) by {
                assert(w.says(m, args, pt) == eval_affine(m, args, pt, w.sum()));
            }
        }
    }
    (v, Ghost((bs, g.terms(), w.sum())))
}

/// `|r < s, p < TABLE_ROW, i < PAGE|` alone.
fn pages_alone(s: LiveCount, table_row: usize, page: usize) -> (r: (Bounds, (Coord, Coord, Coord)))
    ensures
        r.0.ok() ==> {
            &&& r.0.bounds().len() == 3 && r.0.ties() == Seq::<Affine>::empty()
            &&& r.1.0.place == 0 && r.1.1.place == 1 && r.1.2.place == 2
            &&& forall|args: Args, pt: Point|
                is_known(s, args) ==> #[trigger] in_box(args, pt, 3, r.0.bounds()) == is_inside(
                    pt,
                    seq![count(s, args), table_row as int, page as int],
                )
        },
{
    let mut box_ = bounds();
    let ghost known = |args: Args| true;
    let ghost front = |args: Args| Seq::<int>::empty();
    let at = pages_box(&mut box_, s, table_row, page, Ghost(front), Ghost(known));
    proof {
        if box_.ok() {
            assert forall|args: Args, pt: Point| is_known(s, args) implies #[trigger] in_box(
                args,
                pt,
                3,
                box_.bounds(),
            ) == is_inside(pt, seq![count(s, args), table_row as int, page as int]) by {
                let tops = seq![count(s, args), table_row as int, page as int];
                assert(front(args) + tops =~= tops);
                assert(known(args));
                lemma_box(args, box_.bounds(), tops);
            }
        }
    }
    (box_, at)
}

/// The pool rows that requests have from earlier steps:
/// `|r < s, p < TABLE_ROW, i < PAGE| PAGE * p + i < lens[r] - starts[r + 1] + starts[r] ==> PAGE *
/// table[r * TABLE_ROW + p] + i`.
fn kept_rows(page: usize, table_row: usize, s: LiveCount, x: StepTables) -> (v: (
    ValuesOf,
    CoreParts,
))
    ensures
        v.0.ok() ==> {
            let (bs, gs, value) = v.1@;
            &&& bs.len() == 3 && v.0.family() == (Family { rank: 3, bounds: bs, guards: gs, value })
            &&& forall|args: Args, pt: Point|
                is_known(s, args) ==> #[trigger] in_box(args, pt, 3, bs) == is_inside(
                    pt,
                    seq![count(s, args), table_row as int, page as int],
                )
            &&& forall|m: Mem, args: Args, pt: Point|
                pt.len() == 3 ==> #[trigger] guards_defined(m, args, pt, gs) == (stored(
                    m,
                    args,
                    x,
                    pt[0],
                ) is Some)
            &&& forall|m: Mem, args: Args, pt: Point|
                pt.len() == 3 ==> #[trigger] guards_hold(m, args, pt, gs) == (stored(
                    m,
                    args,
                    x,
                    pt[0],
                ) matches Some(have) && page * pt[1] + pt[2] < have)
            &&& forall|m: Mem, args: Args, pt: Point|
                pt.len() == 3 ==> #[trigger] eval_affine(m, args, pt, value) == pool_row(
                    m,
                    args,
                    paged(x, table_row, page),
                    pt[0],
                    pt[1],
                    pt[2],
                )
        },
{
    let (box_, (r, p, i)) = pages_alone(s, table_row, page);
    let guard = lt(place(page, p, i), last(x, at_coord(x.starts, r), r));
    let value = row_of(x, table_row, page, r, p, i);
    let ghost (bs, g, w, open) = (box_.bounds(), guard, value, box_.ties());
    let v = box_.term(implies(guard, value));
    proof {
        if v.ok() {
            assert(g.terms() + open =~= g.terms());
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 3 implies #[trigger] guards_defined(m, args, pt, g.terms()) == (stored(
                m,
                args,
                x,
                pt[0],
            ) is Some) by {
                assert(g.defined(m, args, pt) == guards_defined(m, args, pt, g.terms()));
            }
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 3 implies #[trigger] guards_hold(m, args, pt, g.terms()) == (stored(
                m,
                args,
                x,
                pt[0],
            ) matches Some(have) && page * pt[1] + pt[2] < have) by {
                assert(g.holds(m, args, pt) == guards_hold(m, args, pt, g.terms()));
            }
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 3 implies #[trigger] eval_affine(m, args, pt, w.sum()) == pool_row(
                m,
                args,
                paged(x, table_row, page),
                pt[0],
                pt[1],
                pt[2],
            ) by {
                assert(w.says(m, args, pt) == eval_affine(m, args, pt, w.sum()));
            }
        }
    }
    (v, Ghost((bs, g.terms(), w.sum())))
}

/// What the core says of two families that are apart, closed: its three sentences meet nothing that
/// they are not asked for.
#[verifier::opaque]
spec fn are_apart(m: Mem, args: Args, a: Family, b: Family) -> bool {
    &&& forall|pt: Point| #[trigger]
        in_box(args, pt, a.rank, a.bounds) ==> guards_defined(m, args, pt, a.guards) && (
        guards_hold(m, args, pt, a.guards) ==> eval_affine(m, args, pt, a.value) is Some)
    &&& forall|pt: Point| #[trigger]
        in_box(args, pt, b.rank, b.bounds) ==> guards_defined(m, args, pt, b.guards) && (
        guards_hold(m, args, pt, b.guards) ==> eval_affine(m, args, pt, b.value) is Some)
    &&& forall|u: Point, v: Point| #[trigger]
        in_box(args, u, a.rank, a.bounds) && #[trigger] in_box(args, v, b.rank, b.bounds)
            && guards_hold(m, args, u, a.guards) && guards_hold(m, args, v, b.guards)
            ==> eval_affine(m, args, u, a.value) != eval_affine(m, args, v, b.value)
}

/// The core's assertion holds where they `are_apart`.
proof fn lemma_are_apart(w: World, a: Family, b: Family)
    ensures
        holds(w.cx, w.m, w.args, w.names, MemAssert::Apart { left: a, right: b }, w.env)
            == are_apart(w.m, w.args, a, b),
{
    reveal(are_apart);
    let one = MemAssert::Apart { left: a, right: b };
    match one {
        MemAssert::Apart { left, right } => {
            assert(holds(w.cx, w.m, w.args, w.names, one, w.env) == are_apart(
                w.m,
                w.args,
                left,
                right,
            ));
        },
        _ => {},
    }
}

/// What it says at a point `u` of the first.
proof fn lemma_first_at(m: Mem, args: Args, a: Family, b: Family, u: Point)
    requires
        are_apart(m, args, a, b),
        in_box(args, u, a.rank, a.bounds),
    ensures
        guards_defined(m, args, u, a.guards),
{
    reveal(are_apart);
}

/// What it says at a point `v` of the second.
proof fn lemma_second_at(m: Mem, args: Args, a: Family, b: Family, v: Point)
    requires
        are_apart(m, args, a, b),
        in_box(args, v, b.rank, b.bounds),
    ensures
        guards_defined(m, args, v, b.guards),
        guards_hold(m, args, v, b.guards) ==> eval_affine(m, args, v, b.value) is Some,
{
    reveal(are_apart);
}

/// What the family `f` holds at the point `pt`: its number, if the point is in its box and its
/// guards hold there.
#[verifier::opaque]
spec fn held_at(m: Mem, args: Args, f: Family, pt: Point) -> Option<Option<int>> {
    if in_box(args, pt, f.rank, f.bounds) && guards_hold(m, args, pt, f.guards) {
        Some(eval_affine(m, args, pt, f.value))
    } else {
        None
    }
}

/// What it says of a point of each.
proof fn lemma_both_at(m: Mem, args: Args, a: Family, b: Family, u: Point, v: Point)
    requires
        are_apart(m, args, a, b),
        held_at(m, args, a, u) is Some,
        held_at(m, args, b, v) is Some,
    ensures
        held_at(m, args, a, u) != held_at(m, args, b, v),
{
    reveal(are_apart);
    reveal(held_at);
}

/// The family `a` are the words of the step's rows, at the points below `n`.
#[verifier::opaque]
spec fn is_step(m: Mem, args: Args, a: Family, x: StepTables, n: int) -> bool {
    &&& a.rank == 1
    &&& forall|pt: Point| #[trigger] in_box(args, pt, 1, a.bounds) == is_inside(pt, seq![n])
    &&& forall|pt: Point|
        pt.len() == 1 ==> #[trigger] guards_defined(m, args, pt, a.guards) == (word_in(
            x.slots,
            m,
            args,
            pt[0],
        ) is Some)
    &&& forall|pt: Point|
        pt.len() == 1 ==> #[trigger] guards_hold(m, args, pt, a.guards) == (word_in(
            x.slots,
            m,
            args,
            pt[0],
        ) matches Some(w) && 0 <= w)
    &&& forall|pt: Point|
        pt.len() == 1 ==> #[trigger] eval_affine(m, args, pt, a.value) == word_in(
            x.slots,
            m,
            args,
            pt[0],
        )
}

/// Request `r` has the position of place `i` on its page `p` from an earlier step.
#[verifier::opaque]
spec fn has_before(m: Mem, args: Args, q: PagedTables, r: int, p: int, i: int) -> bool {
    stored(m, args, q.x, r) matches Some(have) && q.page * p + i < have
}

/// The family `b` are the pool rows that requests have from earlier steps.
#[verifier::opaque]
spec fn is_earlier(m: Mem, args: Args, b: Family, q: PagedTables, s: int) -> bool {
    &&& b.rank == 3
    &&& forall|pt: Point| #[trigger]
        in_box(args, pt, 3, b.bounds) == is_inside(pt, seq![s, q.table_row, q.page])
    &&& forall|pt: Point|
        pt.len() == 3 ==> #[trigger] guards_defined(m, args, pt, b.guards) == (stored(
            m,
            args,
            q.x,
            pt[0],
        ) is Some)
    &&& forall|pt: Point|
        pt.len() == 3 ==> #[trigger] guards_hold(m, args, pt, b.guards) == has_before(
            m,
            args,
            q,
            pt[0],
            pt[1],
            pt[2],
        )
    &&& forall|pt: Point|
        pt.len() == 3 ==> #[trigger] eval_affine(m, args, pt, b.value) == pool_row(
            m,
            args,
            q,
            pt[0],
            pt[1],
            pt[2],
        )
}

/// What the first family says at row `t`.
proof fn lemma_step_at(m: Mem, args: Args, a: Family, x: StepTables, n: int, t: int)
    requires
        is_step(m, args, a, x, n),
        0 <= t < n,
    ensures
        (word_in(x.slots, m, args, t) matches Some(w) && 0 <= w) ==> held_at(m, args, a, seq![t])
            == Some(word_in(x.slots, m, args, t)),
{
    reveal(is_step);
    reveal(held_at);
    let u = seq![t];
    assert(u[0] == t && is_inside(u, seq![n]));
}

/// The place `i` on page `p` of request `r` is a point of the second.
proof fn lemma_earlier_in(
    m: Mem,
    args: Args,
    b: Family,
    q: PagedTables,
    s: int,
    (r, p, i): (int, int, int),
)
    requires
        is_earlier(m, args, b, q, s),
        0 <= r < s && 0 <= p < q.table_row && 0 <= i < q.page,
    ensures
        b.rank == 3 && in_box(args, seq![r, p, i], b.rank, b.bounds),
{
    reveal(is_earlier);
    assert(is_inside(seq![r, p, i], seq![s, q.table_row, q.page]));
}

/// What the second says at the place `i` on page `p` of request `r`.
proof fn lemma_earlier_at(
    m: Mem,
    args: Args,
    b: Family,
    q: PagedTables,
    s: int,
    (r, p, i): (int, int, int),
)
    requires
        is_earlier(m, args, b, q, s),
        0 <= r < s && 0 <= p < q.table_row && 0 <= i < q.page,
    ensures
        has_before(m, args, q, r, p, i) ==> held_at(m, args, b, seq![r, p, i]) == Some(
            pool_row(m, args, q, r, p, i),
        ),
{
    reveal(is_earlier);
    reveal(held_at);
    let v = seq![r, p, i];
    assert(v[0] == r && v[1] == p && v[2] == i);
    lemma_earlier_in(m, args, b, q, s, (r, p, i));
}

/// The rows that a step stores, `n` of them, and those that `s` requests have from earlier steps.
ghost struct Families {
    now: Family,
    before: Family,
    n: int,
    s: int,
}

/// A row of the step and a place of a request whose pool rows differ, where both have one, are kept
/// apart.
proof fn lemma_kept_if(m: Mem, args: Args, q: PagedTables, (t, r, p, i): (int, int, int, int))
    requires
        word_in(q.x.slots, m, args, t) is Some,
        is_listed(m, args, q, r, p, i),
        0 <= word_in(q.x.slots, m, args, t)->Some_0 && has_before(m, args, q, r, p, i) ==> word_in(
            q.x.slots,
            m,
            args,
            t,
        ) != pool_row(m, args, q, r, p, i),
    ensures
        is_kept(m, args, q, t, r, p, i),
{
    reveal(has_before);
}

/// Where the two are apart, no row is written over: at one row of the step and one place of a
/// request.
proof fn lemma_kept_at(
    m: Mem,
    args: Args,
    f: Families,
    q: PagedTables,
    (t, r, p, i): (int, int, int, int),
)
    requires
        is_step(m, args, f.now, q.x, f.n),
        is_earlier(m, args, f.before, q, f.s),
        are_apart(m, args, f.now, f.before),
        0 <= t < f.n && 0 <= r < f.s && 0 <= p < q.table_row && 0 <= i < q.page,
        word_in(q.x.slots, m, args, t) is Some,
        is_listed(m, args, q, r, p, i),
    ensures
        is_kept(m, args, q, t, r, p, i),
{
    let (u, v) = (seq![t], seq![r, p, i]);
    lemma_step_at(m, args, f.now, q.x, f.n, t);
    lemma_earlier_at(m, args, f.before, q, f.s, (r, p, i));
    if held_at(m, args, f.now, u) is Some && held_at(m, args, f.before, v) is Some {
        lemma_both_at(m, args, f.now, f.before, u, v);
    }
    lemma_kept_if(m, args, q, (t, r, p, i));
}

/// The same for a row of the step alone.
proof fn lemma_written_at(m: Mem, args: Args, a: Family, b: Family, x: StepTables, n: int, t: int)
    requires
        is_step(m, args, a, x, n),
        are_apart(m, args, a, b),
        0 <= t < n,
    ensures
        word_in(x.slots, m, args, t) is Some,
{
    reveal(is_step);
    let u = seq![t];
    assert(u[0] == t && is_inside(u, seq![n]));
    assert(in_box(args, u, 1, a.bounds));
    lemma_first_at(m, args, a, b, u);
}

/// The same for a place of a request alone.
proof fn lemma_listed_at(
    m: Mem,
    args: Args,
    a: Family,
    b: Family,
    q: PagedTables,
    s: int,
    (r, p, i): (int, int, int),
)
    requires
        is_earlier(m, args, b, q, s),
        are_apart(m, args, a, b),
        0 <= r < s && 0 <= p < q.table_row && 0 <= i < q.page,
    ensures
        is_listed(m, args, q, r, p, i),
{
    reveal(has_before);
    reveal(is_earlier);
    let v = seq![r, p, i];
    assert(v[0] == r && v[1] == p && v[2] == i);
    assert(is_inside(v, seq![s, q.table_row, q.page]));
    assert(in_box(args, v, 3, b.bounds));
    lemma_second_at(m, args, a, b, v);
}

/// Where the two are apart, no row is written over.
proof fn lemma_none_overwritten(m: Mem, args: Args, f: Families, q: PagedTables)
    requires
        is_step(m, args, f.now, q.x, f.n),
        is_earlier(m, args, f.before, q, f.s),
        are_apart(m, args, f.now, f.before),
    ensures
        none_overwritten(m, args, q, f.n, f.s),
{
    reveal(none_overwritten);
    assert forall|t: int| 0 <= t < f.n implies (#[trigger] word_in(
        q.x.slots,
        m,
        args,
        t,
    )) is Some by {
        lemma_written_at(m, args, f.now, f.before, q.x, f.n, t);
    }
    assert forall|r: int, p: int, i: int|
        0 <= r < f.s && 0 <= p < q.table_row && 0 <= i < q.page implies #[trigger] is_listed(
        m,
        args,
        q,
        r,
        p,
        i,
    ) by {
        lemma_listed_at(m, args, f.now, f.before, q, f.s, (r, p, i));
    }
    assert forall|t: int, r: int, p: int, i: int|
        0 <= t < f.n && 0 <= r < f.s && 0 <= p < q.table_row && 0 <= i
            < q.page implies #[trigger] is_kept(m, args, q, t, r, p, i) by {
        assert(word_in(q.x.slots, m, args, t) is Some);
        assert(is_listed(m, args, q, r, p, i));
        lemma_kept_at(m, args, f, q, (t, r, p, i));
    }
}

/// The coordinates of a point below three numbers.
proof fn lemma_three(v: Point, a: int, b: int, c: int)
    requires
        is_inside(v, seq![a, b, c]),
    ensures
        v.len() == 3 && 0 <= v[0] < a && 0 <= v[1] < b && 0 <= v[2] < c,
{
    let tops = seq![a, b, c];
    assert(0 <= v[0] < tops[0] && 0 <= v[1] < tops[1] && 0 <= v[2] < tops[2]);
}

/// Where a row of the step is kept apart from a place, their values differ.
proof fn lemma_differ_at(m: Mem, args: Args, f: Families, q: PagedTables, u: Point, v: Point)
    requires
        is_step(m, args, f.now, q.x, f.n),
        is_earlier(m, args, f.before, q, f.s),
        u.len() == 1 && v.len() == 3,
        is_kept(m, args, q, u[0], v[0], v[1], v[2]),
        guards_hold(m, args, u, f.now.guards) && guards_hold(m, args, v, f.before.guards),
    ensures
        eval_affine(m, args, u, f.now.value) != eval_affine(m, args, v, f.before.value),
{
    reveal(has_before);
    reveal(is_step);
    reveal(is_earlier);
}

/// The values of the second are there.
proof fn lemma_there_at(m: Mem, args: Args, b: Family, q: PagedTables, n: int, s: int, v: Point)
    requires
        is_earlier(m, args, b, q, s),
        none_overwritten(m, args, q, n, s),
        in_box(args, v, 3, b.bounds),
    ensures
        guards_defined(m, args, v, b.guards),
        guards_hold(m, args, v, b.guards) ==> eval_affine(m, args, v, b.value) is Some,
{
    reveal(none_overwritten);
    reveal(has_before);
    reveal(is_earlier);
    let right = seq![s, q.table_row, q.page];
    assert(is_inside(v, right));
    assert(0 <= v[0] < right[0] && 0 <= v[1] < right[1] && 0 <= v[2] < right[2]);
    assert(is_listed(m, args, q, v[0], v[1], v[2]));
}

/// The values of the first are there.
proof fn lemma_here_at(m: Mem, args: Args, a: Family, q: PagedTables, n: int, s: int, u: Point)
    requires
        is_step(m, args, a, q.x, n),
        none_overwritten(m, args, q, n, s),
        in_box(args, u, 1, a.bounds),
    ensures
        guards_defined(m, args, u, a.guards),
        eval_affine(m, args, u, a.value) is Some,
{
    reveal(none_overwritten);
    reveal(is_step);
    let left = seq![n];
    assert(is_inside(u, left));
    assert(0 <= u[0] < left[0]);
    assert(word_in(q.x.slots, m, args, u[0]) is Some);
}

/// Where no row is written over, the two are apart.
proof fn lemma_kept_apart(m: Mem, args: Args, f: Families, q: PagedTables)
    requires
        is_step(m, args, f.now, q.x, f.n),
        is_earlier(m, args, f.before, q, f.s),
        none_overwritten(m, args, q, f.n, f.s),
    ensures
        are_apart(m, args, f.now, f.before),
{
    reveal(none_overwritten);
    reveal(is_step);
    reveal(is_earlier);
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, f.now.rank, f.now.bounds) implies guards_defined(m, args, pt, f.now.guards)
        && (guards_hold(m, args, pt, f.now.guards) ==> eval_affine(
        m,
        args,
        pt,
        f.now.value,
    ) is Some) by {
        lemma_here_at(m, args, f.now, q, f.n, f.s, pt);
    }
    assert forall|pt: Point| #[trigger]
        in_box(args, pt, f.before.rank, f.before.bounds) implies guards_defined(
        m,
        args,
        pt,
        f.before.guards,
    ) && (guards_hold(m, args, pt, f.before.guards) ==> eval_affine(
        m,
        args,
        pt,
        f.before.value,
    ) is Some) by {
        lemma_there_at(m, args, f.before, q, f.n, f.s, pt);
    }
    assert forall|u: Point, v: Point| #[trigger]
        in_box(args, u, f.now.rank, f.now.bounds) && #[trigger] in_box(
            args,
            v,
            f.before.rank,
            f.before.bounds,
        ) && guards_hold(m, args, u, f.now.guards) && guards_hold(
            m,
            args,
            v,
            f.before.guards,
        ) implies eval_affine(m, args, u, f.now.value) != eval_affine(
        m,
        args,
        v,
        f.before.value,
    ) by {
        assert(is_inside(u, seq![f.n]) && is_inside(v, seq![f.s, q.table_row, q.page]));
        assert(0 <= u[0] < seq![f.n][0]);
        lemma_three(v, f.s, q.table_row, q.page);
        assert(is_kept(m, args, q, u[0], v[0], v[1], v[2]));
        lemma_differ_at(m, args, f, q, u, v);
    }
    reveal(are_apart);
}

/// The core's assertion that the step's rows and the rows from earlier steps are apart holds where
/// no row is written over.
proof fn lemma_apart(w: World, f: Families, q: PagedTables)
    requires
        is_step(w.m, w.args, f.now, q.x, f.n),
        is_earlier(w.m, w.args, f.before, q, f.s),
    ensures
        holds(w.cx, w.m, w.args, w.names, MemAssert::Apart { left: f.now, right: f.before }, w.env)
            == none_overwritten(w.m, w.args, q, f.n, f.s),
{
    lemma_are_apart(w, f.now, f.before);
    if are_apart(w.m, w.args, f.now, f.before) {
        lemma_none_overwritten(w.m, w.args, f, q);
    }
    if none_overwritten(w.m, w.args, q, f.n, f.s) {
        lemma_kept_apart(w.m, w.args, f, q);
    }
}

/// `apart(|t < n| .., |r < s, p < TABLE_ROW, i < PAGE| ..)`
fn not_overwritten(page: usize, table_row: usize, n: LiveCount, s: LiveCount, x: StepTables) -> (f:
    Facts)
    ensures
        f.ok() ==> forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
            is_known(n, args) && is_known(s, args) ==> #[trigger] all_hold(
                cx,
                m,
                args,
                names,
                env,
                f.asserts(),
            ) == none_overwritten(
                m,
                args,
                paged(x, table_row, page),
                count(n, args),
                count(s, args),
            ),
{
    proof {
        reveal(is_step);
        reveal(is_earlier);
        reveal(has_before);
    }
    let (one, Ghost(a)) = stored_in(n, x.slots);
    let (two, Ghost(b)) = kept_rows(page, table_row, s, x);
    let ghost (fa, fb) = (one.family(), two.family());
    let f = apart(one, two);
    proof {
        if f.ok() {
            assert forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
                is_known(n, args) && is_known(s, args) implies #[trigger] all_hold(
                cx,
                m,
                args,
                names,
                env,
                f.asserts(),
            ) == none_overwritten(
                m,
                args,
                paged(x, table_row, page),
                count(n, args),
                count(s, args),
            ) by {
                lemma_box(args, a.0, seq![count(n, args)]);
                lemma_apart(
                    World { cx, m, args, names, env },
                    Families { now: fa, before: fb, n: count(n, args), s: count(s, args) },
                    paged(x, table_row, page),
                );
                assert(f.asserts()[0] == MemAssert::Apart { left: fa, right: fb });
                lemma_alone(cx, m, args, names, env, f.asserts());
            }
        }
    }
    f
}

/// Each request that the tables have room for has a length, and none is longer than the longest.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn lengths_fit(
    m: Mem,
    args: Args,
    x: StepTables,
    requests: int,
    longest: int,
) -> bool {
    forall|r: int|
        0 <= r < requests ==> (#[trigger] word_in(x.lens, m, args, r) matches Some(len) && 0 <= len
            <= longest)
}

/// `forall |r < REQS| 0 <= lens[r] && lens[r] <= MAX_LEN`
fn lengths(requests: usize, longest: usize, x: StepTables) -> (f: Facts)
    ensures
        f.ok() ==> forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env| #[trigger]
            all_hold(cx, m, args, names, env, f.asserts()) == lengths_fit(
                m,
                args,
                x,
                requests as int,
                longest as int,
            ),
{
    proof {
        reveal(lengths_fit);
    }
    let mut box_ = bounds();
    let r = box_.below(requests);
    let (low, high) = (le(0i32, at_coord(x.lens, r)), le(at_coord(x.lens, r), longest));
    let ghost (a, b) = (low, high);
    let claim = and(low, high);
    let ghost (bs, c, open) = (box_.bounds(), claim, box_.ties());
    let f = box_.forall(claim);
    proof {
        if f.ok() {
            let none = Seq::<Affine>::empty();
            assert(c.guards() + open =~= none);
            assert forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env| #[trigger]
                all_hold(cx, m, args, names, env, f.asserts()) == lengths_fit(
                    m,
                    args,
                    x,
                    requests as int,
                    longest as int,
                ) by {
                assert forall|pt: Point| #[trigger]
                    eval_linear(args, pt, bs[0]) == Some(requests as int) by {
                    assert(requests.val(m, args, pt) == Some(requests as int));
                }
                lemma_one(args, bs, requests as int);
                lemma_claims(World { cx, m, args, names, env }, bs, none, c);
                assert forall|pt: Point| pt.len() == 1 implies #[trigger] c.holds(m, args, pt) == (
                word_in(x.lens, m, args, pt[0]) matches Some(len) && 0 <= len <= longest) by {
                    assert(a.holds(m, args, pt) == (word_in(x.lens, m, args, pt[0]) matches Some(
                        len,
                    ) && 0 <= len));
                    assert(b.holds(m, args, pt) == (word_in(x.lens, m, args, pt[0]) matches Some(
                        len,
                    ) && len <= longest));
                }
                if all_hold(cx, m, args, names, env, f.asserts()) {
                    assert forall|k: int| 0 <= k < requests implies (#[trigger] word_in(
                        x.lens,
                        m,
                        args,
                        k,
                    ) matches Some(len) && 0 <= len <= longest) by {
                        assert(in_box(args, seq![k], 1, bs));
                        assert(c.holds(m, args, seq![k]));
                    }
                }
                if lengths_fit(m, args, x, requests as int, longest as int) {
                    assert forall|pt: Point| #[trigger] in_box(args, pt, 1, bs) implies c.holds(
                        m,
                        args,
                        pt,
                    ) by {
                        assert(word_in(x.lens, m, args, pt[0]) is Some);
                    }
                }
            }
        }
    }
    f
}

/// The rows of each live request end within the live rows of the step.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn ends_fit(m: Mem, args: Args, x: StepTables, n: int, s: int) -> bool {
    forall|r: int| 0 <= r < s ==> (#[trigger] is_end(m, args, x, n, r))
}

/// The rows of request `r` end within the first `n` of the step.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
pub(crate) open spec fn is_end(m: Mem, args: Args, x: StepTables, n: int, r: int) -> bool {
    word_in(x.starts, m, args, r + 1) matches Some(end) && end <= n
}

/// `forall |r < s| starts[r + 1] <= n`
fn ends(n: LiveCount, s: LiveCount, x: StepTables) -> (f: Facts)
    ensures
        f.ok() ==> forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
            is_known(n, args) && is_known(s, args) ==> #[trigger] all_hold(
                cx,
                m,
                args,
                names,
                env,
                f.asserts(),
            ) == ends_fit(m, args, x, count(n, args), count(s, args)),
{
    proof {
        reveal(ends_fit);
    }
    let mut box_ = bounds();
    let r = box_.below(s);
    let claim = le(behind_coord(x.starts, r), n);
    let ghost (bs, c, open) = (box_.bounds(), claim, box_.ties());
    let f = box_.forall(claim);
    proof {
        if f.ok() {
            let none = Seq::<Affine>::empty();
            assert(c.guards() + open =~= none);
            assert forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
                is_known(n, args) && is_known(s, args) implies #[trigger] all_hold(
                cx,
                m,
                args,
                names,
                env,
                f.asserts(),
            ) == ends_fit(m, args, x, count(n, args), count(s, args)) by {
                let (live, top) = (count(n, args), count(s, args));
                assert forall|pt: Point| #[trigger] eval_linear(args, pt, bs[0]) == Some(top) by {
                    assert(s.val(m, args, pt) == Some(top));
                }
                lemma_one(args, bs, top);
                lemma_claims(World { cx, m, args, names, env }, bs, none, c);
                assert forall|pt: Point| pt.len() == 1 implies #[trigger] c.holds(m, args, pt)
                    == is_end(m, args, x, live, pt[0]) by {
                    assert(n.val(m, args, pt) == Some(live));
                }
                if all_hold(cx, m, args, names, env, f.asserts()) {
                    assert forall|k: int| 0 <= k < top implies #[trigger] is_end(
                        m,
                        args,
                        x,
                        live,
                        k,
                    ) by {
                        assert(in_box(args, seq![k], 1, bs));
                        assert(c.holds(m, args, seq![k]));
                    }
                }
                if ends_fit(m, args, x, live, top) {
                    assert forall|pt: Point| #[trigger] in_box(args, pt, 1, bs) implies c.holds(
                        m,
                        args,
                        pt,
                    ) by {
                        assert(is_end(m, args, x, live, pt[0]));
                    }
                }
            }
        }
    }
    f
}

/// The sizes of the pool and of its table: positions a page, pages a request, the longest request,
/// the most requests.
#[derive(Clone, Copy)]
pub(crate) struct PoolSizes {
    /// Positions a page.
    pub page: usize,
    /// Pages a request.
    pub table_row: usize,
    /// Positions of the longest request.
    pub longest: usize,
    /// The most requests.
    pub most: usize,
}

/// **What `slots_of` asks before a step's rows are stored**: the rows are free (`rows_are_free`),
/// none that a request has from an earlier step is written over, each is stored where the table of
/// its request says, and the lengths and the ends of the requests are in range.
// verus-lint: allow(no-new-open-spec): what a proved text says, which a reader of a contract reads
#[verifier::opaque]
pub(crate) open spec fn slots_fit(
    m: Mem,
    args: Args,
    x: StepTables,
    z: PoolSizes,
    n: LiveCount,
    s: LiveCount,
    pages: LiveCount,
) -> bool {
    let (rows, live) = (count(n, args), count(s, args));
    &&& rows_are_free(m, args, x.slots, z.page as int, n, pages)
    &&& none_overwritten(m, args, paged(x, z.table_row, z.page), rows, live)
    &&& all_placed(m, args, paged(x, z.table_row, z.page), rows, live)
    &&& lengths_fit(m, args, x, s.size as int, z.longest as int)
    &&& ends_fit(m, args, x, rows, live)
}

/// **`slots_of::<PAGE, TABLE_ROW, MAX_LEN, MAX_SLOTS, n, s, pages, held>(slots, table, lens,
/// starts)`**: its facts hold exactly when `slots_fit`. `long` and `short` are the formats `i64`
/// and `i32` of the list, constants that stand outside of what is proved.
pub(crate) fn slots_of(
    (long, short): (NumFormat, NumFormat),
    z: PoolSizes,
    (n, s, pages, held): (LiveCount, LiveCount, LiveCount, LiveCount),
    x: StepTables,
    b: &mut Builder,
) -> (r: Facts)
    ensures
        final(b).said() == old(b).said(),
        final(b).ok() ==> old(b).ok(),
        r.ok() ==> forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
            is_known(n, args) && is_known(s, args) && is_known(pages, args) ==> #[trigger] all_hold(
                cx,
                m,
                args,
                names,
                env,
                r.asserts(),
            ) == slots_fit(m, args, x, z, n, s, pages),
{
    proof {
        reveal(slots_fit);
    }
    let requests = s.size();
    let mut sizes = Vec::new();
    sizes.push(dim(n));
    let slots = x.slots.is(b, long, sizes);
    let table = x.table.is_table(b, short, rows_of(requests, held, z.most), z.table_row);
    let mut sizes = Vec::new();
    sizes.push(dim(requests));
    let lens = x.lens.is(b, short, sizes);
    let mut sizes = Vec::new();
    sizes.push(dim(add(requests, 1i32)));
    let starts = x.starts.is(b, short, sizes);
    let one = fact(kv_rows(long, z.page, n, pages, slots, b));
    let two = fact(not_overwritten(z.page, z.table_row, n, s, x));
    let three = fact(placed(z.page, z.table_row, n, s, x));
    let four = fact(lengths(requests, z.longest, x));
    let five = fact(ends(n, s, x));
    let ghost (f1, f2, f3, f4, f5) = (one, two, three, four, five);
    let mut all = Vec::new();
    all.push(one);
    all.push(two);
    all.push(three);
    all.push(four);
    all.push(five);
    let r = facts(all);
    proof {
        if r.ok() {
            assert(all@[0] == f1 && all@[1] == f2 && all@[2] == f3 && all@[3] == f4 && all@[4]
                == f5);
            assert(f1.ok() && f2.ok() && f3.ok() && f4.ok() && f5.ok());
            reveal_with_fuel(asserts_of, 6);
            let (a, c, d, e, g) = (
                f1.asserts(),
                f2.asserts(),
                f3.asserts(),
                f4.asserts(),
                f5.asserts(),
            );
            assert(r.asserts() =~= a + c + d + e + g);
            assert forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
                is_known(n, args) && is_known(s, args) && is_known(
                    pages,
                    args,
                ) implies #[trigger] all_hold(cx, m, args, names, env, r.asserts()) == slots_fit(
                m,
                args,
                x,
                z,
                n,
                s,
                pages,
            ) by {
                lemma_joined(cx, m, args, names, env, a + c + d + e, g);
                lemma_joined(cx, m, args, names, env, a + c + d, e);
                lemma_joined(cx, m, args, names, env, a + c, d);
                lemma_joined(cx, m, args, names, env, a, c);
            }
        }
    }
    r
}

} // verus!
