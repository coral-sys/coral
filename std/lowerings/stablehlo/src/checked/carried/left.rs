//! **An output over a store of states** (`check_left`): the view shows at a row that is the last of
//! its request the whole unit `to[r]`, and at every other row nothing (`shows_left`).
//!
//! The view's points are `[row, 0, number, request]`, as those of a port over a store. Its guards
//! are that the row is one of the request's, and that no later one is; the contract has the second
//! also as the output's `live` condition, which stands among the view's guards.
use super::super::asked::Asked;
#[cfg(verus_keep_ghost)]
use super::super::attended::{
    said::{lemma_guards_at, says_sum, word, Times},
    step::{lemma_of, nothing, rows_stand},
    tables::lemma_one_on,
};
use super::super::attended::{
    said::{is_sum, same_guards, Sum},
    step::{of, so_often, sum},
};
use super::super::pool::flat::is_param;
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{coordinate, lemma_param, param_sum, Flat};
use super::super::ports::has_format;
#[cfg(verus_keep_ghost)]
use super::super::tables::reads_codecs;
use super::facts::StatesSeen;
#[cfg(verus_keep_ghost)]
use super::facts::{states_fit, units_named};
#[cfg(verus_keep_ghost)]
use super::view::{
    by_request, in_rows, lemma_request_sum, lemma_row_guards, request_sum, row_guards, stands,
};
use super::view::{of_request, StoreSeen};
use crate::compose::dense::rows::is_always;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::rows::lemma_view_parts;
use crate::compose::formats::bytes;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::ByteReading, num::width, wire::*};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::AffineWire;
use coral_plan_schema::data::ViewWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
    lemma_mul_nonnegative,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

// ---------------------------------------------------------------- The view
/// Row `i` is the last of request `r`.
pub(crate) open spec fn ends(t: StatesSeen, m: Mem, args: Args, i: int, r: int) -> bool {
    in_rows(t, m, args, i, r) && i + 1 == t.first(m, args, r + 1)->0
}

/// The three guards of such a view: the row is no earlier than the request's first, no later than
/// its last, and no row of the request is behind it.
#[verifier::opaque]
pub(crate) open spec fn last_guards(t: StatesSeen) -> Seq<Sum> {
    seq![
        request_sum(t.starts, (0, 1, -1, 0)),
        request_sum(t.starts, (-1, -1, 1, 1)),
        request_sum(t.starts, (1, 1, -1, 1)),
    ]
}

/// The byte of number `e` of the unit that request `r` leaves its state in, at a point
/// `[row, 0, e, r]`.
pub(crate) open spec fn left_place(t: StatesSeen, s: StoreSeen) -> Sum {
    Sum {
        flat: Flat { constant: s.at.first, d2: width(s.format) as i64, ..nothing() },
        a: Some(Times { times: s.unit() as i64, at: t.to, index: by_request(0) }),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// **The view shows the unit that a request leaves its state in, at the request's last row.**
#[verifier::opaque]
pub(crate) open spec fn shows_left(v: View, rd: ByteReading, t: StatesSeen, s: StoreSeen) -> bool {
    &&& v.cells.len() == 1 && v.cells[0].buffer == s.at.array().buffer
    &&& v.cells[0].dtype.width == width(s.format) && v.codec == (rd.codec)(s.format)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|m: Mem, args: Args, pt: Point|
        stands(t, m, args) && #[trigger] point_ok(m, args, v, pt) ==> {
            let r = pt[3];
            &&& pt.len() == 4 && pt[1] == 0 && 0 <= pt[2] < s.numbers
            &&& 0 <= pt[0] < t.live(args) && 0 <= r < t.on(args) && ends(t, m, args, pt[0], r)
            &&& eval_affine(m, args, pt, v.cells[0].offset) == Some(
                s.at.array().start + (t.target(m, args, r)->0 * s.numbers + pt[2]) * width(
                    s.format,
                ),
            )
        }
}

/// What the first two of them say of a request that the tables have.
proof fn lemma_own_row(t: StatesSeen, m: Mem, args: Args, pt: Point)
    requires
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests,
    ensures
        ({
            let (gs, r) = (last_guards(t), pt[3]);
            &&& gs[0].at(m, args, pt) == Some(pt[0] - t.first(m, args, r)->0)
            &&& gs[1].at(m, args, pt) == Some(t.first(m, args, r + 1)->0 - 1 - pt[0])
        }),
{
    lemma_row_guards(t, m, args, pt);
    assert(last_guards(t)[0] == row_guards(t)[0] && last_guards(t)[1] == row_guards(t)[1]) by {
        reveal(last_guards);
    }
}

/// And the third.
proof fn lemma_no_later(t: StatesSeen, m: Mem, args: Args, pt: Point)
    requires
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests,
    ensures
        last_guards(t)[2].at(m, args, pt) == Some(1 + pt[0] - t.first(m, args, pt[3] + 1)->0),
{
    assert(rows_stand(t.runs(), m, args)) by {
        reveal(states_fit);
    }
    lemma_one_on(t.runs(), m, args, pt[3]);
    lemma_request_sum(t.starts, (1, 1, -1, 1), m, args, pt);
    assert(last_guards(t)[2] == request_sum(t.starts, (1, 1, -1, 1))) by {
        reveal(last_guards);
    }
}

/// At this point the three guards are there, and none is negative.
pub(crate) open spec fn three_hold(t: StatesSeen, m: Mem, args: Args, pt: Point) -> bool {
    let gs = last_guards(t);
    &&& gs[0].at(m, args, pt) matches Some(a) && a >= 0
    &&& gs[1].at(m, args, pt) matches Some(b) && b >= 0
    &&& gs[2].at(m, args, pt) matches Some(c) && c >= 0
}

/// So it is where a view's guards are the three, the last in front or behind.
proof fn lemma_three_hold(
    guards: Seq<AffineWire>,
    (own, in_front): (Seq<Sum>, bool),
    t: StatesSeen,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        pt.len() == 4 && guards.len() == own.len() && own == (if in_front {
            seq![last_guards(t)[2], last_guards(t)[0], last_guards(t)[1]]
        } else {
            last_guards(t)
        }),
        forall|k: int| 0 <= k < own.len() ==> says_sum(#[trigger] guards[k], 4, own[k]),
        guards_hold(m, args, pt, read_affines(guards)),
    ensures
        three_hold(t, m, args, pt),
{
    assert(last_guards(t).len() == 3) by {
        reveal(last_guards);
    }
    lemma_one_holds(guards, own, 0, m, args, pt);
    lemma_one_holds(guards, own, 1, m, args, pt);
    lemma_one_holds(guards, own, 2, m, args, pt);
}

/// One guard of a view that is this sum is not negative where the guards hold.
proof fn lemma_one_holds(
    guards: Seq<AffineWire>,
    own: Seq<Sum>,
    k: int,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        pt.len() == 4 && guards.len() == own.len() && 0 <= k < own.len(),
        forall|g: int| 0 <= g < own.len() ==> says_sum(#[trigger] guards[g], 4, own[g]),
        guards_hold(m, args, pt, read_affines(guards)),
    ensures
        own[k].at(m, args, pt) matches Some(n) && n >= 0,
{
    let all = read_affines(guards);
    assert(all.len() == guards.len());
    lemma_guards_at(guards, 4, own, m, args, pt);
    assert(eval_affine(m, args, pt, all[k]) == own[k].at(m, args, pt));
}

/// The place of a number at a point.
proof fn lemma_left_place(t: StatesSeen, s: StoreSeen, m: Mem, args: Args, pt: Point)
    requires
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests,
        s.unit() <= i64::MAX,
    ensures
        left_place(t, s).at(m, args, pt) == Some(
            s.at.array().start + (t.target(m, args, pt[3])->0 * s.numbers + pt[2]) * width(
                s.format,
            ),
        ),
{
    let (sum, wide, u) = (left_place(t, s), width(s.format) as int, t.target(m, args, pt[3])->0);
    assert(word(t.to.array(), m, args, pt[3]) is Some) by {
        reveal(states_fit);
        reveal(units_named);
    }
    lemma_of(sum.flat, args, pt);
    lemma_of(by_request(0), args, pt);
    assert(coordinate(pt, 2) == pt[2] && coordinate(pt, 3) == pt[3]);
    lemma_mul_nonnegative(s.numbers as int, wide);
    lemma_mul_is_distributive_add_other_way(wide, u * s.numbers, pt[2]);
    lemma_mul_is_associative(u, s.numbers as int, wide);
    lemma_mul_is_commutative(u, s.unit());
    lemma_mul_is_commutative(wide, pt[2]);
}

/// Whether the guards are the three. The contract's own words put the output's condition first.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn check_guards(v: &ViewWire, t: &StatesSeen) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() == 4 && #[trigger] guards_hold(m, args, pt, read_view(*v).guards)
                ==> three_hold(*t, m, args, pt),
{
    let first = of_request(t.starts, (0, 1, -1, 0));
    let next = of_request(t.starts, (-1, -1, 1, 1));
    let last = of_request(t.starts, (1, 1, -1, 1));
    let mut own: Vec<Sum> = Vec::new();
    own.push(last);
    own.push(first);
    own.push(next);
    let mut behind: Vec<Sum> = Vec::new();
    behind.push(first);
    behind.push(next);
    behind.push(last);
    let in_front = same_guards(&v.guards, 4, &own);
    if !in_front && !same_guards(&v.guards, 4, &behind) {
        return false;
    }
    proof {
        let found = if in_front {
            own@
        } else {
            behind@
        };
        assert(own@ =~= seq![last_guards(*t)[2], last_guards(*t)[0], last_guards(*t)[1]]) by {
            reveal(last_guards);
        }
        assert(behind@ =~= last_guards(*t)) by {
            reveal(last_guards);
        }
        assert(read_view(*v).guards == read_affines(v.guards@)) by {
            reveal(read_view);
        }
        assert forall|m: Mem, args: Args, pt: Point|
            pt.len() == 4 && #[trigger] guards_hold(
                m,
                args,
                pt,
                read_view(*v).guards,
            ) implies three_hold(*t, m, args, pt) by {
            lemma_three_hold(v.guards@, (found, in_front), *t, m, args, pt);
        }
    }
    true
}

/// **Whether the view shows a request's last state.**
pub(crate) fn check_left(asked: Asked<'_>, v: &ViewWire, t: &StatesSeen, s: &StoreSeen) -> (r: bool)
    ensures
        r ==> forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) ==> shows_left(read_view(*v), rd, *t, *s),
{
    if v.rank != 4 || v.bounds.len() != 4 || v.cells.len() != 1 {
        return false;
    }
    let c = &v.cells[0];
    let wide = bytes(s.format);
    if c.buffer.0 != s.at.buffer.0 || c.width != wide || !has_format(asked, v, s.format)
        || !is_always(&v.lane, 0) || s.numbers > i64::MAX as u64 {
        return false;
    }
    let (Some(rows), Some(served), Some(unit)) = (
        is_param(&v.bounds[0]),
        is_param(&v.bounds[3]),
        (s.numbers as i64).checked_mul(wide as i64),
    ) else {
        return false;
    };
    if rows != t.rows || served != t.served || !is_always(&v.bounds[1], 1) || !is_always(
        &v.bounds[2],
        s.numbers as i64,
    ) {
        return false;
    }
    let place = sum(
        of(s.at.first, 0, 0, wide as i64, 0),
        so_often(unit, t.to, of(0, 0, 0, 0, 1)),
        None,
        None,
    );
    if !is_sum(&c.offset, 4, &place) || !check_guards(v, t) {
        return false;
    }
    proof {
        let w = read_view(*v);
        lemma_view_parts(*v);
        assert(place == left_place(*t, *s));
        assert forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) implies shows_left(w, rd, *t, *s) by {
            assert forall|m: Mem, args: Args, pt: Point|
                stands(*t, m, args) && #[trigger] point_ok(m, args, w, pt) implies {
                let r = pt[3];
                &&& pt.len() == 4 && pt[1] == 0 && 0 <= pt[2] < s.numbers
                &&& 0 <= pt[0] < t.live(args) && 0 <= r < t.on(args) && ends(*t, m, args, pt[0], r)
                &&& eval_affine(m, args, pt, w.cells[0].offset) == Some(
                    s.at.array().start + (t.target(m, args, r)->0 * s.numbers + pt[2]) * width(
                        s.format,
                    ),
                )
            } by {
                lemma_param(t.rows, args, pt);
                lemma_param(t.served, args, pt);
                assert(w.bounds[0] == param_sum(t.rows) && w.bounds[3] == param_sum(t.served));
                assert(eval_linear(args, pt, w.bounds[0]) is Some);
                assert(eval_linear(args, pt, w.bounds[1]) == Some(1int));
                assert(eval_linear(args, pt, w.bounds[2]) == Some(s.numbers as int));
                assert(eval_linear(args, pt, w.bounds[3]) is Some);
                lemma_own_row(*t, m, args, pt);
                lemma_no_later(*t, m, args, pt);
                assert(three_hold(*t, m, args, pt));
                lemma_left_place(*t, *s, m, args, pt);
                reveal(says_sum);
            }
            reveal(shows_left);
        }
    }
    true
}

} // verus!
