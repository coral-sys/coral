//! **No row of the step is stored over a position that a request has from before**
//! (`asks_old`): the contract says it as one fact, that two families of numbers are apart. The
//! one is the rows of the pool that the step stores at (`is_step`), the other the rows that the
//! requests have from before, by their lists of pages (`is_old`).
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{coordinate, Flat};
#[cfg(verus_keep_ghost)]
use super::said::{adds, apart, lemma_sum_of, Sum, Times};
use super::said::{asks_apart, Said};
#[cfg(verus_keep_ghost)]
use super::step::{
    all_listed, first_one, lemma_line, lemma_line_word, lemma_of, lemma_once, lemma_position,
    lemma_with, lengths_stand, lists, nothing, old_ones_stay, rows_stand,
};
use super::step::{and_fourth, of, so_often, sum, with, Front, TablesSeen};
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
use coral_plan_schema::data::AssertWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::ints_hold, memory::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_commutative, lemma_mul_unary_negation};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The two families
/// The rows of the step: `|x < n| 0 <= slots[x] ==> slots[x]`.
#[verifier::opaque]
spec fn is_step(t: TablesSeen, a: Said) -> bool {
    let slot = Sum {
        flat: nothing(),
        a: Some(Times { times: 1, at: t.slots, index: first_one() }),
        b: None,
        c: None,
        d: None,
        e: None,
    };
    &&& a.tops@.len() == 1 && a.tops@[0] == (Flat { times: 1, param: Some(t.rows), ..nothing() })
    &&& a.guards@.len() == 1 && a.guards@[0] == slot && a.value == slot
}

/// How many positions request `r` had, less one and less the place's: the guard of the second.
#[verifier::opaque]
spec fn old_guard(t: TablesSeen, front: Option<Front>) -> Sum {
    Sum {
        flat: Flat { constant: (-1) as i64, d1: (-t.page) as i64, d2: (-1) as i64, ..nothing() },
        a: Some(
            Times {
                times: 1,
                at: match front {
                    Some(f) => f.whole,
                    None => t.lens,
                },
                index: first_one(),
            },
        ),
        b: Some(
            Times { times: (-1) as i64, at: t.starts, index: Flat { constant: 1, ..first_one() } },
        ),
        c: Some(Times { times: 1, at: t.starts, index: first_one() }),
        d: match front {
            Some(f) => Some(Times { times: (-t.page) as i64, at: f.first, index: first_one() }),
            None => None,
        },
        e: None,
    }
}

/// The rows of the pool that requests have from before: `|r < s, p < listed, i < page|
/// page * p + i < lens[r] - starts[r + 1] + starts[r] ==> page * table[r * listed + p] + i`.
/// Where front pages have left, `lens` are the whole lengths and `page * first[r]` is taken away.
#[verifier::opaque]
spec fn is_old(t: TablesSeen, front: Option<Front>, b: Said) -> bool {
    &&& b.tops@.len() == 3
    &&& b.tops@[0] == (Flat { times: 1, param: Some(t.served), ..nothing() })
    &&& b.tops@[1] == (Flat { constant: t.listed as i64, ..nothing() })
    &&& b.tops@[2] == (Flat { constant: t.page as i64, ..nothing() })
    &&& b.guards@.len() == 1
    &&& b.guards@[0] == old_guard(t, front)
    &&& b.value == (Sum {
        flat: Flat { d2: 1, ..nothing() },
        a: Some(
            Times {
                times: t.page as i64,
                at: t.table,
                index: Flat { d0: t.listed as i64, d1: 1, ..nothing() },
            },
        ),
        b: None,
        c: None,
        d: None,
        e: None,
    })
}

/// The two families.
fn step_and_old(t: &TablesSeen, front: Option<Front>) -> (r: (Said, Said))
    requires
        t.listed < i64::MAX && 0 < t.page < i64::MAX,
    ensures
        is_step(*t, r.0) && is_old(*t, front, r.1),
{
    let (zero, here, next) = (of(0, 0, 0, 0, 0), of(0, 1, 0, 0, 0), of(1, 1, 0, 0, 0));
    let (listed, page) = (t.listed as i64, t.page as i64);
    let slot = sum(zero, so_often(1, t.slots, here), None, None);
    let mut tops = Vec::new();
    tops.push(with(0, 1, t.rows));
    let mut guards = Vec::new();
    guards.push(slot);
    let a = Said { tops, guards, value: slot };
    let mut tops = Vec::new();
    tops.push(with(0, 1, t.served));
    tops.push(of(listed, 0, 0, 0, 0));
    tops.push(of(page, 0, 0, 0, 0));
    let mut guards = Vec::new();
    let (lens, gone) = match front {
        Some(f) => (f.whole, so_often(-page, f.first, here)),
        None => (t.lens, None),
    };
    let had = sum(
        of(-1, 0, -page, -1, 0),
        so_often(1, lens, here),
        so_often(-1, t.starts, next),
        so_often(1, t.starts, here),
    );
    guards.push(and_fourth(had, gone));
    let words = so_often(page, t.table, of(0, listed, 1, 0, 0));
    let b = Said { tops, guards, value: sum(of(0, 0, 0, 1, 0), words, None, None) };
    proof {
        reveal(is_step);
        reveal(is_old);
        reveal(old_guard);
    }
    (a, b)
}

// ---------------------------------------------------------------- A row of the step
/// A live row of the first family: its guard and its value are its slot.
proof fn lemma_step_row(t: TablesSeen, a: Said, m: Mem, args: Args, x: int)
    requires
        is_step(t, a) && t.has_numbers(args) && 0 <= x < t.live(args),
    ensures
        ({
            let p = seq![x];
            &&& a.inside(args, p) && a.value.at(m, args, p) == t.slot(m, args, x)
            &&& a.guards@.len() == 1 && a.guards@[0].at(m, args, p) == t.slot(m, args, x)
        }),
{
    let p = seq![x];
    reveal(is_step);
    lemma_with(a.tops@[0], args, p);
    lemma_line(a.value, m, args, x);
    lemma_line_word(a.value.a->0, m, args, x);
}

// ---------------------------------------------------------------- A position from before
/// Position `j` of request `r`, as the second family has it: the request, the page and the place.
spec fn old_point(t: TablesSeen, r: int, j: int) -> Point {
    seq![r, j / t.page as int, j % t.page as int]
}

/// It lies below the bounds.
proof fn lemma_old_inside(
    (t, front): (TablesSeen, Option<Front>),
    b: Said,
    args: Args,
    r: int,
    j: int,
)
    requires
        is_old(t, front, b) && t.has_numbers(args) && 0 < t.page < i64::MAX && t.listed < i64::MAX,
        0 <= r < t.on(args) && 0 <= j < t.listed * t.page,
    ensures
        b.inside(args, old_point(t, r, j)) && b.guards@.len() == 1,
{
    let q = old_point(t, r, j);
    reveal(is_old);
    lemma_position(t, j);
    lemma_with(b.tops@[0], args, q);
    lemma_of(b.tops@[1], args, q);
    lemma_of(b.tops@[2], args, q);
    assert forall|k: int| 0 <= k < q.len() implies (#[trigger] b.tops@[k].at(args, q) matches Some(
        top,
    ) && 0 <= q[k] < top) by {
        assert(k == 0 || k == 1 || k == 2);
    }
}

/// Row `r + c` of a table, at a point whose first coordinate is `r`.
proof fn lemma_by_request(f: Flat, args: Args, q: Point)
    requires
        f == (Flat { constant: f.constant, ..first_one() }) && q.len() == 3,
    ensures
        f.at(args, q) == Some(f.constant + q[0]),
{
    lemma_of(f, args, q);
}

/// What the guard has beside its words: how far the position is from the end of what the request
/// had, less the three words.
proof fn lemma_old_place(t: TablesSeen, f: Flat, args: Args, r: int, j: int)
    requires
        0 < t.page < i64::MAX && 0 <= j < t.listed * t.page,
        f == (Flat { constant: (-1) as i64, d1: (-t.page) as i64, d2: (-1) as i64, ..nothing() }),
    ensures
        f.at(args, old_point(t, r, j)) == Some(-1 - j),
{
    let q = old_point(t, r, j);
    let (page, on) = (j / t.page as int, j % t.page as int);
    lemma_position(t, j);
    lemma_of(f, args, q);
    lemma_mul_unary_negation(t.page as int, page);
    assert(coordinate(q, 1) == page && coordinate(q, 2) == on);
}

/// The words of the guard at the position: each is of the request, or of the next one.
proof fn lemma_old_words(
    (t, front): (TablesSeen, Option<Front>),
    m: Mem,
    args: Args,
    (r, j): (int, int),
)
    requires
        front matches Some(f) ==> lists(t, f, m, args, r),
        t.len(m, args, r) is Some && t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
    ensures
        ({
            let (q, g) = (old_point(t, r, j), old_guard(t, front));
            let len = match front {
                Some(f) => f.len(m, args, r)->0,
                None => t.len(m, args, r)->0,
            };
            &&& adds(g.a, m, args, q) == Some(len)
            &&& adds(g.b, m, args, q) == Some(-t.first(m, args, r + 1)->0)
            &&& adds(g.c, m, args, q) == Some(t.first(m, args, r)->0)
            &&& front matches Some(f) ==> 0 < t.page < i64::MAX ==> adds(g.d, m, args, q) == Some(
                -(t.page * f.gone(m, args, r)->0),
            )
            &&& front is None ==> adds(g.d, m, args, q) == Some(0int)
        }),
{
    let (q, g) = (old_point(t, r, j), old_guard(t, front));
    reveal(old_guard);
    let (len, next, first) = (g.a->0, g.b->0, g.c->0);
    lemma_by_request(len.index, args, q);
    lemma_by_request(next.index, args, q);
    lemma_by_request(first.index, args, q);
    lemma_once(len, m, args, q);
    lemma_once(next, m, args, q);
    lemma_once(first, m, args, q);
    assert(1 + r == r + 1);
    if let Some(f) = front {
        lemma_by_request(g.d->0.index, args, q);
        lemma_mul_unary_negation(t.page as int, f.gone(m, args, r)->0);
    }
}

/// Its guard is that the request had it.
proof fn lemma_old_guard(
    (t, front): (TablesSeen, Option<Front>),
    b: Said,
    m: Mem,
    args: Args,
    (r, j): (int, int),
)
    requires
        front matches Some(f) ==> lists(t, f, m, args, r),
        is_old(t, front, b) && 0 < t.page < i64::MAX && 0 <= j < t.listed * t.page,
        t.len(m, args, r) is Some && t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
    ensures
        b.guards@[0].at(m, args, old_point(t, r, j)) == Some(t.had(m, args, r) - 1 - j),
{
    let (q, g) = (old_point(t, r, j), old_guard(t, front));
    assert(b.guards@[0] == g) by {
        reveal(is_old);
    }
    assert(g.flat.at(args, q) == Some(-1 - j)) by {
        reveal(old_guard);
        lemma_old_place(t, g.flat, args, r, j);
    }
    lemma_old_words((t, front), m, args, (r, j));
    let (len, gone) = match front {
        Some(f) => (f.len(m, args, r)->0, t.page * f.gone(m, args, r)->0),
        None => (t.len(m, args, r)->0, 0),
    };
    let (next, first) = (t.first(m, args, r + 1)->0, t.first(m, args, r)->0);
    assert(g.e is None) by {
        reveal(old_guard);
    }
    lemma_sum_of(g, m, args, q);
    assert(-1 - j + len - next + first - gone == t.had(m, args, r) - 1 - j);
}

/// And its value is the row of the pool.
proof fn lemma_old_value(
    (t, front): (TablesSeen, Option<Front>),
    b: Said,
    m: Mem,
    args: Args,
    (r, j): (int, int),
)
    requires
        is_old(t, front, b) && 0 < t.page < i64::MAX && t.listed < i64::MAX,
    ensures
        ({
            let q = old_point(t, r, j);
            b.value.at(m, args, q) is Some ==> b.value.at(m, args, q) == Some(
                t.row_at(m, args, r, j),
            )
        }),
{
    let (q, v) = (old_point(t, r, j), b.value);
    let (page, on) = (j / t.page as int, j % t.page as int);
    let w = v.a->0;
    assert(v.a == Some(w) && v.b is None && v.c is None && v.d is None && v.e is None && w.times
        == t.page && w.at == t.table) by {
        reveal(is_old);
    }
    assert(coordinate(q, 0) == r && coordinate(q, 1) == page && coordinate(q, 2) == on);
    assert(v.flat.at(args, q) == Some(on)) by {
        reveal(is_old);
        lemma_of(v.flat, args, q);
    }
    assert(w.index.at(args, q) == Some(r * t.listed + page)) by {
        reveal(is_old);
        lemma_of(w.index, args, q);
        lemma_mul_is_commutative(t.listed as int, r);
    }
}

/// A position of the second: its guard is that the request had it, and its value the row of the
/// pool.
proof fn lemma_old_row(
    (t, front): (TablesSeen, Option<Front>),
    b: Said,
    m: Mem,
    args: Args,
    (r, j): (int, int),
)
    requires
        front matches Some(f) ==> lists(t, f, m, args, r),
        is_old(t, front, b) && t.has_numbers(args) && 0 < t.page < i64::MAX && t.listed < i64::MAX,
        0 <= r < t.on(args) && 0 <= j < t.listed * t.page,
        t.len(m, args, r) is Some && t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
    ensures
        ({
            let q = seq![r, j / t.page as int, j % t.page as int];
            &&& b.inside(args, q) && b.guards@.len() == 1
            &&& b.guards@[0].at(m, args, q) == Some(t.had(m, args, r) - 1 - j)
            &&& b.value.at(m, args, q) is Some ==> b.value.at(m, args, q) == Some(
                t.row_at(m, args, r, j),
            )
        }),
{
    lemma_old_inside((t, front), b, args, r, j);
    lemma_old_guard((t, front), b, m, args, (r, j));
    lemma_old_value((t, front), b, m, args, (r, j));
}

// ---------------------------------------------------------------- The two are apart
/// The one guard of a family holds, so the point is guarded.
proof fn lemma_one_guard(x: Said, m: Mem, args: Args, p: Point)
    requires
        x.guards@.len() == 1,
        x.guards@[0].at(m, args, p) matches Some(g) && 0 <= g,
    ensures
        x.guarded(m, args, p),
{
}

/// The guards have values at points below the bounds.
proof fn lemma_both_defined(x: Said, y: Said, m: Mem, args: Args, p: Point, q: Point)
    requires
        apart(x, y, m, args) && x.inside(args, p) && y.inside(args, q),
        x.guards@.len() == 1 && y.guards@.len() == 1,
    ensures
        x.guards@[0].at(m, args, p) is Some && y.guards@[0].at(m, args, q) is Some,
{
    reveal(apart);
    assert(x.defined(m, args, p) && y.defined(m, args, q));
}

/// Where both are guarded the values are there, and they are two.
proof fn lemma_two_values(x: Said, y: Said, m: Mem, args: Args, p: Point, q: Point)
    requires
        apart(x, y, m, args) && x.inside(args, p) && y.inside(args, q),
        x.guarded(m, args, p) && y.guarded(m, args, q),
    ensures
        y.value.at(m, args, q) is Some && x.value.at(m, args, p) != y.value.at(m, args, q),
{
    reveal(apart);
}

/// What `apart` says of one point of each: there the values are, and they are two.
proof fn lemma_apart_at(x: Said, y: Said, m: Mem, args: Args, p: Point, q: Point)
    requires
        apart(x, y, m, args) && x.inside(args, p) && y.inside(args, q),
        x.guards@.len() == 1 && y.guards@.len() == 1,
    ensures
        x.guards@[0].at(m, args, p) is Some,
        ({
            let (g, h) = (x.guards@[0].at(m, args, p)->0, y.guards@[0].at(m, args, q)->0);
            0 <= g && 0 <= h ==> y.value.at(m, args, q) is Some && x.value.at(m, args, p)
                != y.value.at(m, args, q)
        }),
{
    lemma_both_defined(x, y, m, args, p, q);
    let (g, h) = (x.guards@[0].at(m, args, p)->0, y.guards@[0].at(m, args, q)->0);
    if 0 <= g && 0 <= h {
        lemma_one_guard(x, m, args, p);
        lemma_one_guard(y, m, args, q);
        lemma_two_values(x, y, m, args, p, q);
    }
}

/// Memory has the slot of each live row.
proof fn lemma_slot_there(t: TablesSeen, a: Said, b: Said, m: Mem, args: Args, x: int)
    requires
        is_step(t, a) && apart(a, b, m, args) && t.has_numbers(args) && 0 <= x < t.live(args),
    ensures
        t.slot(m, args, x) is Some,
{
    lemma_step_row(t, a, m, args, x);
    reveal(apart);
    assert(a.defined(m, args, seq![x]));
    assert(a.guards@[0].at(m, args, seq![x]) is Some);
}

/// Row `x` of the step and position `j` that request `r` had are two rows of the pool.
proof fn lemma_not_over(
    (t, front): (TablesSeen, Option<Front>),
    (a, b): (Said, Said),
    m: Mem,
    args: Args,
    (x, r, j): (int, int, int),
)
    requires
        is_step(t, a) && is_old(t, front, b) && apart(a, b, m, args) && all_listed(
            t,
            front,
            m,
            args,
        ),
        t.has_numbers(args) && t.on(args) <= t.requests,
        rows_stand(t, m, args) && lengths_stand(t, m, args),
        0 < t.page < i64::MAX && t.listed < i64::MAX,
        0 <= x < t.live(args) && 0 <= r < t.on(args),
        0 <= j < t.had(m, args, r) && j < t.listed * t.page && 0 <= t.slot(m, args, x)->0,
    ensures
        t.slot(m, args, x)->0 != t.row_at(m, args, r, j),
{
    assert(t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some) by {
        reveal(rows_stand);
    }
    assert(t.len(m, args, r) is Some) by {
        reveal(lengths_stand);
    }
    lemma_step_row(t, a, m, args, x);
    reveal(all_listed);
    lemma_old_row((t, front), b, m, args, (r, j));
    let q = seq![r, j / t.page as int, j % t.page as int];
    lemma_apart_at(a, b, m, args, seq![x], q);
}

/// What the two families being apart says.
proof fn lemma_old_stay(
    (t, front): (TablesSeen, Option<Front>),
    a: Said,
    b: Said,
    m: Mem,
    args: Args,
)
    requires
        is_step(t, a) && is_old(t, front, b) && apart(a, b, m, args) && all_listed(
            t,
            front,
            m,
            args,
        ),
        t.has_numbers(args) && t.on(args) <= t.requests,
        rows_stand(t, m, args) && lengths_stand(t, m, args),
        0 < t.page < i64::MAX && t.listed < i64::MAX,
    ensures
        old_ones_stay(t, m, args),
{
    assert forall|x: int| 0 <= x < t.live(args) implies (#[trigger] t.slot(m, args, x)) is Some by {
        lemma_slot_there(t, a, b, m, args, x);
    }
    assert forall|x: int, r: int, j: int|
        #![trigger t.slot(m, args, x), t.row_at(m, args, r, j)]
        0 <= x < t.live(args) && 0 <= r < t.on(args) && 0 <= j < t.had(m, args, r) && j < t.listed
            * t.page && 0 <= t.slot(m, args, x)->0 implies t.slot(m, args, x)->0 != t.row_at(
        m,
        args,
        r,
        j,
    ) by {
        lemma_not_over((t, front), (a, b), m, args, (x, r, j));
    }
    reveal(old_ones_stay);
}

// ---------------------------------------------------------------- Asked of the contract
/// Whether it says that no row is stored over an old one.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn asks_old(facts: &Vec<AssertWire>, t: &TablesSeen, front: Option<Front>) -> (r: bool)
    requires
        0 < t.listed < i64::MAX && 0 < t.page < i64::MAX,
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) && t.on(args)
                <= t.requests && rows_stand(*t, m, args) && lengths_stand(*t, m, args)
                && all_listed(*t, front, m, args) ==> old_ones_stay(*t, m, args),
{
    let (a, b) = step_and_old(t, front);
    let r = asks_apart(facts, &a, &b);
    proof {
        if r {
            assert forall|m: Mem, args: Args| #[trigger]
                ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) && t.on(args)
                    <= t.requests && rows_stand(*t, m, args) && lengths_stand(*t, m, args)
                    && all_listed(*t, front, m, args) implies old_ones_stay(*t, m, args) by {
                assert(apart(a, b, m, args));
                lemma_old_stay((*t, front), a, b, m, args);
            }
        }
    }
    r
}

} // verus!
