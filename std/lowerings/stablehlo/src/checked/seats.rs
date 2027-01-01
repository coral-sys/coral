//! **The groups of a long step, by the three tables that the host writes** (`asks_seats`): the
//! first row of each group, the single rows, and of each row its seat, a group or a place among
//! the single ones. The program computes the rows of a group over one array, so it rests on these
//! facts:
//! - each number is in its range, also one of a group that is not in use, and a row past the live
//!   ones has no seat;
//! - a live row has a seat, and it is within its group, or it is that single row;
//! - **a group is of one request**: it does not begin before the first row of the request that a
//!   row of it is of. No fact says that of the seat itself: the contract has one word more for
//!   each row, its group's first row, which no program is given.
//!
//! In a contract "the seat of row `t` is `g`" is a pair of bounds, and what follows is said under
//! that pair (`at_its_seat`). The contracts call the facts `grouped_rows`.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::attended::said::{word, Sum};
use super::attended::said::{asks, Said};
#[cfg(verus_keep_ghost)]
use super::attended::step::{
    lemma_line_said, lemma_of, lemma_with, line_said, nothing, number_of, placed_guard,
};
use super::attended::step::{asks_line, of, so_often, sum, with, TablesSeen};
use super::bytes::named::Lies;
#[cfg(verus_keep_ghost)]
use super::closed::{is_row_of, lemma_guards};
use super::paged::window::array_by;
use super::pool::flat::Flat;
#[cfg(verus_keep_ghost)]
use super::pool::flat::{coordinate, lemma_factors, lemma_simple};
#[cfg(verus_keep_ghost)]
use super::attended::is_array;
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::HloNum, ops::*, wire::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::numbers_of, attention::PagedCall, block_groups::*, block_told::groups_by_request,
    compose::*, paged_port::lemma_flat_small,
};
use coral_plan_schema::data::AssertWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::ints_hold, memory::*};
use vstd::prelude::*;

verus! {

/// The three tables that the program is given, and the one that the contract alone names.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SeatsSeen {
    /// The first row of each group.
    pub start: Lies,
    /// The single rows.
    pub single: Lies,
    /// The seat of each row.
    pub seat: Lies,
    /// The first row of each row's group or place.
    pub front: Lies,
    /// How many groups.
    pub groups: u64,
    /// How many single rows at the most.
    pub singles: u64,
    /// The most rows of a group.
    pub many: u64,
    /// How many seats.
    pub rows: u64,
}

impl SeatsSeen {
    /// The facts can count with the sizes.
    pub(crate) open spec fn small(self) -> bool {
        &&& self.groups <= i32::MAX && self.singles <= i32::MAX && self.rows <= i32::MAX
        &&& 0 < self.many <= i32::MAX
    }

    /// The table of a seat's kind, groups (false) or single rows, how many it has, and the first
    /// seat of that kind.
    pub(crate) open spec fn kind(self, alone: bool) -> (Lies, u64, int) {
        if alone {
            (self.single, self.singles, self.groups as int)
        } else {
            (self.start, self.groups, 0)
        }
    }
}

// ---------------------------------------------------------------- What they are
/// Number `i` of a table is `v`.
spec fn has(at: Lies, m: Mem, args: Args, i: int, v: int) -> bool {
    word(at.array(), m, args, i) == Some(v)
}

/// The numbers of a table are rows of the step, or -1.
#[verifier::opaque]
pub(crate) open spec fn names_rows_or_none(
    at: Lies,
    (many, live): (u64, int),
    m: Mem,
    args: Args,
) -> bool {
    forall|i: int|
        0 <= i < many ==> (#[trigger] word(at.array(), m, args, i) matches Some(v) && -1 <= v
            < live)
}

/// Where live row `i` is computed, if its seat is `k`.
pub(crate) open spec fn sits(s: SeatsSeen, m: Mem, args: Args, (i, k): (int, int)) -> bool {
    &&& 0 <= k < s.groups + s.singles
    &&& if k < s.groups {
        word(s.start.array(), m, args, k) matches Some(v) && 0 <= v <= i < v + s.many
    } else {
        word(s.single.array(), m, args, k - s.groups) == Some(i)
    }
}

/// **All that the facts say of the groups**, in one launch.
#[verifier::opaque]
pub(crate) open spec fn seats_stand(t: TablesSeen, s: SeatsSeen, m: Mem, args: Args) -> bool {
    let live = t.live(args);
    &&& names_rows_or_none(s.start, (s.groups, live), m, args)
    &&& names_rows_or_none(s.single, (s.singles, live), m, args)
    &&& forall|i: int|
        0 <= i < s.rows ==> (#[trigger] word(s.seat.array(), m, args, i) matches Some(k) && -1 <= k
            < s.groups + s.singles && (live <= i ==> k == -1) && (i < live ==> sits(
            s,
            m,
            args,
            (i, k),
        )))
    &&& forall|i: int, r: int|
        #![trigger word(s.seat.array(), m, args, i), t.first(m, args, r)]
        is_row_of(t, m, args, (i, r)) && i < s.rows && (word(
            s.seat.array(),
            m,
            args,
            i,
        ) matches Some(k) && k < s.groups) ==> t.first(m, args, r)->0 <= word(
            s.start.array(),
            m,
            args,
            word(s.seat.array(), m, args, i)->0,
        )->0
}

// ---------------------------------------------------------------- The facts
/// So many numbers.
spec fn so_many(n: int) -> Flat {
    Flat { constant: n as i64, ..nothing() }
}

/// So many times number `d` of a table.
spec fn of_row(at: Lies, times: int) -> Sum {
    Sum {
        flat: nothing(),
        a: so_often_spec(at, times, Flat { d0: 1, ..nothing() }),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// A word, for the proof.
spec fn so_often_spec(at: Lies, times: int, index: Flat) -> Option<super::attended::said::Times> {
    Some(super::attended::said::Times { times: times as i64, at, index })
}

/// `flat + times * table[i]`.
spec fn one_word(flat: Flat, at: Lies, times: int) -> Sum {
    Sum { flat, ..of_row(at, times) }
}

/// The seat past the live ones, taken away from -1.
spec fn seat_past(s: SeatsSeen, p: u64) -> Sum {
    let index = Flat { d0: 1, times: 1, param: Some(p), ..nothing() };
    Sum {
        flat: so_many(-1),
        a: so_often_spec(s.seat, -1, index),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// "The seat of row `d0` is `first + d1`", as two bounds.
spec fn at_its_seat(s: SeatsSeen, first: int, up: bool) -> Sum {
    let row = Flat { d0: 1, ..nothing() };
    if up {
        Sum {
            flat: Flat { constant: first as i64, d1: 1, ..nothing() },
            a: so_often_spec(s.seat, -1, row),
            b: None,
            c: None,
            d: None,
            e: None,
        }
    } else {
        Sum {
            flat: Flat { constant: (-first) as i64, d1: (-1) as i64, ..nothing() },
            a: so_often_spec(s.seat, 1, row),
            b: None,
            c: None,
            d: None,
            e: None,
        }
    }
}

/// What is said of a row at its seat: 0, the table's number there is not negative; 1, it is not
/// behind the row; 2, the row is less than `many` behind it; 3, it is not before the row's front.
spec fn seated_value(s: SeatsSeen, (at, many): (Lies, int), what: int) -> Sum {
    let own = Flat { d1: 1, ..nothing() };
    let none = Sum { flat: nothing(), a: None, b: None, c: None, d: None, e: None };
    if what == 0 {
        Sum { a: so_often_spec(at, 1, own), ..none }
    } else if what == 1 {
        Sum { flat: Flat { d0: 1, ..nothing() }, a: so_often_spec(at, -1, own), ..none }
    } else if what == 2 {
        Sum {
            flat: Flat { constant: (many - 1) as i64, d0: (-1) as i64, ..nothing() },
            a: so_often_spec(at, 1, own),
            ..none
        }
    } else {
        Sum {
            a: so_often_spec(at, 1, own),
            b: so_often_spec(s.front, -1, Flat { d0: 1, ..nothing() }),
            ..none
        }
    }
}

/// The fact that says it.
spec fn is_seated_fact(
    t: TablesSeen,
    s: SeatsSeen,
    (alone, many): (bool, int),
    what: int,
    f: Said,
) -> bool {
    let (at, n, first) = s.kind(alone);
    &&& f.tops@.len() == 2 && f.tops@[0] == number_of(1, t.rows) && f.tops@[1] == so_many(n as int)
    &&& f.guards@.len() == 2 && f.guards@[0] == at_its_seat(s, first, false) && f.guards@[1]
        == at_its_seat(s, first, true)
    &&& f.value == seated_value(s, (at, many), what)
}

/// The fact about a row of a request: its front is not before the request's first row.
spec fn is_front_fact(t: TablesSeen, s: SeatsSeen, f: Said) -> bool {
    &&& f.tops@.len() == 2 && f.tops@[0] == number_of(1, t.rows) && f.tops@[1] == number_of(
        1,
        t.served,
    )
    &&& f.guards@.len() == 2 && f.guards@[0] == placed_guard(t, 0) && f.guards@[1] == placed_guard(
        t,
        1,
    )
    &&& f.value == (Sum {
        flat: nothing(),
        a: so_often_spec(s.front, 1, Flat { d0: 1, ..nothing() }),
        b: so_often_spec(t.starts, -1, Flat { d1: 1, ..nothing() }),
        c: None,
        d: None,
        e: None,
    })
}

// ---------------------------------------------------------------- One launch
/// What `flat + times * table[i]` is at `i`.
proof fn lemma_one_word(
    (flat, at, times): (Flat, Lies, int),
    m: Mem,
    args: Args,
    (i, n): (int, int),
)
    requires
        times == 1 || times == -1,
        flat.at(args, seq![i]) == Some(n),
    ensures
        one_word(flat, at, times).at(m, args, seq![i]) == match word(at.array(), m, args, i) {
            Some(v) => Some(n + times * v),
            None => None,
        },
        forall|v: int| #[trigger]
            (times * v) == if times == 1 {
                v
            } else {
                -v
            },
{
    let q = seq![i];
    assert(coordinate(q, 0) == i);
    lemma_of(one_word(flat, at, times).a->0.index, args, q);
    assert forall|v: int| #[trigger]
        (times * v) == if times == 1 {
            v
        } else {
            -v
        } by {
        lemma_simple(times, v);
    }
}

/// Two lines say that a table's numbers are between -1 and a bound.
proof fn lemma_between(
    facts: Seq<MemAssert>,
    at: Lies,
    (many, over): (u64, Flat),
    m: Mem,
    args: Args,
    (i, top): (int, int),
)
    requires
        line_said(facts, so_many(many as int), one_word(so_many(1), at, 1)),
        line_said(facts, so_many(many as int), one_word(over, at, -1)),
        ints_hold(facts, m, args) && 0 <= i < many <= i32::MAX,
        over.at(args, seq![i]) == Some(top - 1),
    ensures
        word(at.array(), m, args, i) matches Some(v) && -1 <= v < top,
{
    let q = seq![i];
    lemma_of(so_many(many as int), args, q);
    lemma_of(so_many(1), args, q);
    lemma_line_said(facts, so_many(many as int), one_word(so_many(1), at, 1), m, args, i);
    lemma_line_said(facts, so_many(many as int), one_word(over, at, -1), m, args, i);
    lemma_one_word((so_many(1), at, 1), m, args, (i, 1));
    lemma_one_word((over, at, -1), m, args, (i, top - 1));
}

/// So they are rows of the step, or none.
proof fn lemma_names_rows(
    facts: Seq<MemAssert>,
    t: TablesSeen,
    (at, many): (Lies, u64),
    m: Mem,
    args: Args,
)
    requires
        line_said(facts, so_many(many as int), one_word(so_many(1), at, 1)),
        line_said(
            facts,
            so_many(many as int),
            one_word(Flat { constant: (-1) as i64, ..number_of(1, t.rows) }, at, -1),
        ),
        ints_hold(facts, m, args) && many <= i32::MAX && t.has_numbers(args),
    ensures
        names_rows_or_none(at, (many, t.live(args)), m, args),
{
    let over = Flat { constant: (-1) as i64, ..number_of(1, t.rows) };
    assert forall|i: int| 0 <= i < many implies (#[trigger] word(
        at.array(),
        m,
        args,
        i,
    ) matches Some(v) && -1 <= v < t.live(args)) by {
        lemma_with(over, args, seq![i]);
        lemma_between(facts, at, (many, over), m, args, (i, t.live(args)));
    }
    reveal(names_rows_or_none);
}

/// The pair of bounds "its seat is this one" holds at a row and its seat.
proof fn lemma_at_its_seat(
    s: SeatsSeen,
    (first, up): (int, bool),
    m: Mem,
    args: Args,
    (i, k): (int, int),
)
    requires
        word(s.seat.array(), m, args, i) == Some(first + k) && 0 <= first <= i32::MAX,
    ensures
        at_its_seat(s, first, up).at(m, args, seq![i, k]) == Some(0int),
{
    let q = seq![i, k];
    assert(coordinate(q, 0) == i && coordinate(q, 1) == k);
    lemma_of(Flat { d0: 1, ..nothing() }, args, q);
    lemma_of(at_its_seat(s, first, up).flat, args, q);
    lemma_simple(1, first + k);
    lemma_simple(-1, first + k);
}

/// Such a fact speaks of a live row and a seat of its kind.
proof fn lemma_seated_inside(
    (t, s): (TablesSeen, SeatsSeen),
    (alone, many, what): (bool, int, int),
    f: Said,
    args: Args,
    (i, k): (int, int),
)
    requires
        is_seated_fact(t, s, (alone, many), what, f) && s.small() && t.has_numbers(args),
        0 <= i < t.live(args) && 0 <= k < s.kind(alone).1,
    ensures
        f.inside(args, seq![i, k]),
{
    let q = seq![i, k];
    assert(coordinate(q, 0) == i && coordinate(q, 1) == k);
    lemma_with(f.tops@[0], args, q);
    lemma_of(f.tops@[1], args, q);
    assert forall|d: int| 0 <= d < q.len() implies (#[trigger] f.tops@[d].at(args, q) matches Some(
        top,
    ) && 0 <= q[d] < top) by {
        assert(d == 0 || d == 1);
    }
}

/// And of a row whose seat this is.
proof fn lemma_seated_guarded(
    (t, s): (TablesSeen, SeatsSeen),
    (alone, many, what): (bool, int, int),
    f: Said,
    m: Mem,
    args: Args,
    (i, k): (int, int),
)
    requires
        is_seated_fact(t, s, (alone, many), what, f) && s.small(),
        word(s.seat.array(), m, args, i) == Some(s.kind(alone).2 + k),
    ensures
        f.guarded(m, args, seq![i, k]),
{
    let (q, first) = (seq![i, k], s.kind(alone).2);
    lemma_at_its_seat(s, (first, false), m, args, (i, k));
    lemma_at_its_seat(s, (first, true), m, args, (i, k));
    assert forall|g: int| 0 <= g < f.guards@.len() implies ((#[trigger] f.guards@[g]).at(
        m,
        args,
        q,
    ) matches Some(v) && 0 <= v) by {
        assert(g == 0 || g == 1);
    }
}

/// The fact speaks of a row at its seat, and its sum is not negative there.
proof fn lemma_seated_asked(
    (t, s): (TablesSeen, SeatsSeen),
    (alone, many, what): (bool, int, int),
    f: Said,
    m: Mem,
    args: Args,
    (i, k): (int, int),
)
    requires
        is_seated_fact(t, s, (alone, many), what, f) && f.holds(m, args) && s.small(),
        t.has_numbers(args) && 0 <= i < t.live(args) && 0 <= k < s.kind(alone).1,
        word(s.seat.array(), m, args, i) == Some(s.kind(alone).2 + k),
    ensures
        seated_value(s, (s.kind(alone).0, many), what).at(m, args, seq![i, k]) matches Some(x) && 0
            <= x,
{
    lemma_seated_inside((t, s), (alone, many, what), f, args, (i, k));
    lemma_seated_guarded((t, s), (alone, many, what), f, m, args, (i, k));
    f.lemma_at(m, args, seq![i, k]);
}

/// What such a sum says where it is not negative.
proof fn lemma_seated_value(
    s: SeatsSeen,
    (at, many, what): (Lies, int, int),
    m: Mem,
    args: Args,
    (i, k): (int, int),
)
    requires
        seated_value(s, (at, many), what).at(m, args, seq![i, k]) matches Some(x) && 0 <= x,
        0 <= what < 4 && 0 < many <= i32::MAX,
    ensures
        word(at.array(), m, args, k) matches Some(v) && if what == 0 {
            0 <= v
        } else if what == 1 {
            v <= i
        } else if what == 2 {
            i < v + many
        } else {
            word(s.front.array(), m, args, i) matches Some(w) && w <= v
        },
{
    let (q, own) = (seq![i, k], Flat { d1: 1, ..nothing() });
    let value = seated_value(s, (at, many), what);
    assert(coordinate(q, 0) == i && coordinate(q, 1) == k);
    lemma_of(own, args, q);
    lemma_of(value.flat, args, q);
    let v = word(at.array(), m, args, k);
    assert(v is Some);
    lemma_simple(1, v->0);
    lemma_simple(-1, v->0);
    if what == 3 {
        lemma_of(Flat { d0: 1, ..nothing() }, args, q);
        let w = word(s.front.array(), m, args, i);
        assert(w is Some);
        lemma_simple(-1, w->0);
    }
}

/// **The fact of a row at its seat holds there.**
proof fn lemma_seated(
    (t, s): (TablesSeen, SeatsSeen),
    (alone, many, what): (bool, int, int),
    f: Said,
    m: Mem,
    args: Args,
    (i, k): (int, int),
)
    requires
        is_seated_fact(t, s, (alone, many), what, f) && f.holds(m, args) && s.small(),
        t.has_numbers(args) && 0 <= i < t.live(args) && 0 <= k < s.kind(alone).1,
        word(s.seat.array(), m, args, i) == Some(s.kind(alone).2 + k),
        0 <= what < 4 && 0 < many <= i32::MAX,
    ensures
        word(s.kind(alone).0.array(), m, args, k) matches Some(v) && if what == 0 {
            0 <= v
        } else if what == 1 {
            v <= i
        } else if what == 2 {
            i < v + many
        } else {
            word(s.front.array(), m, args, i) matches Some(w) && w <= v
        },
{
    lemma_seated_asked((t, s), (alone, many, what), f, m, args, (i, k));
    lemma_seated_value(s, (s.kind(alone).0, many, what), m, args, (i, k));
}

/// The sum of the fact about a row's front.
spec fn front_value(t: TablesSeen, s: SeatsSeen) -> Sum {
    Sum {
        flat: nothing(),
        a: so_often_spec(s.front, 1, Flat { d0: 1, ..nothing() }),
        b: so_often_spec(t.starts, -1, Flat { d1: 1, ..nothing() }),
        c: None,
        d: None,
        e: None,
    }
}

/// The fact speaks of a row and its request, and its sum is not negative there.
proof fn lemma_front_asked(
    (t, s): (TablesSeen, SeatsSeen),
    f: Said,
    m: Mem,
    args: Args,
    (i, r): (int, int),
)
    requires
        is_front_fact(t, s, f) && f.holds(m, args) && t.has_numbers(args),
        is_row_of(t, m, args, (i, r)),
    ensures
        front_value(t, s).at(m, args, seq![i, r]) matches Some(x) && 0 <= x,
{
    let q = seq![i, r];
    assert(coordinate(q, 0) == i && coordinate(q, 1) == r);
    lemma_with(f.tops@[0], args, q);
    lemma_with(f.tops@[1], args, q);
    assert(f.inside(args, q)) by {
        assert forall|d: int| 0 <= d < q.len() implies (#[trigger] f.tops@[d].at(
            args,
            q,
        ) matches Some(top) && 0 <= q[d] < top) by {
            assert(d == 0 || d == 1);
        }
    }
    assert(f.guarded(m, args, q)) by {
        lemma_guards(t, m, args, (i, r));
        assert forall|g: int| 0 <= g < f.guards@.len() implies ((#[trigger] f.guards@[g]).at(
            m,
            args,
            q,
        ) matches Some(v) && 0 <= v) by {
            assert(g == 0 || g == 1);
        }
    }
    f.lemma_at(m, args, q);
}

/// A row's front is not before its request.
proof fn lemma_front(
    (t, s): (TablesSeen, SeatsSeen),
    f: Said,
    m: Mem,
    args: Args,
    (i, r): (int, int),
)
    requires
        is_front_fact(t, s, f) && f.holds(m, args) && t.has_numbers(args),
        is_row_of(t, m, args, (i, r)),
    ensures
        word(s.front.array(), m, args, i) matches Some(w) && t.first(m, args, r)->0 <= w,
{
    let q = seq![i, r];
    lemma_front_asked((t, s), f, m, args, (i, r));
    assert(coordinate(q, 0) == i && coordinate(q, 1) == r);
    lemma_of(Flat { d0: 1, ..nothing() }, args, q);
    lemma_of(Flat { d1: 1, ..nothing() }, args, q);
    lemma_of(nothing(), args, q);
    let w = word(s.front.array(), m, args, i);
    assert(w is Some);
    lemma_simple(1, w->0);
    lemma_simple(-1, t.first(m, args, r)->0);
}

// ---------------------------------------------------------------- All of them
/// The facts that were found, for the proof.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
ghost struct SeatFacts {
    /// Of a group: the three of a seat, and the front.
    pub group: (Said, Said, Said, Said),
    /// Of a single row: the three.
    pub alone: (Said, Said, Said),
    /// Of a row of a request.
    pub front: Said,
}

/// They are these, and the lines are said.
spec fn all_found(t: TablesSeen, s: SeatsSeen, facts: Seq<MemAssert>, f: SeatFacts) -> bool {
    let (many, g, a) = (s.many as int, f.group, f.alone);
    let over = Flat { constant: (-1) as i64, ..number_of(1, t.rows) };
    &&& is_seated_fact(t, s, (false, many), 0, g.0) && is_seated_fact(t, s, (false, many), 1, g.1)
    &&& is_seated_fact(t, s, (false, many), 2, g.2) && is_seated_fact(t, s, (false, many), 3, g.3)
    &&& is_seated_fact(t, s, (true, 1), 0, a.0) && is_seated_fact(t, s, (true, 1), 1, a.1)
    &&& is_seated_fact(t, s, (true, 1), 2, a.2) && is_front_fact(t, s, f.front)
    &&& line_said(facts, so_many(s.groups as int), one_word(so_many(1), s.start, 1))
    &&& line_said(facts, so_many(s.groups as int), one_word(over, s.start, -1))
    &&& line_said(facts, so_many(s.singles as int), one_word(so_many(1), s.single, 1))
    &&& line_said(facts, so_many(s.singles as int), one_word(over, s.single, -1))
    &&& line_said(facts, so_many(s.rows as int), one_word(so_many(1), s.seat, 1))
    &&& line_said(
        facts,
        so_many(s.rows as int),
        one_word(so_many(s.groups + s.singles - 1), s.seat, -1),
    )
    &&& line_said(facts, number_of(1, t.rows), one_word(nothing(), s.seat, 1))
    &&& line_said(
        facts,
        Flat { constant: s.rows as i64, ..number_of(-1, t.rows) },
        seat_past(s, t.rows),
    )
}

/// All the facts hold in this launch.
spec fn all_hold(f: SeatFacts, m: Mem, args: Args) -> bool {
    let (g, a) = (f.group, f.alone);
    &&& g.0.holds(m, args) && g.1.holds(m, args) && g.2.holds(m, args) && g.3.holds(m, args)
    &&& a.0.holds(m, args) && a.1.holds(m, args) && a.2.holds(m, args) && f.front.holds(m, args)
}

/// Every row of the step has a number for its seat: one of a seat, or -1.
proof fn lemma_seat_ranged(
    (t, s): (TablesSeen, SeatsSeen),
    (facts, f): (Seq<MemAssert>, SeatFacts),
    m: Mem,
    args: Args,
    i: int,
)
    requires
        all_found(t, s, facts, f) && all_hold(f, m, args) && ints_hold(facts, m, args),
        s.small() && t.has_numbers(args) && 0 <= i < s.rows,
    ensures
        word(s.seat.array(), m, args, i) matches Some(k) && -1 <= k < s.groups + s.singles,
{
    let all = s.groups + s.singles;
    lemma_of(so_many(all - 1), args, seq![i]);
    lemma_between(facts, s.seat, (s.rows, so_many(all - 1)), m, args, (i, all));
}

/// A live row's is one of a seat.
proof fn lemma_live_has_one(
    (t, s): (TablesSeen, SeatsSeen),
    (facts, f): (Seq<MemAssert>, SeatFacts),
    m: Mem,
    args: Args,
    i: int,
)
    requires
        all_found(t, s, facts, f) && all_hold(f, m, args) && ints_hold(facts, m, args),
        s.small() && t.has_numbers(args) && 0 <= i < s.rows,
        i < t.live(args),
    ensures
        word(s.seat.array(), m, args, i) matches Some(k) && 0 <= k,
{
    let q = seq![i];
    lemma_with(number_of(1, t.rows), args, q);
    lemma_of(nothing(), args, q);
    lemma_line_said(facts, number_of(1, t.rows), one_word(nothing(), s.seat, 1), m, args, i);
    lemma_one_word((nothing(), s.seat, 1), m, args, (i, 0));
}

/// And one behind the live rows has -1.
proof fn lemma_past_has_none(
    (t, s): (TablesSeen, SeatsSeen),
    (facts, f): (Seq<MemAssert>, SeatFacts),
    m: Mem,
    args: Args,
    i: int,
)
    requires
        all_found(t, s, facts, f) && all_hold(f, m, args) && ints_hold(facts, m, args),
        s.small() && t.has_numbers(args) && 0 <= i < s.rows,
        0 <= t.live(args) <= i,
        word(s.seat.array(), m, args, i) matches Some(k) && -1 <= k,
    ensures
        word(s.seat.array(), m, args, i) == Some(-1int),
{
    let (live, k) = (t.live(args), word(s.seat.array(), m, args, i)->0);
    let (x, top) = (i - live, Flat { constant: s.rows as i64, ..number_of(-1, t.rows) });
    let (v, p) = (seat_past(s, t.rows), seq![x]);
    assert(coordinate(p, 0) == x);
    lemma_with(top, args, p);
    lemma_simple(-1, live);
    lemma_line_said(facts, top, v, m, args, x);
    lemma_of(v.flat, args, p);
    lemma_factors(v.a->0.index, p);
    lemma_simple(1, live);
    lemma_simple(-1, k);
}

/// A live row whose seat is a group is within it.
proof fn lemma_sits_in_group(
    (t, s): (TablesSeen, SeatsSeen),
    g: (Said, Said, Said, Said),
    m: Mem,
    args: Args,
    (i, k): (int, int),
)
    requires
        is_seated_fact(t, s, (false, s.many as int), 0, g.0) && g.0.holds(m, args),
        is_seated_fact(t, s, (false, s.many as int), 1, g.1) && g.1.holds(m, args),
        is_seated_fact(t, s, (false, s.many as int), 2, g.2) && g.2.holds(m, args),
        s.small() && t.has_numbers(args) && 0 <= i < t.live(args) && 0 <= k < s.groups,
        word(s.seat.array(), m, args, i) == Some(k),
    ensures
        sits(s, m, args, (i, k)),
{
    let many = s.many as int;
    lemma_seated((t, s), (false, many, 0), g.0, m, args, (i, k));
    lemma_seated((t, s), (false, many, 1), g.1, m, args, (i, k));
    lemma_seated((t, s), (false, many, 2), g.2, m, args, (i, k));
}

/// And one whose seat is a place among the single rows is that row.
proof fn lemma_sits_alone(
    (t, s): (TablesSeen, SeatsSeen),
    a: (Said, Said, Said),
    m: Mem,
    args: Args,
    (i, k): (int, int),
)
    requires
        is_seated_fact(t, s, (true, 1), 1, a.1) && a.1.holds(m, args),
        is_seated_fact(t, s, (true, 1), 2, a.2) && a.2.holds(m, args),
        s.small() && t.has_numbers(args) && 0 <= i < t.live(args),
        s.groups <= k < s.groups + s.singles && word(s.seat.array(), m, args, i) == Some(k),
    ensures
        sits(s, m, args, (i, k)),
{
    lemma_seated((t, s), (true, 1, 1), a.1, m, args, (i, k - s.groups));
    lemma_seated((t, s), (true, 1, 2), a.2, m, args, (i, k - s.groups));
}

/// A live row has a seat, and it is where the row is.
proof fn lemma_sits(
    (t, s): (TablesSeen, SeatsSeen),
    (facts, f): (Seq<MemAssert>, SeatFacts),
    m: Mem,
    args: Args,
    i: int,
)
    requires
        all_found(t, s, facts, f) && all_hold(f, m, args) && ints_hold(facts, m, args),
        s.small() && t.has_numbers(args) && 0 <= i < s.rows,
    ensures
        word(s.seat.array(), m, args, i) matches Some(k) && -1 <= k < s.groups + s.singles && (i
            < t.live(args) ==> sits(s, m, args, (i, k))) && (t.live(args) <= i && 0 <= t.live(args)
            ==> k == -1),
{
    lemma_seat_ranged((t, s), (facts, f), m, args, i);
    let (live, k) = (t.live(args), word(s.seat.array(), m, args, i)->0);
    if i < live {
        lemma_live_has_one((t, s), (facts, f), m, args, i);
        if k < s.groups {
            lemma_sits_in_group((t, s), f.group, m, args, (i, k));
        } else {
            lemma_sits_alone((t, s), f.alone, m, args, (i, k));
        }
    } else if 0 <= live {
        lemma_past_has_none((t, s), (facts, f), m, args, i);
    }
}

/// **So the groups are as the program rests on them.**
proof fn lemma_seats_stand(
    (t, s): (TablesSeen, SeatsSeen),
    (facts, f): (Seq<MemAssert>, SeatFacts),
    m: Mem,
    args: Args,
)
    requires
        all_found(t, s, facts, f) && all_hold(f, m, args) && ints_hold(facts, m, args),
        s.small() && t.has_numbers(args) && 0 <= t.live(args),
    ensures
        seats_stand(t, s, m, args),
{
    lemma_names_rows(facts, t, (s.start, s.groups), m, args);
    lemma_names_rows(facts, t, (s.single, s.singles), m, args);
    assert forall|i: int| 0 <= i < s.rows implies (#[trigger] word(
        s.seat.array(),
        m,
        args,
        i,
    ) matches Some(k) && -1 <= k < s.groups + s.singles && (t.live(args) <= i ==> k == -1) && (i
        < t.live(args) ==> sits(s, m, args, (i, k)))) by {
        lemma_sits((t, s), (facts, f), m, args, i);
    }
    assert forall|i: int, r: int|
        #![trigger word(s.seat.array(), m, args, i), t.first(m, args, r)]
        is_row_of(t, m, args, (i, r)) && i < s.rows && (word(
            s.seat.array(),
            m,
            args,
            i,
        ) matches Some(k) && k < s.groups) implies t.first(m, args, r)->0 <= word(
        s.start.array(),
        m,
        args,
        word(s.seat.array(), m, args, i)->0,
    )->0 by {
        let k = word(s.seat.array(), m, args, i)->0;
        lemma_sits((t, s), (facts, f), m, args, i);
        lemma_front((t, s), f.front, m, args, (i, r));
        lemma_seated((t, s), (false, s.many as int, 3), f.group.3, m, args, (i, k));
    }
    reveal(seats_stand);
}

// ---------------------------------------------------------------- The check
/// The fact of a row at its seat, to be looked for.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn seated_fact(t: &TablesSeen, s: &SeatsSeen, (alone, many): (bool, u64), what: u8) -> (f: Said)
    requires
        s.small() && 0 < many <= i32::MAX && what < 4,
    ensures
        is_seated_fact(*t, *s, (alone, many as int), what as int, f),
{
    let (at, n, first) = if alone {
        (s.single, s.singles, s.groups as i64)
    } else {
        (s.start, s.groups, 0)
    };
    let (row, own) = (of(0, 1, 0, 0, 0), of(0, 0, 1, 0, 0));
    let mut tops = Vec::new();
    tops.push(with(0, 1, t.rows));
    tops.push(of(n as i64, 0, 0, 0, 0));
    let mut guards = Vec::new();
    guards.push(sum(of(-first, 0, -1, 0, 0), so_often(1, s.seat, row), None, None));
    guards.push(sum(of(first, 0, 1, 0, 0), so_often(-1, s.seat, row), None, None));
    let value = match what {
        0 => sum(of(0, 0, 0, 0, 0), so_often(1, at, own), None, None),
        1 => sum(row, so_often(-1, at, own), None, None),
        2 => sum(of(many as i64 - 1, -1, 0, 0, 0), so_often(1, at, own), None, None),
        _ => sum(of(0, 0, 0, 0, 0), so_often(1, at, own), so_often(-1, s.front, row), None),
    };
    Said { tops, guards, value }
}

/// The fact of a row's front, to be looked for.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn front_fact(t: &TablesSeen, s: &SeatsSeen) -> (f: Said)
    ensures
        is_front_fact(*t, *s, f),
{
    let (row, own, next) = (of(0, 1, 0, 0, 0), of(0, 0, 1, 0, 0), of(1, 0, 1, 0, 0));
    let mut tops = Vec::new();
    tops.push(with(0, 1, t.rows));
    tops.push(with(0, 1, t.served));
    let mut guards = Vec::new();
    guards.push(sum(row, so_often(-1, t.starts, own), None, None));
    guards.push(sum(of(-1, -1, 0, 0, 0), so_often(1, t.starts, next), None, None));
    let value = sum(
        of(0, 0, 0, 0, 0),
        so_often(1, s.front, row),
        so_often(-1, t.starts, own),
        None,
    );
    Said { tops, guards, value }
}

/// Whether the facts say that a table's numbers are rows of the step, or -1.
fn asks_rows_or_none(facts: &Vec<AssertWire>, t: &TablesSeen, (at, many): (Lies, u64)) -> (r: bool)
    requires
        many <= i32::MAX,
    ensures
        r ==> line_said(read_asserts(facts@), so_many(many as int), one_word(so_many(1), at, 1))
            && line_said(
            read_asserts(facts@),
            so_many(many as int),
            one_word(Flat { constant: (-1) as i64, ..number_of(1, t.rows) }, at, -1),
        ),
{
    let (row, all) = (of(0, 1, 0, 0, 0), of(many as i64, 0, 0, 0, 0));
    asks_line(facts, all, sum(of(1, 0, 0, 0, 0), so_often(1, at, row), None, None)) && asks_line(
        facts,
        all,
        sum(with(-1, 1, t.rows), so_often(-1, at, row), None, None),
    )
}

/// The table of the rows' fronts, which no program is given: the one of which a fact says that no
/// row's number is before the first row of the row's request. All tables of a step may lie in one
/// buffer, so it is known by its place there too.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn front_of(facts: &Vec<AssertWire>, t: &TablesSeen, s: &SeatsSeen) -> Option<Lies> {
    let mut k = 0;
    while k < facts.len()
        decreases facts.len() - k,
    {
        if let AssertWire::AllHold { conclusion, .. } = &facts[k] {
            let words = &conclusion.words;
            let mut w = 0;
            while words.len() == 2 && w < 2
                invariant
                    w <= 2,
                decreases 2 - w,
            {
                if words[w].0 == 1 {
                    if let Some(front) = array_by(&words[w].1, 0) {
                        if asks(facts, &front_fact(t, &SeatsSeen { front, ..*s })) {
                            return Some(front);
                        }
                    }
                }
                w += 1;
            }
        }
        k += 1;
    }
    None
}

/// **Whether the contract asks that the groups are as the program rests on them**, whose single
/// rows are single.
///
/// # Errors
/// By its name: what no fact says.
pub(crate) fn asks_seats(facts: &Vec<AssertWire>, t: &TablesSeen, s: &SeatsSeen) -> (r: Result<
    (),
    No,
>)
    ensures
        r is Ok ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) && 0 <= t.live(args)
                ==> seats_stand(*t, *s, m, args),
{
    let most = i32::MAX as u64;
    if s.groups > most || s.singles > most || s.rows > most || s.many > most || s.many == 0 {
        return Err("groups of more rows than an i32 counts, or of none");
    }
    if !asks_rows_or_none(facts, t, (s.start, s.groups)) {
        return Err("a group that may begin at no row of the step");
    }
    if !asks_rows_or_none(facts, t, (s.single, s.singles)) {
        return Err("a single row that may be none of the step's");
    }
    let (row, seats) = (of(0, 1, 0, 0, 0), of(s.rows as i64, 0, 0, 0, 0));
    let last = (s.groups + s.singles) as i64 - 1;
    let ranged = asks_line(
        facts,
        seats,
        sum(of(1, 0, 0, 0, 0), so_often(1, s.seat, row), None, None),
    ) && asks_line(facts, seats, sum(of(last, 0, 0, 0, 0), so_often(-1, s.seat, row), None, None));
    if !ranged {
        return Err("a seat that may be none of a group or of a single row");
    }
    let has_one = sum(of(0, 0, 0, 0, 0), so_often(1, s.seat, row), None, None);
    if !asks_line(facts, with(0, 1, t.rows), has_one) {
        return Err("a live row that may have no seat");
    }
    let index = Flat { d0: 1, ..with(0, 1, t.rows) };
    let past = sum(of(-1, 0, 0, 0, 0), so_often(-1, s.seat, index), None, None);
    if !asks_line(facts, with(s.rows as i64, -1, t.rows), past) {
        return Err("a seat of a row that is not live");
    }
    let (a, b) = (seated_fact(t, s, (false, s.many), 0), seated_fact(t, s, (false, s.many), 1));
    let (c, d) = (seated_fact(t, s, (false, s.many), 2), seated_fact(t, s, (false, s.many), 3));
    if !asks(facts, &a) || !asks(facts, &b) || !asks(facts, &c) {
        return Err("a row that may be outside its group");
    }
    let (x, y, z) = (
        seated_fact(t, s, (true, 1), 0),
        seated_fact(t, s, (true, 1), 1),
        seated_fact(t, s, (true, 1), 2),
    );
    if !asks(facts, &x) || !asks(facts, &y) || !asks(facts, &z) {
        return Err("a single row that may be another's");
    }
    let front = front_fact(t, s);
    if !asks(facts, &d) || !asks(facts, &front) {
        return Err("a group that may be of two requests");
    }
    proof {
        let all = read_asserts(facts@);
        let f = SeatFacts { group: (a, b, c, d), alone: (x, y, z), front };
        assert(all_found(*t, *s, all, f));
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(all, m, args) && t.has_numbers(args) && 0 <= t.live(args) implies seats_stand(
            *t,
            *s,
            m,
            args,
        ) by {
            assert(all_hold(f, m, args));
            lemma_seats_stand((*t, *s), (all, f), m, args);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- What the program has
/// The three tables are the program's, whole on a chip.
pub(crate) open spec fn seats_lie(
    u: Lowered,
    s: SeatsSeen,
    (z, x): (GroupSizes, SeatTables),
    chip: int,
) -> bool {
    &&& is_array(u, x.start, s.start, chip, seq![z.groups]) && is_array(
        u,
        x.alone,
        s.single,
        chip,
        seq![z.singles],
    ) && is_array(u, x.seat, s.seat, chip, seq![z.rows])
    &&& s.groups == z.groups && s.singles == z.singles && s.many == z.many && s.rows == z.rows
    &&& !float_format(s.start.element) && !float_format(s.single.element) && !float_format(
        s.seat.element,
    )
}

/// A number that memory has is the program's.
proof fn lemma_entry_is(
    u: Lowered,
    (v, at): (HloMeaning, Lies),
    (chip, n): (int, u64),
    r: ProgramLaunch,
    i: int,
)
    requires
        is_array(u, v, at, chip, seq![n]) && u.happened(r) && 0 <= i < n,
        !float_format(at.element) && word(at.array(), r.m0, r.args, i) is Some,
    ensures
        index_at(v(u.start(r)), chip, i) == HloNum::Int(word(at.array(), r.m0, r.args, i)->0),
{
    reveal(is_array);
    reveal(numbers_of);
    reveal(inside);
    lemma_flat_small(n, 0, i, 0);
    assert(inside(seq![n], seq![i]));
}

/// The program has the first `n` numbers of a table as memory has them, and memory has each.
#[verifier::opaque]
spec fn read_as_memory(
    (v, l): (HloMeaning, Lies),
    n: u64,
    at: (RunStart, int),
    m: Mem,
    args: Args,
) -> bool {
    forall|g: int|
        0 <= g < n ==> (#[trigger] index_at(v(at.0), at.1, g)) is Int && word(l.array(), m, args, g)
            == Some(entry(v, at, g))
}

/// One of them.
proof fn lemma_read_one(
    (v, l): (HloMeaning, Lies),
    n: u64,
    at: (RunStart, int),
    m: Mem,
    args: Args,
    g: int,
)
    requires
        read_as_memory((v, l), n, at, m, args) && 0 <= g < n,
    ensures
        index_at(v(at.0), at.1, g) is Int,
        word(l.array(), m, args, g) == Some(entry(v, at, g)),
{
    reveal(read_as_memory);
}

/// So it has a table of which memory has each number.
proof fn lemma_table_read(
    u: Lowered,
    (v, l): (HloMeaning, Lies),
    (chip, n): (int, u64),
    r: ProgramLaunch,
)
    requires
        is_array(u, v, l, chip, seq![n]) && u.happened(r) && !float_format(l.element),
        forall|g: int| 0 <= g < n ==> (#[trigger] word(l.array(), r.m0, r.args, g)) is Some,
    ensures
        read_as_memory((v, l), n, (u.start(r), chip), r.m0, r.args),
{
    reveal(read_as_memory);
    assert forall|g: int| 0 <= g < n implies (#[trigger] index_at(v(u.start(r)), chip, g)) is Int
        && word(l.array(), r.m0, r.args, g) == Some(entry(v, (u.start(r), chip), g)) by {
        assert(word(l.array(), r.m0, r.args, g) is Some);
        lemma_entry_is(u, (v, l), (chip, n), r, g);
    }
}

/// All three.
spec fn seats_read(
    s: SeatsSeen,
    (z, x): (GroupSizes, SeatTables),
    at: (RunStart, int),
    m: Mem,
    args: Args,
) -> bool {
    &&& read_as_memory((x.start, s.start), z.groups, at, m, args)
    &&& read_as_memory((x.alone, s.single), z.singles, at, m, args)
    &&& read_as_memory((x.seat, s.seat), z.rows, at, m, args)
}

/// The program has them so.
proof fn lemma_seats_read(
    u: Lowered,
    (t, s): (TablesSeen, SeatsSeen),
    (z, x): (GroupSizes, SeatTables),
    (r, chip): (ProgramLaunch, int),
)
    requires
        seats_lie(u, s, (z, x), chip) && u.happened(r) && seats_stand(t, s, r.m0, r.args),
    ensures
        seats_read(s, (z, x), (u.start(r), chip), r.m0, r.args),
{
    reveal(seats_stand);
    reveal(names_rows_or_none);
    lemma_table_read(u, (x.start, s.start), (chip, z.groups), r);
    lemma_table_read(u, (x.alone, s.single), (chip, z.singles), r);
    lemma_table_read(u, (x.seat, s.seat), (chip, z.rows), r);
}

/// What the facts say of one number of the table of a kind, groups or single rows.
proof fn lemma_names_one((t, s): (TablesSeen, SeatsSeen), alone: bool, m: Mem, args: Args, g: int)
    requires
        seats_stand(t, s, m, args) && 0 <= g < s.kind(alone).1,
    ensures
        word(s.kind(alone).0.array(), m, args, g) matches Some(v) && -1 <= v < t.live(args),
{
    reveal(seats_stand);
    reveal(names_rows_or_none);
}

/// And of one seat.
proof fn lemma_seat_one((t, s): (TablesSeen, SeatsSeen), m: Mem, args: Args, i: int)
    requires
        seats_stand(t, s, m, args) && 0 <= i < s.rows,
    ensures
        word(s.seat.array(), m, args, i) matches Some(k) && -1 <= k < s.groups + s.singles && (
        t.live(args) <= i ==> k == -1) && (i < t.live(args) ==> sits(s, m, args, (i, k))),
{
    reveal(seats_stand);
}

/// The program's seat of a live row fits.
proof fn lemma_seat_fits(
    (t, s): (TablesSeen, SeatsSeen),
    (z, x): (GroupSizes, SeatTables),
    at: (RunStart, int),
    m: Mem,
    args: Args,
    i: int,
)
    requires
        seats_stand(t, s, m, args) && seats_read(s, (z, x), at, m, args),
        s.groups == z.groups && s.singles == z.singles && s.many == z.many && s.rows == z.rows,
        0 <= i < t.live(args) <= z.rows,
    ensures
        seat_fits(z, x, at, i),
{
    lemma_seat_one((t, s), m, args, i);
    lemma_read_one((x.seat, s.seat), z.rows, at, m, args, i);
    let k = entry(x.seat, at, i);
    if k < z.groups {
        lemma_read_one((x.start, s.start), z.groups, at, m, args, k);
    } else {
        lemma_read_one((x.alone, s.single), z.singles, at, m, args, k - z.groups);
    }
}

/// So are all of the program's numbers.
proof fn lemma_seats_fit(
    (t, s): (TablesSeen, SeatsSeen),
    (z, x): (GroupSizes, SeatTables),
    at: (RunStart, int),
    m: Mem,
    args: Args,
)
    requires
        seats_stand(t, s, m, args) && seats_read(s, (z, x), at, m, args),
        s.groups == z.groups && s.singles == z.singles && s.many == z.many && s.rows == z.rows,
        0 <= t.live(args) <= z.rows,
    ensures
        seats_right(z, x, at, t.live(args)),
{
    let live = t.live(args);
    assert forall|g: int| 0 <= g < z.groups implies (#[trigger] index_at(
        (x.start)(at.0),
        at.1,
        g,
    )) is Int && -1 <= entry(x.start, at, g) < live by {
        lemma_read_one((x.start, s.start), z.groups, at, m, args, g);
        lemma_names_one((t, s), false, m, args, g);
    }
    assert forall|k: int| 0 <= k < z.singles implies (#[trigger] index_at(
        (x.alone)(at.0),
        at.1,
        k,
    )) is Int && -1 <= entry(x.alone, at, k) < live by {
        lemma_read_one((x.alone, s.single), z.singles, at, m, args, k);
        lemma_names_one((t, s), true, m, args, k);
    }
    assert forall|i: int| 0 <= i < z.rows implies (#[trigger] index_at(
        (x.seat)(at.0),
        at.1,
        i,
    )) is Int && -1 <= entry(x.seat, at, i) < z.groups + z.singles && (live <= i ==> entry(
        x.seat,
        at,
        i,
    ) == -1) by {
        lemma_read_one((x.seat, s.seat), z.rows, at, m, args, i);
        lemma_seat_one((t, s), m, args, i);
    }
    assert forall|i: int| 0 <= i < live implies #[trigger] seat_fits(z, x, at, i) by {
        lemma_seat_fits((t, s), (z, x), at, m, args, i);
    }
    reveal(seats_right);
}

/// A group does not begin before the request of a row of it.
proof fn lemma_group_one((t, s): (TablesSeen, SeatsSeen), m: Mem, args: Args, (i, r): (int, int))
    requires
        seats_stand(t, s, m, args) && is_row_of(t, m, args, (i, r)) && i < s.rows,
        word(s.seat.array(), m, args, i) matches Some(k) && k < s.groups,
    ensures
        t.first(m, args, r)->0 <= word(
            s.start.array(),
            m,
            args,
            word(s.seat.array(), m, args, i)->0,
        )->0,
{
    reveal(seats_stand);
    let _ = (word(s.seat.array(), m, args, i), t.first(m, args, r));
}

/// **So the program's tables are as it rests on them**, in each launch.
pub(crate) proof fn lemma_seats_right(
    u: Lowered,
    (t, s): (TablesSeen, SeatsSeen),
    (z, x): (GroupSizes, SeatTables),
    (r, chip): (ProgramLaunch, int),
    call: PagedCall,
)
    requires
        seats_lie(u, s, (z, x), chip) && u.happened(r),
        seats_stand(t, s, r.m0, r.args) && 0 <= t.live(r.args) <= z.rows,
        forall|i: int, q: int| #[trigger]
            call.is_row_of(i, q) ==> is_row_of(t, r.m0, r.args, (i, q)) && call.start(q) == t.first(
                r.m0,
                r.args,
                q,
            )->0,
    ensures
        seats_right(z, x, (u.start(r), chip), t.live(r.args)),
        groups_by_request((z, x), call, (u.start(r), chip), t.live(r.args)),
{
    let (at, m, args, live) = ((u.start(r), chip), r.m0, r.args, t.live(r.args));
    lemma_seats_read(u, (t, s), (z, x), (r, chip));
    lemma_seats_fit((t, s), (z, x), at, m, args);
    assert forall|i: int, q: int|
        0 <= i < live && #[trigger] call.is_row_of(i, q) && entry(x.seat, at, i)
            < z.groups implies call.start(q) <= entry(x.start, at, entry(x.seat, at, i)) by {
        lemma_read_one((x.seat, s.seat), z.rows, at, m, args, i);
        lemma_seat_one((t, s), m, args, i);
        lemma_group_one((t, s), m, args, (i, q));
        lemma_read_one((x.start, s.start), z.groups, at, m, args, entry(x.seat, at, i));
    }
    reveal(groups_by_request);
}

} // verus!
