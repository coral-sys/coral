//! **How many blocks of a request are closed**, by two tables that the host writes for each length
//! of a block: up to each row of the step, its own block among them where it ends one, and of each
//! request before the step. A program finds by them which entries a row may read and which the step
//! makes.
//!
//! A contract cannot name a quotient. It says each number by two sides: so many whole blocks are no
//! more than the positions seen, and one block more is more than those. `asks_closed` looks for
//! these facts among those that a contract asks of its launch; and where they hold, **the number is
//! the quotient** (`closed_are`, `before_are`), of each live row and each live request. A row past
//! the live ones has none (`none_past`), so a text that reads its entries reads nothing. Of a
//! request past the live ones no contract says a number, and no live row is its.
//!
//! The contracts call the tables `closed_k` and `before_k`, and the host writes them so
//! (`closed_tests` of table-checks has the facts in the same words).
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::attended::said::word;
use super::attended::said::{asks, Said, Sum};
use super::attended::step::{and_fourth, asks_line, of, so_often, sum, with, TablesSeen};
#[cfg(verus_keep_ghost)]
use super::attended::{
    said::{lemma_sum_of, Times},
    step::{
        first_one, lemma_line_said, lemma_of, lemma_with, line_said, nothing, number_of,
        placed_guard,
    },
};
use super::bytes::named::Lies;
use super::pool::flat::Flat;
#[cfg(verus_keep_ghost)]
use super::pool::flat::{coordinate, lemma_factors, lemma_simple};
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
use coral_plan_schema::data::AssertWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::ints_hold, memory::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod_converse,
    mul::{lemma_mul_is_commutative, lemma_mul_unary_negation},
};
use vstd::prelude::*;

verus! {

/// The two tables, for blocks of one length.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClosedSeen {
    /// Of each row, the blocks that are closed at its position.
    pub up_to: Lies,
    /// Of each request, those that were closed before the step.
    pub before: Lies,
    /// The positions of a block.
    pub block: u64,
    /// The rows that the first table has.
    pub rows: u64,
}

// ---------------------------------------------------------------- What they are
/// The positions of request `r` up to that of its row `x`, this one among them.
pub(crate) open spec fn seen_at(t: TablesSeen, m: Mem, args: Args, (x, r): (int, int)) -> int {
    t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x + 1
}

/// `x` is a row of request `r`, both live.
pub(crate) open spec fn is_row_of(t: TablesSeen, m: Mem, args: Args, (x, r): (int, int)) -> bool {
    &&& 0 <= x < t.live(args) && 0 <= r < t.on(args)
    &&& t.first(m, args, r) matches Some(from) && from <= x
    &&& t.first(m, args, r + 1) matches Some(to) && x < to
}

/// **The first table has for each live row how many blocks are closed at its position.**
#[verifier::opaque]
pub(crate) open spec fn closed_are(t: TablesSeen, c: ClosedSeen, m: Mem, args: Args) -> bool {
    forall|x: int, r: int|
        #![trigger word(c.up_to.array(), m, args, x), t.first(m, args, r)]
        is_row_of(t, m, args, (x, r)) ==> t.len(m, args, r) is Some && word(
            c.up_to.array(),
            m,
            args,
            x,
        ) == Some(seen_at(t, m, args, (x, r)) / c.block as int)
}

/// **The second has for each live request how many were closed before the step.**
#[verifier::opaque]
pub(crate) open spec fn before_are(t: TablesSeen, c: ClosedSeen, m: Mem, args: Args) -> bool {
    forall|r: int|
        0 <= r < t.on(args) ==> {
            &&& t.len(m, args, r) is Some && t.first(m, args, r) is Some && t.first(
                m,
                args,
                r + 1,
            ) is Some
            &&& #[trigger] word(c.before.array(), m, args, r) == Some(
                t.had(m, args, r) / c.block as int,
            )
        }
}

/// **The words of a table past the live ones say none**: of `all`, number `p` of the launch counts
/// the live ones.
#[verifier::opaque]
pub(crate) open spec fn none_past(at: Lies, (p, all): (u64, u64), m: Mem, args: Args) -> bool {
    forall|i: int|
        args.ints[ParamId(p as nat)] <= i < all ==> (#[trigger] word(
            at.array(),
            m,
            args,
            i,
        ) matches Some(v) && v <= 0)
}

/// A whole number of blocks that the positions fill, and that one more does not fit, is the
/// quotient.
proof fn lemma_quotient(block: int, k: int, n: int)
    requires
        0 < block && block * k <= n < block * k + block,
    ensures
        k == n / block,
{
    lemma_mul_is_commutative(block, k);
    lemma_fundamental_div_mod_converse(n, block, k, n - block * k);
}

// ---------------------------------------------------------------- The facts
/// So many times the word of the coordinate `d`, or of the next one.
spec fn by_request(at: Lies, times: int, second: bool, next: bool) -> Times {
    let constant = if next {
        1i64
    } else {
        0i64
    };
    Times {
        times: times as i64,
        at,
        index: if second {
            Flat { constant, d1: 1, ..nothing() }
        } else {
            Flat { constant, d0: 1, ..nothing() }
        },
    }
}

/// How often the number of blocks is counted: taken away from what was seen, or `more`, put against
/// it.
spec fn counted(c: ClosedSeen, more: bool) -> int {
    if more {
        c.block as int
    } else {
        -c.block
    }
}

/// The two sides of a row's number: the length, the start behind the request, and the number, in
/// the order in which the contracts write them. `more`: one block more is more than was seen.
spec fn closed_side(t: TablesSeen, c: ClosedSeen, more: bool) -> Sum {
    let sign = if more {
        -1int
    } else {
        1int
    };
    Sum {
        flat: Flat {
            constant: if more {
                (c.block - 2) as i64
            } else {
                1
            },
            d0: sign as i64,
            ..nothing()
        },
        a: Some(by_request(t.lens, sign, true, false)),
        b: Some(by_request(t.starts, -sign, true, true)),
        c: Some(by_request(c.up_to, counted(c, more), false, false)),
        d: None,
        e: None,
    }
}

/// The two sides of a request's number: the length, the start behind the request, its own start,
/// and the number. Where one block more is more than the request had, the number comes first, as it
/// stands on the larger side of what the contracts write.
spec fn before_side(t: TablesSeen, c: ClosedSeen, more: bool) -> Sum {
    let sign = if more {
        -1int
    } else {
        1int
    };
    let (len, next, own) = (
        by_request(t.lens, sign, false, false),
        by_request(t.starts, -sign, false, true),
        by_request(t.starts, sign, false, false),
    );
    let number = by_request(c.before, counted(c, more), false, false);
    if more {
        let flat = Flat { constant: (c.block - 1) as i64, ..nothing() };
        Sum { flat, a: Some(number), b: Some(len), c: Some(next), d: Some(own), e: None }
    } else {
        Sum { flat: nothing(), a: Some(len), b: Some(next), c: Some(own), d: Some(number), e: None }
    }
}

/// How many are past the live ones.
spec fn past_top((p, all): (u64, u64)) -> Flat {
    Flat { constant: all as i64, times: (-1) as i64, param: Some(p), ..nothing() }
}

/// The number of one of them, taken away.
spec fn past_side(at: Lies, p: u64) -> Sum {
    let index = Flat { d0: 1, times: 1, param: Some(p), ..nothing() };
    Sum {
        flat: nothing(),
        a: Some(Times { times: (-1) as i64, at, index }),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// The fact about each row of each request.
spec fn is_closed_fact(t: TablesSeen, c: ClosedSeen, more: bool, s: Said) -> bool {
    &&& s.tops@.len() == 2 && s.tops@[0] == number_of(1, t.rows) && s.tops@[1] == number_of(
        1,
        t.served,
    )
    &&& s.guards@.len() == 2 && s.guards@[0] == placed_guard(t, 0) && s.guards@[1] == placed_guard(
        t,
        1,
    )
    &&& s.value == closed_side(t, c, more)
}

/// A length that the facts can count with.
pub(crate) open spec fn is_block(block: u64) -> bool {
    0 < block <= i32::MAX
}

// ---------------------------------------------------------------- One launch
/// What a word of a coordinate adds.
proof fn lemma_by_request(
    (at, times): (Lies, int),
    (second, next): (bool, bool),
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        i64::MIN <= times <= i64::MAX,
    ensures
        ({
            let i = coordinate(
                pt,
                if second {
                    1
                } else {
                    0
                },
            ) + if next {
                1int
            } else {
                0int
            };
            by_request(at, times, second, next).at(m, args, pt) == match word(
                at.array(),
                m,
                args,
                i,
            ) {
                Some(v) => Some(times * v),
                None => None,
            }
        }),
{
    lemma_of(by_request(at, times, second, next).index, args, pt);
}

/// The two guards at a row and a request.
pub(crate) proof fn lemma_guards(t: TablesSeen, m: Mem, args: Args, (x, r): (int, int))
    ensures
        ({
            let q = seq![x, r];
            &&& placed_guard(t, 0).at(m, args, q) == match t.first(m, args, r) {
                Some(from) => Some(x - from),
                None => None,
            }
            &&& placed_guard(t, 1).at(m, args, q) == match t.first(m, args, r + 1) {
                Some(to) => Some(to - 1 - x),
                None => None,
            }
        }),
{
    let q = seq![x, r];
    let (g, h) = (placed_guard(t, 0), placed_guard(t, 1));
    assert(coordinate(q, 0) == x && coordinate(q, 1) == r);
    lemma_of(g.flat, args, q);
    lemma_of(h.flat, args, q);
    lemma_by_request((t.starts, -1), (true, false), m, args, q);
    lemma_by_request((t.starts, 1), (true, true), m, args, q);
    assert(g.a == Some(by_request(t.starts, -1, true, false)));
    assert(h.a == Some(by_request(t.starts, 1, true, true)));
    if let Some(from) = t.first(m, args, r) {
        lemma_simple(-1, from);
    }
    if let Some(to) = t.first(m, args, r + 1) {
        lemma_simple(1, to);
    }
}

/// The sum of a row's side at the row and its request, where all its words are there.
proof fn lemma_closed_sum(
    (t, c, more): (TablesSeen, ClosedSeen, bool),
    m: Mem,
    args: Args,
    (x, r): (int, int),
)
    requires
        is_block(c.block) && closed_side(t, c, more).at(m, args, seq![x, r]) is Some,
    ensures
        t.len(m, args, r) is Some && t.first(m, args, r + 1) is Some,
        word(c.up_to.array(), m, args, x) is Some,
        ({
            let (k, n) = (word(c.up_to.array(), m, args, x)->0, seen_at(t, m, args, (x, r)));
            closed_side(t, c, more).at(m, args, seq![x, r]) == Some(
                if more {
                    c.block * k + c.block - 1 - n
                } else {
                    n - c.block * k
                },
            )
        }),
{
    let (q, v) = (seq![x, r], closed_side(t, c, more));
    let sign = if more {
        -1int
    } else {
        1int
    };
    assert(coordinate(q, 0) == x && coordinate(q, 1) == r);
    lemma_of(v.flat, args, q);
    lemma_by_request((t.lens, sign), (true, false), m, args, q);
    lemma_by_request((t.starts, -sign), (true, true), m, args, q);
    lemma_by_request((c.up_to, counted(c, more)), (false, false), m, args, q);
    let (n, b, k) = (
        t.len(m, args, r)->0,
        t.first(m, args, r + 1)->0,
        word(c.up_to.array(), m, args, x)->0,
    );
    lemma_simple(sign, n);
    lemma_simple(-sign, b);
    lemma_mul_unary_negation(c.block as int, k);
}

/// The row and its request lie below the fact's bounds.
proof fn lemma_closed_inside(
    (t, c, more): (TablesSeen, ClosedSeen, bool),
    s: Said,
    args: Args,
    (x, r): (int, int),
)
    requires
        is_closed_fact(t, c, more, s) && t.has_numbers(args),
        0 <= x < t.live(args) && 0 <= r < t.on(args),
    ensures
        s.inside(args, seq![x, r]),
{
    let q = seq![x, r];
    lemma_with(s.tops@[0], args, q);
    lemma_with(s.tops@[1], args, q);
    assert forall|k: int| 0 <= k < q.len() implies (#[trigger] s.tops@[k].at(args, q) matches Some(
        top,
    ) && 0 <= q[k] < top) by {
        assert(k == 0 || k == 1);
    }
}

/// The fact holds at the row and its request.
proof fn lemma_closed_value(
    (t, c, more): (TablesSeen, ClosedSeen, bool),
    s: Said,
    m: Mem,
    args: Args,
    (x, r): (int, int),
)
    requires
        is_closed_fact(t, c, more, s) && s.holds(m, args),
        t.has_numbers(args) && is_row_of(t, m, args, (x, r)),
    ensures
        closed_side(t, c, more).at(m, args, seq![x, r]) matches Some(v) && 0 <= v,
{
    let q = seq![x, r];
    lemma_closed_inside((t, c, more), s, args, (x, r));
    s.lemma_at(m, args, q);
    assert(s.guarded(m, args, q)) by {
        lemma_guards(t, m, args, (x, r));
        assert forall|g: int| 0 <= g < s.guards@.len() implies ((#[trigger] s.guards@[g]).at(
            m,
            args,
            q,
        ) matches Some(v) && 0 <= v) by {
            assert(g == 0 || g == 1);
        }
    }
}

/// One side of a row's number says what it is meant to.
proof fn lemma_closed_side(
    (t, c, more): (TablesSeen, ClosedSeen, bool),
    s: Said,
    m: Mem,
    args: Args,
    (x, r): (int, int),
)
    requires
        is_closed_fact(t, c, more, s) && s.holds(m, args) && is_block(c.block),
        t.has_numbers(args) && is_row_of(t, m, args, (x, r)),
    ensures
        t.len(m, args, r) is Some && word(c.up_to.array(), m, args, x) is Some,
        ({
            let (k, n) = (word(c.up_to.array(), m, args, x)->0, seen_at(t, m, args, (x, r)));
            if more {
                n < c.block * k + c.block
            } else {
                c.block * k <= n
            }
        }),
{
    lemma_closed_value((t, c, more), s, m, args, (x, r));
    lemma_closed_sum((t, c, more), m, args, (x, r));
}

/// So the number is the quotient, of every live row.
proof fn lemma_closed_are(
    t: TablesSeen,
    c: ClosedSeen,
    (low, high): (Said, Said),
    m: Mem,
    args: Args,
)
    requires
        is_closed_fact(t, c, false, low) && is_closed_fact(t, c, true, high),
        low.holds(m, args) && high.holds(m, args),
        is_block(c.block) && t.has_numbers(args),
    ensures
        closed_are(t, c, m, args),
{
    assert forall|x: int, r: int|
        #![trigger word(c.up_to.array(), m, args, x), t.first(m, args, r)]
        is_row_of(t, m, args, (x, r)) implies t.len(m, args, r) is Some && word(
        c.up_to.array(),
        m,
        args,
        x,
    ) == Some(seen_at(t, m, args, (x, r)) / c.block as int) by {
        lemma_closed_side((t, c, false), low, m, args, (x, r));
        lemma_closed_side((t, c, true), high, m, args, (x, r));
        lemma_quotient(
            c.block as int,
            word(c.up_to.array(), m, args, x)->0,
            seen_at(t, m, args, (x, r)),
        );
    }
    reveal(closed_are);
}

/// And of every live request.
proof fn lemma_before_are(t: TablesSeen, c: ClosedSeen, facts: Seq<MemAssert>, m: Mem, args: Args)
    requires
        line_said(facts, number_of(1, t.served), before_side(t, c, false)),
        line_said(facts, number_of(1, t.served), before_side(t, c, true)),
        ints_hold(facts, m, args) && is_block(c.block) && t.has_numbers(args),
    ensures
        before_are(t, c, m, args),
{
    assert forall|r: int| 0 <= r < t.on(args) implies t.len(m, args, r) is Some && t.first(
        m,
        args,
        r,
    ) is Some && t.first(m, args, r + 1) is Some && #[trigger] word(c.before.array(), m, args, r)
        == Some(t.had(m, args, r) / c.block as int) by {
        lemma_before_side((t, c, false), facts, m, args, r);
        lemma_before_side((t, c, true), facts, m, args, r);
        lemma_quotient(c.block as int, word(c.before.array(), m, args, r)->0, t.had(m, args, r));
    }
    reveal(before_are);
}

/// One side of a request's number.
proof fn lemma_before_side(
    (t, c, more): (TablesSeen, ClosedSeen, bool),
    facts: Seq<MemAssert>,
    m: Mem,
    args: Args,
    r: int,
)
    requires
        line_said(facts, number_of(1, t.served), before_side(t, c, more)) && ints_hold(
            facts,
            m,
            args,
        ),
        is_block(c.block) && t.has_numbers(args) && 0 <= r < t.on(args),
    ensures
        t.len(m, args, r) is Some && t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
        word(c.before.array(), m, args, r) is Some,
        ({
            let (k, n) = (word(c.before.array(), m, args, r)->0, t.had(m, args, r));
            if more {
                n < c.block * k + c.block
            } else {
                c.block * k <= n
            }
        }),
{
    let (q, v) = (seq![r], before_side(t, c, more));
    let sign = if more {
        -1int
    } else {
        1int
    };
    assert(coordinate(q, 0) == r);
    lemma_with(number_of(1, t.served), args, q);
    lemma_line_said(facts, number_of(1, t.served), v, m, args, r);
    lemma_of(v.flat, args, q);
    lemma_by_request((t.lens, sign), (false, false), m, args, q);
    lemma_by_request((t.starts, -sign), (false, true), m, args, q);
    lemma_by_request((t.starts, sign), (false, false), m, args, q);
    lemma_by_request((c.before, counted(c, more)), (false, false), m, args, q);
    let (n, a, b, k) = (
        t.len(m, args, r)->0,
        t.first(m, args, r)->0,
        t.first(m, args, r + 1)->0,
        word(c.before.array(), m, args, r)->0,
    );
    lemma_simple(sign, n);
    lemma_simple(-sign, b);
    lemma_simple(sign, a);
    lemma_mul_unary_negation(c.block as int, k);
}

/// Past the live ones there are none.
proof fn lemma_none_past(facts: Seq<MemAssert>, at: Lies, (p, all): (u64, u64), m: Mem, args: Args)
    requires
        line_said(facts, past_top((p, all)), past_side(at, p)) && ints_hold(facts, m, args),
        args.ints.contains_key(ParamId(p as nat)) && all <= i64::MAX,
        0 <= args.ints[ParamId(p as nat)],
    ensures
        none_past(at, (p, all), m, args),
{
    let live = args.ints[ParamId(p as nat)];
    assert forall|i: int| live <= i < all implies (#[trigger] word(
        at.array(),
        m,
        args,
        i,
    ) matches Some(v) && v <= 0) by {
        let (k, v) = (i - live, past_side(at, p));
        let q = seq![k];
        assert(coordinate(q, 0) == k);
        lemma_with(past_top((p, all)), args, q);
        lemma_line_said(facts, past_top((p, all)), v, m, args, k);
        lemma_of(v.flat, args, q);
        lemma_factors(v.a->0.index, q);
        lemma_simple(1, live);
        lemma_simple(-1, word(at.array(), m, args, i)->0);
    }
    reveal(none_past);
}

// ---------------------------------------------------------------- The check
/// Whether the facts say that a table has none past the live ones.
fn asks_none_past(facts: &Vec<AssertWire>, at: Lies, (p, all): (u64, u64)) -> (r: bool)
    requires
        all <= i64::MAX,
    ensures
        r ==> line_said(read_asserts(facts@), past_top((p, all)), past_side(at, p)),
{
    let index = Flat { d0: 1, ..with(0, 1, p) };
    let value = sum(of(0, 0, 0, 0, 0), so_often(-1, at, index), None, None);
    asks_line(facts, with(all as i64, -1, p), value)
}

/// The fact about each row of each request, to be looked for.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn closed_fact(t: &TablesSeen, c: &ClosedSeen, more: bool) -> (s: Said)
    requires
        is_block(c.block),
    ensures
        is_closed_fact(*t, *c, more, s),
{
    let (own, next) = (of(0, 0, 1, 0, 0), of(1, 0, 1, 0, 0));
    let row = of(0, 1, 0, 0, 0);
    let mut tops = Vec::new();
    tops.push(with(0, 1, t.rows));
    tops.push(with(0, 1, t.served));
    let mut guards = Vec::new();
    guards.push(sum(row, so_often(-1, t.starts, own), None, None));
    guards.push(sum(of(-1, -1, 0, 0, 0), so_often(1, t.starts, next), None, None));
    let block = c.block as i64;
    let value = if more {
        sum(
            of(block - 2, -1, 0, 0, 0),
            so_often(-1, t.lens, own),
            so_often(1, t.starts, next),
            so_often(block, c.up_to, row),
        )
    } else {
        sum(
            of(1, 1, 0, 0, 0),
            so_often(1, t.lens, own),
            so_often(-1, t.starts, next),
            so_often(-block, c.up_to, row),
        )
    };
    Said { tops, guards, value }
}

/// One side of a request's number, to be looked for.
fn before_fact(t: &TablesSeen, c: &ClosedSeen, more: bool) -> (s: Sum)
    requires
        is_block(c.block),
    ensures
        s == before_side(*t, *c, more),
{
    let (own, next) = (of(0, 1, 0, 0, 0), of(1, 1, 0, 0, 0));
    let block = c.block as i64;
    if more {
        let three = sum(
            of(block - 1, 0, 0, 0, 0),
            so_often(block, c.before, own),
            so_often(-1, t.lens, own),
            so_often(1, t.starts, next),
        );
        and_fourth(three, so_often(-1, t.starts, own))
    } else {
        let three = sum(
            of(0, 0, 0, 0, 0),
            so_often(1, t.lens, own),
            so_often(-1, t.starts, next),
            so_often(1, t.starts, own),
        );
        and_fourth(three, so_often(-block, c.before, own))
    }
}

/// The live rows and requests are no fewer than none.
pub(crate) open spec fn counts_on(t: TablesSeen, args: Args) -> bool {
    t.has_numbers(args) && 0 <= t.live(args) && 0 <= t.on(args)
}

/// **All that the facts say of both tables**, in one launch.
#[verifier::opaque]
pub(crate) open spec fn blocks_closed(t: TablesSeen, c: ClosedSeen, m: Mem, args: Args) -> bool {
    &&& closed_are(t, c, m, args) && before_are(t, c, m, args)
    &&& none_past(c.up_to, (t.rows, c.rows), m, args)
}

/// **Whether the contract asks that the first table is the closed blocks of each live row**, of
/// blocks of this length.
///
/// # Errors
/// By its name: which side of the number no fact says.
pub(crate) fn asks_closed_rows(facts: &Vec<AssertWire>, t: &TablesSeen, c: &ClosedSeen) -> (r:
    Result<(), No>)
    ensures
        r is Ok ==> is_block(c.block) && forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) ==> closed_are(
                *t,
                *c,
                m,
                args,
            ),
{
    if c.block == 0 || c.block > i32::MAX as u64 {
        return Err("blocks of no position, or of more than an i32 counts");
    }
    let (low, high) = (closed_fact(t, c, false), closed_fact(t, c, true));
    if !asks(facts, &low) {
        return Err("closed blocks that may be more than the positions of a row fill");
    }
    if !asks(facts, &high) {
        return Err("closed blocks of which one that a row has closed may be missing");
    }
    proof {
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) implies closed_are(
            *t,
            *c,
            m,
            args,
        ) by {
            assert(low.holds(m, args) && high.holds(m, args));
            lemma_closed_are(*t, *c, (low, high), m, args);
        }
    }
    Ok(())
}

/// **Whether the contract asks that both tables are the closed blocks**, of blocks of this length.
///
/// # Errors
/// By its name: which side of which number no fact says.
pub(crate) fn asks_closed(facts: &Vec<AssertWire>, t: &TablesSeen, c: &ClosedSeen) -> (r: Result<
    (),
    No,
>)
    ensures
        r is Ok ==> 0 < c.block && forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && counts_on(*t, args) ==> blocks_closed(
                *t,
                *c,
                m,
                args,
            ),
{
    asks_closed_rows(facts, t, c)?;
    let requests = with(0, 1, t.served);
    if !asks_line(facts, requests, before_fact(t, c, false)) {
        return Err("closed blocks that may be more than a request had positions for");
    }
    if !asks_line(facts, requests, before_fact(t, c, true)) {
        return Err("closed blocks of which one that a request had may be missing");
    }
    let most = i64::MAX as u64;
    if c.rows > most {
        return Err("tables of more words than an i64 counts");
    }
    if !asks_none_past(facts, c.up_to, (t.rows, c.rows)) {
        return Err("closed blocks of a row that is not live");
    }
    proof {
        let all = read_asserts(facts@);
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(all, m, args) && counts_on(*t, args) implies blocks_closed(
            *t,
            *c,
            m,
            args,
        ) by {
            assert(closed_are(*t, *c, m, args));
            lemma_before_are(*t, *c, all, m, args);
            lemma_none_past(all, c.up_to, (t.rows, c.rows), m, args);
            reveal(blocks_closed);
        }
    }
    Ok(())
}

} // verus!
