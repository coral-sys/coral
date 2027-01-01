//! **What a row sees through its window, found among the contract's facts** (`check_window`). The
//! contract speaks by a table that no program is given, the first position that each row sees. Its
//! facts leave that one value: the window's last positions up to the row's own, or all from the
//! first on ([`crate::proofs::listed_place`]). So a port that reads from there reads what the
//! program's own tables say (`lemma_window_sound`).
//!
//! **Where a port counts its members by a sum, a step may have no more rows than the window.** Else
//! the window of a row could begin behind the positions from before the step, and the port would
//! show the row fewer than no members. No fact of a contract says it: the two numbers are compared
//! here, and such a step is refused by name.
//!
//! **Where it counts them by a word of the host for each row, a step may have more.** Three facts
//! leave that word one value, the old positions that the row sees and none where its window begins
//! behind them ([`had_said`]).
use super::super::asked::No;
use super::super::attended::said::{asks, Said, Sum};
#[cfg(verus_keep_ghost)]
use super::super::attended::said::{adds, word, Times};
use super::super::attended::step::{asks_line, of, so_often, sum, with, Front, TablesSeen};
#[cfg(verus_keep_ghost)]
use super::super::attended::step::*;
use super::super::bytes::named::Lies;
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{coordinate, lemma_param, lemma_simple, Flat};
use super::{PagedSeen, WindowSeen};
use crate::compose::formats::bytes;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::element_bytes, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{listed_place::*, paged_port::*};
use coral_plan_schema::data::{AffineWire, AssertWire, PortWire, VarWire, WordKindWire, WordWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::ints_hold, memory::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_nonnegative, lemma_mul_unary_negation};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is found
/// Row `x` is one of request `r`.
pub(crate) open spec fn row_is_of(t: TablesSeen, m: Mem, args: Args, x: int, r: int) -> bool {
    &&& 0 <= x < t.live(args) && 0 <= r < t.on(args)
    &&& t.first(m, args, r)->0 <= x < t.first(m, args, r + 1)->0
}

/// If row `x` is one of request `r`, what it sees begins where its window does, counted from the
/// first listed page on; and no later than the request's old positions end, or the host's word says
/// how many of these it sees.
pub(crate) open spec fn row_sees(
    (t, f): (TablesSeen, Front),
    w: WindowSeen,
    m: Mem,
    args: Args,
    (x, r): (int, int),
) -> bool {
    row_is_of(t, m, args, x, r) ==> {
        let at = t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x;
        let from = window_from(at, w.size as int);
        &&& word(w.low.array(), m, args, x)->0 - t.page * f.gone(m, args, r)->0 == from
        &&& 0 <= from && 0 <= t.had(m, args, r)
        &&& match w.had {
            None => from <= t.had(m, args, r),
            Some(h) => word(h.array(), m, args, x)->0 == if from < t.had(m, args, r) {
                t.had(m, args, r) - from
            } else {
                0
            },
        }
    }
}

/// **Each live row sees through its window**, and memory has the word that says from where.
#[verifier::opaque]
pub(crate) open spec fn all_see(
    of: (TablesSeen, Front),
    w: WindowSeen,
    m: Mem,
    args: Args,
) -> bool {
    &&& forall|x: int|
        0 <= x < of.0.live(args) ==> (#[trigger] word(w.low.array(), m, args, x)) is Some
    &&& w.had matches Some(h) ==> forall|x: int|
        0 <= x < of.0.live(args) ==> (#[trigger] word(h.array(), m, args, x)) is Some
    &&& forall|x: int, r: int| #[trigger] row_sees(of, w, m, args, (x, r))
}

// ---------------------------------------------------------------- A fact of a row and its request
/// The fact over `|x < n, r < s|` whose guards are that row `x` is one of request `r`, and one
/// more.
spec fn is_of_rows(t: TablesSeen, more: Option<Sum>, value: Sum, s: Said) -> bool {
    &&& s.tops@.len() == 2 && s.value == value
    &&& s.tops@[0] == (Flat { times: 1, param: Some(t.rows), ..nothing() })
    &&& s.tops@[1] == (Flat { times: 1, param: Some(t.served), ..nothing() })
    &&& s.guards@.len() == if more is Some {
        3int
    } else {
        2
    }
    &&& s.guards@[0] == placed_guard(t, 0) && s.guards@[1] == placed_guard(t, 1)
    &&& more matches Some(g) ==> s.guards@[2] == g
}

/// That fact.
fn of_rows(t: &TablesSeen, more: Option<Sum>, value: Sum) -> (r: Said)
    ensures
        is_of_rows(*t, more, value, r),
{
    let (own, after) = (of(0, 0, 1, 0, 0), of(1, 0, 1, 0, 0));
    let mut tops = Vec::new();
    tops.push(with(0, 1, t.rows));
    tops.push(with(0, 1, t.served));
    let mut guards = Vec::new();
    guards.push(sum(of(0, 1, 0, 0, 0), so_often(-1, t.starts, own), None, None));
    guards.push(sum(of(-1, -1, 0, 0, 0), so_often(1, t.starts, after), None, None));
    if let Some(g) = more {
        guards.push(g);
    }
    Said { tops, guards, value }
}

/// Entry `c + n * x + k * r` of a table, at the point of row `x` and request `r`.
proof fn lemma_entry(f: Flat, args: Args, (x, r): (int, int))
    requires
        f.param is None && f.d2 == 0 && f.d3 == 0 && f.d4 == 0,
        f.d0 == 0 || f.d0 == 1 || f.d0 == -1,
        f.d1 == 0 || f.d1 == 1,
    ensures
        f.at(args, seq![x, r]) == Some(
            f.constant + (if f.d0 == 0 {
                0
            } else if f.d0 == 1 {
                x
            } else {
                -x
            }) + (if f.d1 == 0 {
                0
            } else {
                r
            }),
        ),
{
    let pt = seq![x, r];
    lemma_of(f, args, pt);
    assert(coordinate(pt, 0) == x && coordinate(pt, 1) == r);
}

/// The row and its request lie below the bounds.
proof fn lemma_rows_inside(
    t: TablesSeen,
    (more, value): (Option<Sum>, Sum),
    s: Said,
    args: Args,
    (x, r): (int, int),
)
    requires
        is_of_rows(t, more, value, s) && t.has_numbers(args),
        0 <= x < t.live(args) && 0 <= r < t.on(args),
    ensures
        s.inside(args, seq![x, r]),
{
    let pt = seq![x, r];
    lemma_with(s.tops@[0], args, pt);
    lemma_with(s.tops@[1], args, pt);
    assert forall|k: int| 0 <= k < pt.len() implies (#[trigger] s.tops@[k].at(
        args,
        pt,
    ) matches Some(top) && 0 <= pt[k] < top) by {
        assert(k == 0 || k == 1);
    }
}

/// The first two guards there: how far the row is from the request's ends.
proof fn lemma_own_guards(t: TablesSeen, m: Mem, args: Args, (x, r): (int, int))
    requires
        t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
    ensures
        placed_guard(t, 0).at(m, args, seq![x, r]) == Some(x - t.first(m, args, r)->0),
        placed_guard(t, 1).at(m, args, seq![x, r]) == Some(t.first(m, args, r + 1)->0 - 1 - x),
{
    let (from, to) = (placed_guard(t, 0), placed_guard(t, 1));
    lemma_entry(from.flat, args, (x, r));
    lemma_entry(from.a->0.index, args, (x, r));
    lemma_simple(-1, t.first(m, args, r)->0);
    lemma_entry(to.flat, args, (x, r));
    lemma_entry(to.a->0.index, args, (x, r));
    lemma_simple(1, t.first(m, args, r + 1)->0);
    assert(1 + r == r + 1);
}

/// The guard is not negative.
spec fn passes(g: Sum, m: Mem, args: Args, pt: Point) -> bool {
    g.at(m, args, pt) matches Some(v) && 0 <= v
}

/// Three guards at the most, each of which holds, so all do.
proof fn lemma_all_pass(s: Said, m: Mem, args: Args, pt: Point)
    requires
        s.guards@.len() == 2 || s.guards@.len() == 3,
        passes(s.guards@[0], m, args, pt) && passes(s.guards@[1], m, args, pt),
        s.guards@.len() == 3 ==> passes(s.guards@[2], m, args, pt),
    ensures
        s.guarded(m, args, pt),
{
    assert forall|k: int| 0 <= k < s.guards@.len() implies ((#[trigger] s.guards@[k]).at(
        m,
        args,
        pt,
    ) matches Some(v) && 0 <= v) by {
        assert(k == 0 || k == 1 || k == 2);
        assert(passes(s.guards@[k], m, args, pt));
    }
}

/// The contract says it in each launch: of each row and its request, where the guard `more` holds,
/// that the sum is not negative.
#[verifier::opaque]
spec fn rows_said(facts: Seq<MemAssert>, t: TablesSeen, (more, value): (Option<Sum>, Sum)) -> bool {
    exists|s: Said| is_of_rows(t, more, value, s) && #[trigger] always(facts, s)
}

/// The facts give this one in every launch.
spec fn always(facts: Seq<MemAssert>, s: Said) -> bool {
    forall|m: Mem, args: Args| #[trigger] ints_hold(facts, m, args) ==> s.holds(m, args)
}

/// **What such a fact says of a row and its request.** Where memory has the guard `more`, and it
/// does not hold, it says nothing.
proof fn lemma_of_rows(
    facts: Seq<MemAssert>,
    t: TablesSeen,
    (more, value): (Option<Sum>, Sum),
    m: Mem,
    args: Args,
    (x, r): (int, int),
)
    requires
        rows_said(facts, t, (more, value)) && ints_hold(facts, m, args),
        t.has_numbers(args) && row_is_of(t, m, args, x, r),
        t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
        more matches Some(g) ==> passes(g, m, args, seq![x, r]),
    ensures
        passes(value, m, args, seq![x, r]),
{
    let pt = seq![x, r];
    reveal(rows_said);
    let s = choose|s: Said| is_of_rows(t, more, value, s) && #[trigger] always(facts, s);
    assert(s.holds(m, args));
    lemma_rows_inside(t, (more, value), s, args, (x, r));
    lemma_own_guards(t, m, args, (x, r));
    lemma_all_pass(s, m, args, pt);
    s.lemma_at(m, args, pt);
}

// ---------------------------------------------------------------- The facts of a window
/// So many times a word of row `x`.
spec fn of_row(times: int, at: Lies) -> Option<Times> {
    Some(Times { times: times as i64, at, index: first_one() })
}

/// So many times word `r + more` of a request.
spec fn of_request(times: int, at: Lies, more: int) -> Option<Times> {
    Some(
        Times {
            times: times as i64,
            at,
            index: Flat { constant: more as i64, d1: 1, ..nothing() },
        },
    )
}

/// `low[x]`, and less one.
spec fn low_less(w: WindowSeen, less: int) -> Sum {
    Sum {
        flat: Flat { constant: (-less) as i64, ..nothing() },
        a: of_row(1, w.low),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// `low[x] - page * first[r]`: how far what the row sees is from the first listed page.
spec fn low_listed(t: TablesSeen, w: WindowSeen) -> Sum {
    Sum {
        flat: nothing(),
        a: of_row(1, w.low),
        b: of_request(-t.page, w.first, 0),
        c: None,
        d: None,
        e: None,
    }
}

/// `size - 1 - (whole[r] - starts[r + 1] + x - low[x])`: how much of the window is left.
spec fn window_left(t: TablesSeen, w: WindowSeen) -> Sum {
    Sum {
        flat: Flat { constant: (w.size - 1) as i64, d0: (-1) as i64, ..nothing() },
        a: of_request(-1, w.whole, 0),
        b: of_request(1, t.starts, 1),
        c: of_row(1, w.low),
        d: None,
        e: None,
    }
}

/// `whole[r] - starts[r + 1] + x + 1 - low[x] - size`: a whole window is seen.
spec fn window_full(t: TablesSeen, w: WindowSeen) -> Sum {
    Sum {
        flat: Flat { constant: (1 - w.size) as i64, d0: 1, ..nothing() },
        a: of_request(1, w.whole, 0),
        b: of_request(-1, t.starts, 1),
        c: of_row(-1, w.low),
        d: None,
        e: None,
    }
}

/// What a word of the row adds.
proof fn lemma_row_word(n: int, at: Lies, m: Mem, args: Args, (x, r): (int, int))
    requires
        i64::MIN <= n <= i64::MAX && word(at.array(), m, args, x) is Some,
    ensures
        adds(of_row(n, at), m, args, seq![x, r]) == Some(n * word(at.array(), m, args, x)->0),
{
    lemma_entry(first_one(), args, (x, r));
}

/// What a word of the request adds, or of the next one.
proof fn lemma_request_word(n: int, at: Lies, more: int, m: Mem, args: Args, (x, r): (int, int))
    requires
        i64::MIN <= n <= i64::MAX && (more == 0 || more == 1),
        word(at.array(), m, args, r + more) is Some,
    ensures
        adds(of_request(n, at, more), m, args, seq![x, r]) == Some(
            n * word(at.array(), m, args, r + more)->0,
        ),
{
    lemma_entry(of_request(n, at, more)->0.index, args, (x, r));
    assert(more + r == r + more);
}

/// `low[x] - 1` there.
proof fn lemma_low_at(w: WindowSeen, m: Mem, args: Args, (x, r): (int, int))
    requires
        word(w.low.array(), m, args, x) is Some,
    ensures
        low_less(w, 1).at(m, args, seq![x, r]) == Some(word(w.low.array(), m, args, x)->0 - 1),
{
    lemma_entry(low_less(w, 1).flat, args, (x, r));
    lemma_row_word(1, w.low, m, args, (x, r));
    lemma_simple(1, word(w.low.array(), m, args, x)->0);
}

/// How far what the row sees is from the first listed page.
proof fn lemma_listed_at(t: TablesSeen, w: WindowSeen, m: Mem, args: Args, (x, r): (int, int))
    requires
        0 < t.page < i64::MAX && word(w.low.array(), m, args, x) is Some,
        word(w.first.array(), m, args, r) is Some,
    ensures
        low_listed(t, w).at(m, args, seq![x, r]) == Some(
            word(w.low.array(), m, args, x)->0 - t.page * word(w.first.array(), m, args, r)->0,
        ),
{
    lemma_entry(nothing(), args, (x, r));
    lemma_row_word(1, w.low, m, args, (x, r));
    lemma_request_word(-t.page, w.first, 0, m, args, (x, r));
    lemma_simple(1, word(w.low.array(), m, args, x)->0);
    lemma_mul_unary_negation(t.page as int, word(w.first.array(), m, args, r)->0);
}

/// The position of row `x` among all of its request.
spec fn last_of(t: TablesSeen, w: WindowSeen, m: Mem, args: Args, (x, r): (int, int)) -> int {
    word(w.whole.array(), m, args, r)->0 - t.first(m, args, r + 1)->0 + x
}

/// How much of the window is left.
proof fn lemma_left_at(t: TablesSeen, w: WindowSeen, m: Mem, args: Args, (x, r): (int, int))
    requires
        0 < w.size < i64::MAX && word(w.low.array(), m, args, x) is Some,
        word(w.whole.array(), m, args, r) is Some && t.first(m, args, r + 1) is Some,
    ensures
        window_left(t, w).at(m, args, seq![x, r]) == Some(
            w.size - 1 - (last_of(t, w, m, args, (x, r)) - word(w.low.array(), m, args, x)->0),
        ),
{
    lemma_entry(window_left(t, w).flat, args, (x, r));
    lemma_request_word(-1, w.whole, 0, m, args, (x, r));
    lemma_request_word(1, t.starts, 1, m, args, (x, r));
    lemma_row_word(1, w.low, m, args, (x, r));
    lemma_simple(-1, word(w.whole.array(), m, args, r)->0);
    lemma_simple(1, t.first(m, args, r + 1)->0);
    lemma_simple(1, word(w.low.array(), m, args, x)->0);
}

/// How far the row is behind a whole window.
proof fn lemma_full_at(t: TablesSeen, w: WindowSeen, m: Mem, args: Args, (x, r): (int, int))
    requires
        0 < w.size < i64::MAX && word(w.low.array(), m, args, x) is Some,
        word(w.whole.array(), m, args, r) is Some && t.first(m, args, r + 1) is Some,
    ensures
        window_full(t, w).at(m, args, seq![x, r]) == Some(
            last_of(t, w, m, args, (x, r)) + 1 - word(w.low.array(), m, args, x)->0 - w.size,
        ),
{
    lemma_entry(window_full(t, w).flat, args, (x, r));
    lemma_request_word(1, w.whole, 0, m, args, (x, r));
    lemma_request_word(-1, t.starts, 1, m, args, (x, r));
    lemma_row_word(-1, w.low, m, args, (x, r));
    lemma_simple(1, word(w.whole.array(), m, args, r)->0);
    lemma_simple(-1, t.first(m, args, r + 1)->0);
    lemma_simple(-1, word(w.low.array(), m, args, x)->0);
}

/// `first[r]`, of each live request.
spec fn gone_of(w: WindowSeen) -> Sum {
    Sum { flat: nothing(), a: of_row(1, w.first), b: None, c: None, d: None, e: None }
}

/// `had[x]`, and less one.
spec fn had_less(h: Lies, less: int) -> Sum {
    Sum {
        flat: Flat { constant: (-less) as i64, ..nothing() },
        a: of_row(1, h),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// `had[x] - (whole[r] - starts[r + 1] + starts[r] - low[x])`: no old position is left out.
spec fn had_all(t: TablesSeen, w: WindowSeen, h: Lies) -> Sum {
    Sum {
        flat: nothing(),
        a: of_row(1, h),
        b: of_request(-1, w.whole, 0),
        c: of_request(1, t.starts, 1),
        d: of_request(-1, t.starts, 0),
        e: of_row(1, w.low),
    }
}

/// `whole[r] - starts[r + 1] + starts[r] - low[x] - had[x]`: nothing else is counted.
spec fn had_alone(t: TablesSeen, w: WindowSeen, h: Lies) -> Sum {
    Sum {
        flat: nothing(),
        a: of_request(1, w.whole, 0),
        b: of_request(-1, t.starts, 1),
        c: of_request(1, t.starts, 0),
        d: of_row(-1, w.low),
        e: of_row(-1, h),
    }
}

/// How many of its whole length a request had before the step, less where the row's window begins.
spec fn old_seen(t: TablesSeen, w: WindowSeen, m: Mem, args: Args, (x, r): (int, int)) -> int {
    word(w.whole.array(), m, args, r)->0 - t.first(m, args, r + 1)->0 + t.first(m, args, r)->0
        - word(w.low.array(), m, args, x)->0
}

/// `had[x] - 1` there.
proof fn lemma_had_less_at(h: Lies, (m, args): (Mem, Args), (x, r): (int, int))
    requires
        word(h.array(), m, args, x) is Some,
    ensures
        had_less(h, 1).at(m, args, seq![x, r]) == Some(word(h.array(), m, args, x)->0 - 1),
{
    lemma_entry(had_less(h, 1).flat, args, (x, r));
    lemma_row_word(1, h, m, args, (x, r));
    lemma_simple(1, word(h.array(), m, args, x)->0);
}

/// Memory has all words of the two sums.
spec fn had_words(
    t: TablesSeen,
    w: WindowSeen,
    h: Lies,
    (m, args): (Mem, Args),
    (x, r): (int, int),
) -> bool {
    &&& word(h.array(), m, args, x) is Some && word(w.low.array(), m, args, x) is Some
    &&& word(w.whole.array(), m, args, r) is Some && t.first(m, args, r) is Some && t.first(
        m,
        args,
        r + 1,
    ) is Some
}

/// By how much the word is more than the old positions there.
proof fn lemma_had_all_at(
    t: TablesSeen,
    w: WindowSeen,
    h: Lies,
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        had_words(t, w, h, (m, args), (x, r)),
    ensures
        had_all(t, w, h).at(m, args, seq![x, r]) == Some(
            word(h.array(), m, args, x)->0 - old_seen(t, w, m, args, (x, r)),
        ),
{
    let at = (x, r);
    lemma_entry(nothing(), args, at);
    lemma_row_word(1, h, m, args, at);
    lemma_request_word(-1, w.whole, 0, m, args, at);
    lemma_request_word(1, t.starts, 1, m, args, at);
    lemma_request_word(-1, t.starts, 0, m, args, at);
    lemma_row_word(1, w.low, m, args, at);
    lemma_simple(1, word(h.array(), m, args, x)->0);
    lemma_simple(-1, word(w.whole.array(), m, args, r)->0);
    lemma_simple(1, t.first(m, args, r + 1)->0);
    lemma_simple(-1, t.first(m, args, r)->0);
    lemma_simple(1, word(w.low.array(), m, args, x)->0);
}

/// And by how much it is less.
proof fn lemma_had_alone_at(
    t: TablesSeen,
    w: WindowSeen,
    h: Lies,
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        had_words(t, w, h, (m, args), (x, r)),
    ensures
        had_alone(t, w, h).at(m, args, seq![x, r]) == Some(
            old_seen(t, w, m, args, (x, r)) - word(h.array(), m, args, x)->0,
        ),
{
    let at = (x, r);
    lemma_entry(nothing(), args, at);
    lemma_request_word(1, w.whole, 0, m, args, at);
    lemma_request_word(-1, t.starts, 1, m, args, at);
    lemma_request_word(1, t.starts, 0, m, args, at);
    lemma_row_word(-1, w.low, m, args, at);
    lemma_row_word(-1, h, m, args, at);
    lemma_simple(1, word(w.whole.array(), m, args, r)->0);
    lemma_simple(-1, t.first(m, args, r + 1)->0);
    lemma_simple(1, t.first(m, args, r)->0);
    lemma_simple(-1, word(w.low.array(), m, args, x)->0);
    lemma_simple(-1, word(h.array(), m, args, x)->0);
}

/// **The three facts that leave the host's word one value.** The first is of all `rows` rows that a
/// step may have.
#[verifier::opaque]
spec fn had_said(facts: Seq<MemAssert>, t: TablesSeen, w: WindowSeen, rows: u64) -> bool {
    w.had matches Some(h) ==> {
        &&& line_said(facts, Flat { constant: rows as i64, ..nothing() }, had_less(h, 0))
        &&& rows_said(facts, t, (None, had_all(t, w, h)))
        &&& rows_said(facts, t, (Some(had_less(h, 1)), had_alone(t, w, h)))
    }
}

/// Memory has the host's word of a live row, and it is no less than 0.
proof fn lemma_had_there(
    facts: Seq<MemAssert>,
    t: TablesSeen,
    w: WindowSeen,
    rows: u64,
    (m, args): (Mem, Args),
    x: int,
)
    requires
        had_said(facts, t, w, rows) && ints_hold(facts, m, args) && w.had is Some,
        0 <= x < t.live(args) <= rows <= i64::MAX,
    ensures
        word(w.had->0.array(), m, args, x) matches Some(v) && 0 <= v,
{
    let (h, top) = (w.had->0, Flat { constant: rows as i64, ..nothing() });
    reveal(had_said);
    lemma_of(top, args, seq![x]);
    lemma_simple(0, x);
    lemma_line(had_less(h, 0), m, args, x);
    lemma_line_word(had_less(h, 0).a->0, m, args, x);
    lemma_line_said(facts, top, had_less(h, 0), m, args, x);
}

/// It is no less than the old positions that the row sees.
proof fn lemma_had_least(
    facts: Seq<MemAssert>,
    t: TablesSeen,
    w: WindowSeen,
    rows: u64,
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        had_said(facts, t, w, rows) && ints_hold(facts, m, args) && t.has_numbers(args),
        w.had is Some && row_is_of(t, m, args, x, r) && had_words(
            t,
            w,
            w.had->0,
            (m, args),
            (x, r),
        ),
    ensures
        old_seen(t, w, m, args, (x, r)) <= word(w.had->0.array(), m, args, x)->0,
{
    lemma_had_all_at(t, w, w.had->0, (m, args), (x, r));
    assert(rows_said(facts, t, (None, had_all(t, w, w.had->0)))) by {
        reveal(had_said);
    }
    lemma_of_rows(facts, t, (None, had_all(t, w, w.had->0)), m, args, (x, r));
}

/// And no more, where it counts one.
proof fn lemma_had_most(
    facts: Seq<MemAssert>,
    t: TablesSeen,
    w: WindowSeen,
    rows: u64,
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        had_said(facts, t, w, rows) && ints_hold(facts, m, args) && t.has_numbers(args),
        w.had is Some && row_is_of(t, m, args, x, r) && had_words(
            t,
            w,
            w.had->0,
            (m, args),
            (x, r),
        ),
        1 <= word(w.had->0.array(), m, args, x)->0,
    ensures
        word(w.had->0.array(), m, args, x)->0 <= old_seen(t, w, m, args, (x, r)),
{
    let h = w.had->0;
    lemma_had_less_at(h, (m, args), (x, r));
    lemma_had_alone_at(t, w, h, (m, args), (x, r));
    assert(rows_said(facts, t, (Some(had_less(h, 1)), had_alone(t, w, h)))) by {
        reveal(had_said);
    }
    lemma_of_rows(facts, t, (Some(had_less(h, 1)), had_alone(t, w, h)), m, args, (x, r));
}

/// **So it is how many old positions the row sees.**
proof fn lemma_had_is(
    facts: Seq<MemAssert>,
    t: TablesSeen,
    w: WindowSeen,
    rows: u64,
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        had_said(facts, t, w, rows) && ints_hold(facts, m, args) && t.has_numbers(args),
        w.had is Some && t.live(args) <= rows <= i64::MAX && row_is_of(t, m, args, x, r),
        word(w.low.array(), m, args, x) is Some && word(w.whole.array(), m, args, r) is Some,
        t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
    ensures
        ({
            let old = old_seen(t, w, m, args, (x, r));
            word(w.had->0.array(), m, args, x)->0 == if 0 < old {
                old
            } else {
                0
            }
        }),
{
    lemma_had_there(facts, t, w, rows, (m, args), x);
    lemma_had_least(facts, t, w, rows, (m, args), (x, r));
    if 1 <= word(w.had->0.array(), m, args, x)->0 {
        lemma_had_most(facts, t, w, rows, (m, args), (x, r));
    }
}

/// The facts are among those that the contract asks.
#[verifier::opaque]
spec fn window_said(facts: Seq<MemAssert>, t: TablesSeen, w: WindowSeen) -> bool {
    &&& line_said(facts, number_of(1, t.rows), low_less(w, 0))
    &&& line_said(facts, number_of(1, t.served), gone_of(w))
    &&& rows_said(facts, t, (None, low_listed(t, w)))
    &&& rows_said(facts, t, (None, window_left(t, w)))
    &&& rows_said(facts, t, (Some(low_less(w, 1)), window_full(t, w)))
}

/// Memory has the first position that a live row sees, and it is no less than 0.
proof fn lemma_low_there(
    facts: Seq<MemAssert>,
    t: TablesSeen,
    w: WindowSeen,
    m: Mem,
    args: Args,
    x: int,
)
    requires
        window_said(facts, t, w) && ints_hold(facts, m, args) && t.has_numbers(args),
        0 <= x < t.live(args),
    ensures
        word(w.low.array(), m, args, x) matches Some(v) && 0 <= v,
{
    reveal(window_said);
    lemma_with(number_of(1, t.rows), args, seq![x]);
    lemma_line(low_less(w, 0), m, args, x);
    lemma_line_word(low_less(w, 0).a->0, m, args, x);
    lemma_line_said(facts, number_of(1, t.rows), low_less(w, 0), m, args, x);
}

/// And how many pages a live request has given back.
proof fn lemma_gone_there(
    facts: Seq<MemAssert>,
    t: TablesSeen,
    w: WindowSeen,
    m: Mem,
    args: Args,
    r: int,
)
    requires
        window_said(facts, t, w) && ints_hold(facts, m, args) && t.has_numbers(args),
        0 <= r < t.on(args),
    ensures
        word(w.first.array(), m, args, r) matches Some(v) && 0 <= v,
{
    reveal(window_said);
    lemma_with(number_of(1, t.served), args, seq![r]);
    lemma_line(gone_of(w), m, args, r);
    lemma_line_word(gone_of(w).a->0, m, args, r);
    lemma_line_said(facts, number_of(1, t.served), gone_of(w), m, args, r);
}

/// **What the facts say of a row's first position, in numbers**: it is on no page that has left,
/// the window reaches from it to the row, and where it is not the request's first the row sees a
/// whole window.
proof fn lemma_window_numbers(
    facts: Seq<MemAssert>,
    t: TablesSeen,
    w: WindowSeen,
    m: Mem,
    args: Args,
    (x, r): (int, int),
)
    requires
        window_said(facts, t, w) && ints_hold(facts, m, args) && t.has_numbers(args),
        0 < t.page < i64::MAX && 0 < w.size < i64::MAX && row_is_of(t, m, args, x, r),
        t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
        word(w.whole.array(), m, args, r) is Some,
    ensures
        ({
            let (low, last) = (word(w.low.array(), m, args, x)->0, last_of(t, w, m, args, (x, r)));
            &&& 0 <= t.page * word(w.first.array(), m, args, r)->0 <= low
            &&& last - low < w.size && (1 <= low ==> low + w.size <= last + 1)
        }),
{
    let at = (x, r);
    lemma_low_there(facts, t, w, m, args, x);
    lemma_gone_there(facts, t, w, m, args, r);
    lemma_mul_nonnegative(t.page as int, word(w.first.array(), m, args, r)->0);
    lemma_low_at(w, m, args, at);
    lemma_listed_at(t, w, m, args, at);
    lemma_left_at(t, w, m, args, at);
    lemma_full_at(t, w, m, args, at);
    reveal(window_said);
    lemma_of_rows(facts, t, (None, low_listed(t, w)), m, args, at);
    lemma_of_rows(facts, t, (None, window_left(t, w)), m, args, at);
    if 1 <= word(w.low.array(), m, args, x)->0 {
        lemma_of_rows(facts, t, (Some(low_less(w, 1)), window_full(t, w)), m, args, at);
    }
}

/// **So a row sees from its window on.**
proof fn lemma_sees(
    facts: Seq<MemAssert>,
    (t, f): (TablesSeen, Front),
    w: WindowSeen,
    rows: int,
    m: Mem,
    args: Args,
    (x, r): (int, int),
)
    requires
        window_said(facts, t, w) && ints_hold(facts, m, args) && t.has_numbers(args),
        had_said(facts, t, w, rows as u64) && 0 <= rows <= i64::MAX,
        w.first == f.first && w.whole == f.whole && 0 < t.page < i64::MAX && 0 < w.size < i64::MAX,
        rows_stand(t, m, args) && lengths_stand(t, m, args) && all_listed(t, Some(f), m, args),
        t.live(args) <= rows && t.on(args) <= t.requests && (w.had is None ==> rows <= w.size),
        row_is_of(t, m, args, x, r) && word(w.low.array(), m, args, x) is Some,
    ensures
        row_sees((t, f), w, m, args, (x, r)),
{
    let (low, left) = (word(w.low.array(), m, args, x)->0, f.gone(m, args, r)->0);
    assert(t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some && 0 <= t.first(
        m,
        args,
        r,
    )->0) by {
        reveal(rows_stand);
    }
    assert(lists(t, f, m, args, r)) by {
        reveal(all_listed);
    }
    assert(0 <= t.had(m, args, r)) by {
        reveal(lengths_stand);
    }
    lemma_window_numbers(facts, t, w, m, args, (x, r));
    lemma_first_seen(last_of(t, w, m, args, (x, r)), low, t.page * left, w.size as int);
    if w.had is None {
        lemma_window_reaches(t.had(m, args, r), x - t.first(m, args, r)->0, w.size as int);
    } else {
        lemma_had_is(facts, t, w, rows as u64, (m, args), (x, r));
    }
}

// ---------------------------------------------------------------- The check
/// Whether the contract asks the facts.
fn asks_window(facts: &Vec<AssertWire>, t: &TablesSeen, w: &WindowSeen) -> (r: bool)
    requires
        0 < t.page < i64::MAX && 0 < w.size < i64::MAX,
    ensures
        r ==> window_said(read_asserts(facts@), *t, *w),
{
    let (page, size) = (t.page as i64, w.size as i64);
    let (zero, here, own) = (of(0, 0, 0, 0, 0), of(0, 1, 0, 0, 0), of(0, 0, 1, 0, 0));
    let after = of(1, 0, 1, 0, 0);
    let (rows, served) = (with(0, 1, t.rows), with(0, 1, t.served));
    let low = so_often(1, w.low, here);
    let gone = sum(zero, so_often(1, w.first, here), None, None);
    let listed = of_rows(t, None, sum(zero, low, so_often(-page, w.first, own), None));
    let left = sum(
        of(size - 1, -1, 0, 0, 0),
        so_often(-1, w.whole, own),
        so_often(1, t.starts, after),
        low,
    );
    let left = of_rows(t, None, left);
    let full = sum(
        of(1 - size, 1, 0, 0, 0),
        so_often(1, w.whole, own),
        so_often(-1, t.starts, after),
        so_often(-1, w.low, here),
    );
    let full = of_rows(t, Some(sum(of(-1, 0, 0, 0, 0), low, None, None)), full);
    let r = asks_line(facts, rows, sum(zero, low, None, None)) && asks_line(facts, served, gone)
        && asks(facts, &listed) && asks(facts, &left) && asks(facts, &full);
    proof {
        if r {
            let all = read_asserts(facts@);
            assert(rows_said(all, *t, (None, low_listed(*t, *w)))) by {
                assert(is_of_rows(*t, None, low_listed(*t, *w), listed) && always(all, listed));
                reveal(rows_said);
            }
            assert(rows_said(all, *t, (None, window_left(*t, *w)))) by {
                assert(is_of_rows(*t, None, window_left(*t, *w), left) && always(all, left));
                reveal(rows_said);
            }
            assert(rows_said(all, *t, (Some(low_less(*w, 1)), window_full(*t, *w)))) by {
                assert(is_of_rows(*t, Some(low_less(*w, 1)), window_full(*t, *w), full) && always(
                    all,
                    full,
                ));
                reveal(rows_said);
            }
            reveal(window_said);
        }
    }
    r
}

/// Whether the contract asks the three facts of the host's word, where the port counts by one.
fn asks_had(facts: &Vec<AssertWire>, t: &TablesSeen, w: &WindowSeen, rows: u64) -> (r: bool)
    requires
        rows <= i64::MAX,
    ensures
        r ==> had_said(read_asserts(facts@), *t, *w, rows),
{
    let Some(h) = w.had else {
        proof {
            reveal(had_said);
        }
        return true;
    };
    let (zero, here, own) = (of(0, 0, 0, 0, 0), of(0, 1, 0, 0, 0), of(0, 0, 1, 0, 0));
    let after = of(1, 0, 1, 0, 0);
    let had = so_often(1, h, here);
    let all = Sum {
        flat: zero,
        a: had,
        b: so_often(-1, w.whole, own),
        c: so_often(1, t.starts, after),
        d: so_often(-1, t.starts, own),
        e: so_often(1, w.low, here),
    };
    let alone = Sum {
        flat: zero,
        a: so_often(1, w.whole, own),
        b: so_often(-1, t.starts, after),
        c: so_often(1, t.starts, own),
        d: so_often(-1, w.low, here),
        e: so_often(-1, h, here),
    };
    let above = of_rows(t, None, all);
    let below = of_rows(t, Some(sum(of(-1, 0, 0, 0, 0), had, None, None)), alone);
    let r = asks_line(facts, of(rows as i64, 0, 0, 0, 0), sum(zero, had, None, None)) && asks(
        facts,
        &above,
    ) && asks(facts, &below);
    proof {
        if r {
            let said = read_asserts(facts@);
            assert(rows_said(said, *t, (None, had_all(*t, *w, h)))) by {
                assert(is_of_rows(*t, None, had_all(*t, *w, h), above) && always(said, above));
                reveal(rows_said);
            }
            assert(rows_said(said, *t, (Some(had_less(h, 1)), had_alone(*t, *w, h)))) by {
                assert(is_of_rows(*t, Some(had_less(h, 1)), had_alone(*t, *w, h), below) && always(
                    said,
                    below,
                ));
                reveal(rows_said);
            }
            reveal(had_said);
        }
    }
    r
}

/// **Whether each row of a step of at most `rows` rows sees through its window**, by tables that
/// [`super::super::attended::step::check_step`] has taken with these front pages.
///
/// # Errors
/// The step has more rows than the window and its port counts by no word of the host, or the
/// contract does not say what a row sees.
pub(crate) fn check_window(
    facts: &Vec<AssertWire>,
    t: &TablesSeen,
    front: Front,
    w: &WindowSeen,
    rows: u64,
) -> (r: Result<(), No>)
    requires
        w.first == front.first && w.whole == front.whole,
    ensures
        r is Ok ==> 0 < w.size && (w.had is None ==> rows <= w.size) && forall|m: Mem, args: Args|
         #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) && t.live(args) <= rows
                && t.on(args) <= t.requests && step_fits(*t, m, args) && all_listed(
                *t,
                Some(front),
                m,
                args,
            ) ==> all_see((*t, front), *w, m, args),
{
    if rows > w.size && w.had.is_none() {
        return Err("a step of more rows than its window, which would leave the first of them out");
    }
    let most = i64::MAX as u64;
    if w.size == 0 || w.size >= most || t.page == 0 || t.page >= most {
        return Err("a window of a size that no contract has");
    }
    if !asks_window(facts, t, w) {
        return Err("a contract that does not say what a row sees through its window");
    }
    if rows > most || !asks_had(facts, t, w, rows) {
        return Err("a contract that does not say how many old positions a row sees");
    }
    proof {
        let all = read_asserts(facts@);
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(all, m, args) && t.has_numbers(args) && t.live(args) <= rows && t.on(args)
                <= t.requests && step_fits(*t, m, args) && all_listed(
                *t,
                Some(front),
                m,
                args,
            ) implies all_see((*t, front), *w, m, args) by {
            assert forall|x: int| 0 <= x < t.live(args) implies (#[trigger] word(
                w.low.array(),
                m,
                args,
                x,
            )) is Some by {
                lemma_low_there(all, *t, *w, m, args, x);
            }
            if let Some(h) = w.had {
                assert forall|x: int| 0 <= x < t.live(args) implies (#[trigger] word(
                    h.array(),
                    m,
                    args,
                    x,
                )) is Some by {
                    lemma_had_there(all, *t, *w, rows, (m, args), x);
                }
            }
            assert forall|x: int, r: int| #[trigger] row_sees((*t, front), *w, m, args, (x, r)) by {
                if row_is_of(*t, m, args, x, r) {
                    assert(word(w.low.array(), m, args, x) is Some);
                    lemma_sees(all, (*t, front), *w, rows as int, m, args, (x, r));
                }
            }
            reveal(all_see);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- What a port asks
/// The port's record names the step's tables, and its window those of the front pages.
pub(crate) open spec fn one_step(s: PagedSeen, t: TablesSeen, f: Front, w: WindowSeen) -> bool {
    &&& t.lens == s.lens && t.starts == s.starts && t.table == s.table
    &&& t.rows == s.rows && t.served == s.served
    &&& t.requests == s.requests && t.listed == s.listed && t.page == s.page
    &&& s.window == Some(w) && w.first == f.first && w.whole == f.whole
}

/// The launch has a step's live rows and requests, and its facts hold.
spec fn window_step(
    s: PagedSeen,
    (t, f): (TablesSeen, Front),
    w: WindowSeen,
    m: Mem,
    args: Args,
) -> bool {
    &&& one_step(s, t, f, w) && t.has_numbers(args) && t.on(args) <= t.requests
    &&& rows_stand(t, m, args) && all_listed(t, Some(f), m, args) && all_see((t, f), w, m, args)
}

/// Memory has the window's words of a live row and of a live request.
proof fn lemma_live_there(
    s: PagedSeen,
    (t, f): (TablesSeen, Front),
    w: WindowSeen,
    half: int,
    (m, args): (Mem, Args),
    (i, r): (int, int),
)
    requires
        window_step(s, (t, f), w, m, args) && s.rows(half).is_live(args, i, r),
    ensures
        ({
            let v = w.tables();
            &&& args.base.contains_key(v.low.buffer) && args.base.contains_key(v.first.buffer)
                && args.base.contains_key(v.whole.buffer)
            &&& element_bytes(m, v.low.begins(args), v.low.element, i) is Some
            &&& element_bytes(m, v.first.begins(args), v.first.element, r) is Some
            &&& element_bytes(m, v.whole.begins(args), v.whole.element, r) is Some
            &&& v.had matches Some(h) ==> args.base.contains_key(h.buffer) && element_bytes(
                m,
                h.begins(args),
                h.element,
                i,
            ) is Some
        }),
{
    lemma_param(t.rows, args, Seq::empty());
    lemma_param(t.served, args, Seq::empty());
    assert(word(w.low.array(), m, args, i) is Some && (w.had matches Some(h) ==> word(
        h.array(),
        m,
        args,
        i,
    ) is Some)) by {
        reveal(all_see);
    }
    assert(lists(t, f, m, args, r)) by {
        reveal(all_listed);
    }
}

/// And they agree with the lists for each live row of its request.
proof fn lemma_row_agrees(
    s: PagedSeen,
    (t, f): (TablesSeen, Front),
    w: WindowSeen,
    half: int,
    (m, args): (Mem, Args),
    (i, r): (int, int),
)
    requires
        window_step(s, (t, f), w, m, args) && s.rows(half).is_row(m, args, i, r),
    ensures
        ({
            let x = s.rows(half);
            let gone = x.page * x.gone(m, args, r);
            &&& word_of(x.lens, m, args, r) == x.whole(m, args, r) - gone
            &&& x.low(m, args, i) - gone == x.sees(m, args, i, r)
            &&& 0 <= x.from(m, args, i, r) <= x.had(m, args, r)
            &&& match w.had {
                None => x.sees(m, args, i, r) <= x.had(m, args, r),
                Some(h) => word_of(h.array(), m, args, i) == x.had(m, args, r) - x.from(
                    m,
                    args,
                    i,
                    r,
                ),
            }
        }),
{
    lemma_param(t.rows, args, Seq::empty());
    lemma_param(t.served, args, Seq::empty());
    assert(lists(t, f, m, args, r)) by {
        reveal(all_listed);
    }
    assert(t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some) by {
        reveal(rows_stand);
    }
    assert(row_sees((t, f), w, m, args, (i, r)) && word(w.low.array(), m, args, i) is Some && (
    w.had matches Some(h) ==> word(h.array(), m, args, i) is Some)) by {
        reveal(all_see);
    }
}

/// **The tables of the window agree with the lists**, for a port over the keys or over the values.
pub(crate) proof fn lemma_window_sound(
    s: PagedSeen,
    (t, f): (TablesSeen, Front),
    w: WindowSeen,
    half: int,
    m: Mem,
    args: Args,
)
    requires
        one_step(s, t, f, w) && t.has_numbers(args) && 0 < t.live(args) && 0 < t.on(args)
            <= t.requests,
        rows_stand(t, m, args) && all_listed(t, Some(f), m, args) && all_see((t, f), w, m, args),
    ensures
        s.rows(half).window_sound(w.tables(), m, args),
        forall|i: int, r: int| #[trigger]
            s.rows(half).is_row(m, args, i, r) ==> 0 <= s.rows(half).from(m, args, i, r) <= s.rows(
                half,
            ).had(m, args, r) && (w.had is None ==> s.rows(half).sees(m, args, i, r) <= s.rows(
                half,
            ).had(m, args, r)),
{
    let (x, v) = (s.rows(half), w.tables());
    assert(x.is_live(args, 0, 0)) by {
        lemma_param(t.rows, args, Seq::empty());
        lemma_param(t.served, args, Seq::empty());
    }
    lemma_live_there(s, (t, f), w, half, (m, args), (0, 0));
    assert forall|i: int, r: int| #[trigger] x.is_live(args, i, r) implies element_bytes(
        m,
        v.low.begins(args),
        v.low.element,
        i,
    ) is Some && element_bytes(m, v.first.begins(args), v.first.element, r) is Some
        && element_bytes(m, v.whole.begins(args), v.whole.element, r) is Some by {
        lemma_live_there(s, (t, f), w, half, (m, args), (i, r));
    }
    assert forall|i: int, r: int| #[trigger] x.is_row(m, args, i, r) implies {
        let gone = x.page * x.gone(m, args, r);
        &&& word_of(x.lens, m, args, r) == x.whole(m, args, r) - gone
        &&& x.low(m, args, i) - gone == x.sees(m, args, i, r)
        &&& 0 <= x.from(m, args, i, r) <= x.had(m, args, r)
        &&& w.had is None ==> x.sees(m, args, i, r) <= x.had(m, args, r)
    } by {
        lemma_row_agrees(s, (t, f), w, half, (m, args), (i, r));
    }
    if let Some(h) = w.had {
        assert(x.had_told(h.array(), m, args)) by {
            assert forall|i: int, r: int| #[trigger] x.is_live(args, i, r) implies element_bytes(
                m,
                h.array().begins(args),
                h.array().element,
                i,
            ) is Some by {
                lemma_live_there(s, (t, f), w, half, (m, args), (i, r));
            }
            assert forall|i: int, r: int| #[trigger] x.is_row(m, args, i, r) implies word_of(
                h.array(),
                m,
                args,
                i,
            ) == x.had(m, args, r) - x.from(m, args, i, r) by {
                lemma_row_agrees(s, (t, f), w, half, (m, args), (i, r));
            }
            reveal(PoolWithTables::had_told);
        }
    }
    reveal(PoolWithTables::window_sound);
}

// ---------------------------------------------------------------- Where the tables are
/// The array of which the word is the entry that coordinate `d` counts.
pub(crate) fn array_by(w: &WordWire, d: u64) -> Option<Lies> {
    let element = match w.kind {
        WordKindWire::I32 => Element::I32,
        WordKindWire::I64 => Element::I64,
        _ => return None,
    };
    if w.index.terms.len() != 1 || w.index.constant < 0 {
        return None;
    }
    match &w.index.terms[0] {
        (1, VarWire::Dim(at)) if *at == d => {},
        _ => return None,
    }
    let first = w.index.constant.checked_mul(bytes(element) as i64)?;
    Some(Lies { buffer: w.buffer, first, element })
}

/// **Which tables a port through a window speaks by**: the first position of a row stands in the
/// member count by the row's coordinate, the whole length by the request's, and the pages that left
/// in a condition, a page's positions each. It is a hint: what is found is held against the port
/// and the facts by those who use it, and a wrong one is refused there.
pub(crate) fn window_of(port: &PortWire, s: &PagedSeen) -> Option<WindowSeen> {
    window_by(port, &s.starts, s.page)
}

/// The front pages that a port speaks of: none where it reads through no window.
pub(crate) fn front_of_port(port: &PortWire, starts: &Lies, page: u64) -> Option<Front> {
    let w = window_by(port, starts, page)?;
    Some(Front { whole: w.whole, first: w.first })
}

/// The one table of which the sum has a word `times` often by coordinate `d`, but for `but`.
pub(crate) fn word_by(a: &AffineWire, (times, d): (i64, u64), but: &Lies) -> Option<Lies> {
    let mut found = None;
    let mut i: usize = 0;
    while i < a.words.len()
        decreases a.words.len() - i,
    {
        if a.words[i].0 == times {
            if let Some(t) = array_by(&a.words[i].1, d) {
                if t.buffer.0 != but.buffer.0 || t.first != but.first {
                    found = Some(t);
                }
            }
        }
        i += 1;
    }
    found
}

/// The tables of the window that a port reads through, where the step's first rows are `starts` and
/// a page has `page` positions. The condition of an old position names the first that the row sees
/// and the whole length, and a page's place the pages that left. The member count is the same sum,
/// or one word of the host.
fn window_by(port: &PortWire, starts: &Lies, page: u64) -> Option<WindowSeen> {
    let (mut low, mut whole, mut first) = (None, None, None);
    let had = word_by(&port.members, (1, 0), starts);
    let mut g: usize = 0;
    while g < port.view.guards.len()
        decreases port.view.guards.len() - g,
    {
        let guard = &port.view.guards[g];
        if let (Some(l), Some(w)) = (
            word_by(guard, (-1, 0), starts),
            word_by(guard, (1, 3), starts),
        ) {
            low = Some(l);
            whole = Some(w);
        }
        if page > 1 && page <= i64::MAX as u64 {
            if let Some(f) = word_by(guard, (page as i64, 3), starts) {
                first = Some(f);
            }
        }
        g += 1;
    }
    if port.view.bounds.len() < 2 || port.view.bounds[1].constant <= 0 {
        return None;
    }
    Some(
        WindowSeen {
            low: low?,
            first: first?,
            whole: whole?,
            had,
            size: port.view.bounds[1].constant as u64,
        },
    )
}

} // verus!
