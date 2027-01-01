//! **What the contract says of the tables of a recurrent layer's step** (`StatesSeen`), found among
//! the facts that it asks of its launch: which rows are whose (`run_starts`), which unit a request
//! leaves its state in (`written_rows`) and which it starts from (`rows_started_from`).
//! `check_states` looks for all of them and names the one that is missing; what they are together
//! is `states_fit`, over the whole numbers in memory.
use super::super::asked::No;
use super::super::attended::said::{asks, asks_apart, asks_distinct, Said, Sum};
#[cfg(verus_keep_ghost)]
use super::super::attended::said::{all_differ, apart, word, Times};
use super::super::attended::step::{asks_line, asks_rows, of, so_often, sum, with, TablesSeen};
#[cfg(verus_keep_ghost)]
use super::super::attended::step::{
    first_one, lemma_line_said, lemma_of, lemma_with, line_said, nothing, rows_stand,
};
use super::super::bytes::named::Lies;
use super::super::pool::flat::Flat;
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{coordinate, lemma_factors, lemma_simple};
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
use coral_plan_schema::data::AssertWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::ints_hold, memory::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The tables
/// The tables of a step, where they lie, and the numbers that a contract speaks of them by.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StatesSeen {
    /// The unit of the store that each request starts from.
    pub from: Lies,
    /// The one that it leaves its state in; 0 is nobody's.
    pub to: Lies,
    /// 1 for a request that has a state, else 0.
    pub has: Lies,
    /// The first row of each request, and behind the last one's the live rows.
    pub starts: Lies,
    /// Which number of the launch says how many rows are live.
    pub rows: u64,
    /// Which one says how many requests are.
    pub served: u64,
    /// Requests that the tables have.
    pub requests: u64,
    /// Units of the store.
    pub units: u64,
}

impl StatesSeen {
    /// The table of first rows, as an attention's step has it. It has no other table here, so those
    /// that a step of that kind has besides stand for nothing.
    pub(crate) open spec fn runs(self) -> TablesSeen {
        TablesSeen {
            lens: self.starts,
            starts: self.starts,
            table: self.starts,
            slots: self.starts,
            rows: self.rows,
            served: self.served,
            pages: self.served,
            requests: self.requests,
            listed: 1,
            page: 1,
        }
    }

    /// The live rows.
    pub(crate) open spec fn live(self, args: Args) -> int {
        args.ints[ParamId(self.rows as nat)]
    }

    /// The live requests.
    pub(crate) open spec fn on(self, args: Args) -> int {
        args.ints[ParamId(self.served as nat)]
    }

    /// The first row of request `r`.
    pub(crate) open spec fn first(self, m: Mem, args: Args, r: int) -> Option<int> {
        word(self.starts.array(), m, args, r)
    }

    /// The unit that request `r` starts from.
    pub(crate) open spec fn source(self, m: Mem, args: Args, r: int) -> Option<int> {
        word(self.from.array(), m, args, r)
    }

    /// The one that it leaves its state in.
    pub(crate) open spec fn target(self, m: Mem, args: Args, r: int) -> Option<int> {
        word(self.to.array(), m, args, r)
    }

    /// Whether it has a state, as a number.
    pub(crate) open spec fn state(self, m: Mem, args: Args, r: int) -> Option<int> {
        word(self.has.array(), m, args, r)
    }

    /// The launch has the numbers.
    pub(crate) open spec fn has_numbers(self, args: Args) -> bool {
        &&& args.ints.contains_key(ParamId(self.rows as nat))
        &&& args.ints.contains_key(ParamId(self.served as nat))
    }
}

/// **The live requests come first, and each has a row.**
#[verifier::opaque]
pub(crate) open spec fn all_run(t: StatesSeen, m: Mem, args: Args) -> bool {
    forall|r: int|
        0 <= r < t.on(args) ==> ((#[trigger] t.first(m, args, r)) matches Some(a) && t.first(
            m,
            args,
            r + 1,
        ) matches Some(b) && a < b)
}

/// The words of a table of units: each names one of the store, a live request's not the first, and
/// one past them no other than the first.
#[verifier::opaque]
pub(crate) open spec fn units_named(t: StatesSeen, at: Lies, m: Mem, args: Args) -> bool {
    forall|r: int|
        0 <= r < t.requests ==> ((#[trigger] word(at.array(), m, args, r)) matches Some(u) && 0 <= u
            < t.units && (r < t.on(args) ==> 1 <= u) && (t.on(args) <= r ==> u == 0))
}

/// Each request has a state or none.
#[verifier::opaque]
pub(crate) open spec fn has_or_not(t: StatesSeen, m: Mem, args: Args) -> bool {
    forall|r: int|
        0 <= r < t.requests ==> ((#[trigger] t.state(m, args, r)) matches Some(h) && 0 <= h <= 1)
}

/// No two live requests leave a state in one unit, and none starts from a unit that another one
/// writes.
#[verifier::opaque]
pub(crate) open spec fn units_apart(t: StatesSeen, m: Mem, args: Args) -> bool {
    &&& forall|r: int, q: int|
        0 <= r < t.on(args) && 0 <= q < t.on(args) && r != q ==> #[trigger] t.target(m, args, r)
            != #[trigger] t.target(m, args, q)
    &&& forall|r: int, q: int|
        0 <= r < t.on(args) && 0 <= q < t.on(args) && r != q ==> #[trigger] t.target(m, args, r)
            != #[trigger] t.source(m, args, q)
}

/// **All that the contract says of the tables**, of one launch.
#[verifier::opaque]
pub(crate) open spec fn states_fit(t: StatesSeen, m: Mem, args: Args) -> bool {
    &&& rows_stand(t.runs(), m, args) && all_run(t, m, args)
    &&& units_named(t, t.from, m, args) && units_named(t, t.to, m, args)
    &&& has_or_not(t, m, args) && units_apart(t, m, args)
}

// ---------------------------------------------------------------- One word a request
/// `r` itself, as an index.
pub(crate) open spec fn itself() -> Flat {
    first_one()
}

/// As many as are live.
pub(crate) open spec fn served_top(t: StatesSeen) -> Flat {
    Flat { times: 1, param: Some(t.served), ..nothing() }
}

/// All.
pub(crate) open spec fn all_top(t: StatesSeen) -> Flat {
    Flat { constant: t.requests as i64, ..nothing() }
}

/// Those past the live ones.
pub(crate) open spec fn past_top(t: StatesSeen) -> Flat {
    Flat { constant: t.requests as i64, times: (-1) as i64, param: Some(t.served), ..nothing() }
}

/// Request `r` past the live ones.
pub(crate) open spec fn past_one(t: StatesSeen) -> Flat {
    Flat { d0: 1, times: 1, param: Some(t.served), ..nothing() }
}

/// `least + times * table[index]` for one word.
pub(crate) open spec fn one_word(at: Lies, (index, least, times): (Flat, int, int)) -> Sum {
    Sum {
        flat: Flat { constant: least as i64, ..nothing() },
        a: Some(Times { times: times as i64, at, index }),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// Whether the facts say it is not negative for each `r` below `top`.
fn asks_word(
    facts: &Vec<AssertWire>,
    top: Flat,
    at: Lies,
    (index, least, times): (Flat, i64, i64),
) -> (r: bool)
    ensures
        r ==> line_said(
            read_asserts(facts@),
            top,
            one_word(at, (index, least as int, times as int)),
        ),
{
    asks_line(facts, top, sum(of(least, 0, 0, 0, 0), so_often(times, at, index), None, None))
}

/// In one launch: the word is there, and it is `-least` or more, or `least` or less.
proof fn lemma_word_said(
    facts: Seq<MemAssert>,
    top: Flat,
    at: Lies,
    (index, least, times): (Flat, int, int),
    m: Mem,
    args: Args,
    (i, n, bound): (int, int, int),
)
    requires
        line_said(facts, top, one_word(at, (index, least, times))) && ints_hold(facts, m, args),
        times == 1 || times == -1,
        i64::MIN <= least <= i64::MAX,
        top.at(args, seq![i]) == Some(bound) && 0 <= i < bound,
        index.at(args, seq![i]) == Some(n),
    ensures
        word(at.array(), m, args, n) matches Some(v) && if times == 1 {
            0 <= least + v
        } else {
            v <= least
        },
{
    let s = one_word(at, (index, least, times));
    lemma_line_said(facts, top, s, m, args, i);
    lemma_of(s.flat, args, seq![i]);
    let v = word(at.array(), m, args, n)->0;
    lemma_simple(times, v);
}

/// The three bounds and the two indices, at a request.
proof fn lemma_tops(t: StatesSeen, args: Args, i: int)
    requires
        t.has_numbers(args) && t.requests < i64::MAX,
    ensures
        all_top(t).at(args, seq![i]) == Some(t.requests as int),
        served_top(t).at(args, seq![i]) == Some(t.on(args)),
        past_top(t).at(args, seq![i]) == Some(t.requests - t.on(args)),
        itself().at(args, seq![i]) == Some(i),
        past_one(t).at(args, seq![i]) == Some(i + t.on(args)),
{
    let pt = seq![i];
    lemma_of(all_top(t), args, pt);
    lemma_with(served_top(t), args, pt);
    lemma_with(past_top(t), args, pt);
    lemma_of(itself(), args, pt);
    lemma_factors(past_one(t), pt);
    lemma_simple(1, args.ints[ParamId(t.served as nat)]);
    assert(coordinate(pt, 0) == i);
}

// ---------------------------------------------------------------- A table of units
/// The facts say of a table of units what `units_named` is.
spec fn units_said(facts: Seq<MemAssert>, t: StatesSeen, at: Lies) -> bool {
    &&& line_said(facts, all_top(t), one_word(at, (itself(), 0, 1)))
    &&& line_said(facts, all_top(t), one_word(at, (itself(), t.units - 1, -1)))
    &&& line_said(facts, served_top(t), one_word(at, (itself(), -1, 1)))
    &&& line_said(facts, past_top(t), one_word(at, (past_one(t), 0, -1)))
}

/// Then it is so in each launch.
proof fn lemma_units(facts: Seq<MemAssert>, t: StatesSeen, at: Lies, m: Mem, args: Args)
    requires
        units_said(facts, t, at) && ints_hold(facts, m, args) && t.has_numbers(args),
        0 <= t.on(args) <= t.requests < i64::MAX && 0 < t.units < i64::MAX,
    ensures
        units_named(t, at, m, args),
{
    let (all, on) = (t.requests as int, t.on(args));
    assert forall|r: int| 0 <= r < t.requests implies ((#[trigger] word(
        at.array(),
        m,
        args,
        r,
    )) matches Some(u) && 0 <= u < t.units && (r < on ==> 1 <= u) && (on <= r ==> u == 0)) by {
        lemma_tops(t, args, r);
        lemma_word_said(facts, all_top(t), at, (itself(), 0, 1), m, args, (r, r, all));
        let most = t.units - 1;
        lemma_word_said(facts, all_top(t), at, (itself(), most, -1), m, args, (r, r, all));
        if r < on {
            lemma_word_said(facts, served_top(t), at, (itself(), -1, 1), m, args, (r, r, on));
        } else {
            let i = r - on;
            lemma_tops(t, args, i);
            lemma_word_said(
                facts,
                past_top(t),
                at,
                (past_one(t), 0, -1),
                m,
                args,
                (i, r, all - on),
            );
        }
    }
    reveal(units_named);
}

/// Whether the contract says so of this table.
fn asks_units(facts: &Vec<AssertWire>, t: &StatesSeen, at: Lies) -> (r: bool)
    requires
        0 < t.requests < i64::MAX && 0 < t.units < i64::MAX,
    ensures
        r ==> units_said(read_asserts(facts@), *t, at),
{
    let (own, all) = (of(0, 1, 0, 0, 0), of(t.requests as i64, 0, 0, 0, 0));
    let (served, past) = (with(0, 1, t.served), with(t.requests as i64, -1, t.served));
    let behind = Flat {
        constant: 0,
        d0: 1,
        d1: 0,
        d2: 0,
        d3: 0,
        d4: 0,
        times: 1,
        param: Some(t.served),
    };
    asks_word(facts, all, at, (own, 0, 1)) && asks_word(
        facts,
        all,
        at,
        (own, t.units as i64 - 1, -1),
    ) && asks_word(facts, served, at, (own, -1, 1)) && asks_word(facts, past, at, (behind, 0, -1))
}

// ---------------------------------------------------------------- Whether a request has a state
/// The facts say that each word is 0 or 1.
spec fn states_said(facts: Seq<MemAssert>, t: StatesSeen) -> bool {
    &&& line_said(facts, all_top(t), one_word(t.has, (itself(), 0, 1)))
    &&& line_said(facts, all_top(t), one_word(t.has, (itself(), 1, -1)))
}

/// Then it is so in each launch.
proof fn lemma_states(facts: Seq<MemAssert>, t: StatesSeen, m: Mem, args: Args)
    requires
        states_said(facts, t) && ints_hold(facts, m, args) && t.has_numbers(args) && t.requests
            < i64::MAX,
    ensures
        has_or_not(t, m, args),
{
    let all = t.requests as int;
    assert forall|r: int| 0 <= r < t.requests implies ((#[trigger] t.state(
        m,
        args,
        r,
    )) matches Some(h) && 0 <= h <= 1) by {
        lemma_tops(t, args, r);
        lemma_word_said(facts, all_top(t), t.has, (itself(), 0, 1), m, args, (r, r, all));
        lemma_word_said(facts, all_top(t), t.has, (itself(), 1, -1), m, args, (r, r, all));
    }
    reveal(has_or_not);
}

// ---------------------------------------------------------------- Each live request has a row
/// `starts[r + 1] - starts[r] - 1`.
pub(crate) open spec fn one_more(t: StatesSeen) -> Sum {
    Sum {
        flat: Flat { constant: (-1) as i64, ..nothing() },
        a: Some(Times { times: 1, at: t.starts, index: Flat { constant: 1, ..first_one() } }),
        b: Some(Times { times: (-1) as i64, at: t.starts, index: first_one() }),
        c: None,
        d: None,
        e: None,
    }
}

/// Where the facts say it is not negative, each has.
proof fn lemma_all_run(facts: Seq<MemAssert>, t: StatesSeen, m: Mem, args: Args)
    requires
        line_said(facts, served_top(t), one_more(t)) && ints_hold(facts, m, args),
        t.has_numbers(args) && t.requests < i64::MAX,
    ensures
        all_run(t, m, args),
{
    let s = one_more(t);
    assert forall|r: int| 0 <= r < t.on(args) implies ((#[trigger] t.first(
        m,
        args,
        r,
    )) matches Some(a) && t.first(m, args, r + 1) matches Some(b) && a < b) by {
        let pt = seq![r];
        lemma_tops(t, args, r);
        lemma_line_said(facts, served_top(t), s, m, args, r);
        lemma_of(s.flat, args, pt);
        lemma_of(s.a->0.index, args, pt);
        lemma_of(s.b->0.index, args, pt);
        lemma_simple(1, t.first(m, args, r + 1)->0);
        lemma_simple(-1, t.first(m, args, r)->0);
    }
    reveal(all_run);
}

// ---------------------------------------------------------------- Units apart
/// The unit that each live request writes, or that it starts from, where the guard lets it count.
spec fn is_units(t: StatesSeen, at: Lies, guard: Option<Sum>, s: Said) -> bool {
    &&& s.tops@ == seq![served_top(t)]
    &&& s.guards@ == match guard {
        Some(g) => seq![g],
        None => Seq::empty(),
    }
    &&& s.value == one_word(at, (itself(), 0, 1))
}

/// Of the two units of request `r`, the first is above the second: `x[r] - y[r] - 1`.
pub(crate) open spec fn is_above(x: Lies, y: Lies) -> Sum {
    Sum {
        flat: Flat { constant: (-1) as i64, ..nothing() },
        a: Some(Times { times: 1, at: x, index: first_one() }),
        b: Some(Times { times: (-1) as i64, at: y, index: first_one() }),
        c: None,
        d: None,
        e: None,
    }
}

/// The families as data.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn units_of(t: &StatesSeen, at: Lies, guard: Option<Sum>) -> (r: Said)
    ensures
        is_units(*t, at, guard, r),
{
    let mut tops = Vec::new();
    tops.push(with(0, 1, t.served));
    let mut guards = Vec::new();
    if let Some(g) = guard {
        guards.push(g);
    }
    let value = sum(of(0, 0, 0, 0, 0), so_often(1, at, of(0, 1, 0, 0, 0)), None, None);
    let s = Said { tops, guards, value };
    proof {
        assert(s.tops@ =~= seq![served_top(*t)]);
        assert(s.guards@ =~= match guard {
            Some(g) => seq![g],
            None => Seq::empty(),
        });
    }
    s
}

/// One of them, as data.
fn above(x: Lies, y: Lies) -> (r: Sum)
    ensures
        r == is_above(x, y),
{
    let own = of(0, 1, 0, 0, 0);
    sum(of(-1, 0, 0, 0, 0), so_often(1, x, own), so_often(-1, y, own), None)
}

/// Such a family at request `r`: its value is the word.
proof fn lemma_units_at(
    t: StatesSeen,
    (at, guard, s): (Lies, Option<Sum>, Said),
    m: Mem,
    args: Args,
    r: int,
)
    requires
        is_units(t, at, guard, s) && t.has_numbers(args) && t.requests < i64::MAX,
        0 <= r < t.on(args),
    ensures
        s.inside(args, seq![r]),
        s.value.at(m, args, seq![r]) == word(at.array(), m, args, r),
{
    let pt = seq![r];
    lemma_tops(t, args, r);
    assert(s.tops@[0] == served_top(t));
    lemma_of(s.value.flat, args, pt);
    if let Some(v) = word(at.array(), m, args, r) {
        lemma_simple(1, v);
    }
}

/// The guard at request `r`, where both words are there.
proof fn lemma_above_at((x, y): (Lies, Lies), m: Mem, args: Args, r: int)
    requires
        word(x.array(), m, args, r) is Some && word(y.array(), m, args, r) is Some,
    ensures
        is_above(x, y).at(m, args, seq![r]) == Some(
            word(x.array(), m, args, r)->0 - word(y.array(), m, args, r)->0 - 1,
        ),
{
    let (s, pt) = (is_above(x, y), seq![r]);
    lemma_of(s.flat, args, pt);
    lemma_of(first_one(), args, pt);
    lemma_simple(1, word(x.array(), m, args, r)->0);
    lemma_simple(-1, word(y.array(), m, args, r)->0);
    assert(coordinate(pt, 0) == r);
}

/// Request `r` writes no unit that request `q` starts from, where that is above or below its own.
proof fn lemma_not_one(
    t: StatesSeen,
    (x, y): (Said, Said),
    up: bool,
    m: Mem,
    args: Args,
    (r, q): (int, int),
)
    requires
        ({
            let guard = if up {
                is_above(t.to, t.from)
            } else {
                is_above(t.from, t.to)
            };
            is_units(t, t.to, None, x) && is_units(t, t.from, Some(guard), y)
        }),
        apart(x, y, m, args) && t.has_numbers(args) && 0 <= t.on(args) <= t.requests < i64::MAX,
        units_named(t, t.from, m, args) && units_named(t, t.to, m, args),
        0 <= r < t.on(args) && 0 <= q < t.on(args),
        up ==> t.source(m, args, q)->0 < t.target(m, args, q)->0,
        !up ==> t.target(m, args, q)->0 < t.source(m, args, q)->0,
    ensures
        t.target(m, args, r) != t.source(m, args, q),
{
    let guard = if up {
        is_above(t.to, t.from)
    } else {
        is_above(t.from, t.to)
    };
    reveal(units_named);
    lemma_units_at(t, (t.to, None, x), m, args, r);
    lemma_units_at(t, (t.from, Some(guard), y), m, args, q);
    if up {
        lemma_above_at((t.to, t.from), m, args, q);
    } else {
        lemma_above_at((t.from, t.to), m, args, q);
    }
    assert(y.guards@[0] == guard);
    assert(y.guarded(m, args, seq![q]));
    assert(x.guarded(m, args, seq![r]));
    reveal(apart);
}

/// What the three facts are together.
proof fn lemma_apart_all(t: StatesSeen, (x, up, down): (Said, Said, Said), m: Mem, args: Args)
    requires
        is_units(t, t.to, None, x),
        is_units(t, t.from, Some(is_above(t.to, t.from)), up),
        is_units(t, t.from, Some(is_above(t.from, t.to)), down),
        all_differ(x, m, args) && apart(x, up, m, args) && apart(x, down, m, args),
        t.has_numbers(args) && 0 <= t.on(args) <= t.requests < i64::MAX,
        units_named(t, t.from, m, args) && units_named(t, t.to, m, args),
    ensures
        units_apart(t, m, args),
{
    assert forall|r: int, q: int|
        0 <= r < t.on(args) && 0 <= q < t.on(args) && r != q implies #[trigger] t.target(m, args, r)
        != #[trigger] t.target(m, args, q) by {
        lemma_units_at(t, (t.to, None, x), m, args, r);
        lemma_units_at(t, (t.to, None, x), m, args, q);
        assert(seq![r][0] != seq![q][0]);
        assert(x.guarded(m, args, seq![r]) && x.guarded(m, args, seq![q]));
        reveal(all_differ);
    }
    assert forall|r: int, q: int|
        0 <= r < t.on(args) && 0 <= q < t.on(args) && r != q implies #[trigger] t.target(m, args, r)
        != #[trigger] t.source(m, args, q) by {
        assert(t.source(m, args, q) is Some && t.target(m, args, q) is Some) by {
            reveal(units_named);
        }
        let (a, b) = (t.source(m, args, q)->0, t.target(m, args, q)->0);
        if a < b {
            lemma_not_one(t, (x, up), true, m, args, (r, q));
        } else if b < a {
            lemma_not_one(t, (x, down), false, m, args, (r, q));
        } else {
            assert(t.target(m, args, r) != t.target(m, args, q));
        }
    }
    reveal(units_apart);
}

// ---------------------------------------------------------------- Asked of the contract
/// Whether the contract says which rows are whose, and that each live request has one
/// (`run_starts`).
fn asks_runs(facts: &Vec<AssertWire>, t: &StatesSeen) -> (r: bool)
    requires
        0 < t.requests < i64::MAX,
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) ==> rows_stand(
                t.runs(),
                m,
                args,
            ) && all_run(*t, m, args),
{
    let runs = TablesSeen {
        lens: t.starts,
        starts: t.starts,
        table: t.starts,
        slots: t.starts,
        rows: t.rows,
        served: t.served,
        pages: t.served,
        requests: t.requests,
        listed: 1,
        page: 1,
    };
    let (here, next) = (of(0, 1, 0, 0, 0), of(1, 1, 0, 0, 0));
    let more = sum(
        of(-1, 0, 0, 0, 0),
        so_often(1, t.starts, next),
        so_often(-1, t.starts, here),
        None,
    );
    let r = asks_rows(facts, &runs) && asks_line(facts, with(0, 1, t.served), more);
    proof {
        if r {
            assert(more == one_more(*t) && runs == t.runs());
            assert forall|m: Mem, args: Args| #[trigger]
                ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) implies rows_stand(
                t.runs(),
                m,
                args,
            ) && all_run(*t, m, args) by {
                assert(t.runs().has_numbers(args));
                lemma_all_run(read_asserts(facts@), *t, m, args);
            }
        }
    }
    r
}

/// **What the contract asks of the tables is all that the kernel may rest on.**
///
/// # Errors
/// The contract does not say one of the three, by its name.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn check_states(facts: &Vec<AssertWire>, t: &StatesSeen) -> (r: Result<(), No>)
    requires
        0 < t.requests < i64::MAX && 0 < t.units < i64::MAX,
    ensures
        r is Ok ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) && 0 <= t.on(args)
                <= t.requests ==> states_fit(*t, m, args),
{
    if !asks_runs(facts, t) {
        return Err("a contract that does not say which rows are whose (run_starts)");
    }
    let written = units_of(t, t.to, None);
    if !asks_units(facts, t, t.to) || !asks_distinct(facts, &written) {
        return Err(
            "a contract that does not say where the requests leave their states (written_rows)",
        );
    }
    let own = of(0, 1, 0, 0, 0);
    let all = of(t.requests as i64, 0, 0, 0, 0);
    if !asks_units(facts, t, t.from) || !asks_word(facts, all, t.has, (own, 0, 1)) || !asks_word(
        facts,
        all,
        t.has,
        (own, 1, -1),
    ) {
        return Err(
            "a contract that does not say where the requests' states are (rows_started_from)",
        );
    }
    let up = units_of(t, t.from, Some(above(t.to, t.from)));
    let down = units_of(t, t.from, Some(above(t.from, t.to)));
    if !asks_apart(facts, &written, &up) || !asks_apart(facts, &written, &down) {
        return Err(
            "a contract that lets a request start from a unit which another one writes (rows_started_from)",
        );
    }
    proof {
        let fs = read_asserts(facts@);
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(fs, m, args) && t.has_numbers(args) && 0 <= t.on(args)
                <= t.requests implies states_fit(*t, m, args) by {
            lemma_units(fs, *t, t.from, m, args);
            lemma_units(fs, *t, t.to, m, args);
            lemma_states(fs, *t, m, args);
            lemma_apart_all(*t, (written, up, down), m, args);
            reveal(states_fit);
        }
    }
    Ok(())
}

/// Whether the contract says that number `p` of the launch is at least 1.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
pub(crate) fn asks_some(facts: &Vec<AssertWire>, p: u64) -> (r: bool)
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && args.ints.contains_key(ParamId(p as nat))
                ==> 1 <= args.ints[ParamId(p as nat)],
{
    let s = Said {
        tops: Vec::new(),
        guards: Vec::new(),
        value: sum(with(-1, 1, p), None, None, None),
    };
    let r = asks(facts, &s);
    proof {
        if r {
            assert forall|m: Mem, args: Args| #[trigger]
                ints_hold(read_asserts(facts@), m, args) && args.ints.contains_key(
                    ParamId(p as nat),
                ) implies 1 <= args.ints[ParamId(p as nat)] by {
                let pt = Seq::<int>::empty();
                assert(s.inside(args, pt));
                s.lemma_at(m, args, pt);
                assert(s.guarded(m, args, pt));
                lemma_with(s.value.flat, args, pt);
            }
        }
    }
    r
}

} // verus!
