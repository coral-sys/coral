//! **What the contract says of the tables of an attention's step** (`TablesSeen`), found among
//! the facts that it asks of its launch: which rows are whose (`rows_by_request`), how long the
//! requests are (`lengths`), which pages they have, and where each row is stored (`slots_of`).
//! `check_step` looks for all of them; what they are together is `step_fits`, over the whole
//! numbers in memory.
use super::super::asked::No;
use super::super::bytes::named::Lies;
use super::super::pool::flat::Flat;
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{coordinate, lemma_factors, lemma_simple};
use super::old::asks_old;
use super::said::{asks, Said, Sum, Times};
#[cfg(verus_keep_ghost)]
use super::said::{adds, both, lemma_sum_of, word};
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
use coral_plan_schema::data::{AssertWire, VarWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::ints_hold, memory::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_unary_negation},
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The tables
/// The tables of a step, where they lie, and the numbers that a contract speaks of them by.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TablesSeen {
    /// How long each request is, this step's rows among it.
    pub lens: Lies,
    /// The first row of each request, and behind the last one's the live rows.
    pub starts: Lies,
    /// The pages of each request.
    pub table: Lies,
    /// The row of the pool that each row is stored at.
    pub slots: Lies,
    /// Which number of the launch says how many rows are live.
    pub rows: u64,
    /// Which one says how many requests are.
    pub served: u64,
    /// Which one says how many pages are.
    pub pages: u64,
    /// Requests that the tables have.
    pub requests: u64,
    /// Pages that are listed of a request.
    pub listed: u64,
    /// Positions of a page.
    pub page: u64,
}

impl TablesSeen {
    /// Number `p` of the launch.
    pub(crate) open spec fn number(p: u64, args: Args) -> int {
        args.ints[ParamId(p as nat)]
    }

    /// The live rows.
    pub(crate) open spec fn live(self, args: Args) -> int {
        Self::number(self.rows, args)
    }

    /// The live requests.
    pub(crate) open spec fn on(self, args: Args) -> int {
        Self::number(self.served, args)
    }

    /// The first row of request `r`.
    pub(crate) open spec fn first(self, m: Mem, args: Args, r: int) -> Option<int> {
        word(self.starts.array(), m, args, r)
    }

    /// The length of request `r`.
    pub(crate) open spec fn len(self, m: Mem, args: Args, r: int) -> Option<int> {
        word(self.lens.array(), m, args, r)
    }

    /// How many positions it had before the step.
    pub(crate) open spec fn had(self, m: Mem, args: Args, r: int) -> int {
        self.len(m, args, r)->0 - self.first(m, args, r + 1)->0 + self.first(m, args, r)->0
    }

    /// Word `x` of the table of pages.
    pub(crate) open spec fn listing(self, m: Mem, args: Args, x: int) -> Option<int> {
        word(self.table.array(), m, args, x)
    }

    /// The row of the pool that has position `j` of request `r`.
    pub(crate) open spec fn row_at(self, m: Mem, args: Args, r: int, j: int) -> int {
        self.page * self.listing(m, args, r * self.listed + j / self.page as int)->0 + j
            % self.page as int
    }

    /// The row of the pool that row `t` is stored at.
    pub(crate) open spec fn slot(self, m: Mem, args: Args, t: int) -> Option<int> {
        word(self.slots.array(), m, args, t)
    }

    /// The launch has the numbers.
    pub(crate) open spec fn has_numbers(self, args: Args) -> bool {
        &&& args.ints.contains_key(ParamId(self.rows as nat))
        &&& args.ints.contains_key(ParamId(self.served as nat))
        &&& args.ints.contains_key(ParamId(self.pages as nat))
    }
}

/// **Where the front pages of a request may have left its list**: the contract's facts then count
/// all its positions, and the lengths that the kernel is given ([`TablesSeen::lens`]) are those
/// on the pages that are still listed.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Front {
    /// How long each request is, the positions on the pages that left among it.
    pub whole: Lies,
    /// How many pages of each request have left.
    pub first: Lies,
}

impl Front {
    /// The whole length of request `r`.
    pub(crate) open spec fn len(self, m: Mem, args: Args, r: int) -> Option<int> {
        word(self.whole.array(), m, args, r)
    }

    /// How many of its pages have left.
    pub(crate) open spec fn gone(self, m: Mem, args: Args, r: int) -> Option<int> {
        word(self.first.array(), m, args, r)
    }
}

/// **Request `r` lists all its positions but for those on the pages that left.**
pub(crate) open spec fn lists(t: TablesSeen, f: Front, m: Mem, args: Args, r: int) -> bool {
    &&& t.len(m, args, r) is Some && f.len(m, args, r) is Some && f.gone(m, args, r) is Some
    &&& t.len(m, args, r)->0 == f.len(m, args, r)->0 - t.page * f.gone(m, args, r)->0
}

/// Each live request does.
#[verifier::opaque]
pub(crate) open spec fn all_listed(
    t: TablesSeen,
    front: Option<Front>,
    m: Mem,
    args: Args,
) -> bool {
    front matches Some(f) ==> forall|r: int|
        0 <= r < t.on(args) ==> #[trigger] lists(t, f, m, args, r)
}

/// **The rows of the requests stand one behind the other**, and all are live ones.
#[verifier::opaque]
pub(crate) open spec fn rows_stand(t: TablesSeen, m: Mem, args: Args) -> bool {
    &&& t.first(m, args, 0) == Some(0int)
    &&& t.first(m, args, t.on(args)) == Some(t.live(args))
    &&& t.first(m, args, t.requests as int) == Some(t.live(args))
    &&& forall|r: int|
        0 <= r < t.requests ==> ((#[trigger] t.first(m, args, r)) matches Some(a) && t.first(
            m,
            args,
            r + 1,
        ) matches Some(b) && 0 <= a <= b)
}

/// **No request is longer than its list of pages**, and no live one shorter than its rows here.
#[verifier::opaque]
pub(crate) open spec fn lengths_stand(t: TablesSeen, m: Mem, args: Args) -> bool {
    &&& forall|r: int|
        0 <= r < t.requests ==> ((#[trigger] t.len(m, args, r)) matches Some(a) && 0 <= a
            <= t.listed * t.page)
    &&& forall|r: int| 0 <= r < t.on(args) ==> 0 <= #[trigger] t.had(m, args, r)
}

/// **Each page that is listed is a live one.**
#[verifier::opaque]
pub(crate) open spec fn pages_stand(t: TablesSeen, m: Mem, args: Args) -> bool {
    forall|x: int|
        0 <= x < t.requests * t.listed ==> ((#[trigger] t.listing(m, args, x)) matches Some(p) && 0
            <= p < TablesSeen::number(t.pages, args))
}

/// **Each row is stored where the table of its request says.**
#[verifier::opaque]
pub(crate) open spec fn rows_placed(t: TablesSeen, m: Mem, args: Args) -> bool {
    forall|x: int, r: int|
        #![trigger t.slot(m, args, x), t.first(m, args, r)]
        0 <= x < t.live(args) && 0 <= r < t.on(args) && t.first(m, args, r)->0 <= x < t.first(
            m,
            args,
            r + 1,
        )->0 ==> {
            let j = t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x;
            0 <= j < t.listed * t.page ==> t.slot(m, args, x) == Some(t.row_at(m, args, r, j))
        }
}

/// **None is stored over a position that a request has from before.**
#[verifier::opaque]
pub(crate) open spec fn old_ones_stay(t: TablesSeen, m: Mem, args: Args) -> bool {
    &&& forall|x: int| 0 <= x < t.live(args) ==> (#[trigger] t.slot(m, args, x)) is Some
    &&& forall|x: int, r: int, j: int|
        #![trigger t.slot(m, args, x), t.row_at(m, args, r, j)]
        0 <= x < t.live(args) && 0 <= r < t.on(args) && 0 <= j < t.had(m, args, r) && j < t.listed
            * t.page && 0 <= t.slot(m, args, x)->0 ==> t.slot(m, args, x)->0 != t.row_at(
            m,
            args,
            r,
            j,
        )
}

/// **All that the contract says of the tables**, of a launch.
pub(crate) open spec fn step_fits(t: TablesSeen, m: Mem, args: Args) -> bool {
    &&& rows_stand(t, m, args) && lengths_stand(t, m, args) && pages_stand(t, m, args)
    &&& rows_placed(t, m, args) && old_ones_stay(t, m, args)
}

// ---------------------------------------------------------------- Sums, by their factors
/// So much for each of four coordinates.
pub(crate) fn of(constant: i64, d0: i64, d1: i64, d2: i64, d3: i64) -> (r: Flat)
    ensures
        r == (Flat { constant, d0, d1, d2, d3, d4: 0, times: 0, param: None }),
{
    Flat { constant, d0, d1, d2, d3, d4: 0, times: 0, param: None }
}

/// So many times a number of the launch.
pub(crate) fn with(constant: i64, times: i64, p: u64) -> (r: Flat)
    ensures
        r == (Flat { constant, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, times, param: Some(p) }),
{
    Flat { constant, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, times, param: Some(p) }
}

/// So many times one number of a table.
pub(crate) fn so_often(times: i64, at: Lies, index: Flat) -> (r: Option<Times>)
    ensures
        r == Some(Times { times, at, index }),
{
    Some(Times { times, at, index })
}

/// A sum of up to three words.
pub(crate) fn sum(flat: Flat, a: Option<Times>, b: Option<Times>, c: Option<Times>) -> (r: Sum)
    ensures
        r == (Sum { flat, a, b, c, d: None, e: None }),
{
    Sum { flat, a, b, c, d: None, e: None }
}

/// The same with a fourth word.
pub(crate) fn and_fourth(s: Sum, d: Option<Times>) -> (r: Sum)
    ensures
        r == (Sum { d, ..s }),
{
    Sum { d, ..s }
}

/// A sum of coordinates at a point.
pub(crate) proof fn lemma_of(f: Flat, args: Args, pt: Point)
    requires
        f.param is None && f.d4 == 0,
    ensures
        f.at(args, pt) == Some(
            f.constant + f.d0 * coordinate(pt, 0) + f.d1 * coordinate(pt, 1) + f.d2 * coordinate(
                pt,
                2,
            ) + f.d3 * coordinate(pt, 3),
        ),
        plain_factors(f, pt),
{
    lemma_factors(f, pt);
}

/// The factors that need no multiplying.
pub(crate) open spec fn plain_factors(f: Flat, pt: Point) -> bool {
    &&& super::super::pool::flat::is_simple(f.d0 as int, coordinate(pt, 0))
    &&& super::super::pool::flat::is_simple(f.d1 as int, coordinate(pt, 1))
    &&& super::super::pool::flat::is_simple(f.d2 as int, coordinate(pt, 2))
    &&& super::super::pool::flat::is_simple(f.d3 as int, coordinate(pt, 3))
}

/// A sum of one number of the launch.
pub(crate) proof fn lemma_with(f: Flat, args: Args, pt: Point)
    requires
        f.param matches Some(p) && args.ints.contains_key(ParamId(p as nat)),
        f.d0 == 0 && f.d1 == 0 && f.d2 == 0 && f.d3 == 0 && f.d4 == 0,
    ensures
        f.at(args, pt) == Some(f.constant + f.times * args.ints[ParamId(f.param->0 as nat)]),
        super::super::pool::flat::is_simple(f.times as int, args.ints[ParamId(f.param->0 as nat)]),
{
    lemma_factors(f, pt);
    lemma_simple(f.times as int, args.ints[ParamId(f.param->0 as nat)]);
}

/// A word that is counted once, or taken away once.
pub(crate) proof fn lemma_once(t: Times, m: Mem, args: Args, pt: Point)
    requires
        t.times == 1 || t.times == -1,
    ensures
        t.index.at(args, pt) matches Some(n) ==> t.at(m, args, pt) == match word(
            t.at.array(),
            m,
            args,
            n,
        ) {
            Some(x) => Some(t.times * x),
            None => None,
        } && forall|x: int| #[trigger]
            (t.times * x) == if t.times == 1 {
                x
            } else {
                -x
            },
{
    assert forall|x: int| #[trigger]
        (t.times * x) == if t.times == 1 {
            x
        } else {
            -x
        } by {
        lemma_simple(t.times as int, x);
    }
}

// ---------------------------------------------------------------- One fact at a time
/// The facts say so of one number of a table: `0 <= flat + times * table[index]`.
#[verifier::opaque]
spec fn one_said(facts: Seq<MemAssert>, at: Lies, (index, flat, times): (Flat, Flat, i64)) -> bool {
    forall|m: Mem, args: Args| #[trigger]
        ints_hold(facts, m, args) ==> {
            let pt = Seq::<int>::empty();
            &&& index.at(args, pt) matches Some(n) && flat.at(args, pt) matches Some(x) && word(
                at.array(),
                m,
                args,
                n,
            ) matches Some(v) && 0 <= x + times * v
        }
}

/// In one launch: number `n` of the table is `least` or more, or `most` or less.
proof fn lemma_one_said(
    facts: Seq<MemAssert>,
    at: Lies,
    (index, flat, times): (Flat, Flat, i64),
    m: Mem,
    args: Args,
)
    requires
        one_said(facts, at, (index, flat, times)) && ints_hold(facts, m, args),
        times == 1 || times == -1,
    ensures
        ({
            let pt = Seq::<int>::empty();
            &&& index.at(args, pt) matches Some(n) && flat.at(args, pt) matches Some(x) && word(
                at.array(),
                m,
                args,
                n,
            ) matches Some(v) && if times == 1 {
                0 <= x + v
            } else {
                v <= x
            }
        }),
{
    reveal(one_said);
    let pt = Seq::<int>::empty();
    let v = word(at.array(), m, args, index.at(args, pt)->0)->0;
    lemma_simple(times as int, v);
}

/// The facts say so of each row below `top`: `0 <= value`.
#[verifier::opaque]
pub(crate) open spec fn line_said(facts: Seq<MemAssert>, top: Flat, value: Sum) -> bool {
    forall|m: Mem, args: Args, i: int|
        #![trigger ints_hold(facts, m, args), value.at(m, args, seq![i])]
        ints_hold(facts, m, args) && (top.at(args, seq![i]) matches Some(n) && 0 <= i < n) ==> (
        value.at(m, args, seq![i]) matches Some(x) && 0 <= x)
}

/// In one launch and of one row.
pub(crate) proof fn lemma_line_said(
    facts: Seq<MemAssert>,
    top: Flat,
    value: Sum,
    m: Mem,
    args: Args,
    i: int,
)
    requires
        line_said(facts, top, value) && ints_hold(facts, m, args),
        top.at(args, seq![i]) matches Some(n) && 0 <= i < n,
    ensures
        value.at(m, args, seq![i]) matches Some(x) && 0 <= x,
{
    reveal(line_said);
    let _ = value.at(m, args, seq![i]);
    assert(value.at(m, args, seq![i]) is Some);
}

/// A fact about one number of a table, at a point that the launch gives: it is `n` or more
/// (`times` 1), or `-n` or less (`times` -1).
fn asks_one(facts: &Vec<AssertWire>, at: Lies, (index, flat, times): (Flat, Flat, i64)) -> (r: bool)
    requires
        times == 1 || times == -1,
        index.d0 == 0 && index.d1 == 0 && index.d2 == 0 && index.d3 == 0 && index.d4 == 0,
        flat.d0 == 0 && flat.d1 == 0 && flat.d2 == 0 && flat.d3 == 0 && flat.d4 == 0,
    ensures
        r ==> one_said(read_asserts(facts@), at, (index, flat, times)),
{
    let s = Said {
        tops: Vec::new(),
        guards: Vec::new(),
        value: sum(flat, so_often(times, at, index), None, None),
    };
    let r = asks(facts, &s);
    proof {
        if r {
            assert forall|m: Mem, args: Args| #[trigger]
                ints_hold(read_asserts(facts@), m, args) implies {
                let pt = Seq::<int>::empty();
                &&& index.at(args, pt) matches Some(n) && flat.at(args, pt) matches Some(x) && word(
                    at.array(),
                    m,
                    args,
                    n,
                ) matches Some(v) && 0 <= x + times * v
            } by {
                let pt = Seq::<int>::empty();
                assert(s.inside(args, pt));
                s.lemma_at(m, args, pt);
                assert(s.guarded(m, args, pt));
            }
            reveal(one_said);
        }
    }
    r
}

/// `0 <= flat + a * x[r + c] + b * y[r + d] + ..` for each `r` below `top`, over up to three words
/// of tables whose index is `r` and a constant.
pub(crate) fn asks_line(facts: &Vec<AssertWire>, top: Flat, value: Sum) -> (r: bool)
    ensures
        r ==> line_said(read_asserts(facts@), top, value),
{
    let mut tops = Vec::new();
    tops.push(top);
    let s = Said { tops, guards: Vec::new(), value };
    let r = asks(facts, &s);
    proof {
        if r {
            assert forall|m: Mem, args: Args, i: int|
                #![trigger ints_hold(read_asserts(facts@), m, args), value.at(m, args, seq![i])]
                ints_hold(read_asserts(facts@), m, args) && (top.at(args, seq![i]) matches Some(n)
                    && 0 <= i < n) implies (value.at(m, args, seq![i]) matches Some(x) && 0
                <= x) by {
                let pt = seq![i];
                assert(s.tops@[0] == top && s.tops@.len() == 1);
                assert(s.inside(args, pt));
                s.lemma_at(m, args, pt);
                assert(s.guarded(m, args, pt));
            }
            reveal(line_said);
        }
    }
    r
}

/// The value of a line's sum at `i`: each word is of row `i + c` of its table.
pub(crate) proof fn lemma_line(s: Sum, m: Mem, args: Args, i: int)
    requires
        s.flat.param is None || args.ints.contains_key(ParamId(s.flat.param->0 as nat)),
    ensures
        coordinate(seq![i], 0) == i,
        s.flat.d1 == 0 && s.flat.d2 == 0 && s.flat.d3 == 0 && s.flat.d4 == 0 && s.flat.d0 == 0
            ==> s.flat.at(args, seq![i]) == Some(
            s.flat.constant + if s.flat.param is Some {
                s.flat.times * args.ints[ParamId(s.flat.param->0 as nat)]
            } else {
                0
            },
        ),
{
    lemma_factors(s.flat, seq![i]);
}

/// A word at row `i + c`.
pub(crate) proof fn lemma_line_word(t: Times, m: Mem, args: Args, i: int)
    requires
        t.times == 1 || t.times == -1,
        t.index.param is None && t.index.d0 == 1,
        t.index.d1 == 0 && t.index.d2 == 0 && t.index.d3 == 0 && t.index.d4 == 0,
    ensures
        t.at(m, args, seq![i]) == match word(t.at.array(), m, args, i + t.index.constant) {
            Some(x) => Some(
                if t.times == 1 {
                    x
                } else {
                    -x
                },
            ),
            None => None,
        },
{
    lemma_factors(t.index, seq![i]);
    assert(coordinate(seq![i], 0) == i);
    assert(t.index.at(args, seq![i]) == Some(t.index.constant + i));
    if let Some(x) = word(t.at.array(), m, args, t.index.constant + i) {
        lemma_simple(t.times as int, x);
    }
}

// ---------------------------------------------------------------- The tables, one by one
/// So many rows below a number that is `n`.
spec fn below(n: int) -> Flat {
    Flat { constant: n as i64, ..nothing() }
}

/// So many times number `p` of the launch.
pub(crate) open spec fn number_of(times: int, p: u64) -> Flat {
    Flat { times: times as i64, param: Some(p), ..nothing() }
}

/// The first row of request `r`, so many times.
spec fn first_row(t: TablesSeen, times: int, next: bool) -> Times {
    Times {
        times: times as i64,
        at: t.starts,
        index: Flat {
            constant: if next {
                1
            } else {
                0
            },
            ..first_one()
        },
    }
}

/// Where the first rows begin and where they end.
spec fn ends_said(facts: Seq<MemAssert>, t: TablesSeen) -> bool {
    let (one, less) = (1i64, (-1) as i64);
    let (last, own) = (below(t.requests as int), number_of(1, t.served));
    let (minus, plus) = (number_of(-1, t.rows), number_of(1, t.rows));
    &&& one_said(facts, t.starts, (nothing(), nothing(), one)) && one_said(
        facts,
        t.starts,
        (nothing(), nothing(), less),
    )
    &&& one_said(facts, t.starts, (own, minus, one)) && one_said(facts, t.starts, (own, plus, less))
    &&& one_said(facts, t.starts, (last, minus, one)) && one_said(
        facts,
        t.starts,
        (last, plus, less),
    )
}

/// None is below 0, and none is behind the next one.
spec fn rise_said(facts: Seq<MemAssert>, t: TablesSeen) -> bool {
    let last = below(t.requests as int);
    &&& line_said(
        facts,
        last,
        Sum {
            flat: nothing(),
            a: Some(first_row(t, 1, false)),
            b: None,
            c: None,
            d: None,
            e: None,
        },
    )
    &&& line_said(
        facts,
        last,
        Sum {
            flat: nothing(),
            a: Some(first_row(t, 1, true)),
            b: Some(first_row(t, -1, false)),
            c: None,
            d: None,
            e: None,
        },
    )
}

/// One of them, at a point that the launch gives.
proof fn lemma_one_end(
    facts: Seq<MemAssert>,
    t: TablesSeen,
    (index, p): (Flat, Option<u64>),
    m: Mem,
    args: Args,
    (n, x): (int, int),
)
    requires
        ints_hold(facts, m, args),
        index.at(args, Seq::empty()) == Some(n),
        ({
            let (minus, plus) = match p {
                Some(p) => (number_of(-1, p), number_of(1, p)),
                None => (nothing(), nothing()),
            };
            &&& one_said(facts, t.starts, (index, minus, 1i64)) && one_said(
                facts,
                t.starts,
                (index, plus, (-1) as i64),
            )
            &&& minus.at(args, Seq::empty()) == Some(-x) && plus.at(args, Seq::empty()) == Some(x)
        }),
    ensures
        t.first(m, args, n) == Some(x),
{
    let (minus, plus) = match p {
        Some(p) => (number_of(-1, p), number_of(1, p)),
        None => (nothing(), nothing()),
    };
    lemma_one_said(facts, t.starts, (index, minus, 1i64), m, args);
    lemma_one_said(facts, t.starts, (index, plus, (-1) as i64), m, args);
}

/// All three of them.
proof fn lemma_ends(facts: Seq<MemAssert>, t: TablesSeen, m: Mem, args: Args)
    requires
        ends_said(facts, t) && ints_hold(facts, m, args) && t.has_numbers(args) && t.requests
            < i64::MAX,
    ensures
        t.first(m, args, 0) == Some(0int),
        t.first(m, args, t.on(args)) == Some(t.live(args)),
        t.first(m, args, t.requests as int) == Some(t.live(args)),
{
    let pt = Seq::<int>::empty();
    let (last, own) = (below(t.requests as int), number_of(1, t.served));
    lemma_of(nothing(), args, pt);
    lemma_of(last, args, pt);
    lemma_with(own, args, pt);
    lemma_with(number_of(-1, t.rows), args, pt);
    lemma_with(number_of(1, t.rows), args, pt);
    lemma_one_end(facts, t, (nothing(), None), m, args, (0, 0));
    lemma_one_end(facts, t, (own, Some(t.rows)), m, args, (t.on(args), t.live(args)));
    lemma_one_end(facts, t, (last, Some(t.rows)), m, args, (t.requests as int, t.live(args)));
}

/// Two first rows, one behind the other.
proof fn lemma_one_rise(facts: Seq<MemAssert>, t: TablesSeen, m: Mem, args: Args, r: int)
    requires
        rise_said(facts, t) && ints_hold(facts, m, args) && 0 <= r < t.requests < i64::MAX,
    ensures
        t.first(m, args, r) matches Some(a) && t.first(m, args, r + 1) matches Some(b) && 0 <= a
            <= b,
{
    let last = below(t.requests as int);
    let least = Sum {
        flat: nothing(),
        a: Some(first_row(t, 1, false)),
        b: None,
        c: None,
        d: None,
        e: None,
    };
    let rise = Sum {
        flat: nothing(),
        a: Some(first_row(t, 1, true)),
        b: Some(first_row(t, -1, false)),
        c: None,
        d: None,
        e: None,
    };
    lemma_of(last, args, seq![r]);
    lemma_line(least, m, args, r);
    lemma_line_word(least.a->0, m, args, r);
    lemma_line(rise, m, args, r);
    lemma_line_word(rise.a->0, m, args, r);
    lemma_line_word(rise.b->0, m, args, r);
    lemma_line_said(facts, last, least, m, args, r);
    lemma_line_said(facts, last, rise, m, args, r);
}

/// So the rows of the requests stand one behind the other.
proof fn lemma_rows_said(facts: Seq<MemAssert>, t: TablesSeen, m: Mem, args: Args)
    requires
        ends_said(facts, t) && rise_said(facts, t) && ints_hold(facts, m, args),
        t.has_numbers(args) && t.requests < i64::MAX,
    ensures
        rows_stand(t, m, args),
{
    lemma_ends(facts, t, m, args);
    assert forall|r: int| 0 <= r < t.requests implies ((#[trigger] t.first(
        m,
        args,
        r,
    )) matches Some(a) && t.first(m, args, r + 1) matches Some(b) && 0 <= a <= b) by {
        lemma_one_rise(facts, t, m, args, r);
    }
    reveal(rows_stand);
}

/// Whether the contract says that the rows of the requests stand one behind the other.
pub(crate) fn asks_rows(facts: &Vec<AssertWire>, t: &TablesSeen) -> (r: bool)
    requires
        0 < t.requests < i64::MAX,
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) ==> rows_stand(
                *t,
                m,
                args,
            ),
{
    let r = asks_ends(facts, t) && asks_rise(facts, t);
    proof {
        if r {
            assert forall|m: Mem, args: Args| #[trigger]
                ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) implies rows_stand(
                *t,
                m,
                args,
            ) by {
                lemma_rows_said(read_asserts(facts@), *t, m, args);
            }
        }
    }
    r
}

/// Whether it says where the first rows begin and end.
fn asks_ends(facts: &Vec<AssertWire>, t: &TablesSeen) -> (r: bool)
    requires
        0 < t.requests < i64::MAX,
    ensures
        r ==> ends_said(read_asserts(facts@), *t),
{
    let (zero, last, own) = (
        of(0, 0, 0, 0, 0),
        of(t.requests as i64, 0, 0, 0, 0),
        with(0, 1, t.served),
    );
    let (less, more, at) = (with(0, -1, t.rows), with(0, 1, t.rows), t.starts);
    asks_one(facts, at, (zero, zero, 1)) && asks_one(facts, at, (zero, zero, -1)) && asks_one(
        facts,
        at,
        (own, less, 1),
    ) && asks_one(facts, at, (own, more, -1)) && asks_one(facts, at, (last, less, 1)) && asks_one(
        facts,
        at,
        (last, more, -1),
    )
}

/// Whether it says that they never fall.
fn asks_rise(facts: &Vec<AssertWire>, t: &TablesSeen) -> (r: bool)
    requires
        0 < t.requests < i64::MAX,
    ensures
        r ==> rise_said(read_asserts(facts@), *t),
{
    let (zero, last) = (of(0, 0, 0, 0, 0), of(t.requests as i64, 0, 0, 0, 0));
    let (here, next) = (of(0, 1, 0, 0, 0), of(1, 1, 0, 0, 0));
    asks_line(facts, last, sum(zero, so_often(1, t.starts, here), None, None)) && asks_line(
        facts,
        last,
        sum(zero, so_often(1, t.starts, next), so_often(-1, t.starts, here), None),
    )
}

/// A word at row `i`, so many times.
proof fn lemma_line_times(t: Times, m: Mem, args: Args, i: int)
    requires
        t.index.param is None && t.index.constant == 0 && t.index.d0 == 1,
        t.index.d1 == 0 && t.index.d2 == 0 && t.index.d3 == 0 && t.index.d4 == 0,
    ensures
        t.at(m, args, seq![i]) == match word(t.at.array(), m, args, i) {
            Some(x) => Some(t.times * x),
            None => None,
        },
{
    lemma_factors(t.index, seq![i]);
    assert(coordinate(seq![i], 0) == i);
}

/// The request had no fewer positions than none.
spec fn had_some(t: TablesSeen, m: Mem, args: Args, r: int) -> bool {
    0 <= t.had(m, args, r)
}

/// The three facts where the front pages have left: a request lists its positions but for those of
/// the pages that left, no fewer and no more, and none of those is a row of this step.
spec fn front_said(facts: Seq<MemAssert>, t: TablesSeen, f: Front) -> bool {
    let own = number_of(1, t.served);
    &&& line_said(facts, own, listed_less(t, f, 1))
    &&& line_said(facts, own, listed_less(t, f, -1))
    &&& line_said(facts, own, had_listed(t, f))
}

/// `sign * (listed[r] - whole[r] + page * first[r])`.
spec fn listed_less(t: TablesSeen, f: Front, sign: int) -> Sum {
    Sum {
        flat: nothing(),
        a: Some(Times { times: sign as i64, at: t.lens, index: first_one() }),
        b: Some(Times { times: (-sign) as i64, at: f.whole, index: first_one() }),
        c: Some(Times { times: (sign * t.page) as i64, at: f.first, index: first_one() }),
        d: None,
        e: None,
    }
}

/// `whole[r] - starts[r + 1] + starts[r] - page * first[r]`.
spec fn had_listed(t: TablesSeen, f: Front) -> Sum {
    Sum {
        flat: nothing(),
        a: Some(Times { times: 1, at: f.whole, index: first_one() }),
        b: Some(first_row(t, -1, true)),
        c: Some(first_row(t, 1, false)),
        d: Some(Times { times: (-t.page) as i64, at: f.first, index: first_one() }),
        e: None,
    }
}

/// The first two say that the request lists what is left of its positions.
proof fn lemma_front_lists(
    facts: Seq<MemAssert>,
    (t, f): (TablesSeen, Front),
    m: Mem,
    args: Args,
    r: int,
)
    requires
        front_said(facts, t, f) && ints_hold(facts, m, args) && t.has_numbers(args),
        0 < t.page < i64::MAX && 0 <= r < t.on(args),
    ensures
        lists(t, f, m, args, r),
{
    let own = number_of(1, t.served);
    let (more, less) = (listed_less(t, f, 1), listed_less(t, f, -1));
    lemma_with(own, args, seq![r]);
    lemma_line(more, m, args, r);
    lemma_line_word(more.a->0, m, args, r);
    lemma_line_word(more.b->0, m, args, r);
    lemma_line_times(more.c->0, m, args, r);
    lemma_line_word(less.a->0, m, args, r);
    lemma_line_word(less.b->0, m, args, r);
    lemma_line_times(less.c->0, m, args, r);
    lemma_mul_unary_negation(t.page as int, f.gone(m, args, r)->0);
    lemma_line_said(facts, own, more, m, args, r);
    lemma_line_said(facts, own, less, m, args, r);
}

/// And the third that it had no fewer than none before the step.
proof fn lemma_front_at(facts: Seq<MemAssert>, t: TablesSeen, f: Front, m: Mem, args: Args, r: int)
    requires
        front_said(facts, t, f) && ints_hold(facts, m, args) && t.has_numbers(args),
        0 < t.page < i64::MAX && 0 <= r < t.on(args),
    ensures
        lists(t, f, m, args, r) && had_some(t, m, args, r),
{
    let (own, had) = (number_of(1, t.served), had_listed(t, f));
    lemma_front_lists(facts, (t, f), m, args, r);
    lemma_with(own, args, seq![r]);
    lemma_line(had, m, args, r);
    lemma_line_word(had.a->0, m, args, r);
    lemma_line_word(had.b->0, m, args, r);
    lemma_line_word(had.c->0, m, args, r);
    lemma_line_times(had.d->0, m, args, r);
    lemma_mul_unary_negation(t.page as int, f.gone(m, args, r)->0);
    lemma_line_said(facts, own, had, m, args, r);
}

/// Whether the contract says them.
fn asks_front(facts: &Vec<AssertWire>, t: &TablesSeen, f: Front) -> (r: bool)
    requires
        0 < t.page < i64::MAX,
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) ==> all_listed(
                *t,
                Some(f),
                m,
                args,
            ) && forall|r: int| 0 <= r < t.on(args) ==> #[trigger] had_some(*t, m, args, r),
{
    let (zero, own, page) = (of(0, 0, 0, 0, 0), with(0, 1, t.served), t.page as i64);
    let (here, next) = (of(0, 1, 0, 0, 0), of(1, 1, 0, 0, 0));
    let (all, gone) = (so_often(1, f.whole, here), so_often(-page, f.first, here));
    let more = sum(
        zero,
        so_often(1, t.lens, here),
        so_often(-1, f.whole, here),
        so_often(page, f.first, here),
    );
    let less = sum(zero, so_often(-1, t.lens, here), all, gone);
    let before = sum(zero, all, so_often(-1, t.starts, next), so_often(1, t.starts, here));
    let had = and_fourth(before, gone);
    let r = asks_line(facts, own, more) && asks_line(facts, own, less) && asks_line(
        facts,
        own,
        had,
    );
    proof {
        if r {
            assert(more == listed_less(*t, f, 1) && less == listed_less(*t, f, -1));
            assert(had == had_listed(*t, f) && own == number_of(1, t.served));
            assert forall|m: Mem, args: Args| #[trigger]
                ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) implies all_listed(
                *t,
                Some(f),
                m,
                args,
            ) && forall|r: int| 0 <= r < t.on(args) ==> #[trigger] had_some(*t, m, args, r) by {
                assert forall|r: int| 0 <= r < t.on(args) implies #[trigger] lists(
                    *t,
                    f,
                    m,
                    args,
                    r,
                ) by {
                    lemma_front_at(read_asserts(facts@), *t, f, m, args, r);
                }
                assert forall|r: int| 0 <= r < t.on(args) implies #[trigger] had_some(
                    *t,
                    m,
                    args,
                    r,
                ) by {
                    lemma_front_at(read_asserts(facts@), *t, f, m, args, r);
                }
                reveal(all_listed);
            }
        }
    }
    r
}

/// Whether it says how long the requests are, none longer than `longest`.
pub(crate) fn asks_lengths(
    facts: &Vec<AssertWire>,
    t: &TablesSeen,
    front: Option<Front>,
    longest: i64,
) -> (r: bool)
    requires
        0 < t.requests < i64::MAX && 0 < t.page < i64::MAX,
        longest == t.listed * t.page,
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) ==> lengths_stand(
                *t,
                m,
                args,
            ) && all_listed(*t, front, m, args),
{
    let (zero, all, own) = (
        of(0, 0, 0, 0, 0),
        of(t.requests as i64, 0, 0, 0, 0),
        with(0, 1, t.served),
    );
    let (here, next) = (of(0, 1, 0, 0, 0), of(1, 1, 0, 0, 0));
    let least = sum(zero, so_often(1, t.lens, here), None, None);
    let most = sum(of(longest, 0, 0, 0, 0), so_often(-1, t.lens, here), None, None);
    let before = sum(
        zero,
        so_often(1, t.lens, here),
        so_often(-1, t.starts, next),
        so_often(1, t.starts, here),
    );
    let had = match front {
        None => asks_line(facts, own, before),
        Some(f) => asks_front(facts, t, f),
    };
    let r = asks_line(facts, all, least) && asks_line(facts, all, most) && had;
    proof {
        if r {
            assert forall|m: Mem, args: Args| #[trigger]
                ints_hold(read_asserts(facts@), m, args) && t.has_numbers(
                    args,
                ) implies lengths_stand(*t, m, args) && all_listed(*t, front, m, args) by {
                if front is None {
                    reveal(all_listed);
                }
                assert forall|r: int| 0 <= r < t.requests implies ((#[trigger] t.len(
                    m,
                    args,
                    r,
                )) matches Some(a) && 0 <= a <= t.listed * t.page) by {
                    lemma_of(all, args, seq![r]);
                    lemma_line(least, m, args, r);
                    lemma_line_word(least.a->0, m, args, r);
                    lemma_line(most, m, args, r);
                    lemma_line_word(most.a->0, m, args, r);
                    lemma_line_said(read_asserts(facts@), all, least, m, args, r);
                    lemma_line_said(read_asserts(facts@), all, most, m, args, r);
                }
                assert forall|r: int| 0 <= r < t.on(args) implies 0 <= #[trigger] t.had(
                    m,
                    args,
                    r,
                ) by {
                    if front is None {
                        lemma_with(own, args, seq![r]);
                        lemma_line(before, m, args, r);
                        lemma_line_word(before.a->0, m, args, r);
                        lemma_line_word(before.b->0, m, args, r);
                        lemma_line_word(before.c->0, m, args, r);
                        lemma_line_said(read_asserts(facts@), own, before, m, args, r);
                    } else {
                        assert(had_some(*t, m, args, r));
                    }
                }
                reveal(lengths_stand);
            }
        }
    }
    r
}

/// Whether it says that each page listed is a live one, by a table of so many requests as number
/// `held` of the launch says.
fn asks_pages(facts: &Vec<AssertWire>, t: &TablesSeen, held: u64) -> (r: bool)
    requires
        0 < t.requests < i64::MAX && 0 < t.listed < i64::MAX,
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) ==> pages_stand(
                *t,
                m,
                args,
            ),
{
    let zero = of(0, 0, 0, 0, 0);
    let here = of(0, 1, 0, 0, 0);
    let all = with(0, t.listed as i64, held);
    let least = sum(zero, so_often(1, t.table, here), None, None);
    let most = sum(with(-1, 1, t.pages), so_often(-1, t.table, here), None, None);
    let enough = Said {
        tops: Vec::new(),
        guards: Vec::new(),
        value: sum(with(-(t.requests as i64), 1, held), None, None, None),
    };
    let r = asks_line(facts, all, least) && asks_line(facts, all, most) && asks(facts, &enough);
    proof {
        if r {
            assert forall|m: Mem, args: Args| #[trigger]
                ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) implies pages_stand(
                *t,
                m,
                args,
            ) by {
                let pt = Seq::<int>::empty();
                let n = TablesSeen::number(held, args);
                assert(enough.inside(args, pt));
                enough.lemma_at(m, args, pt);
                assert(enough.guarded(m, args, pt));
                assert(args.ints.contains_key(ParamId(held as nat)));
                lemma_with(enough.value.flat, args, pt);
                assert(t.requests <= n);
                lemma_mul_inequality(t.requests as int, n, t.listed as int);
                lemma_mul_is_commutative(n, t.listed as int);
                assert forall|x: int| 0 <= x < t.requests * t.listed implies ((#[trigger] t.listing(
                    m,
                    args,
                    x,
                )) matches Some(p) && 0 <= p < TablesSeen::number(t.pages, args)) by {
                    lemma_with(all, args, seq![x]);
                    lemma_line(least, m, args, x);
                    lemma_line_word(least.a->0, m, args, x);
                    lemma_line(most, m, args, x);
                    lemma_line_word(most.a->0, m, args, x);
                    lemma_simple(1, TablesSeen::number(t.pages, args));
                    lemma_line_said(read_asserts(facts@), all, least, m, args, x);
                    lemma_line_said(read_asserts(facts@), all, most, m, args, x);
                }
                reveal(pages_stand);
            }
        }
    }
    r
}

/// The number of the launch by which some fact counts `listed` words a request.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn held_at(facts: &Vec<AssertWire>, k: usize, listed: i64) -> Option<u64>
    requires
        k < facts@.len(),
{
    let AssertWire::AllHold { rank, bounds, .. } = &facts[k] else {
        return None;
    };
    if *rank != 1 || bounds.len() != 1 || bounds[0].constant != 0 || bounds[0].terms.len() != 1 {
        return None;
    }
    match &bounds[0].terms[0] {
        (times, VarWire::Param(p)) if *times == listed => Some(p.0),
        _ => None,
    }
}

/// Whether it says that each page listed is a live one.
pub(crate) fn finds_pages(facts: &Vec<AssertWire>, t: &TablesSeen) -> (r: bool)
    requires
        0 < t.requests < i64::MAX && 0 < t.listed < i64::MAX,
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) ==> pages_stand(
                *t,
                m,
                args,
            ),
{
    let mut k = 0;
    while k < facts.len()
        invariant
            k <= facts@.len(),
            0 < t.requests < i64::MAX && 0 < t.listed < i64::MAX,
        decreases facts@.len() - k,
    {
        if let Some(held) = held_at(facts, k, t.listed as i64) {
            if asks_pages(facts, t, held) {
                return true;
            }
        }
        k += 1;
    }
    false
}

// ---------------------------------------------------------------- Where the rows are stored
/// No coordinate, no number of the launch.
pub(crate) open spec fn nothing() -> Flat {
    Flat { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, times: 0, param: None }
}

/// The first coordinate.
pub(crate) open spec fn first_one() -> Flat {
    Flat { d0: 1, ..nothing() }
}

/// The page and the place on it of a position that the list of pages has.
pub(crate) proof fn lemma_position(t: TablesSeen, j: int)
    requires
        0 < t.page,
        0 <= j < t.listed * t.page,
    ensures
        0 <= j / t.page as int && j / (t.page as int) < t.listed,
        0 <= j % t.page as int && j % (t.page as int) < t.page,
        j == t.page * (j / t.page as int) + j % t.page as int,
{
    lemma_fundamental_div_mod(j, t.page as int);
    lemma_mod_bound(j, t.page as int);
    lemma_div_pos_is_pos(j, t.page as int);
    lemma_mul_is_commutative(t.listed as int, t.page as int);
    lemma_multiply_divide_lt(j, t.page as int, t.listed as int);
}

/// The guards of such a fact: the row is no earlier than the request's first, and before the next
/// one's; its position is no later than the place's, and no earlier.
pub(crate) open spec fn placed_guard(t: TablesSeen, g: int) -> Sum {
    let request = Flat { d1: 1, ..nothing() };
    let after = Flat { constant: 1, ..request };
    let (one, less) = (1i64, (-1) as i64);
    if g == 0 {
        let from = Times { times: less, at: t.starts, index: request };
        Sum { flat: first_one(), a: Some(from), b: None, c: None, d: None, e: None }
    } else if g == 1 {
        let to = Times { times: one, at: t.starts, index: after };
        Sum {
            flat: Flat { constant: less, d0: less, ..nothing() },
            a: Some(to),
            b: None,
            c: None,
            d: None,
            e: None,
        }
    } else if g == 2 {
        Sum {
            flat: Flat { d0: less, d2: t.page as i64, d3: 1, ..nothing() },
            a: Some(Times { times: less, at: t.lens, index: request }),
            b: Some(Times { times: one, at: t.starts, index: after }),
            c: None,
            d: None,
            e: None,
        }
    } else {
        Sum {
            flat: Flat { d0: 1, d2: (-t.page) as i64, d3: less, ..nothing() },
            a: Some(Times { times: one, at: t.lens, index: request }),
            b: Some(Times { times: less, at: t.starts, index: after }),
            c: None,
            d: None,
            e: None,
        }
    }
}

/// The same where the front pages have left: the contract counts all positions of a request, and
/// the pages from the first listed one, `front.first[r] + p`.
spec fn guard_of(t: TablesSeen, front: Option<Front>, g: int) -> Sum {
    let request = Flat { d1: 1, ..nothing() };
    let after = Flat { constant: 1, ..request };
    let (one, less) = (1i64, (-1) as i64);
    match front {
        Some(f) => {
            let gone = |times: int|
                Some(Times { times: times as i64, at: f.first, index: request });
            let whole = |times: i64| Some(Times { times, at: f.whole, index: request });
            let next = |times: i64| Some(Times { times, at: t.starts, index: after });
            if g == 2 {
                let (a, b, c) = (gone(t.page as int), whole(less), next(one));
                Sum { flat: placed_guard(t, g).flat, a, b, c, d: None, e: None }
            } else if g == 3 {
                let (a, b, c) = (whole(one), next(less), gone(-t.page));
                Sum { flat: placed_guard(t, g).flat, a, b, c, d: None, e: None }
            } else {
                placed_guard(t, g)
            }
        },
        None => placed_guard(t, g),
    }
}

/// Row `x` of the step at place `(p, i)` of request `r`, over `|x < n, r < s, p < listed, i <
/// page|`: it is the request's, and its position is that place's. `up`: the slot is no less than
/// the place's row of the pool; else no more.
spec fn is_placed(t: TablesSeen, front: Option<Front>, s: Said, up: bool) -> bool {
    let one = if up {
        1
    } else {
        (-1) as i64
    };
    let slot = Times { times: one, at: t.slots, index: first_one() };
    let place = Times {
        times: if up {
            (-t.page) as i64
        } else {
            t.page as i64
        },
        at: t.table,
        index: Flat { d1: t.listed as i64, d2: 1, ..nothing() },
    };
    &&& s.tops@.len() == 4
    &&& s.tops@[0] == (Flat { times: 1, param: Some(t.rows), ..nothing() })
    &&& s.tops@[1] == (Flat { times: 1, param: Some(t.served), ..nothing() })
    &&& s.tops@[2] == (Flat { constant: t.listed as i64, ..nothing() })
    &&& s.tops@[3] == (Flat { constant: t.page as i64, ..nothing() })
    &&& s.guards@.len() == 4
    &&& forall|g: int| 0 <= g < 4 ==> #[trigger] s.guards@[g] == guard_of(t, front, g)
    &&& s.value == (Sum {
        flat: Flat {
            d3: if up {
                (-1) as i64
            } else {
                1
            },
            ..nothing()
        },
        a: Some(
            if up {
                slot
            } else {
                place
            },
        ),
        b: Some(
            if up {
                place
            } else {
                slot
            },
        ),
        c: None,
        d: None,
        e: None,
    })
}

/// That fact.
fn placed(t: &TablesSeen, front: Option<Front>, up: bool) -> (r: Said)
    requires
        t.listed < i64::MAX && 0 < t.page < i64::MAX,
    ensures
        is_placed(*t, front, r, up),
{
    let (listed, page) = (t.listed as i64, t.page as i64);
    let (own, after) = (of(0, 0, 1, 0, 0), of(1, 0, 1, 0, 0));
    let mut tops = Vec::new();
    tops.push(with(0, 1, t.rows));
    tops.push(with(0, 1, t.served));
    tops.push(of(listed, 0, 0, 0, 0));
    tops.push(of(page, 0, 0, 0, 0));
    let mut guards = Vec::new();
    guards.push(sum(of(0, 1, 0, 0, 0), so_often(-1, t.starts, own), None, None));
    guards.push(sum(of(-1, -1, 0, 0, 0), so_often(1, t.starts, after), None, None));
    let (behind, ahead) = (of(0, -1, 0, page, 1), of(0, 1, 0, -page, -1));
    match front {
        None => {
            guards.push(sum(behind, so_often(-1, t.lens, own), so_often(1, t.starts, after), None));
            guards.push(sum(ahead, so_often(1, t.lens, own), so_often(-1, t.starts, after), None));
        },
        Some(f) => {
            guards.push(
                sum(
                    behind,
                    so_often(page, f.first, own),
                    so_often(-1, f.whole, own),
                    so_often(1, t.starts, after),
                ),
            );
            guards.push(
                sum(
                    ahead,
                    so_often(1, f.whole, own),
                    so_often(-1, t.starts, after),
                    so_often(-page, f.first, own),
                ),
            );
        },
    }
    let (here, there) = (of(0, 1, 0, 0, 0), of(0, 0, listed, 1, 0));
    let value = if up {
        sum(of(0, 0, 0, 0, -1), so_often(1, t.slots, here), so_often(-page, t.table, there), None)
    } else {
        sum(of(0, 0, 0, 0, 1), so_often(page, t.table, there), so_often(-1, t.slots, here), None)
    };
    proof {
        assert forall|g: int| 0 <= g < 4 implies #[trigger] guards@[g] == guard_of(
            *t,
            front,
            g,
        ) by {
            assert(g == 0 || g == 1 || g == 2 || g == 3);
        }
    }
    Said { tops, guards, value }
}

/// The point of row `x` at its own position.
spec fn own_point(t: TablesSeen, x: int, r: int, j: int) -> Point {
    seq![x, r, j / t.page as int, j % t.page as int]
}

/// It lies below the fact's bounds.
proof fn lemma_placed_inside(
    (t, front): (TablesSeen, Option<Front>),
    s: Said,
    up: bool,
    args: Args,
    (x, r, j): (int, int, int),
)
    requires
        is_placed(t, front, s, up) && t.has_numbers(args) && 0 < t.page < i64::MAX && t.listed
            < i64::MAX,
        0 <= x < t.live(args) && 0 <= r < t.on(args) && 0 <= j < t.listed * t.page,
    ensures
        s.inside(args, own_point(t, x, r, j)),
{
    let q = own_point(t, x, r, j);
    lemma_position(t, j);
    lemma_with(s.tops@[0], args, q);
    lemma_with(s.tops@[1], args, q);
    lemma_of(s.tops@[2], args, q);
    lemma_of(s.tops@[3], args, q);
    assert forall|k: int| 0 <= k < q.len() implies (#[trigger] s.tops@[k].at(args, q) matches Some(
        top,
    ) && 0 <= q[k] < top) by {
        assert(k == 0 || k == 1 || k == 2 || k == 3);
    }
}

/// A sum of one word that is counted once or taken away once, at a point.
proof fn lemma_with_word(s: Sum, a: Times, m: Mem, args: Args, pt: Point)
    requires
        s.a == Some(a) && s.b is None && s.c is None && s.d is None && s.e is None && (a.times == 1
            || a.times == -1),
        s.flat.param is None && s.flat.d4 == 0 && a.index.param is None && a.index.d4 == 0,
    ensures
        s.at(m, args, pt) == both(s.flat.at(args, pt), once(a, m, args, pt)),
{
    lemma_of(a.index, args, pt);
    lemma_once(a, m, args, pt);
}

/// A sum of two such words.
proof fn lemma_with_words(s: Sum, a: Times, b: Times, m: Mem, args: Args, pt: Point)
    requires
        s.a == Some(a) && s.b == Some(b) && s.c is None && s.d is None && s.e is None,
        a.times == 1 || a.times == -1,
        b.times == 1 || b.times == -1,
        a.index.param is None && a.index.d4 == 0 && b.index.param is None && b.index.d4 == 0,
    ensures
        s.at(m, args, pt) == both(
            both(s.flat.at(args, pt), once(a, m, args, pt)),
            once(b, m, args, pt),
        ),
{
    lemma_of(a.index, args, pt);
    lemma_of(b.index, args, pt);
    lemma_once(a, m, args, pt);
    lemma_once(b, m, args, pt);
}

/// A number of a table, or what is taken away for it.
pub(crate) open spec fn once(t: Times, m: Mem, args: Args, pt: Point) -> Option<int> {
    match word(t.at.array(), m, args, t.index.at(args, pt)->0) {
        Some(x) => Some(
            if t.times == 1 {
                x
            } else {
                -x
            },
        ),
        None => None,
    }
}

/// The first two guards at the row's own point.
proof fn lemma_request_guards(t: TablesSeen, m: Mem, args: Args, (x, r, j): (int, int, int))
    requires
        t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
    ensures
        ({
            let q = own_point(t, x, r, j);
            &&& placed_guard(t, 0).at(m, args, q) == Some(x - t.first(m, args, r)->0)
            &&& placed_guard(t, 1).at(m, args, q) == Some(t.first(m, args, r + 1)->0 - 1 - x)
        }),
{
    let q = own_point(t, x, r, j);
    let (g, h) = (placed_guard(t, 0), placed_guard(t, 1));
    assert(coordinate(q, 0) == x && coordinate(q, 1) == r);
    lemma_with_word(g, g.a->0, m, args, q);
    lemma_of(g.flat, args, q);
    lemma_of(g.a->0.index, args, q);
    lemma_with_word(h, h.a->0, m, args, q);
    lemma_of(h.flat, args, q);
    lemma_of(h.a->0.index, args, q);
}

/// The other two: the position is the place's.
proof fn lemma_place_guards(t: TablesSeen, m: Mem, args: Args, (x, r, g): (int, int, int))
    requires
        g == 2 || g == 3,
        0 < t.page < i64::MAX,
        t.len(m, args, r) is Some && t.first(m, args, r + 1) is Some,
        0 <= t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x < t.listed * t.page,
    ensures
        ({
            let j = t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x;
            placed_guard(t, g).at(m, args, own_point(t, x, r, j)) == Some(0int)
        }),
{
    let j = t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x;
    let (p, q, s) = (j / t.page as int, own_point(t, x, r, j), placed_guard(t, g));
    lemma_position(t, j);
    assert(coordinate(q, 0) == x && coordinate(q, 1) == r && coordinate(q, 2) == p && coordinate(
        q,
        3,
    ) == j % t.page as int);
    lemma_mul_unary_negation(t.page as int, p);
    lemma_with_words(s, s.a->0, s.b->0, m, args, q);
    lemma_of(s.flat, args, q);
    lemma_of(s.a->0.index, args, q);
    lemma_of(s.b->0.index, args, q);
}

/// A word of the point's request, or of the next one, so many times.
proof fn lemma_by_row(a: Times, m: Mem, args: Args, q: Point)
    requires
        q.len() == 4 && a.index.param is None && a.index.d1 == 1,
        a.index.d0 == 0 && a.index.d2 == 0 && a.index.d3 == 0 && a.index.d4 == 0,
    ensures
        a.at(m, args, q) == match word(a.at.array(), m, args, a.index.constant + q[1]) {
            Some(v) => Some(a.times * v),
            None => None,
        },
{
    lemma_of(a.index, args, q);
    assert(coordinate(q, 1) == q[1]);
}

/// What the two guards have beside their words, where the front pages have left.
proof fn lemma_beside_front(t: TablesSeen, args: Args, (x, r, j): (int, int, int))
    requires
        0 < t.page < i64::MAX && 0 <= j < t.listed * t.page,
    ensures
        placed_guard(t, 2).flat.at(args, own_point(t, x, r, j)) == Some(j - x),
        placed_guard(t, 3).flat.at(args, own_point(t, x, r, j)) == Some(x - j),
{
    let q = own_point(t, x, r, j);
    let p = j / t.page as int;
    lemma_position(t, j);
    assert(coordinate(q, 0) == x && coordinate(q, 1) == r && coordinate(q, 2) == p && coordinate(
        q,
        3,
    ) == j % t.page as int);
    lemma_mul_unary_negation(t.page as int, p);
    lemma_of(placed_guard(t, 2).flat, args, q);
    lemma_of(placed_guard(t, 3).flat, args, q);
}

/// The first of the two there: the position is no later than the place's.
proof fn lemma_front_behind(
    (t, f): (TablesSeen, Front),
    m: Mem,
    args: Args,
    (x, r, j): (int, int, int),
)
    requires
        0 < t.page < i64::MAX && 0 <= j < t.listed * t.page,
        t.first(m, args, r + 1) is Some && lists(t, f, m, args, r),
        j == t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x,
    ensures
        guard_of(t, Some(f), 2).at(m, args, own_point(t, x, r, j)) == Some(0int),
{
    let (q, s) = (own_point(t, x, r, j), guard_of(t, Some(f), 2));
    let (len, next) = (f.len(m, args, r)->0, t.first(m, args, r + 1)->0);
    let gone = t.page * f.gone(m, args, r)->0;
    lemma_beside_front(t, args, (x, r, j));
    assert(adds(s.a, m, args, q) == Some(gone)) by {
        lemma_by_row(s.a->0, m, args, q);
    }
    assert(adds(s.b, m, args, q) == Some(-len)) by {
        lemma_by_row(s.b->0, m, args, q);
        lemma_simple(-1, len);
    }
    assert(adds(s.c, m, args, q) == Some(next)) by {
        lemma_by_row(s.c->0, m, args, q);
        lemma_simple(1, next);
        assert(1 + r == r + 1);
    }
    assert(s.d is None && s.e is None && s.flat == placed_guard(t, 2).flat);
    lemma_sum_of(s, m, args, q);
    assert(adds(s.d, m, args, q) == Some(0int));
}

/// And the second: it is no earlier.
proof fn lemma_front_ahead(
    (t, f): (TablesSeen, Front),
    m: Mem,
    args: Args,
    (x, r, j): (int, int, int),
)
    requires
        0 < t.page < i64::MAX && 0 <= j < t.listed * t.page,
        t.first(m, args, r + 1) is Some && lists(t, f, m, args, r),
        j == t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x,
    ensures
        guard_of(t, Some(f), 3).at(m, args, own_point(t, x, r, j)) == Some(0int),
{
    let (q, s) = (own_point(t, x, r, j), guard_of(t, Some(f), 3));
    lemma_beside_front(t, args, (x, r, j));
    lemma_by_row(s.a->0, m, args, q);
    lemma_by_row(s.b->0, m, args, q);
    lemma_by_row(s.c->0, m, args, q);
    lemma_simple(1, f.len(m, args, r)->0);
    lemma_simple(-1, t.first(m, args, r + 1)->0);
    lemma_mul_unary_negation(t.page as int, f.gone(m, args, r)->0);
    assert(1 + r == r + 1);
}

/// Each of the four guards holds at the row's own point.
proof fn lemma_guard_holds(
    (t, front): (TablesSeen, Option<Front>),
    m: Mem,
    args: Args,
    (x, r): (int, int),
    g: int,
)
    requires
        0 <= g < 4 && 0 < t.page < i64::MAX && t.listed < i64::MAX,
        t.len(m, args, r) is Some && t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
        t.first(m, args, r)->0 <= x < t.first(m, args, r + 1)->0,
        0 <= t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x < t.listed * t.page,
        front matches Some(f) ==> lists(t, f, m, args, r),
    ensures
        guard_of(t, front, g).at(
            m,
            args,
            own_point(t, x, r, t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x),
        ) matches Some(v) && 0 <= v,
{
    let j = t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x;
    if g < 2 {
        assert(guard_of(t, front, g) == placed_guard(t, g));
        lemma_request_guards(t, m, args, (x, r, j));
    } else if let Some(f) = front {
        if g == 2 {
            lemma_front_behind((t, f), m, args, (x, r, j));
        } else {
            lemma_front_ahead((t, f), m, args, (x, r, j));
        }
    } else {
        lemma_place_guards(t, m, args, (x, r, g));
    }
}

/// The row is the request's, and its position is the point's: each guard is 0 or more there.
proof fn lemma_placed_guarded(
    (t, front): (TablesSeen, Option<Front>),
    s: Said,
    up: bool,
    m: Mem,
    args: Args,
    (x, r): (int, int),
)
    requires
        is_placed(t, front, s, up) && 0 < t.page < i64::MAX && t.listed < i64::MAX,
        t.len(m, args, r) is Some && t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
        t.first(m, args, r)->0 <= x < t.first(m, args, r + 1)->0,
        0 <= t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x < t.listed * t.page,
        front matches Some(f) ==> lists(t, f, m, args, r),
    ensures
        s.guarded(
            m,
            args,
            own_point(t, x, r, t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x),
        ),
{
    let j = t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x;
    let (q, gs) = (own_point(t, x, r, j), s.guards@);
    assert forall|g: int| 0 <= g < gs.len() implies ((#[trigger] gs[g]).at(m, args, q) matches Some(
        v,
    ) && 0 <= v) by {
        assert(gs[g] == guard_of(t, front, g));
        lemma_guard_holds((t, front), m, args, (x, r), g);
    }
}

/// What the slot's word adds to the sum.
proof fn lemma_slot_adds(
    t: TablesSeen,
    up: bool,
    a: Times,
    m: Mem,
    args: Args,
    (x, r, j): (int, int, int),
)
    requires
        a.at == t.slots && a.index == first_one() && a.times == if up {
            1
        } else {
            -1int
        },
    ensures
        a.at(m, args, own_point(t, x, r, j)) == match t.slot(m, args, x) {
            Some(v) => Some(
                if up {
                    v
                } else {
                    -v
                },
            ),
            None => None,
        },
{
    let q = own_point(t, x, r, j);
    assert(coordinate(q, 0) == x);
    lemma_of(a.index, args, q);
    lemma_simple(1, t.slot(m, args, x)->0);
    lemma_simple(-1, t.slot(m, args, x)->0);
}

/// And the page's.
proof fn lemma_page_adds(
    t: TablesSeen,
    up: bool,
    a: Times,
    m: Mem,
    args: Args,
    (x, r, j): (int, int, int),
)
    requires
        a.at == t.table && a.index == (Flat { d1: t.listed as i64, d2: 1, ..nothing() }),
        0 < t.page < i64::MAX && t.listed < i64::MAX,
        a.times == if up {
            -t.page
        } else {
            t.page as int
        },
    ensures
        a.at(m, args, own_point(t, x, r, j)) == match t.listing(
            m,
            args,
            r * t.listed + j / t.page as int,
        ) {
            Some(v) => Some(
                if up {
                    -(t.page * v)
                } else {
                    t.page * v
                },
            ),
            None => None,
        },
{
    let q = own_point(t, x, r, j);
    assert(coordinate(q, 1) == r && coordinate(q, 2) == j / t.page as int);
    lemma_of(a.index, args, q);
    lemma_mul_is_commutative(t.listed as int, r);
    lemma_mul_unary_negation(
        t.page as int,
        t.listing(m, args, r * t.listed + j / t.page as int)->0,
    );
}

/// And what the fact then says is that the slot is no less, or no more, than the place's row.
proof fn lemma_placed_value(
    (t, front): (TablesSeen, Option<Front>),
    s: Said,
    up: bool,
    m: Mem,
    args: Args,
    (x, r, j): (int, int, int),
)
    requires
        is_placed(t, front, s, up) && 0 < t.page < i64::MAX && t.listed < i64::MAX,
        s.value.at(m, args, own_point(t, x, r, j)) matches Some(v) && 0 <= v,
    ensures
        t.slot(m, args, x) matches Some(v) && if up {
            t.row_at(m, args, r, j) <= v
        } else {
            v <= t.row_at(m, args, r, j)
        },
{
    let (q, at) = (own_point(t, x, r, j), (x, r, j));
    let (a, b) = (s.value.a->0, s.value.b->0);
    assert(coordinate(q, 3) == j % t.page as int);
    lemma_of(s.value.flat, args, q);
    if up {
        lemma_slot_adds(t, up, a, m, args, at);
        lemma_page_adds(t, up, b, m, args, at);
    } else {
        lemma_page_adds(t, up, a, m, args, at);
        lemma_slot_adds(t, up, b, m, args, at);
    }
}

/// What the fact says at the position of row `x`.
proof fn lemma_placed(
    (t, front): (TablesSeen, Option<Front>),
    s: Said,
    up: bool,
    m: Mem,
    args: Args,
    (x, r): (int, int),
)
    requires
        front matches Some(f) ==> lists(t, f, m, args, r),
        is_placed(t, front, s, up) && s.holds(m, args),
        t.has_numbers(args) && 0 < t.page < i64::MAX && t.listed < i64::MAX,
        0 <= x < t.live(args) && 0 <= r < t.on(args),
        t.len(m, args, r) is Some && t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
        t.first(m, args, r)->0 <= x < t.first(m, args, r + 1)->0,
        0 <= t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x < t.listed * t.page,
    ensures
        ({
            let j = t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x;
            t.slot(m, args, x) matches Some(v) && if up {
                t.row_at(m, args, r, j) <= v
            } else {
                v <= t.row_at(m, args, r, j)
            }
        }),
{
    let j = t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x;
    lemma_placed_inside((t, front), s, up, args, (x, r, j));
    lemma_placed_guarded((t, front), s, up, m, args, (x, r));
    s.lemma_at(m, args, own_point(t, x, r, j));
    lemma_placed_value((t, front), s, up, m, args, (x, r, j));
}

/// Whether it says that each row is stored where the table of its request has its position.
fn asks_placed(facts: &Vec<AssertWire>, t: &TablesSeen, front: Option<Front>) -> (r: bool)
    requires
        0 < t.listed < i64::MAX && 0 < t.page < i64::MAX,
    ensures
        r ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) && t.on(args)
                <= t.requests && rows_stand(*t, m, args) && lengths_stand(*t, m, args)
                && all_listed(*t, front, m, args) ==> rows_placed(*t, m, args),
{
    let (least, most) = (placed(t, front, true), placed(t, front, false));
    let r = asks(facts, &least) && asks(facts, &most);
    proof {
        if r {
            assert forall|m: Mem, args: Args| #[trigger]
                ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) && t.on(args)
                    <= t.requests && rows_stand(*t, m, args) && lengths_stand(*t, m, args)
                    && all_listed(*t, front, m, args) implies rows_placed(*t, m, args) by {
                assert forall|x: int, r: int|
                    #![trigger t.slot(m, args, x), t.first(m, args, r)]
                    0 <= x < t.live(args) && 0 <= r < t.on(args) && t.first(m, args, r)->0 <= x
                        < t.first(m, args, r + 1)->0 implies {
                    let j = t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x;
                    0 <= j < t.listed * t.page ==> t.slot(m, args, x) == Some(
                        t.row_at(m, args, r, j),
                    )
                } by {
                    assert(t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some) by {
                        reveal(rows_stand);
                    }
                    assert(t.len(m, args, r) is Some) by {
                        reveal(lengths_stand);
                    }
                    let j = t.len(m, args, r)->0 - t.first(m, args, r + 1)->0 + x;
                    if 0 <= j < t.listed * t.page {
                        reveal(all_listed);
                        lemma_placed((*t, front), least, true, m, args, (x, r));
                        lemma_placed((*t, front), most, false, m, args, (x, r));
                    }
                }
                reveal(rows_placed);
            }
        }
    }
    r
}

// ---------------------------------------------------------------- All together
/// **Whether the contract says all of it**, for tables of at most `requests` live requests.
/// `front`: where front pages may have left the lists.
pub(crate) fn check_step(facts: &Vec<AssertWire>, t: &TablesSeen, front: Option<Front>) -> (r:
    Result<(), No>)
    ensures
        r is Ok ==> 0 < t.requests < i64::MAX && 0 < t.listed && 0 < t.page && t.listed * t.page
            <= i64::MAX,
        r is Ok ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) && t.on(args)
                <= t.requests ==> step_fits(*t, m, args) && all_listed(*t, front, m, args),
{
    let most = i64::MAX as u64;
    let small = 0 < t.requests && t.requests < most && 0 < t.listed && t.listed < most && 0 < t.page
        && t.page < most;
    let longest = match t.listed.checked_mul(t.page) {
        Some(n) if small && n <= most => n as i64,
        _ => return Err("tables of a size that no step has"),
    };
    if !asks_rows(facts, t) {
        return Err("a contract that does not say which rows are whose");
    }
    if !asks_lengths(facts, t, front, longest) {
        return Err("a contract that does not say how long the requests are");
    }
    if !finds_pages(facts, t) {
        return Err("a contract that does not say that the pages are the pool's");
    }
    if !asks_placed(facts, t, front) {
        return Err("a contract that does not say where the rows of a request are stored");
    }
    if !asks_old(facts, t, front) {
        return Err("a contract that lets a row be stored over an old one");
    }
    Ok(())
}

} // verus!
