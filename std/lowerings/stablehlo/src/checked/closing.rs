//! **The rows that close a block, as the host lists them** (`closing_rows` of the contracts'
//! tables): `which` names for each of its entries a row of the step, or none by -1, and `nth` says
//! of each row at which entry it stands. `asks_closing` looks for these facts among those that a
//! contract asks of its launch. Where they hold, every live row that closes a block stands in the
//! list, and no row stands there twice (`closing_listed`).
//!
//! A row closes a block where its position, counted from 1, is no more than all positions of the
//! blocks that are closed there ([`super::closed`]). The facts say so, and not by the row's slot:
//! that the two are one is `lemma_closes_by_slot`.
//!
//! One fact of the contract is not asked here: that a row which the list names closes a block. A
//! listed row that closes none has no place of a block, so nothing is stored for it.
use super::asked::No;
#[cfg(verus_keep_ghost)]
use super::attended::{
    said::{adds, lemma_sum_of, word, Times},
    step::{lemma_of, lemma_with, line_said, lemma_line_said, nothing, rows_placed, number_of},
};
use super::attended::{
    said::{asks, Said, Sum},
    step::{asks_line, of, so_often, sum, with, TablesSeen},
};
use super::bytes::named::Lies;
use super::closed::ClosedSeen;
#[cfg(verus_keep_ghost)]
use super::closed::{closed_are, is_block, is_row_of, seen_at};
use super::pool::flat::Flat;
#[cfg(verus_keep_ghost)]
use super::pool::flat::{coordinate, lemma_simple};
#[cfg(verus_keep_ghost)]
use crate::meaning::wire::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::{row_store::closed_place, row_store_ends::lemma_closes_by_count};
use coral_plan_schema::data::AssertWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::ints_hold, memory::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_fundamental_div_mod, lemma_mod_bound},
    mul::lemma_mul_is_commutative,
};
use vstd::prelude::*;

verus! {

/// The host's list for blocks of one length.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ClosingSeen {
    /// The rows that close a block, and -1 for an entry that is not used.
    pub which: Lies,
    /// Of each row the entry that it stands at, or -1.
    pub nth: Lies,
    /// Entries of the list.
    pub many: u64,
    /// The rows that the second table has.
    pub rows: u64,
}

// ---------------------------------------------------------------- What it is
/// Live row `x` of request `r` closes a block, by the contract's count.
pub(crate) open spec fn closes(
    (t, c): (TablesSeen, ClosedSeen),
    m: Mem,
    args: Args,
    (x, r): (int, int),
) -> bool {
    &&& is_row_of(t, m, args, (x, r)) && word(c.up_to.array(), m, args, x) is Some
    &&& seen_at(t, m, args, (x, r)) <= c.block * word(c.up_to.array(), m, args, x)->0
}

/// Row `x` stands at entry `q` of the list, and the list says so too.
pub(crate) open spec fn stands_at(l: ClosingSeen, m: Mem, args: Args, (x, q): (int, int)) -> bool {
    &&& 0 <= q < l.many && word(l.nth.array(), m, args, x) == Some(q)
    &&& word(l.which.array(), m, args, q) == Some(x)
}

/// **Each entry names a live row or none, each live row that closes a block stands at an entry, and
/// no two entries name one row.**
#[verifier::opaque]
pub(crate) open spec fn closing_listed(
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    m: Mem,
    args: Args,
) -> bool {
    &&& forall|k: int|
        0 <= k < l.many ==> (#[trigger] word(l.which.array(), m, args, k) matches Some(v) && -1 <= v
            < t.live(args))
    &&& forall|x: int, r: int| #[trigger]
        closes((t, c), m, args, (x, r)) ==> stands_at(
            l,
            m,
            args,
            (x, word(l.nth.array(), m, args, x)->0),
        )
    &&& forall|k: int, n: int|
        0 <= k < n < l.many && 0 <= (#[trigger] word(l.which.array(), m, args, k))->0 ==> word(
            l.which.array(),
            m,
            args,
            k,
        ) != #[trigger] word(l.which.array(), m, args, n)
}

// ---------------------------------------------------------------- The facts
/// So much, and so many times each of two coordinates.
spec fn flat_of(constant: int, d0: int, d1: int) -> Flat {
    Flat { constant: constant as i64, d0: d0 as i64, d1: d1 as i64, ..nothing() }
}

/// That, and once more or less the word of a table at one of the two.
spec fn one_word(f: Flat, times: int, at: Lies, second: bool) -> Sum {
    let index = if second {
        flat_of(0, 0, 1)
    } else {
        flat_of(0, 1, 0)
    };
    Sum {
        flat: f,
        a: Some(Times { times: times as i64, at, index }),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// So many as the second table says of row `x`, less `k` (`more`), or `k` less those.
#[verifier::opaque]
spec fn number_less(l: ClosingSeen, more: bool) -> Sum {
    if more {
        one_word(flat_of(0, 0, -1), 1, l.nth, false)
    } else {
        one_word(flat_of(0, 0, 1), -1, l.nth, false)
    }
}

/// The row that entry `k` names, less `x` (`more`), or `x` less that.
#[verifier::opaque]
spec fn row_less(l: ClosingSeen, more: bool) -> Sum {
    if more {
        one_word(flat_of(0, -1, 0), 1, l.which, true)
    } else {
        one_word(flat_of(0, 1, 0), -1, l.which, true)
    }
}

/// The fact of each live row and each entry: two guards, which say that a number is another, and
/// one side of what follows.
#[verifier::opaque]
spec fn is_pair_fact(
    (t, l): (TablesSeen, ClosingSeen),
    (one, two, value): (Sum, Sum, Sum),
    s: Said,
) -> bool {
    &&& s.tops@.len() == 2 && s.tops@[0] == number_of(1, t.rows) && s.tops@[1] == flat_of(
        l.many as int,
        0,
        0,
    )
    &&& s.guards@.len() == 2 && s.guards@[0] == one && s.guards@[1] == two
    &&& s.value == value
}

/// What a request's first row takes away from a row, and the next one's gives.
spec fn starts_word(t: TablesSeen, times: int, next: bool) -> Times {
    Times {
        times: times as i64,
        at: t.starts,
        index: flat_of(
            if next {
                1
            } else {
                0
            },
            0,
            1,
        ),
    }
}

/// The third guard: how far the row is from behind all positions of the closed blocks.
#[verifier::opaque]
spec fn closes_side(t: TablesSeen, c: ClosedSeen) -> Sum {
    Sum {
        flat: flat_of(-1, -1, 0),
        a: Some(Times { times: c.block as i64, at: c.up_to, index: flat_of(0, 1, 0) }),
        b: Some(Times { times: (-1) as i64, at: t.lens, index: flat_of(0, 0, 1) }),
        c: Some(starts_word(t, 1, true)),
        d: None,
        e: None,
    }
}

/// How far the row is behind its request's first one.
#[verifier::opaque]
spec fn from_first(t: TablesSeen) -> Sum {
    Sum {
        flat: flat_of(0, 1, 0),
        a: Some(starts_word(t, -1, false)),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// How far it is before the next one's.
#[verifier::opaque]
spec fn to_next(t: TablesSeen) -> Sum {
    Sum {
        flat: flat_of(-1, -1, 0),
        a: Some(starts_word(t, 1, true)),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// The row's number.
#[verifier::opaque]
spec fn own_number(l: ClosingSeen) -> Sum {
    one_word(flat_of(0, 0, 0), 1, l.nth, false)
}

/// The fact of each row that closes a block: it has a number.
spec fn is_closing_fact((t, c, l): (TablesSeen, ClosedSeen, ClosingSeen), s: Said) -> bool {
    &&& s.tops@.len() == 2 && s.tops@[0] == number_of(1, t.rows) && s.tops@[1] == number_of(
        1,
        t.served,
    )
    &&& s.guards@.len() == 3 && s.guards@[0] == from_first(t) && s.guards@[1] == to_next(t)
    &&& s.guards@[2] == closes_side(t, c) && s.value == own_number(l)
}

// ---------------------------------------------------------------- One launch
/// A plain factor is none, one, or one less than none.
spec fn is_plain(n: int) -> bool {
    n == 0 || n == 1 || n == -1
}

/// A sum of coordinates at two of them.
proof fn lemma_flat_of((constant, d0, d1): (int, int, int), args: Args, (x, k): (int, int))
    requires
        is_plain(d0) && is_plain(d1) && i64::MIN <= constant <= i64::MAX,
    ensures
        flat_of(constant, d0, d1).at(args, seq![x, k]) == Some(constant + d0 * x + d1 * k),
{
    let pt = seq![x, k];
    assert(coordinate(pt, 0) == x && coordinate(pt, 1) == k);
    lemma_of(flat_of(constant, d0, d1), args, pt);
}

/// What a plain factor makes of a number.
spec fn plain_part(n: int, v: int) -> int {
    if n == 0 {
        0
    } else if n == 1 {
        v
    } else {
        -v
    }
}

/// A sum of coordinates at two of them, without a product.
proof fn lemma_flat_plain((constant, d0, d1): (int, int, int), args: Args, (x, k): (int, int))
    requires
        is_plain(d0) && is_plain(d1) && i64::MIN <= constant <= i64::MAX,
    ensures
        flat_of(constant, d0, d1).at(args, seq![x, k]) == Some(
            constant + plain_part(d0, x) + plain_part(d1, k),
        ),
{
    lemma_flat_of((constant, d0, d1), args, (x, k));
    lemma_simple(d0, x);
    lemma_simple(d1, k);
}

/// What a word of a table adds, so often (once more or once less), where the sum of coordinates
/// that it stands at is `n`.
proof fn lemma_adds(
    (times, at, index): (int, Lies, Flat),
    (m, args, q): (Mem, Args, Point),
    (n, v): (int, int),
)
    requires
        times == 1 || times == -1,
        index.at(args, q) == Some(n) && word(at.array(), m, args, n) == Some(v),
    ensures
        adds(Some(Times { times: times as i64, at, index }), m, args, q) == Some(
            if times == 1 {
                v
            } else {
                -v
            },
        ),
{
    lemma_simple(times, v);
}

/// Each of the two coordinates by itself.
proof fn lemma_own_index(args: Args, (x, k): (int, int))
    ensures
        flat_of(0, 1, 0).at(args, seq![x, k]) == Some(x),
        flat_of(0, 0, 1).at(args, seq![x, k]) == Some(k),
{
    lemma_flat_plain((0, 1, 0), args, (x, k));
    lemma_flat_plain((0, 0, 1), args, (x, k));
}

/// One with a word is that number and the word's.
proof fn lemma_one_word(
    (constant, d0, d1): (int, int, int),
    (times, at, second): (int, Lies, bool),
    m: Mem,
    args: Args,
    (x, k): (int, int),
)
    requires
        is_plain(d0) && is_plain(d1) && i64::MIN <= constant <= i64::MAX,
        times == 1 || times == -1,
    ensures
        one_word(flat_of(constant, d0, d1), times, at, second).at(m, args, seq![x, k])
            == match word(
            at.array(),
            m,
            args,
            if second {
                k
            } else {
                x
            },
        ) {
            Some(v) => Some(constant + d0 * x + d1 * k + times * v),
            None => None,
        },
{
    let (q, n) = (
        seq![x, k],
        if second {
            k
        } else {
            x
        },
    );
    let s = one_word(flat_of(constant, d0, d1), times, at, second);
    let index = if second {
        flat_of(0, 0, 1)
    } else {
        flat_of(0, 1, 0)
    };
    lemma_own_index(args, (x, k));
    assert(index.at(args, q) == Some(n));
    lemma_flat_of((constant, d0, d1), args, (x, k));
    assert(s.a == Some(Times { times: times as i64, at, index }));
    if let Some(v) = word(at.array(), m, args, n) {
        lemma_simple(times, v);
        lemma_sum_of(s, m, args, q);
    }
}

/// The two guards have numbers of row `x` and entry `k`, and where both are at least 0, so is the
/// value.
#[verifier::opaque]
spec fn pair_says(
    (one, two, value): (Sum, Sum, Sum),
    (m, args): (Mem, Args),
    (x, k): (int, int),
) -> bool {
    let q = seq![x, k];
    &&& one.at(m, args, q) is Some && two.at(m, args, q) is Some
    &&& one.at(m, args, q)->0 >= 0 && two.at(m, args, q)->0 >= 0 ==> (value.at(
        m,
        args,
        q,
    ) matches Some(v) && 0 <= v)
}

/// What a fact of the one kind says of row `x` and entry `k`.
proof fn lemma_pair_said(
    (t, l): (TablesSeen, ClosingSeen),
    (one, two, value): (Sum, Sum, Sum),
    s: Said,
    (m, args): (Mem, Args),
    (x, k): (int, int),
)
    requires
        is_pair_fact((t, l), (one, two, value), s) && s.holds(m, args),
        t.has_numbers(args) && 0 <= x < t.live(args) && 0 <= k < l.many && l.many <= i64::MAX,
    ensures
        pair_says((one, two, value), (m, args), (x, k)),
{
    let q = seq![x, k];
    reveal(is_pair_fact);
    reveal(pair_says);
    lemma_with(s.tops@[0], args, q);
    lemma_flat_of((l.many as int, 0, 0), args, (x, k));
    assert(s.inside(args, q)) by {
        assert forall|j: int| 0 <= j < q.len() implies (#[trigger] s.tops@[j].at(
            args,
            q,
        ) matches Some(top) && 0 <= q[j] < top) by {
            assert(j == 0 || j == 1);
        }
    }
    s.lemma_at(m, args, q);
    assert(s.guards@[0].at(m, args, q) is Some && s.guards@[1].at(m, args, q) is Some);
    if one.at(m, args, q)->0 >= 0 && two.at(m, args, q)->0 >= 0 {
        assert(s.guarded(m, args, q)) by {
            assert forall|g: int| 0 <= g < s.guards@.len() implies ((#[trigger] s.guards@[g]).at(
                m,
                args,
                q,
            ) matches Some(v) && 0 <= v) by {
                assert(g == 0 || g == 1);
            }
        }
    }
}

/// What the two differences with the row's number are.
proof fn lemma_number_values(l: ClosingSeen, (m, args): (Mem, Args), (x, k): (int, int))
    ensures
        ({
            let (q, n) = (seq![x, k], word(l.nth.array(), m, args, x));
            &&& n is None ==> number_less(l, true).at(m, args, q) is None
            &&& n matches Some(v) ==> number_less(l, true).at(m, args, q) == Some(v - k)
                && number_less(l, false).at(m, args, q) == Some(k - v)
        }),
{
    reveal(number_less);
    lemma_one_word((0, 0, -1), (1, l.nth, false), m, args, (x, k));
    lemma_one_word((0, 0, 1), (-1, l.nth, false), m, args, (x, k));
}

/// And those with the row that the entry names.
proof fn lemma_row_values(l: ClosingSeen, (m, args): (Mem, Args), (x, k): (int, int))
    ensures
        ({
            let (q, r) = (seq![x, k], word(l.which.array(), m, args, k));
            &&& r is None ==> row_less(l, true).at(m, args, q) is None
            &&& r matches Some(v) ==> row_less(l, true).at(m, args, q) == Some(v - x) && row_less(
                l,
                false,
            ).at(m, args, q) == Some(x - v)
        }),
{
    reveal(row_less);
    lemma_one_word((0, -1, 0), (1, l.which, true), m, args, (x, k));
    lemma_one_word((0, 1, 0), (-1, l.which, true), m, args, (x, k));
}

/// A number that is at least another and at the most is that one: of both words, what the four
/// differences say together.
proof fn lemma_words_meet(l: ClosingSeen, (m, args): (Mem, Args), (x, k): (int, int))
    requires
        ({
            let (up, down) = (number_less(l, true), number_less(l, false));
            let (back, forth) = (row_less(l, true), row_less(l, false));
            &&& pair_says((up, down, forth), (m, args), (x, k))
            &&& pair_says((up, down, back), (m, args), (x, k))
            &&& pair_says((back, forth, up), (m, args), (x, k))
            &&& pair_says((back, forth, down), (m, args), (x, k))
        }),
    ensures
        word(l.nth.array(), m, args, x) is Some && word(l.which.array(), m, args, k) is Some,
        (word(l.nth.array(), m, args, x) == Some(k)) == (word(l.which.array(), m, args, k) == Some(
            x,
        )),
{
    lemma_number_values(l, (m, args), (x, k));
    lemma_row_values(l, (m, args), (x, k));
    reveal(pair_says);
}

/// The four facts of a row and an entry: the row's number is the entry just where the entry names
/// the row.
proof fn lemma_one_entry(
    (t, l): (TablesSeen, ClosingSeen),
    (a, b, c, d): (Said, Said, Said, Said),
    (m, args): (Mem, Args),
    (x, k): (int, int),
)
    requires
        is_pair_fact((t, l), (number_less(l, true), number_less(l, false), row_less(l, false)), a),
        is_pair_fact((t, l), (number_less(l, true), number_less(l, false), row_less(l, true)), b),
        is_pair_fact((t, l), (row_less(l, true), row_less(l, false), number_less(l, true)), c),
        is_pair_fact((t, l), (row_less(l, true), row_less(l, false), number_less(l, false)), d),
        a.holds(m, args) && b.holds(m, args) && c.holds(m, args) && d.holds(m, args),
        t.has_numbers(args) && 0 <= x < t.live(args) && 0 <= k < l.many && l.many <= i64::MAX,
    ensures
        word(l.nth.array(), m, args, x) is Some && word(l.which.array(), m, args, k) is Some,
        (word(l.nth.array(), m, args, x) == Some(k)) == (word(l.which.array(), m, args, k) == Some(
            x,
        )),
{
    let of = (m, args);
    lemma_pair_said(
        (t, l),
        (number_less(l, true), number_less(l, false), row_less(l, false)),
        a,
        of,
        (x, k),
    );
    lemma_pair_said(
        (t, l),
        (number_less(l, true), number_less(l, false), row_less(l, true)),
        b,
        of,
        (x, k),
    );
    lemma_pair_said(
        (t, l),
        (row_less(l, true), row_less(l, false), number_less(l, true)),
        c,
        of,
        (x, k),
    );
    lemma_pair_said(
        (t, l),
        (row_less(l, true), row_less(l, false), number_less(l, false)),
        d,
        of,
        (x, k),
    );
    lemma_words_meet(l, of, (x, k));
}

/// How far row `x` is behind its request's first row, and how far before the next one's.
proof fn lemma_first_guards(
    (t, c): (TablesSeen, ClosedSeen),
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        is_row_of(t, m, args, (x, r)),
    ensures
        from_first(t).at(m, args, seq![x, r]) == Some(x - t.first(m, args, r)->0),
        to_next(t).at(m, args, seq![x, r]) == Some(t.first(m, args, r + 1)->0 - 1 - x),
{
    let (q, from, to) = (seq![x, r], t.first(m, args, r)->0, t.first(m, args, r + 1)->0);
    lemma_own_index(args, (x, r));
    assert(from_first(t).at(m, args, q) == Some(x - from)) by {
        reveal(from_first);
        lemma_adds((-1, t.starts, flat_of(0, 0, 1)), (m, args, q), (r, from));
        lemma_sum_of(from_first(t), m, args, q);
    }
    assert(to_next(t).at(m, args, q) == Some(to - 1 - x)) by {
        reveal(to_next);
        lemma_flat_plain((-1, -1, 0), args, (x, r));
        lemma_flat_plain((1, 0, 1), args, (x, r));
        lemma_adds((1, t.starts, flat_of(1, 0, 1)), (m, args, q), (r + 1, to));
        lemma_sum_of(to_next(t), m, args, q);
    }
}

/// How far the row's position is from behind all positions of the closed blocks, where the words
/// are there.
proof fn lemma_closes_value(
    (t, c): (TablesSeen, ClosedSeen),
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        is_row_of(t, m, args, (x, r)) && is_block(c.block),
        closes_side(t, c).at(m, args, seq![x, r]) is Some,
    ensures
        closes_side(t, c).at(m, args, seq![x, r]) == Some(
            c.block * word(c.up_to.array(), m, args, x)->0 - seen_at(t, m, args, (x, r)),
        ),
{
    reveal(closes_side);
    let (q, s) = (seq![x, r], closes_side(t, c));
    let (n, to, k) = (
        t.len(m, args, r)->0,
        t.first(m, args, r + 1)->0,
        word(c.up_to.array(), m, args, x)->0,
    );
    assert(s.flat.at(args, q) == Some(-1 - x)) by {
        lemma_flat_plain((-1, -1, 0), args, (x, r));
    }
    assert(adds(s.a, m, args, q) == Some(c.block * k)) by {
        lemma_flat_plain((0, 1, 0), args, (x, r));
    }
    assert(adds(s.b, m, args, q) == Some(-n)) by {
        lemma_own_index(args, (x, r));
        lemma_adds((-1, t.lens, flat_of(0, 0, 1)), (m, args, q), (r, n));
    }
    assert(adds(s.c, m, args, q) == Some(to)) by {
        lemma_flat_plain((1, 0, 1), args, (x, r));
        lemma_adds((1, t.starts, flat_of(1, 0, 1)), (m, args, q), (r + 1, to));
    }
    lemma_sum_of(s, m, args, q);
}

/// The row's number is the word of the second table.
proof fn lemma_own_number(l: ClosingSeen, (m, args): (Mem, Args), (x, r): (int, int))
    ensures
        own_number(l).at(m, args, seq![x, r]) == word(l.nth.array(), m, args, x),
{
    reveal(own_number);
    lemma_one_word((0, 0, 0), (1, l.nth, false), m, args, (x, r));
}

/// The three guards of a row that closes a block are met.
proof fn lemma_closing_guards(
    (t, c): (TablesSeen, ClosedSeen),
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        closes((t, c), m, args, (x, r)) && is_block(c.block),
        closes_side(t, c).at(m, args, seq![x, r]) is Some,
    ensures
        from_first(t).at(m, args, seq![x, r]) matches Some(v) && 0 <= v,
        to_next(t).at(m, args, seq![x, r]) matches Some(v) && 0 <= v,
        closes_side(t, c).at(m, args, seq![x, r]) matches Some(v) && 0 <= v,
{
    lemma_first_guards((t, c), (m, args), (x, r));
    lemma_closes_value((t, c), (m, args), (x, r));
}

/// Three guards that are met are all of three.
proof fn lemma_three_met(s: Said, (m, args): (Mem, Args), q: Point)
    requires
        s.guards@.len() == 3,
        s.guards@[0].at(m, args, q) matches Some(v) && 0 <= v,
        s.guards@[1].at(m, args, q) matches Some(v) && 0 <= v,
        s.guards@[2].at(m, args, q) matches Some(v) && 0 <= v,
    ensures
        s.guarded(m, args, q),
{
    assert forall|g: int| 0 <= g < s.guards@.len() implies ((#[trigger] s.guards@[g]).at(
        m,
        args,
        q,
    ) matches Some(v) && 0 <= v) by {
        assert(g == 0 || g == 1 || g == 2);
    }
}

/// A live row of a live request is a point of such a fact.
proof fn lemma_row_inside(s: Said, t: TablesSeen, args: Args, (x, r): (int, int))
    requires
        s.tops@.len() == 2 && s.tops@[0] == number_of(1, t.rows) && s.tops@[1] == number_of(
            1,
            t.served,
        ),
        t.has_numbers(args) && 0 <= x < t.live(args) && 0 <= r < t.on(args),
    ensures
        s.inside(args, seq![x, r]),
{
    let q = seq![x, r];
    lemma_with(s.tops@[0], args, q);
    lemma_with(s.tops@[1], args, q);
    assert forall|j: int| 0 <= j < q.len() implies (#[trigger] s.tops@[j].at(args, q) matches Some(
        top,
    ) && 0 <= q[j] < top) by {
        assert(j == 0 || j == 1);
    }
}

/// A row that closes a block has a number.
proof fn lemma_has_number(
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    s: Said,
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        is_closing_fact((t, c, l), s) && s.holds(m, args) && is_block(c.block),
        t.has_numbers(args) && closes((t, c), m, args, (x, r)),
    ensures
        word(l.nth.array(), m, args, x) matches Some(v) && 0 <= v,
{
    let q = seq![x, r];
    lemma_row_inside(s, t, args, (x, r));
    s.lemma_at(m, args, q);
    assert(s.guards@[2].at(m, args, q) is Some);
    lemma_closing_guards((t, c), (m, args), (x, r));
    lemma_three_met(s, (m, args), q);
    lemma_own_number(l, (m, args), (x, r));
}

/// The range of a word of one table: no less than `least`, and one or more below the top.
proof fn lemma_word_within(
    facts: Seq<MemAssert>,
    (at, many): (Lies, u64),
    (low, high): (Flat, Flat),
    (m, args): (Mem, Args),
    i: int,
)
    requires
        line_said(facts, flat_of(many as int, 0, 0), one_word(low, 1, at, false)),
        line_said(facts, flat_of(many as int, 0, 0), one_word(high, -1, at, false)),
        ints_hold(facts, m, args) && 0 <= i < many && many <= i64::MAX,
        low.at(args, seq![i]) is Some && high.at(args, seq![i]) is Some,
    ensures
        word(at.array(), m, args, i) matches Some(v) && 0 <= low.at(args, seq![i])->0 + v && 0
            <= high.at(args, seq![i])->0 - v,
{
    let pt = seq![i];
    assert(coordinate(pt, 0) == i);
    lemma_of(flat_of(many as int, 0, 0), args, pt);
    lemma_of(flat_of(0, 1, 0), args, pt);
    lemma_line_said(facts, flat_of(many as int, 0, 0), one_word(low, 1, at, false), m, args, i);
    lemma_line_said(facts, flat_of(many as int, 0, 0), one_word(high, -1, at, false), m, args, i);
    if let Some(v) = word(at.array(), m, args, i) {
        lemma_simple(1, v);
        lemma_simple(-1, v);
    }
}

// ---------------------------------------------------------------- The slot says the same
/// **A row closes a block by the count just where its slot has a block's place.**
pub(crate) proof fn lemma_closes_by_slot(
    (t, c): (TablesSeen, ClosedSeen),
    whole: int,
    (m, args): (Mem, Args),
    (x, r): (int, int),
)
    requires
        rows_placed(t, m, args) && closed_are(t, c, m, args) && is_row_of(t, m, args, (x, r)),
        0 < c.block && 0 < whole && t.page == whole * c.block,
        0 <= seen_at(t, m, args, (x, r)) - 1 < t.listed * t.page,
        ({
            let j = seen_at(t, m, args, (x, r)) - 1;
            0 <= t.listing(m, args, r * t.listed + j / t.page as int)->0
        }),
    ensures
        t.slot(m, args, x) is Some,
        closes((t, c), m, args, (x, r)) == (closed_place(t.slot(m, args, x)->0, c.block as int)
            >= 0),
{
    let n = seen_at(t, m, args, (x, r));
    let (j, page, block) = (n - 1, t.page as int, c.block as int);
    let on = t.listing(m, args, r * t.listed + j / page)->0;
    let _ = (t.slot(m, args, x), word(c.up_to.array(), m, args, x), t.first(m, args, r));
    assert(t.slot(m, args, x) == Some(t.row_at(m, args, r, j))) by {
        reveal(rows_placed);
    }
    assert(word(c.up_to.array(), m, args, x) == Some(n / block)) by {
        reveal(closed_are);
    }
    lemma_mul_is_commutative(page, on);
    lemma_fundamental_div_mod(n, block);
    lemma_mod_bound(n, block);
    lemma_closes_by_count((t.row_at(m, args, r, j), j, n / block), (on, page), (block, whole));
}

// ---------------------------------------------------------------- The check
/// A sum of one word, to be looked for.
fn one_of(f: Flat, times: i64, at: Lies, second: bool) -> (r: Sum)
    ensures
        r == one_word(f, times as int, at, second),
{
    let index = if second {
        of(0, 0, 1, 0, 0)
    } else {
        of(0, 1, 0, 0, 0)
    };
    sum(f, so_often(times, at, index), None, None)
}

/// A fact of a row and an entry, to be looked for.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn pair_fact(t: &TablesSeen, l: &ClosingSeen, (one, two, value): (Sum, Sum, Sum)) -> (s: Said)
    requires
        l.many <= i64::MAX,
    ensures
        is_pair_fact((*t, *l), (one, two, value), s),
{
    proof {
        reveal(is_pair_fact);
    }
    let mut tops = Vec::new();
    tops.push(with(0, 1, t.rows));
    tops.push(of(l.many as i64, 0, 0, 0, 0));
    let mut guards = Vec::new();
    guards.push(one);
    guards.push(two);
    Said { tops, guards, value }
}

/// The fact that a row which closes a block has a number, to be looked for.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn closing_fact(t: &TablesSeen, c: &ClosedSeen, l: &ClosingSeen) -> (s: Said)
    requires
        is_block(c.block),
    ensures
        is_closing_fact((*t, *c, *l), s),
{
    proof {
        reveal(from_first);
        reveal(to_next);
        reveal(closes_side);
        reveal(own_number);
    }
    let (own, next) = (of(0, 0, 1, 0, 0), of(1, 0, 1, 0, 0));
    let row = of(0, 1, 0, 0, 0);
    let mut tops = Vec::new();
    tops.push(with(0, 1, t.rows));
    tops.push(with(0, 1, t.served));
    let mut guards = Vec::new();
    guards.push(sum(row, so_often(-1, t.starts, own), None, None));
    guards.push(sum(of(-1, -1, 0, 0, 0), so_often(1, t.starts, next), None, None));
    guards.push(
        sum(
            of(-1, -1, 0, 0, 0),
            so_often(c.block as i64, c.up_to, row),
            so_often(-1, t.lens, own),
            so_often(1, t.starts, next),
        ),
    );
    Said { tops, guards, value: one_of(of(0, 0, 0, 0, 0), 1, l.nth, false) }
}

/// **Whether the contract asks that the two tables are the host's list of the closing rows.**
///
/// # Errors
/// By its name: which of the facts nobody asks.
pub(crate) fn asks_closing(
    facts: &Vec<AssertWire>,
    (t, c): (&TablesSeen, &ClosedSeen),
    l: &ClosingSeen,
) -> (r: Result<(), No>)
    ensures
        r is Ok ==> forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(facts@), m, args) && t.has_numbers(args) && t.live(args)
                <= l.rows ==> closing_listed((*t, *c, *l), m, args),
{
    if c.block == 0 || c.block > i32::MAX as u64 {
        return Err("blocks of no position, or of more than an i32 counts");
    }
    if l.many == 0 || l.many > i32::MAX as u64 || l.rows > i32::MAX as u64 {
        return Err("a list of closing rows of no entry, or of more than an i32 counts");
    }
    let (entries, rows) = (of(l.many as i64, 0, 0, 0, 0), of(l.rows as i64, 0, 0, 0, 0));
    let one = of(1, 0, 0, 0, 0);
    if !asks_line(facts, entries, one_of(one, 1, l.which, false)) || !asks_line(
        facts,
        entries,
        one_of(with(-1, 1, t.rows), -1, l.which, false),
    ) {
        return Err("a list of closing rows that may name a row that is not live");
    }
    if !asks_line(facts, rows, one_of(one, 1, l.nth, false)) || !asks_line(
        facts,
        rows,
        one_of(of(l.many as i64 - 1, 0, 0, 0, 0), -1, l.nth, false),
    ) {
        return Err("a closing row whose number may be behind the list");
    }
    let has = closing_fact(t, c, l);
    if !asks(facts, &has) {
        return Err("a row that closes a block may have no number");
    }
    proof {
        reveal(number_less);
        reveal(row_less);
    }
    let (up, down) = (of(0, 0, -1, 0, 0), of(0, 0, 1, 0, 0));
    let (back, forth) = (of(0, -1, 0, 0, 0), of(0, 1, 0, 0, 0));
    let a = pair_fact(
        t,
        l,
        (
            one_of(up, 1, l.nth, false),
            one_of(down, -1, l.nth, false),
            one_of(forth, -1, l.which, true),
        ),
    );
    let b = pair_fact(
        t,
        l,
        (
            one_of(up, 1, l.nth, false),
            one_of(down, -1, l.nth, false),
            one_of(back, 1, l.which, true),
        ),
    );
    if !asks(facts, &a) || !asks(facts, &b) {
        return Err("a closing row that may not stand at its number in the list");
    }
    let d = pair_fact(
        t,
        l,
        (
            one_of(back, 1, l.which, true),
            one_of(forth, -1, l.which, true),
            one_of(up, 1, l.nth, false),
        ),
    );
    let e = pair_fact(
        t,
        l,
        (
            one_of(back, 1, l.which, true),
            one_of(forth, -1, l.which, true),
            one_of(down, -1, l.nth, false),
        ),
    );
    if !asks(facts, &d) || !asks(facts, &e) {
        return Err("a row that may stand in the list twice");
    }
    proof {
        let all = read_asserts(facts@);
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(all, m, args) && t.has_numbers(args) && t.live(args)
                <= l.rows implies closing_listed((*t, *c, *l), m, args) by {
            assert(has.holds(m, args) && a.holds(m, args) && b.holds(m, args) && d.holds(m, args)
                && e.holds(m, args));
            lemma_closing_listed((*t, *c, *l), all, (has, (a, b, d, e)), (m, args));
        }
    }
    Ok(())
}

/// The facts of one launch, together.
proof fn lemma_closing_listed(
    (t, c, l): (TablesSeen, ClosedSeen, ClosingSeen),
    facts: Seq<MemAssert>,
    (has, (a, b, d, e)): (Said, (Said, Said, Said, Said)),
    (m, args): (Mem, Args),
)
    requires
        ints_hold(facts, m, args) && t.has_numbers(args) && t.live(args) <= l.rows,
        is_block(c.block) && 0 < l.many <= i32::MAX && l.rows <= i32::MAX,
        line_said(
            facts,
            flat_of(l.many as int, 0, 0),
            one_word(flat_of(1, 0, 0), 1, l.which, false),
        ),
        line_said(
            facts,
            flat_of(l.many as int, 0, 0),
            one_word(
                Flat { constant: (-1) as i64, times: 1, param: Some(t.rows), ..nothing() },
                -1,
                l.which,
                false,
            ),
        ),
        line_said(facts, flat_of(l.rows as int, 0, 0), one_word(flat_of(1, 0, 0), 1, l.nth, false)),
        line_said(
            facts,
            flat_of(l.rows as int, 0, 0),
            one_word(flat_of(l.many - 1, 0, 0), -1, l.nth, false),
        ),
        is_closing_fact((t, c, l), has) && has.holds(m, args),
        is_pair_fact((t, l), (number_less(l, true), number_less(l, false), row_less(l, false)), a),
        is_pair_fact((t, l), (number_less(l, true), number_less(l, false), row_less(l, true)), b),
        is_pair_fact((t, l), (row_less(l, true), row_less(l, false), number_less(l, true)), d),
        is_pair_fact((t, l), (row_less(l, true), row_less(l, false), number_less(l, false)), e),
        a.holds(m, args) && b.holds(m, args) && d.holds(m, args) && e.holds(m, args),
    ensures
        closing_listed((t, c, l), m, args),
{
    let past = Flat { constant: (-1) as i64, times: 1, param: Some(t.rows), ..nothing() };
    assert forall|k: int| 0 <= k < l.many implies (#[trigger] word(
        l.which.array(),
        m,
        args,
        k,
    ) matches Some(v) && -1 <= v < t.live(args)) by {
        lemma_of(flat_of(1, 0, 0), args, seq![k]);
        lemma_with(past, args, seq![k]);
        lemma_word_within(facts, (l.which, l.many), (flat_of(1, 0, 0), past), (m, args), k);
    }
    assert forall|x: int, r: int| #[trigger] closes((t, c), m, args, (x, r)) implies stands_at(
        l,
        m,
        args,
        (x, word(l.nth.array(), m, args, x)->0),
    ) by {
        lemma_has_number((t, c, l), has, (m, args), (x, r));
        let (low, high) = (flat_of(1, 0, 0), flat_of(l.many - 1, 0, 0));
        lemma_of(low, args, seq![x]);
        lemma_of(high, args, seq![x]);
        lemma_word_within(facts, (l.nth, l.rows), (low, high), (m, args), x);
        lemma_one_entry((t, l), (a, b, d, e), (m, args), (x, word(l.nth.array(), m, args, x)->0));
    }
    assert forall|k: int, n: int|
        0 <= k < n < l.many && 0 <= (#[trigger] word(l.which.array(), m, args, k))->0 implies word(
        l.which.array(),
        m,
        args,
        k,
    ) != #[trigger] word(l.which.array(), m, args, n) by {
        let x = word(l.which.array(), m, args, k)->0;
        if word(l.which.array(), m, args, k) == word(l.which.array(), m, args, n) {
            lemma_one_entry((t, l), (a, b, d, e), (m, args), (x, k));
            lemma_one_entry((t, l), (a, b, d, e), (m, args), (x, n));
        }
    }
    reveal(closing_listed);
}

} // verus!
