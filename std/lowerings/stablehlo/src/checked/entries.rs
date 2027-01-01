//! **A port over the entries of closed blocks, read from the contract's plain data**
//! (`check_entries_port`): of the row's request the first entries, as many as a word of the launch
//! says for the row, and of each the numbers of one run. It says what `proofs::entries_shown` asks
//! of the contract by name, `shows_pages`.
//!
//! The view's points are `[row, member, number, request, entry, place]`. Its five conditions are
//! that the row is one of the request (two), that the row has so many closed blocks, and that entry
//! and place are the member's quotient and rest by the page's length (two). They are asked in this
//! order, which is the one that the contracts write. The pin asks the first two alone.
use super::asked::{Asked, No};
use super::bytes::named::Lies;
use super::paged::terms::{entry, six, Six};
use super::paged::counts_by_word;
#[cfg(verus_keep_ghost)]
use super::paged::{
    lemma_place_terms, lemma_says_had, says_had,
    terms::{lemma_six, reads_entry},
};
use super::pool::flat::is_param;
#[cfg(verus_keep_ghost)]
use super::pool::flat::{coordinate, lemma_param, lemma_simple, param_sum};
use super::ports::has_format;
#[cfg(verus_keep_ghost)]
use super::tables::reads_codecs;
use crate::compose::dense::rows::is_always;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::rows::lemma_view_parts;
use crate::compose::formats::bytes;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::{element_bytes, ByteReading},
    num::width,
    wire::*,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    entries_shown::*, last_rows::lemma_on_its_page, paged_port::word_of, pages_shown::*,
};
use crate::proofs::pages_shown::PagesShown;
use coral_plan_schema::data::{AffineWire, PinWire, PortWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::Port, memory::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_basics, lemma_mul_is_commutative, lemma_mul_unary_negation};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

pub(crate) mod asked;
pub(crate) mod before;
pub(crate) mod beside;
pub(crate) mod counted;
mod words;

verus! {

/// The tables of the entries, where they lie, and the numbers that a contract speaks of them by.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EntriesSeen {
    /// The pages of each request's entries.
    pub table: Lies,
    /// The first row of each request, and behind the last one's the live rows.
    pub starts: Lies,
    /// How many blocks are closed at each row.
    pub closed: Lies,
    /// Which number of the launch says how many rows are live.
    pub rows: u64,
    /// Which one says how many requests are.
    pub served: u64,
    /// Requests that the tables have.
    pub requests: u64,
    /// Pages that are listed of a request.
    pub listed: u64,
    /// Pages of the pool.
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
    pub pages: u64,
    /// Entries of a page.
    pub page: u64,
}

/// One run of every entry's numbers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RunSeen {
    /// The array; its elements are integers.
    pub array: Lies,
    /// The format of the numbers whose bits they are.
    pub of: Element,
    /// Numbers of an entry in this array.
    pub wide: u64,
    /// The first of the run.
    pub first: u64,
    /// How many it has.
    pub many: u64,
}

impl EntriesSeen {
    /// The same for what is said of memory.
    pub(crate) open spec fn tables(self) -> EntryTables {
        EntryTables {
            table: self.table.array(),
            starts: self.starts.array(),
            closed: self.closed.array(),
            rows: param_sum(self.rows),
            served: param_sum(self.served),
            requests: self.requests as int,
            listed: self.listed as int,
            pages: self.pages as int,
            page: self.page as int,
        }
    }
}

impl RunSeen {
    /// The same for what is said of memory.
    pub(crate) open spec fn run(self) -> EntryRun {
        EntryRun {
            array: self.array.array(),
            of: self.of,
            wide: self.wide as int,
            first: self.first as int,
            many: self.many as nat,
        }
    }
}

// ---------------------------------------------------------------- A sum with one word
/// A sum of a point's coordinates, and so many times one word of a table.
#[derive(Clone, Copy, Debug)]
pub(crate) struct OneWord {
    /// All but the word.
    pub six: Six,
    /// How often the word counts, its table, and which of the table's numbers it is.
    pub word: Option<(i64, Lies, Six)>,
}

impl OneWord {
    /// Memory has the word.
    pub(crate) open spec fn known(self, m: Mem, args: Args, pt: Point) -> bool {
        self.word matches Some((_, t, f)) ==> args.base.contains_key(t.array().buffer)
            && element_bytes(m, t.array().begins(args), t.element, f.at(pt)) is Some
    }

    /// The sum at a point.
    pub(crate) open spec fn at(self, m: Mem, args: Args, pt: Point) -> int {
        self.six.at(pt) + match self.word {
            Some((n, t, f)) => n * word_of(t.array(), m, args, f.at(pt)),
            None => 0,
        }
    }
}

/// The sum of a contract is this one, wherever memory has the word.
#[verifier::opaque]
pub(super) open spec fn says(a: Affine, s: OneWord, rank: int) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        pt.len() == rank && s.known(m, args, pt) ==> #[trigger] eval_affine(m, args, pt, a) == Some(
            s.at(m, args, pt),
        )
}

/// Whether a sum of a contract is the one asked for.
pub(super) fn is_one(a: &AffineWire, rank: u64, s: &OneWord) -> (r: bool)
    requires
        rank <= 6,
    ensures
        r ==> says(read_affine(*a), *s, rank as int),
{
    match six(&a.linear, rank) {
        Some(f) if f.same(&s.six) => {},
        _ => return false,
    }
    match &s.word {
        None => if !a.words.is_empty() {
            return false;
        },
        Some((n, t, i)) => {
            if a.words.len() != 1 || a.words[0].0 != *n {
                return false;
            }
            match entry(t, &a.words[0].1, rank) {
                Some(f) if f.same(i) => {},
                _ => return false,
            }
        },
    }
    proof {
        let own = read_affine(*a);
        if a.words@.len() == 1 {
            assert(own.words[0] == (a.words@[0].0 as int, read_word(a.words@[0].1)));
        }
        reveal(reads_entry);
        reveal_with_fuel(sum_words, 2);
        reveal(says);
    }
    true
}

// ---------------------------------------------------------------- The conditions
/// The conditions of the view in their order, each as a sum that is not negative.
spec fn condition(t: EntriesSeen, k: int) -> OneWord {
    let none = Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    let (less, back) = ((-1) as i64, (-t.page) as i64);
    if k == 0 {
        // The row is no earlier than the request's first.
        OneWord { six: Six { d0: 1, ..none }, word: Some((less, t.starts, Six { d3: 1, ..none })) }
    } else if k == 1 {
        // And before the next request's.
        OneWord {
            six: Six { constant: less, d0: less, ..none },
            word: Some((1, t.starts, Six { constant: 1, d3: 1, ..none })),
        }
    } else if k == 2 {
        // The member's block is closed at the row.
        OneWord {
            six: Six { constant: less, d1: less, ..none },
            word: Some((1, t.closed, Six { d0: 1, ..none })),
        }
    } else if k == 3 {
        // It is at that place of that page, or behind it,
        OneWord { six: Six { d1: 1, d4: back, d5: less, ..none }, word: None }
    } else {
        // and not behind it.
        OneWord { six: Six { d1: less, d4: t.page as i64, d5: 1, ..none }, word: None }
    }
}

/// [`condition`], for running code.
fn condition_of(t: &EntriesSeen, k: u64) -> (r: OneWord)
    requires
        t.page <= i64::MAX,
    ensures
        r == condition(*t, k as int),
{
    let none = Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    let page = t.page as i64;
    match k {
        0 => OneWord {
            six: Six { d0: 1, ..none },
            word: Some((-1, t.starts, Six { d3: 1, ..none })),
        },
        1 => OneWord {
            six: Six { constant: -1, d0: -1, ..none },
            word: Some((1, t.starts, Six { constant: 1, d3: 1, ..none })),
        },
        2 => OneWord {
            six: Six { constant: -1, d1: -1, ..none },
            word: Some((1, t.closed, Six { d0: 1, ..none })),
        },
        3 => OneWord { six: Six { d1: 1, d4: -page, d5: -1, ..none }, word: None },
        _ => OneWord { six: Six { d1: -1, d4: page, d5: 1, ..none }, word: None },
    }
}

/// By how much a point keeps a condition; below 0 it does not.
spec fn margin(t: EntryTables, k: int, m: Mem, args: Args, pt: Point) -> int {
    let place = t.page * pt[4] + pt[5];
    if k == 0 {
        pt[0] - word_of(t.starts, m, args, pt[3])
    } else if k == 1 {
        word_of(t.starts, m, args, pt[3] + 1) - 1 - pt[0]
    } else if k == 2 {
        word_of(t.closed, m, args, pt[0]) - 1 - pt[1]
    } else if k == 3 {
        pt[1] - place
    } else {
        place - pt[1]
    }
}

/// The tables have the words of a live request, and of a row of it.
proof fn lemma_words_there(t: EntryTables, m: Mem, args: Args, (i, r): (int, int))
    requires
        t.sound(m, args) && t.is_live(args, r),
    ensures
        args.base.contains_key(t.starts.buffer),
        element_bytes(m, t.starts.begins(args), t.starts.element, r) is Some,
        element_bytes(m, t.starts.begins(args), t.starts.element, r + 1) is Some,
        t.has_row(m, args, i, r) ==> args.base.contains_key(t.closed.buffer) && element_bytes(
            m,
            t.closed.begins(args),
            t.closed.element,
            i,
        ) is Some,
{
    reveal(EntryTables::sound);
}

/// Each condition's sum is its margin; that of the closed blocks where the row is one of the
/// request.
proof fn lemma_margin(t: EntriesSeen, k: int, m: Mem, args: Args, pt: Point)
    requires
        0 <= k < 5 && t.page <= i64::MAX,
        pt.len() == 6 || (pt.len() == 4 && k < 2),
        t.tables().sound(m, args) && t.tables().is_live(args, pt[3]),
        k == 2 ==> t.tables().has_row(m, args, pt[0], pt[3]),
    ensures
        condition(t, k).known(m, args, pt),
        condition(t, k).at(m, args, pt) == margin(t.tables(), k, m, args, pt),
{
    let c = condition(t, k);
    lemma_words_there(t.tables(), m, args, (pt[0], pt[3]));
    lemma_six(c.six, pt);
    assert(coordinate(pt, 0) == pt[0] && coordinate(pt, 1) == pt[1] && coordinate(pt, 3) == pt[3]);
    if let Some((n, at, f)) = c.word {
        lemma_six(f, pt);
        lemma_simple(n as int, word_of(at.array(), m, args, f.at(pt)));
    }
    if k >= 3 {
        assert(coordinate(pt, 4) == pt[4] && coordinate(pt, 5) == pt[5]);
        lemma_mul_unary_negation(t.page as int, pt[4]);
    }
}

/// Guard `k` of a contract has its condition's margin at a point.
proof fn lemma_guard_is(
    gs: Seq<AffineWire>,
    t: EntriesSeen,
    k: int,
    (m, args, pt): (Mem, Args, Point),
)
    requires
        0 <= k < 5 && k < gs.len() && t.page <= i64::MAX,
        pt.len() == 6 || (pt.len() == 4 && k < 2),
        says(read_affine(gs[k]), condition(t, k), pt.len() as int),
        t.tables().sound(m, args) && t.tables().is_live(args, pt[3]),
        k == 2 ==> t.tables().has_row(m, args, pt[0], pt[3]),
    ensures
        eval_affine(m, args, pt, read_affines(gs)[k]) == Some(margin(t.tables(), k, m, args, pt)),
{
    assert(read_affines(gs)[k] == read_affine(gs[k]));
    lemma_margin(t, k, m, args, pt);
    reveal(says);
}

/// The first `n` conditions, as the guards of a contract, hold where their margins are not
/// negative. A row of another request fails the first two, whatever its own number is.
proof fn lemma_conditions_hold(
    gs: Seq<AffineWire>,
    t: EntriesSeen,
    n: int,
    (m, args, pt): (Mem, Args, Point),
)
    requires
        2 <= n <= 5 && gs.len() == n && t.page <= i64::MAX,
        pt.len() == 6 || (pt.len() == 4 && n == 2),
        forall|k: int|
            0 <= k < n ==> says(read_affine(#[trigger] gs[k]), condition(t, k), pt.len() as int),
        t.tables().sound(m, args) && t.tables().is_live(args, pt[3]),
        eval_linear(args, Seq::empty(), t.tables().rows) matches Some(n) && 0 <= pt[0] < n,
    ensures
        guards_hold(m, args, pt, read_affines(gs)) <==> forall|k: int|
            0 <= k < n ==> #[trigger] margin(t.tables(), k, m, args, pt) >= 0,
{
    let (all, own) = (read_affines(gs), t.tables());
    assert(all.len() == n);
    assert(gs[0] == gs[0] && gs[1] == gs[1]);
    lemma_guard_is(gs, t, 0, (m, args, pt));
    lemma_guard_is(gs, t, 1, (m, args, pt));
    let of_it = margin(own, 0, m, args, pt) >= 0 && margin(own, 1, m, args, pt) >= 0;
    if of_it {
        assert(own.has_row(m, args, pt[0], pt[3]));
        assert forall|k: int| 0 <= k < n implies eval_affine(m, args, pt, #[trigger] all[k])
            == Some(margin(own, k, m, args, pt)) by {
            assert(says(read_affine(gs[k]), condition(t, k), pt.len() as int));
            lemma_guard_is(gs, t, k, (m, args, pt));
        }
        if guards_hold(m, args, pt, all) {
            assert forall|k: int| 0 <= k < n implies #[trigger] margin(own, k, m, args, pt)
                >= 0 by {
                assert(eval_affine(m, args, pt, all[k]) == Some(margin(own, k, m, args, pt)));
            }
        }
        if forall|k: int| 0 <= k < n ==> #[trigger] margin(own, k, m, args, pt) >= 0 {
            assert forall|k: int| 0 <= k < all.len() implies match #[trigger] eval_affine(
                m,
                args,
                pt,
                all[k],
            ) {
                Some(v) => v >= 0,
                None => false,
            } by {
                assert(margin(own, k, m, args, pt) >= 0);
            }
        }
    } else {
        if guards_hold(m, args, pt, all) {
            assert(eval_affine(m, args, pt, all[0]) is Some && eval_affine(
                m,
                args,
                pt,
                all[1],
            ) is Some);
        }
    }
}

/// Whether the guards are the first `n` conditions, in their order.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn are_conditions(gs: &Vec<AffineWire>, t: &EntriesSeen, n: u64, rank: u64) -> (r: bool)
    requires
        rank <= 6 && t.page <= i64::MAX,
    ensures
        r ==> gs@.len() == n && forall|k: int|
            0 <= k < n ==> says(read_affine(#[trigger] gs@[k]), condition(*t, k), rank as int),
{
    if gs.len() as u64 != n {
        return false;
    }
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len() && gs@.len() == n && rank <= 6 && t.page <= i64::MAX,
            forall|j: int|
                0 <= j < k ==> says(read_affine(#[trigger] gs@[j]), condition(*t, j), rank as int),
        decreases gs@.len() - k,
    {
        if !is_one(&gs[k], rank, &condition_of(t, k as u64)) {
            return false;
        }
        k += 1;
    }
    true
}

// ---------------------------------------------------------------- Where a number stands
/// The lists of pages by which a position is found.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ListsSeen {
    /// The pages of each request.
    pub table: Lies,
    /// Pages that are listed of a request.
    pub listed: u64,
    /// Positions of a page.
    pub page: u64,
}

impl ListsSeen {
    /// Which word of the table has position `k` of request `r`.
    pub(crate) open spec fn entry(self, r: int, k: int) -> int {
        r * self.listed + k / self.page as int
    }

    /// Memory has that word.
    pub(crate) open spec fn there(self, m: Mem, args: Args, (r, k): (int, int)) -> bool {
        &&& args.base.contains_key(self.table.array().buffer)
        &&& element_bytes(
            m,
            self.table.array().begins(args),
            self.table.element,
            self.entry(r, k),
        ) is Some
    }

    /// The line of position `k` of request `r`.
    pub(crate) open spec fn line(self, m: Mem, args: Args, (r, k): (int, int)) -> int {
        word_of(self.table.array(), m, args, self.entry(r, k)) * self.page + k % self.page as int
    }
}

/// The byte of a number at its point, term by term.
spec fn number_place(
    t: ListsSeen,
    x: RunSeen,
    (w, line, all): (i64, i64, i64),
    first: i64,
) -> OneWord {
    let none = Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    OneWord {
        six: Six { constant: first, d2: w, d5: line, ..none },
        word: Some((all, t.table, Six { d3: t.listed as i64, d4: 1, ..none })),
    }
}

/// The point of number `e` of member `at.0`, listed position `at.1` of request `row.1`, for row
/// `row.0`.
pub(crate) open spec fn number_point(
    t: ListsSeen,
    row: (int, int),
    at: (int, int),
    e: int,
) -> Point {
    seq![row.0, at.0, e, row.1, at.1 / t.page as int, at.1 % t.page as int]
}

/// **The sum is the byte of each number** of the run at its point, by the layout.
#[verifier::opaque]
pub(crate) open spec fn says_places(a: Affine, t: ListsSeen, x: RunSeen) -> bool {
    forall|m: Mem, args: Args, row: (int, int), at: (int, int), e: int|
        t.there(m, args, (row.1, at.1)) && 0 <= at.1 < t.listed * t.page ==> #[trigger] eval_affine(
            m,
            args,
            number_point(t, row, at, e),
            a,
        ) == Some(
            x.array.array().start + x.run().place(t.line(m, args, (row.1, at.1)), e) * width(x.of),
        )
}

/// One number of it.
proof fn lemma_number_place(
    (t, x): (ListsSeen, RunSeen),
    (w, line, all, first): (i64, i64, i64, i64),
    a: Affine,
    (m, args): (Mem, Args),
    (row, at, e): ((int, int), (int, int), int),
)
    requires
        0 < t.page && t.listed <= i64::MAX && w == width(x.of) && line == x.wide * w && all
            == t.page * line && first == x.array.array().start + x.first * w,
        says(a, number_place(t, x, (w, line, all), first), 6),
        t.there(m, args, (row.1, at.1)) && 0 <= at.1 < t.listed * t.page,
    ensures
        eval_affine(m, args, number_point(t, row, at, e), a) == Some(
            x.array.array().start + x.run().place(t.line(m, args, (row.1, at.1)), e) * width(x.of),
        ),
{
    let (pt, sum) = (number_point(t, row, at, e), number_place(t, x, (w, line, all), first));
    let (page, r) = (t.page as int, row.1);
    let (p, q) = (at.1 / page, at.1 % page);
    let (named, index) = (word_of(t.table.array(), m, args, t.entry(r, at.1)), sum.word->0);
    let index = index.2;
    lemma_six(index, pt);
    lemma_six(sum.six, pt);
    assert(coordinate(pt, 2) == e && coordinate(pt, 3) == r && coordinate(pt, 4) == p && coordinate(
        pt,
        5,
    ) == q);
    lemma_mul_is_commutative(r, t.listed as int);
    assert(index.at(pt) == r * t.listed + p);
    assert(sum.known(m, args, pt));
    assert(eval_affine(m, args, pt, a) == Some(sum.at(m, args, pt))) by {
        reveal(says);
    }
    lemma_place_terms(
        (x.array.array().start, w as int, 1, x.wide as int, page),
        (x.first as int, named, q, e),
    );
    lemma_mul_basics(w as int);
    lemma_mul_basics(x.first as int);
}

/// The cell stands where the layout says: the run's first byte, the number's, the place's and the
/// page's, and the page is the word that the request's list has.
pub(crate) fn stands_there(a: &AffineWire, t: &ListsSeen, x: &RunSeen) -> (r: bool)
    requires
        0 < t.page <= i64::MAX && t.listed <= i64::MAX,
    ensures
        r ==> says_places(read_affine(*a), *t, *x),
{
    if x.wide > i64::MAX as u64 || x.first > i64::MAX as u64 {
        return false;
    }
    let w = bytes(x.of) as i64;
    let Some(line) = (x.wide as i64).checked_mul(w) else {
        return false;
    };
    let Some(all) = (t.page as i64).checked_mul(line) else {
        return false;
    };
    let Some(own) = (x.first as i64).checked_mul(w) else {
        return false;
    };
    let Some(first) = x.array.first.checked_add(own) else {
        return false;
    };
    let none = Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    let sum = OneWord {
        six: Six { constant: first, d2: w, d5: line, ..none },
        word: Some((all, t.table, Six { d3: t.listed as i64, d4: 1, ..none })),
    };
    if !is_one(a, 6, &sum) {
        return false;
    }
    proof {
        assert(sum == number_place(*t, *x, (w, line, all), first));
        assert forall|m: Mem, args: Args, row: (int, int), at: (int, int), e: int|
            t.there(m, args, (row.1, at.1)) && 0 <= at.1 < t.listed
                * t.page implies #[trigger] eval_affine(
            m,
            args,
            number_point(*t, row, at, e),
            read_affine(*a),
        ) == Some(
            x.array.array().start + x.run().place(t.line(m, args, (row.1, at.1)), e) * width(x.of),
        ) by {
            lemma_number_place(
                (*t, *x),
                (w, line, all, first),
                read_affine(*a),
                (m, args),
                (row, at, e),
            );
        }
        reveal(says_places);
    }
    true
}

// ---------------------------------------------------------------- The port
/// The refusal of a port whose numbers are of another format than the run's.
pub(super) const OTHER_FORMAT: No = "a port over entries with numbers of another format";

/// **All of `pages_view` but the view's guards**: what it reads, its bounds, and where a number
/// stands.
#[verifier::opaque]
pub(super) open spec fn frame_view(p: Port, x: PagesShown) -> bool {
    let v = p.view;
    &&& p.zero.len() == 0 && v.rank == 6 && v.bounds.len() == 6
    &&& v.cells.len() == 1 && v.cells[0].buffer == x.buffer
    &&& v.cells[0].dtype.width == x.width && v.codec == x.codec
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[0])) == eval_linear(args, Seq::empty(), x.rows)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[1])) == Some(x.most)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(x.dim as int)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[3])) == eval_linear(args, Seq::empty(), x.served)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[4])) == Some(x.listed)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[5])) == Some(x.page)
    &&& forall|m: Mem, args: Args, row: (int, int), at: (int, int), e: int|
        (x.sound)(m, args) && x.is_live(args, row.0, row.1) && 0 <= at.1 < x.listed * x.page
            ==> #[trigger] eval_affine(m, args, point_on(x, row, at, e), v.cells[0].offset) == Some(
            x.start + (x.place)(m, args, (row.1, at.1, e)) * x.width,
        )
}

/// With the guards it is the whole view.
pub(super) proof fn lemma_view_of(p: Port, x: PagesShown)
    requires
        frame_view(p, x),
        forall|m: Mem, args: Args, pt: Point|
            (x.sound)(m, args) && pt.len() == 6 && x.is_live(args, pt[0], pt[3]) ==> (
            #[trigger] guards_hold(m, args, pt, p.view.guards) <==> at_seen(x, m, args, pt)),
    ensures
        pages_view(p, x),
{
    reveal(frame_view);
    reveal(pages_view);
}

/// The view is that of a run of the entries, but for its guards and for how it reads a number: that
/// is by its own codec, whichever it is.
pub(super) fn check_entries_frame(port: &PortWire, t: &EntriesSeen, x: &RunSeen) -> (r: Result<
    (),
    No,
>)
    requires
        0 < t.page <= i64::MAX && t.listed <= i64::MAX,
    ensures
        r is Ok ==> frame_view(
            read_port(*port),
            t.tables().shown(x.run(), read_port(*port).view.codec),
        ),
{
    let v = &port.view;
    if !port.zero.is_empty() || v.rank != 6 || v.bounds.len() != 6 || v.cells.len() != 1 {
        return Err("a port over entries with a view of another form");
    }
    let c = &v.cells[0];
    if c.buffer.0 != x.array.buffer.0 {
        return Err("a port that reads another array than the entries'");
    }
    if c.width != bytes(x.of) || !is_always(&v.lane, 0) {
        return Err(OTHER_FORMAT);
    }
    match (is_param(&v.bounds[0]), is_param(&v.bounds[3])) {
        (Some(rows), Some(served)) if rows == t.rows && served == t.served => {},
        _ => return Err("a port over entries with other rows or requests"),
    }
    let Some(most) = (t.listed as i64).checked_mul(t.page as i64) else {
        return Err("entries of larger sizes than a contract's numbers");
    };
    if x.many > i64::MAX as u64 || !is_always(&v.bounds[1], most) || !is_always(
        &v.bounds[2],
        x.many as i64,
    ) || !is_always(&v.bounds[4], t.listed as i64) || !is_always(&v.bounds[5], t.page as i64) {
        return Err("a port over entries with other sizes");
    }
    let lists = ListsSeen { table: t.table, listed: t.listed, page: t.page };
    if !stands_there(&c.offset, &lists, x) {
        return Err("a port whose numbers stand elsewhere in the entries");
    }
    proof {
        let w = read_view(*v);
        lemma_view_parts(*v);
        assert forall|args: Args, pt: Point|
            (#[trigger] eval_linear(args, pt, w.bounds[0])) == eval_linear(
                args,
                Seq::empty(),
                param_sum(t.rows),
            ) by {
            lemma_param(t.rows, args, pt);
            lemma_param(t.rows, args, Seq::empty());
        }
        assert forall|args: Args, pt: Point|
            (#[trigger] eval_linear(args, pt, w.bounds[3])) == eval_linear(
                args,
                Seq::empty(),
                param_sum(t.served),
            ) by {
            lemma_param(t.served, args, pt);
            lemma_param(t.served, args, Seq::empty());
        }
        let s = t.tables().shown(x.run(), read_port(*port).view.codec);
        assert(read_port(*port).zero.len() == 0 && read_port(*port).view == w) by {
            reveal(read_port);
        }
        assert forall|m: Mem, args: Args, row: (int, int), at: (int, int), e: int|
            (s.sound)(m, args) && s.is_live(args, row.0, row.1) && 0 <= at.1 < s.listed
                * s.page implies #[trigger] eval_affine(
            m,
            args,
            point_on(s, row, at, e),
            w.cells[0].offset,
        ) == Some(s.start + (s.place)(m, args, (row.1, at.1, e)) * s.width) by {
            let p = at.1 / t.page as int;
            lemma_on_its_page(at.1, t.listed as int, t.page as int);
            assert(t.tables().names_page(m, args, row.1, p)) by {
                reveal(EntryTables::sound);
            }
            assert(lists.there(m, args, (row.1, at.1))) by {
                reveal(EntryTables::sound);
            }
            reveal(says_places);
            assert(number_point(lists, row, at, e) == point_on(s, row, at, e));
            assert(t.tables().is_live(args, row.1));
            assert(w.cells[0].offset == read_affine(c.offset));
        }
        reveal(frame_view);
    }
    Ok(())
}

/// The guards of a port's view are the contract's.
pub(super) proof fn lemma_port_guards(port: PortWire)
    ensures
        read_port(port).view.guards == read_affines(port.view.guards@),
{
    reveal(read_port);
    reveal(read_view);
}

/// The view is that of the row's entries (`pages_view`).
fn check_entries_view(asked: Asked<'_>, port: &PortWire, t: &EntriesSeen, x: &RunSeen) -> (r:
    Result<(), No>)
    requires
        0 < t.page <= i64::MAX && t.listed <= i64::MAX,
    ensures
        r is Ok ==> forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) ==> pages_view(
                read_port(*port),
                t.tables().shown(x.run(), (rd.codec)(x.of)),
            ),
{
    check_entries_frame(port, t, x)?;
    if !has_format(asked, &port.view, x.of) {
        return Err(OTHER_FORMAT);
    }
    let guards = &port.view.guards;
    if !are_conditions(guards, t, 5, 6) {
        return Err("a port over entries with other conditions than the five");
    }
    proof {
        let w = read_port(*port).view;
        assert(w == read_view(port.view)) by {
            reveal(read_port);
        }
        lemma_port_guards(*port);
        assert forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) implies pages_view(
            read_port(*port),
            t.tables().shown(x.run(), (rd.codec)(x.of)),
        ) by {
            let s = t.tables().shown(x.run(), (rd.codec)(x.of));
            assert forall|m: Mem, args: Args, pt: Point|
                (s.sound)(m, args) && pt.len() == 6 && s.is_live(args, pt[0], pt[3]) implies (
            #[trigger] guards_hold(m, args, pt, w.guards) <==> at_seen(s, m, args, pt)) by {
                lemma_entry_conditions(guards@, *t, *x, (rd.codec)(x.of), (m, args, pt));
            }
            lemma_view_of(read_port(*port), s);
        }
    }
    Ok(())
}

/// The five conditions together are that the member is one that the row sees.
proof fn lemma_entry_conditions(
    gs: Seq<AffineWire>,
    t: EntriesSeen,
    x: RunSeen,
    codec: coral_spec::model::eval::CodecId,
    (m, args, pt): (Mem, Args, Point),
)
    requires
        gs.len() == 5 && t.page <= i64::MAX && pt.len() == 6,
        forall|k: int| 0 <= k < 5 ==> says(read_affine(#[trigger] gs[k]), condition(t, k), 6),
        t.tables().sound(m, args) && t.tables().shown(x.run(), codec).is_live(args, pt[0], pt[3]),
    ensures
        guards_hold(m, args, pt, read_affines(gs)) <==> at_seen(
            t.tables().shown(x.run(), codec),
            m,
            args,
            pt,
        ),
{
    let own = t.tables();
    lemma_conditions_hold(gs, t, 5, (m, args, pt));
    if forall|k: int| 0 <= k < 5 ==> #[trigger] margin(own, k, m, args, pt) >= 0 {
        assert(margin(own, 0, m, args, pt) >= 0 && margin(own, 1, m, args, pt) >= 0);
        assert(margin(own, 2, m, args, pt) >= 0 && margin(own, 3, m, args, pt) >= 0);
        assert(margin(own, 4, m, args, pt) >= 0);
    }
}

/// The port's pin is the row's request (`pins_the_request`).
fn check_entries_pin(pin: &PinWire, t: &EntriesSeen, Ghost(x): Ghost<PagesShown>) -> (r: Result<
    (),
    No,
>)
    requires
        0 < t.page <= i64::MAX,
        exists|run: RunSeen, codec: coral_spec::model::eval::CodecId|
            x == #[trigger] t.tables().shown(run.run(), codec),
    ensures
        r is Ok ==> pins_the_request(read_pin(Some(*pin)), x),
{
    match is_param(&pin.count) {
        Some(p) if p == t.served => {},
        _ => return Err("a pin over other requests than the live ones"),
    }
    if !are_conditions(&pin.guards, t, 2, 4) {
        return Err("a pin that does not ask that the row is one of the request");
    }
    proof {
        let own = t.tables();
        let p = Pin { guards: read_affines(pin.guards@), count: read_linear(pin.count) };
        lemma_pinned(p);
        assert(read_pin(Some(*pin)).get() == Some(p));
        assert forall|args: Args|
            (#[trigger] eval_linear(args, Seq::empty(), p.count)) == eval_linear(
                args,
                Seq::empty(),
                x.served,
            ) by {
            lemma_param(t.served, args, Seq::empty());
        }
        assert forall|m: Mem, args: Args, i: int, r: int|
            (x.sound)(m, args) && x.is_live(args, i, r) implies (#[trigger] pin_hit(
            m,
            args,
            p,
            i,
            r,
        ) <==> x.between(m, args, i, r)) by {
            let pt = pin_point(i, 0, r);
            assert(pt.len() == 4 && pt[0] == i && pt[3] == r);
            lemma_conditions_hold(pin.guards@, *t, 2, (m, args, pt));
            if forall|k: int| 0 <= k < 2 ==> #[trigger] margin(own, k, m, args, pt) >= 0 {
                assert(margin(own, 0, m, args, pt) >= 0 && margin(own, 1, m, args, pt) >= 0);
            }
        }
        reveal(pins_the_request);
    }
    Ok(())
}

/// **The port shows one run of each entry of the row's closed blocks**, the first of its request
/// on.
///
/// # Errors
/// The part of the port that is of another form, by its name.
pub(crate) fn check_entries_port(
    asked: Asked<'_>,
    port: &PortWire,
    t: &EntriesSeen,
    x: &RunSeen,
) -> (r: Result<(), No>)
    ensures
        r is Ok ==> forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) ==> shows_pages(
                read_port(*port),
                t.tables().shown(x.run(), (rd.codec)(x.of)),
            ),
{
    if t.page == 0 || t.page > i64::MAX as u64 || t.listed > i64::MAX as u64 {
        return Err("entries of another form");
    }
    let Some(pin) = &port.pin else {
        return Err("a port over entries without a pin");
    };
    check_entries_view(asked, port, t, x)?;
    check_entries_pin(pin, t, Ghost(t.tables().shown(x.run(), arbitrary())))?;
    if !counts_by_word(&port.members, &t.closed) {
        return Err("a port with other members than the row's closed blocks");
    }
    proof {
        let p = read_port(*port);
        assert(p.pin == read_pin(Some(*pin)) && p.members == read_affine(port.members)) by {
            reveal(read_port);
        }
        assert forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) implies shows_pages(
            p,
            t.tables().shown(x.run(), (rd.codec)(x.of)),
        ) by {
            let (own, s) = (t.tables(), t.tables().shown(x.run(), (rd.codec)(x.of)));
            lemma_entries_lawful(own, x.run(), (rd.codec)(x.of));
            assert(pins_the_request(p.pin, s)) by {
                reveal(pins_the_request);
            }
            assert(counts_members(p.members, s)) by {
                assert forall|m: Mem, args: Args, i: int, r: int|
                    (s.sound)(m, args) && s.is_row(m, args, i, r) implies #[trigger] eval_affine(
                    m,
                    args,
                    pin_point(i, 0, r),
                    p.members,
                ) == Some(s.many(m, args, i, r)) by {
                    let pt = pin_point(i, 0, r);
                    assert(pt.len() == 4 && pt[0] == i);
                    assert(own.has_row(m, args, i, r));
                    lemma_words_there(own, m, args, (i, r));
                    lemma_says_had(p.members, own.closed, m, args, pt);
                    assert(0 <= word_of(own.closed, m, args, i)) by {
                        reveal(EntryTables::sound);
                    }
                }
                reveal(counts_members);
            }
            lemma_shows_pages(p, s);
        }
    }
    Ok(())
}

} // verus!
