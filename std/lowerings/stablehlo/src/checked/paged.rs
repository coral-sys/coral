//! **A port over a pool of pages, read from the contract's plain data** (`check_paged_port`): the
//! keys or the values at the positions that a row's request had before this call, and how many
//! members the operand that begins with them has. It says what `proofs::paged_port` asks of the
//! contract by name: `shows_pool` and `counts_own_rows`.
//!
//! The view's points are `[row, member, number, request, entry, place]`. Its five conditions are
//! that the row is one of the request, that the member's position is an old one, and that entry and
//! place are the position's quotient and rest by the page's length. The pin asks the first two
//! alone. Through a window the first member is the first position that the row sees, and a sixth
//! condition says that the position is listed.
//! Each sum is brought to one form before it is compared ([`terms`]).
use super::asked::{Asked, No};
use super::bytes::named::Lies;
use super::pool::flat::is_param;
#[cfg(verus_keep_ghost)]
use super::pool::flat::{coordinate, is_simple, lemma_param, lemma_simple, param_sum};
use super::ports::has_format;
#[cfg(verus_keep_ghost)]
use super::tables::reads_codecs;
use crate::meaning::readings::is_power_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::readings::CellReading;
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
use crate::proofs::{array_places::ArrayIn, paged_port::*, paged_view::*, table_reads::lemma_made_row};
use coral_plan_schema::data::{AffineWire, LinearWire, PinWire, PortWire, VarWire, ViewWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::KernelContract;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
    lemma_mul_unary_negation,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

pub mod terms;
#[allow(
    clippy::vec_init_then_push,
    reason = "Verus has no vec! literal; the lists of a fact are built by push"
)]
pub(crate) mod window;

use terms::{entry, is_entry, six, terms_of, Six, Terms};
#[cfg(verus_keep_ghost)]
use terms::{is_sum, lemma_six, lemma_stands_at, of_request, reads_entry, stands_at, the_word};

verus! {

/// What a contract names beside the tables of a program where rows see through a window.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WindowSeen {
    /// The first position that each row sees.
    pub low: Lies,
    /// How many pages each request has given back.
    pub first: Lies,
    /// How many positions each request has, those on these pages among them.
    pub whole: Lies,
    /// How many of the positions that a row sees were there before the step, where the port counts
    /// its members by such a word: so it may be a step of more rows than the window.
    pub had: Option<Lies>,
    /// The most positions that a row sees.
    pub size: u64,
}

impl WindowSeen {
    /// The same for what is said of memory.
    pub(crate) open spec fn tables(self) -> PagedWindow {
        PagedWindow {
            low: self.low.array(),
            first: self.first.array(),
            whole: self.whole.array(),
            had: match self.had {
                Some(h) => Some(h.array()),
                None => None,
            },
            size: self.size as int,
        }
    }
}

/// A pool of pages and its tables as the module and the contract have them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PagedSeen {
    /// The pool, `[pages, page, 2, heads, head]` in integers.
    pub pool: Lies,
    /// The format of the numbers whose bits they are; u8 where each byte names a power of two.
    pub format: Element,
    /// The row of the plan's formats by which each byte names a power of two. None where they are
    /// the bits of numbers.
    pub powers: Option<u64>,
    /// The pages of each request, `[requests, listed]`.
    pub table: Lies,
    /// How many positions each request has on the pages that it lists, `[requests]`.
    pub lens: Lies,
    /// The first row of each request, `[requests + 1]`.
    pub starts: Lies,
    /// Which number of the launch says how many rows are live.
    pub rows: u64,
    /// Which one says how many requests are.
    pub served: u64,
    /// Requests that the tables have.
    pub requests: u64,
    /// Pages that the table lists of a request.
    pub listed: u64,
    /// Pages of the pool.
    pub pages: u64,
    /// Positions of a page.
    pub page: u64,
    /// Numbers of a key, and of a value, of all its heads.
    pub dim: u64,
    /// Key heads.
    pub heads: u64,
    /// Numbers of a head.
    pub head: u64,
    /// All numbers of a position; none where they are a key and a value.
    pub line: Option<u64>,
    /// None where each row sees its whole request.
    pub window: Option<WindowSeen>,
}

impl PagedSeen {
    /// The pool has one key head.
    pub(crate) open spec fn one_head(self) -> bool {
        self.heads == 1 && self.head == self.dim
    }

    /// A position has room for this run of its numbers: for a key and a value, or for as many as
    /// its line has.
    pub(crate) open spec fn has_half(self, half: int) -> bool {
        0 <= half && match self.line {
            Some(n) => (half + 1) * self.dim <= n,
            None => half < 2,
        }
    }

    /// All numbers of a position, if a contract can count them.
    fn numbers(&self) -> (r: Option<i64>)
        ensures
            r matches Some(n) ==> n == self.rows(0).line && 0 <= n,
    {
        let all = match self.line {
            Some(n) => n,
            None => self.dim.checked_mul(2)?,
        };
        if all <= i64::MAX as u64 {
            Some(all as i64)
        } else {
            None
        }
    }

    /// The same for what is said of memory: half 0 are the keys, 1 the values, and of a position
    /// with more numbers any run of so many.
    pub(crate) open spec fn rows(self, half: int) -> PoolWithTables {
        PoolWithTables {
            pool: self.pool.array(),
            format: self.format,
            powers: match self.powers {
                Some(n) => Some(n as nat),
                None => None,
            },
            table: self.table.array(),
            lens: self.lens.array(),
            starts: self.starts.array(),
            rows: param_sum(self.rows),
            served: param_sum(self.served),
            requests: self.requests as int,
            listed: self.listed as int,
            pages: self.pages as int,
            page: self.page as int,
            dim: self.dim as nat,
            heads: self.heads as int,
            head: self.head as int,
            half,
            line: match self.line {
                Some(n) => n as int,
                None => 2 * self.dim,
            },
            plain: self.line is Some,
            window: match self.window {
                Some(w) => Some(w.tables()),
                None => None,
            },
        }
    }
}

// ---------------------------------------------------------------- The conditions
/// Nothing of any coordinate and of any word.
pub(crate) open spec fn no_terms() -> Terms {
    let six = Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    Terms { six, lens: 0, first: 0, next: 0, whole: 0, gone: 0, low: 0 }
}

/// The conditions of the view, each as a sum that is not negative: five, and through a window a
/// sixth. The pin asks 0 and 1.
#[verifier::opaque]
pub(crate) open spec fn wanted(k: int, page: i64, window: bool) -> Terms {
    let (less, back) = ((-1) as i64, (-page) as i64);
    let (none, all) = (no_terms().six, no_terms());
    if k == 0 {
        // The row is no earlier than the request's first.
        Terms { six: Six { d0: 1, ..none }, first: less, ..all }
    } else if k == 1 {
        // And before the next request's.
        Terms { six: Six { constant: less, d0: less, ..none }, next: 1, ..all }
    } else if k == 2 {
        // The position is one from before this call.
        let six = Six { constant: less, d1: less, ..none };
        if window {
            Terms { six, first: 1, next: less, whole: 1, low: less, ..all }
        } else {
            Terms { six, lens: 1, first: 1, next: less, ..all }
        }
    } else if k == 3 {
        // It is at that place of that entry's page, or behind it,
        let six = Six { d1: 1, d4: back, d5: less, ..none };
        if window {
            Terms { six, low: 1, gone: back, ..all }
        } else {
            Terms { six, ..all }
        }
    } else if k == 4 {
        // and not behind it.
        let six = Six { d1: less, d4: page, d5: 1, ..none };
        if window {
            Terms { six, low: less, gone: page, ..all }
        } else {
            Terms { six, ..all }
        }
    } else {
        // It is one that the request lists.
        Terms { six: Six { constant: less, d4: back, d5: less, ..none }, lens: 1, ..all }
    }
}

/// [`wanted`], for running code.
fn want(k: u64, page: i64, window: bool) -> (r: Terms)
    requires
        page >= 0,
    ensures
        r == wanted(k as int, page, window),
{
    proof {
        reveal(wanted);
    }
    let none = Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    let all = Terms { six: none, lens: 0, first: 0, next: 0, whole: 0, gone: 0, low: 0 };
    let old = Six { constant: -1, d1: -1, ..none };
    let (behind, ahead) = (
        Six { d1: 1, d4: -page, d5: -1, ..none },
        Six { d1: -1, d4: page, d5: 1, ..none },
    );
    match (k, window) {
        (0, _) => Terms { six: Six { d0: 1, ..none }, first: -1, ..all },
        (1, _) => Terms { six: Six { constant: -1, d0: -1, ..none }, next: 1, ..all },
        (2, false) => Terms { six: old, lens: 1, first: 1, next: -1, ..all },
        (2, true) => Terms { six: old, first: 1, next: -1, whole: 1, low: -1, ..all },
        (3, false) => Terms { six: behind, ..all },
        (3, true) => Terms { six: behind, low: 1, gone: -page, ..all },
        (4, false) => Terms { six: ahead, ..all },
        (4, true) => Terms { six: ahead, low: -1, gone: page, ..all },
        _ => Terms { six: Six { constant: -1, d4: -page, d5: -1, ..none }, lens: 1, ..all },
    }
}

/// How many conditions the view has.
pub(crate) open spec fn conditions(x: PoolWithTables) -> int {
    if x.window is Some {
        6
    } else {
        5
    }
}

/// By how much a point keeps a condition; below 0 it does not.
pub(crate) open spec fn margin(k: int, x: PoolWithTables, m: Mem, args: Args, pt: Point) -> int {
    let (i, r, place) = (pt[0], pt[3], x.page * pt[4] + pt[5]);
    // The member's position, counted from the first listed page on.
    let at = x.low(m, args, i) - x.page * x.gone(m, args, r) + pt[1];
    if k == 0 {
        i - x.first(m, args, r)
    } else if k == 1 {
        x.first(m, args, r + 1) - 1 - i
    } else if k == 2 {
        if x.window is Some {
            x.whole(m, args, r) - x.first(m, args, r + 1) + x.first(m, args, r) - x.low(m, args, i)
                - 1 - pt[1]
        } else {
            x.had(m, args, r) - 1 - pt[1]
        }
    } else if k == 3 {
        at - place
    } else if k == 4 {
        place - at
    } else {
        word_of(x.lens, m, args, r) - 1 - place
    }
}

/// What the words add, each times its factor.
proof fn lemma_words_add(t: Terms, x: PoolWithTables, m: Mem, args: Args, at: (int, int))
    ensures
        is_simple(t.lens as int, the_word(x, 0, m, args, at)) && is_simple(
            t.first as int,
            the_word(x, 1, m, args, at),
        ) && is_simple(t.next as int, the_word(x, 2, m, args, at)),
        is_simple(t.whole as int, the_word(x, 3, m, args, at)) && is_simple(
            t.gone as int,
            the_word(x, 4, m, args, at),
        ) && is_simple(t.low as int, the_word(x, 5, m, args, at)),
        t.of_words(x, m, args, at) == t.lens * the_word(x, 0, m, args, at) + t.first * the_word(
            x,
            1,
            m,
            args,
            at,
        ) + t.next * the_word(x, 2, m, args, at) + t.whole * the_word(x, 3, m, args, at) + t.gone
            * the_word(x, 4, m, args, at) + t.low * the_word(x, 5, m, args, at),
{
    reveal(Terms::of_words);
    lemma_simple(t.lens as int, the_word(x, 0, m, args, at));
    lemma_simple(t.first as int, the_word(x, 1, m, args, at));
    lemma_simple(t.next as int, the_word(x, 2, m, args, at));
    lemma_simple(t.whole as int, the_word(x, 3, m, args, at));
    lemma_simple(t.gone as int, the_word(x, 4, m, args, at));
    lemma_simple(t.low as int, the_word(x, 5, m, args, at));
}

/// Each condition's sum is its margin.
proof fn lemma_wanted(x: PoolWithTables, m: Mem, args: Args, pt: Point, page: i64, k: int)
    requires
        0 <= k < 6 && 0 <= page && page == x.page,
        pt.len() == 4 || pt.len() == 6,
        pt.len() == 4 ==> k < 2,
    ensures
        wanted(k, page, x.window is Some).at(x, m, args, pt) == margin(k, x, m, args, pt),
{
    reveal(wanted);
    let t = wanted(k, page, x.window is Some);
    lemma_six(t.six, pt);
    lemma_words_add(t, x, m, args, (pt[0], pt[3]));
    assert(coordinate(pt, 0) == pt[0] && coordinate(pt, 1) == pt[1] && coordinate(pt, 3) == pt[3]);
    if k >= 3 {
        let (p, gone) = (pt[4], x.gone(m, args, pt[3]));
        assert(coordinate(pt, 4) == p && coordinate(pt, 5) == pt[5]);
        lemma_mul_unary_negation(page as int, p);
        lemma_mul_unary_negation(page as int, gone);
        lemma_simple(page as int, gone);
    }
}

/// The first `n` conditions hold where their margins are not negative.
proof fn lemma_margins(x: PoolWithTables, m: Mem, args: Args, pt: Point, page: i64, n: int)
    requires
        0 <= n <= 6 && 0 <= page && page == x.page,
        pt.len() == 6 || (pt.len() == 4 && n == 2),
    ensures
        (forall|k: int|
            0 <= k < n ==> (#[trigger] wanted(k, page, x.window is Some)).at(x, m, args, pt) >= 0)
            <==> (forall|k: int| 0 <= k < n ==> #[trigger] margin(k, x, m, args, pt) >= 0),
{
    let window = x.window is Some;
    if forall|k: int| 0 <= k < n ==> (#[trigger] wanted(k, page, window)).at(x, m, args, pt) >= 0 {
        assert forall|k: int| 0 <= k < n implies #[trigger] margin(k, x, m, args, pt) >= 0 by {
            lemma_wanted(x, m, args, pt, page, k);
            assert(wanted(k, page, window).at(x, m, args, pt) >= 0);
        }
    }
    if forall|k: int| 0 <= k < n ==> #[trigger] margin(k, x, m, args, pt) >= 0 {
        assert forall|k: int| 0 <= k < n implies (#[trigger] wanted(k, page, window)).at(
            x,
            m,
            args,
            pt,
        ) >= 0 by {
            lemma_wanted(x, m, args, pt, page, k);
            assert(margin(k, x, m, args, pt) >= 0);
        }
    }
}

/// A row's request lists what is left of its whole length, and the row sees from its window on.
proof fn lemma_window_row(x: PoolWithTables, m: Mem, args: Args, i: int, r: int)
    requires
        x.sound(m, args) && x.names(args, i, r) && between(x, m, args, i, r),
        x.window is Some,
    ensures
        ({
            let gone = x.page * x.gone(m, args, r);
            &&& word_of(x.lens, m, args, r) == x.whole(m, args, r) - gone
            &&& x.low(m, args, i) - gone == x.sees(m, args, i, r)
            &&& x.window->0.had is None ==> x.sees(m, args, i, r) <= x.had(m, args, r)
        }),
{
    reveal(PoolWithTables::sound);
    reveal(PoolWithTables::window_sound);
    assert(x.is_row(m, args, i, r));
}

/// All margins together.
proof fn lemma_together(x: PoolWithTables, m: Mem, args: Args, pt: Point)
    requires
        x.sound(m, args) && x.names(args, pt[0], pt[3]),
    ensures
        (forall|k: int| 0 <= k < conditions(x) ==> #[trigger] margin(k, x, m, args, pt) >= 0)
            <==> at_old_row(x, m, args, pt),
{
    if x.window is None {
        lemma_simple(x.page, 0);
    } else if between(x, m, args, pt[0], pt[3]) {
        lemma_window_row(x, m, args, pt[0], pt[3]);
    }
    if forall|k: int| 0 <= k < conditions(x) ==> #[trigger] margin(k, x, m, args, pt) >= 0 {
        assert(margin(0, x, m, args, pt) >= 0 && margin(1, x, m, args, pt) >= 0);
        assert(margin(2, x, m, args, pt) >= 0 && margin(3, x, m, args, pt) >= 0);
        assert(margin(4, x, m, args, pt) >= 0);
    }
}

/// Which of the conditions each sum is.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn kinds_of(gs: &Vec<AffineWire>, s: &PagedSeen, rank: u64, Ghost(h): Ghost<int>) -> (r: Option<
    Vec<u64>,
>)
    requires
        4 <= rank <= 6 && s.page <= i64::MAX,
    ensures
        r matches Some(ks) ==> ks@.len() == gs@.len() && forall|g: int|
            0 <= g < gs@.len() ==> (#[trigger] ks@[g]) < 6 && is_sum(
                read_affine(gs@[g]),
                wanted(ks@[g] as int, s.page as i64, s.window is Some),
                s.rows(h),
                rank as int,
            ),
{
    let (page, window) = (s.page as i64, s.window.is_some());
    let mut ks: Vec<u64> = Vec::new();
    let mut i = 0;
    while i < gs.len()
        invariant
            i <= gs.len() && ks@.len() == i,
            4 <= rank <= 6 && s.page <= i64::MAX && page == s.page as i64,
            window == (s.window is Some),
            forall|g: int|
                0 <= g < i ==> (#[trigger] ks@[g]) < 6 && is_sum(
                    read_affine(gs@[g]),
                    wanted(ks@[g] as int, page, window),
                    s.rows(h),
                    rank as int,
                ),
        decreases gs.len() - i,
    {
        let t = terms_of(&gs[i], s, rank, Ghost(h))?;
        let mut k = 0;
        while k < 6 && !t.same(&want(k, page, window))
            invariant
                k <= 6 && page >= 0,
            decreases 6 - k,
        {
            k += 1;
        }
        if k == 6 || !t.same(&want(k, page, window)) {
            return None;
        }
        ks.push(k);
        i += 1;
    }
    Some(ks)
}

/// The conditions are the first `n`, all of them and no other.
#[allow(clippy::ptr_arg, reason = "the loops read its length and its elements")]
fn are_first(ks: &Vec<u64>, n: u64) -> (r: bool)
    ensures
        r ==> forall|g: int| 0 <= g < ks@.len() ==> #[trigger] ks@[g] < n,
        r ==> forall|k: int| 0 <= k < n ==> #[trigger] has_kind(ks@, k),
{
    let mut i = 0;
    while i < ks.len()
        invariant
            i <= ks.len(),
            forall|g: int| 0 <= g < i ==> #[trigger] ks@[g] < n,
        decreases ks.len() - i,
    {
        if ks[i] >= n {
            return false;
        }
        i += 1;
    }
    let mut k = 0;
    while k < n
        invariant
            k <= n,
            forall|j: int| 0 <= j < k ==> #[trigger] has_kind(ks@, j),
        decreases n - k,
    {
        let mut g = 0;
        while g < ks.len() && ks[g] != k
            invariant
                g <= ks.len(),
            decreases ks.len() - g,
        {
            g += 1;
        }
        if g == ks.len() {
            return false;
        }
        assert(ks@[g as int] == k);
        assert(has_kind(ks@, k as int));
        k += 1;
    }
    true
}

/// One of them is condition `k`.
pub(crate) open spec fn has_kind(ks: Seq<u64>, k: int) -> bool {
    exists|g: int| 0 <= g < ks.len() && #[trigger] ks[g] == k
}

/// **All conditions hold where the first `n` of [`wanted`] do.**
proof fn lemma_all_hold(
    gs: Seq<AffineWire>,
    ks: Seq<u64>,
    n: int,
    page: i64,
    x: PoolWithTables,
    (m, args, pt): (Mem, Args, Point),
)
    requires
        of_request(x, m, args, pt, pt.len() as int),
        ks.len() == gs.len() && 0 <= n <= 6,
        forall|g: int|
            0 <= g < gs.len() ==> (#[trigger] ks[g]) < n && is_sum(
                read_affine(gs[g]),
                wanted(ks[g] as int, page, x.window is Some),
                x,
                pt.len() as int,
            ),
        forall|k: int| 0 <= k < n ==> #[trigger] has_kind(ks, k),
    ensures
        guards_hold(m, args, pt, read_affines(gs)) <==> forall|k: int|
            0 <= k < n ==> (#[trigger] wanted(k, page, x.window is Some)).at(x, m, args, pt) >= 0,
{
    let all = read_affines(gs);
    assert(all.len() == gs.len());
    assert forall|g: int| 0 <= g < gs.len() implies eval_affine(m, args, pt, #[trigger] all[g])
        == Some(wanted(ks[g] as int, page, x.window is Some).at(x, m, args, pt)) by {
        assert(all[g] == read_affine(gs[g]) && ks[g] < n);
        reveal(is_sum);
    }
    if guards_hold(m, args, pt, all) {
        assert forall|k: int| 0 <= k < n implies (#[trigger] wanted(k, page, x.window is Some)).at(
            x,
            m,
            args,
            pt,
        ) >= 0 by {
            assert(has_kind(ks, k));
            let g = choose|g: int| 0 <= g < ks.len() && #[trigger] ks[g] == k;
            assert(eval_affine(m, args, pt, all[g]) == Some(
                wanted(ks[g] as int, page, x.window is Some).at(x, m, args, pt),
            ));
        }
    }
    if forall|k: int|
        0 <= k < n ==> (#[trigger] wanted(k, page, x.window is Some)).at(x, m, args, pt) >= 0 {
        assert forall|g: int| 0 <= g < all.len() implies match #[trigger] eval_affine(
            m,
            args,
            pt,
            all[g],
        ) {
            Some(v) => v >= 0,
            None => false,
        } by {
            assert(ks[g] < n);
            assert(wanted(ks[g] as int, page, x.window is Some).at(x, m, args, pt) >= 0);
        }
    }
}

// ---------------------------------------------------------------- The place in the pool
/// The byte of a number, term by term: `first` is the pool's first byte, `w` a number's width, and
/// number `e` of half `half` stands at position `q` of page `p`.
pub(crate) proof fn lemma_place_terms(
    (first, w, dim, line, page): (int, int, int, int, int),
    (half, p, q, e): (int, int, int, int),
)
    ensures
        first + ((p * page + q) * line + half * dim + e) * w == first + half * (dim * w) + w * e + (
        line * w) * q + (page * (line * w)) * p,
{
    let (all, wide) = (p * page + q, line * w);
    lemma_mul_is_distributive_add_other_way(w, all * line + half * dim, e);
    lemma_mul_is_distributive_add_other_way(w, all * line, half * dim);
    lemma_mul_is_associative(all, line, w);
    lemma_mul_is_associative(half, dim, w);
    lemma_mul_is_distributive_add_other_way(wide, p * page, q);
    lemma_mul_is_associative(p, page, wide);
    lemma_mul_is_commutative(p, page * wide);
    lemma_mul_is_commutative(q, wide);
    lemma_mul_is_commutative(e, w);
}

/// **The sum is the byte of a number of the pool**, at each number's point.
pub(crate) open spec fn is_place(a: Affine, x: PoolWithTables) -> bool {
    forall|m: Mem, args: Args, i: int, r: int, at: (int, int), e: int|
        x.sound(m, args) && 0 <= r < x.requests && 0 <= at.1 < x.listed * x.page
            ==> #[trigger] eval_affine(m, args, paged_point(x, i, r, at, e), a) == Some(
            x.pool.start + x.number(m, args, r, at.1, e) * width(x.format),
        )
}

/// The factors of a number's byte, but for the page's word.
spec fn is_number_sum(f: Six, x: PoolWithTables) -> bool {
    let w = width(x.format) as int;
    &&& f.constant == x.pool.start + x.half * (x.dim * w)
    &&& f.d0 == 0 && f.d1 == 0 && f.d2 == w && f.d3 == 0 && f.d4 == 0 && f.d5 == x.line * w
}

/// The factors of the entry of the page table that names the page.
spec fn is_page_entry(i: Six, x: PoolWithTables) -> bool {
    &&& i.constant == 0 && i.d0 == 0 && i.d1 == 0 && i.d2 == 0
    &&& i.d3 == x.listed && i.d4 == 1 && i.d5 == 0
}

/// What the factors of a number's byte give at its point.
proof fn lemma_number_sum(f: Six, x: PoolWithTables, pt: Point)
    requires
        is_number_sum(f, x) && pt.len() == 6,
    ensures
        f.at(pt) == x.pool.start + x.half * (x.dim * width(x.format)) + width(x.format) * pt[2] + (
        x.line * width(x.format)) * pt[5],
{
    lemma_six(f, pt);
    assert(coordinate(pt, 2) == pt[2] && coordinate(pt, 5) == pt[5]);
}

/// And those of the page table's entry.
proof fn lemma_page_entry(i: Six, x: PoolWithTables, pt: Point)
    requires
        is_page_entry(i, x) && pt.len() == 6,
    ensures
        i.at(pt) == pt[3] * x.listed + pt[4],
{
    lemma_six(i, pt);
    assert(coordinate(pt, 3) == pt[3] && coordinate(pt, 4) == pt[4]);
    lemma_mul_is_commutative(pt[3], x.listed);
}

/// What the one word of the term adds: the page that holds position `j` of request `r`, times the
/// bytes of a page.
proof fn lemma_page_word(
    a: Affine,
    x: PoolWithTables,
    i: Six,
    m: Mem,
    args: Args,
    (pt, r, j): (Point, int, int),
)
    requires
        x.sound(m, args) && 0 <= r < x.requests && 0 <= j < x.listed * x.page && 0 < x.page,
        pt.len() == 6 && pt[3] == r && pt[4] == j / x.page,
        is_page_entry(i, x) && a.words.len() == 1 && reads_entry(x.table, a.words[0].1, i, 6),
    ensures
        sum_words(m, args, pt, a.words, 1) == Some(a.words[0].0 * x.page_at(m, args, r, j)),
{
    lemma_page_listed(x, x.listed * x.page, j);
    lemma_page_entry(i, x, pt);
    lemma_entry_there(x, m, args, r, j / x.page);
    assert(word_value(m, args, pt, a.words[0].1) == Some(x.page_at(m, args, r, j))) by {
        reveal(reads_entry);
    }
    reveal_with_fuel(sum_words, 2);
}

/// The sum at the point of one number.
proof fn lemma_at_number(
    a: Affine,
    x: PoolWithTables,
    f: Six,
    i: Six,
    m: Mem,
    args: Args,
    at: (int, int, (int, int), int),
)
    requires
        x.sound(m, args) && 0 <= at.1 < x.requests && 0 <= at.2.1 < x.listed * x.page && 0 < x.page,
        is_number_sum(f, x) && is_page_entry(i, x),
        a.words.len() == 1 && a.words[0].0 == x.page * (x.line * width(x.format)),
        reads_entry(x.table, a.words[0].1, i, 6),
        eval_linear(args, paged_point(x, at.0, at.1, at.2, at.3), a.linear) == Some(
            f.at(paged_point(x, at.0, at.1, at.2, at.3)),
        ),
    ensures
        eval_affine(m, args, paged_point(x, at.0, at.1, at.2, at.3), a) == Some(
            x.pool.start + x.number(m, args, at.1, at.2.1, at.3) * width(x.format),
        ),
{
    let (k, r, (_, j), e) = at;
    let pt = paged_point(x, k, r, at.2, e);
    let (w, page) = (width(x.format) as int, x.page_at(m, args, r, j));
    lemma_page_listed(x, x.listed * x.page, j);
    assert(pt.len() == 6 && pt[2] == e && pt[3] == r && pt[4] == j / x.page && pt[5] == j % x.page);
    lemma_number_sum(f, x, pt);
    lemma_page_word(a, x, i, m, args, (pt, r, j));
    lemma_place_terms(
        (x.pool.start, w, x.dim as int, x.line, x.page),
        (x.half, page, j % x.page, e),
    );
}

/// The cell's place: the half's first byte, the number's, the place's and the page's, and the page
/// is the word that the request's list has at the entry.
fn has_place(a: &AffineWire, s: &PagedSeen, half: u64) -> (r: bool)
    requires
        0 < s.page,
    ensures
        r ==> is_place(read_affine(*a), s.rows(half as int)),
{
    if a.words.len() != 1 || s.dim > i64::MAX as u64 || s.page > i64::MAX as u64 || s.listed
        > i64::MAX as u64 || half > i64::MAX as u64 {
        return false;
    }
    let (Some(f), Some(i)) = (six(&a.linear, 6), entry(&s.table, &a.words[0].1, 6)) else {
        return false;
    };
    let wide = bytes(s.format) as i64;
    let Some(one) = (s.dim as i64).checked_mul(wide) else {
        return false;
    };
    let Some(numbers) = s.numbers() else {
        return false;
    };
    let Some(line) = numbers.checked_mul(wide) else {
        return false;
    };
    let Some(all) = (s.page as i64).checked_mul(line) else {
        return false;
    };
    let Some(own) = (half as i64).checked_mul(one) else {
        return false;
    };
    let Some(first) = s.pool.first.checked_add(own) else {
        return false;
    };
    let listed = s.listed as i64;
    let right = f.same(&Six { constant: first, d0: 0, d1: 0, d2: wide, d3: 0, d4: 0, d5: line })
        && i.same(&Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: listed, d4: 1, d5: 0 })
        && a.words[0].0 == all;
    if !right {
        return false;
    }
    proof {
        let x = s.rows(half as int);
        let (n, w) = (a.words@[0].0, a.words@[0].1);
        lemma_mul_is_commutative(s.dim as int, width(x.format) as int);
        lemma_mul_is_commutative(x.line, width(x.format) as int);
        assert(is_number_sum(f, x) && is_page_entry(i, x) && n == x.page * (x.line * width(
            x.format,
        )));
        assert forall|m: Mem, args: Args, k: int, r: int, j: (int, int), e: int|
            x.sound(m, args) && 0 <= r < x.requests && 0 <= j.1 < x.listed
                * x.page implies #[trigger] eval_affine(
            m,
            args,
            paged_point(x, k, r, j, e),
            read_affine(*a),
        ) == Some(x.pool.start + x.number(m, args, r, j.1, e) * width(x.format)) by {
            let pt = paged_point(x, k, r, j, e);
            assert(eval_linear(args, pt, read_affine(*a).linear) == Some(f.at(pt)));
            assert(read_affine(*a).words[0] == (n as int, read_word(w)));
            lemma_at_number(read_affine(*a), x, f, i, m, args, (k, r, j, e));
        }
    }
    true
}

/// Whole tables have each entry of a request's list.
proof fn lemma_entry_there(x: PoolWithTables, m: Mem, args: Args, r: int, p: int)
    requires
        x.sound(m, args) && 0 <= r < x.requests && 0 <= p < x.listed,
    ensures
        args.base.contains_key(x.table.buffer),
        crate::meaning::border::element_bytes(
            m,
            x.table.begins(args),
            x.table.element,
            r * x.listed + p,
        ) is Some,
{
    assert(0 <= r * x.listed + p < x.requests * x.listed) by {
        vstd::arithmetic::mul::lemma_mul_nonnegative(r, x.listed);
        vstd::arithmetic::mul::lemma_mul_inequality(r + 1, x.requests, x.listed);
        lemma_mul_is_distributive_add_other_way(x.listed, r, 1);
    }
    reveal(PoolWithTables::sound);
}

// ---------------------------------------------------------------- The view and the pin
/// Whether the view's codec reads the pool's numbers: by their format, or as powers of two.
fn has_reading(asked: Asked<'_>, view: &ViewWire, s: &PagedSeen, Ghost(h): Ghost<int>) -> (r: bool)
    ensures
        r ==> forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) ==> read_view(*view).codec == s.rows(h).codec(rd)
                && s.rows(h).reads_right(rd),
{
    let Some(n) = s.powers else {
        return has_format(asked, view, s.format);
    };
    if n != view.codec || n >= asked.codecs.len() as u64 || !is_power_format(
        &asked.codecs[n as usize],
    ) {
        return false;
    }
    proof {
        assert forall|rd: ByteReading| #[trigger] reads_codecs(rd, asked.codecs@) implies read_view(
            *view,
        ).codec == s.rows(h).codec(rd) && s.rows(h).reads_right(rd) by {
            lemma_made_row(rd, asked.codecs@, n as int, CellReading::Power);
            reveal(read_view);
        }
    }
    true
}

/// The view is that of the old positions of a row's request (`pool_view`).
fn check_view(asked: Asked<'_>, port: &PortWire, s: &PagedSeen, half: u64) -> (r: Result<(), No>)
    requires
        0 < s.page <= i64::MAX,
    ensures
        r is Ok ==> forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) ==> pool_view(
                read_port(*port),
                rd,
                s.rows(half as int),
            ),
        r is Ok ==> (s.window matches Some(w) ==> 0 < w.size),
{
    let v = &port.view;
    if !port.zero.is_empty() {
        return Err("a port over a pool of pages with numbers that are 0");
    }
    if v.rank != 6 || v.bounds.len() != 6 || v.cells.len() != 1 {
        return Err("a port over a pool of pages with a view of another form");
    }
    let c = &v.cells[0];
    if c.buffer.0 != s.pool.buffer.0 {
        return Err("a port that reads another pool");
    }
    if c.width != bytes(s.format) || !has_reading(asked, v, s, Ghost(half as int)) || !is_always(
        &v.lane,
        0,
    ) {
        return Err("a port over a pool of pages with numbers of another format");
    }
    let (Some(rows), Some(served)) = (is_param(&v.bounds[0]), is_param(&v.bounds[3])) else {
        return Err("a port over a pool of pages with other rows or requests");
    };
    if rows != s.rows || served != s.served {
        return Err("a port over a pool of pages with other rows or requests");
    }
    if s.listed > i64::MAX as u64 || s.dim > i64::MAX as u64 {
        return Err("a pool of pages with larger sizes than a contract's numbers");
    }
    let Some(long) = (s.listed as i64).checked_mul(s.page as i64) else {
        return Err("a pool of pages with larger sizes than a contract's numbers");
    };
    let mut most = long;
    if let Some(w) = &s.window {
        if w.size == 0 || w.size > i64::MAX as u64 {
            return Err("a window of a size that no contract has");
        }
        most = w.size as i64;
    }
    if !is_always(&v.bounds[1], most) || !is_always(&v.bounds[2], s.dim as i64) || !is_always(
        &v.bounds[4],
        s.listed as i64,
    ) || !is_always(&v.bounds[5], s.page as i64) {
        return Err("a port over a pool of pages with other sizes");
    }
    if !has_place(&c.offset, s, half) {
        return Err("a port whose numbers stand elsewhere in the pool");
    }
    let Some(ks) = kinds_of(&v.guards, s, 6, Ghost(half as int)) else {
        return Err("a port over a pool of pages with a condition that is none of the five");
    };
    let all = if s.window.is_some() {
        6
    } else {
        5
    };
    if !are_first(&ks, all) {
        return Err("a port over a pool of pages without one of the five conditions");
    }
    proof {
        let (x, w) = (s.rows(half as int), read_view(*v));
        let page = s.page as i64;
        lemma_view_parts(*v);
        assert(w.guards == read_affines(v.guards@)) by {
            reveal(read_view);
        }
        assert forall|args: Args, pt: Point|
            (#[trigger] eval_linear(args, pt, w.bounds[0])) == eval_linear(
                args,
                Seq::empty(),
                x.rows,
            ) by {
            lemma_param(s.rows, args, pt);
            lemma_param(s.rows, args, Seq::empty());
        }
        assert forall|args: Args, pt: Point|
            (#[trigger] eval_linear(args, pt, w.bounds[3])) == eval_linear(
                args,
                Seq::empty(),
                x.served,
            ) by {
            lemma_param(s.served, args, pt);
            lemma_param(s.served, args, Seq::empty());
        }
        assert forall|m: Mem, args: Args, pt: Point|
            x.sound(m, args) && pt.len() == 6 && x.names(args, pt[0], pt[3]) implies (
        #[trigger] guards_hold(m, args, pt, w.guards) <==> at_old_row(x, m, args, pt)) by {
            lemma_view_holds(v.guards@, ks@, page, x, m, args, pt);
        }
        assert forall|rd: ByteReading| #[trigger] reads_codecs(rd, asked.codecs@) implies pool_view(
            read_port(*port),
            rd,
            x,
        ) by {
            reveal(read_port);
            assert(read_port(*port).zero.len() == 0 && read_port(*port).view == w);
            reveal(pool_view);
        }
    }
    Ok(())
}

/// The conditions at a point of the view.
proof fn lemma_view_holds(
    gs: Seq<AffineWire>,
    ks: Seq<u64>,
    page: i64,
    x: PoolWithTables,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        x.sound(m, args) && pt.len() == 6 && x.names(args, pt[0], pt[3]) && 0 <= page && page
            == x.page,
        ks.len() == gs.len(),
        forall|g: int|
            0 <= g < gs.len() ==> (#[trigger] ks[g]) < conditions(x) && is_sum(
                read_affine(gs[g]),
                wanted(ks[g] as int, page, x.window is Some),
                x,
                6,
            ),
        forall|k: int| 0 <= k < conditions(x) ==> #[trigger] has_kind(ks, k),
    ensures
        guards_hold(m, args, pt, read_affines(gs)) <==> at_old_row(x, m, args, pt),
{
    lemma_all_hold(gs, ks, conditions(x), page, x, (m, args, pt));
    lemma_margins(x, m, args, pt, page, conditions(x));
    lemma_together(x, m, args, pt);
}

/// The port's pin is the row's request (`pins_request`).
fn check_pin(pin: &PinWire, s: &PagedSeen, Ghost(h): Ghost<int>) -> (r: Result<(), No>)
    requires
        0 < s.page <= i64::MAX,
    ensures
        r is Ok ==> pins_request(read_pin(Some(*pin)), s.rows(h)),
{
    match is_param(&pin.count) {
        Some(p) if p == s.served => {},
        _ => return Err("a pin over other requests than the live ones"),
    }
    let Some(ks) = kinds_of(&pin.guards, s, 4, Ghost(h)) else {
        return Err("a pin with a condition that is none of a row's request");
    };
    if !are_first(&ks, 2) {
        return Err("a pin that does not ask that the row is one of the request");
    }
    proof {
        let (x, page) = (s.rows(h), s.page as i64);
        let p = Pin { guards: read_affines(pin.guards@), count: read_linear(pin.count) };
        lemma_pinned(p);
        assert(read_pin(Some(*pin)).get() == Some(p));
        assert forall|m: Mem, args: Args, i: int, r: int|
            x.sound(m, args) && x.names(args, i, r) implies (#[trigger] pin_hit(m, args, p, i, r)
            <==> between(x, m, args, i, r)) by {
            let pt = pin_point(i, 0, r);
            assert(pt.len() == 4 && pt[0] == i && pt[3] == r);
            lemma_all_hold(pin.guards@, ks@, 2, page, x, (m, args, pt));
            lemma_margins(x, m, args, pt, page, 2);
            assert((forall|k: int| 0 <= k < 2 ==> #[trigger] margin(k, x, m, args, pt) >= 0)
                <==> between(x, m, args, i, r)) by {
                assert(margin(0, x, m, args, pt) >= 0 && margin(1, x, m, args, pt) >= 0
                    <==> between(x, m, args, i, r));
            }
        }
        reveal(pins_request);
    }
    Ok(())
}

// ---------------------------------------------------------------- The two counts
/// The sum names the row and the pinned request alone.
pub(crate) fn names_row_alone(l: &LinearWire) -> (r: bool)
    ensures
        r ==> linear_pinned(read_linear(*l), 1),
{
    if !l.stride_terms.is_empty() {
        return false;
    }
    let mut i = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms.len(),
            forall|t: int|
                0 <= t < i ==> match (#[trigger] l.terms@[t]).1 {
                    VarWire::Dim(d) => d < 1 || d == 3,
                    _ => true,
                },
        decreases l.terms.len() - i,
    {
        if let VarWire::Dim(d) = &l.terms[i].1 {
            if *d != 0 && *d != 3 {
                return false;
            }
        }
        i += 1;
    }
    proof {
        let ts = read_linear(*l).terms;
        assert forall|t: int| 0 <= t < ts.len() implies match (#[trigger] ts[t]).1 {
            Var::Dim(d) => d.0 < 1 || d.0 == pin_dim(),
            _ => true,
        } by {
            assert(ts[t] == (l.terms@[t].0 as int, read_var(l.terms@[t].1)));
        }
    }
    true
}

/// The sum and the places of its words name the row and the pinned request alone.
pub(crate) fn names_pinned_alone(a: &AffineWire) -> (r: bool)
    ensures
        r ==> affine_pinned(read_affine(*a), 1),
{
    if !names_row_alone(&a.linear) {
        return false;
    }
    let mut i = 0;
    while i < a.words.len()
        invariant
            i <= a.words.len(),
            forall|t: int|
                0 <= t < i ==> linear_pinned(read_linear((#[trigger] a.words@[t]).1.index), 1),
        decreases a.words.len() - i,
    {
        if !names_row_alone(&a.words[i].1.index) {
            return false;
        }
        i += 1;
    }
    proof {
        let ws = read_affine(*a).words;
        assert forall|t: int| 0 <= t < ws.len() implies linear_pinned(
            (#[trigger] ws[t]).1.index,
            1,
        ) by {
            assert(ws[t] == (a.words@[t].0 as int, read_word(a.words@[t].1)));
        }
    }
    true
}

/// The sum is these terms of a row and its request, and names nothing else.
fn is_count(a: &AffineWire, t: Terms, s: &PagedSeen, Ghost(h): Ghost<int>) -> (r: bool)
    ensures
        r ==> affine_pinned(read_affine(*a), 1) && is_sum(read_affine(*a), t, s.rows(h), 4),
{
    match terms_of(a, s, 4, Ghost(h)) {
        Some(own) => if !own.same(&t) {
            return false;
        },
        None => return false,
    }
    names_pinned_alone(a)
}

/// The members: the old positions that the row sees, where no window begins behind them.
pub(crate) open spec fn members_wanted(window: bool) -> Terms {
    let less = (-1) as i64;
    if window {
        Terms { whole: 1, first: 1, next: less, low: less, ..no_terms() }
    } else {
        Terms { lens: 1, first: 1, next: less, ..no_terms() }
    }
}

/// The operand's count: the row's position and one, less those that it does not see. The request's
/// first row falls out of it.
pub(crate) open spec fn count_wanted(window: bool) -> Terms {
    let (less, all) = ((-1) as i64, no_terms());
    let six = Six { constant: 1, d0: 1, ..all.six };
    if window {
        Terms { six, whole: 1, next: less, low: less, ..all }
    } else {
        Terms { six, lens: 1, next: less, ..all }
    }
}

/// The two, for running code.
fn counts_wanted(window: bool) -> (r: (Terms, Terms))
    ensures
        r == (members_wanted(window), count_wanted(window)),
{
    let none = Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    let all = Terms { six: none, lens: 0, first: 0, next: -1, whole: 0, gone: 0, low: 0 };
    let six = Six { constant: 1, d0: 1, ..none };
    if window {
        let own = Terms { whole: 1, low: -1, ..all };
        (Terms { first: 1, ..own }, Terms { six, ..own })
    } else {
        let own = Terms { lens: 1, ..all };
        (Terms { first: 1, ..own }, Terms { six, ..own })
    }
}

/// The port's members are counted by the host's word for the row.
pub(crate) fn counts_by_word(a: &AffineWire, had: &Lies) -> (r: bool)
    ensures
        r ==> affine_pinned(read_affine(*a), 1) && says_had(read_affine(*a), had.array()),
{
    if a.words.len() != 1 || a.words[0].0 != 1 || !is_always(&a.linear, 0) || !names_row_alone(
        &a.linear,
    ) || !names_row_alone(&a.words[0].1.index) || !is_entry(had, &a.words[0].1, (0, 0), 4) {
        return false;
    }
    proof {
        let w = read_affine(*a);
        assert(w.words[0] == (1int, read_word(a.words@[0].1)));
        assert forall|t: int| 0 <= t < w.words.len() implies linear_pinned(
            (#[trigger] w.words[t]).1.index,
            1,
        ) by {}
        reveal(says_had);
    }
    true
}

/// The sum is one word of the table, the row's.
#[verifier::opaque]
pub(crate) open spec fn says_had(a: Affine, had: ArrayIn) -> bool {
    &&& a.words.len() == 1 && a.words[0].0 == 1 && stands_at(had, a.words[0].1, (0, 0), 4)
    &&& forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, a.linear) == Some(0int)
}

/// The host's word of a row, in whole tables, is how many old positions the row sees.
proof fn lemma_had_word(x: PoolWithTables, had: ArrayIn, m: Mem, args: Args, (i, r): (int, int))
    requires
        x.window matches Some(w) && w.had == Some(had),
        x.sound(m, args) && x.is_row(m, args, i, r),
    ensures
        args.base.contains_key(had.buffer),
        element_bytes(m, had.begins(args), had.element, i) is Some,
        word_of(had, m, args, i) == x.had(m, args, r) - x.from(m, args, i, r),
{
    assert(args.base.contains_key(had.buffer) && x.had_told(had, m, args)) by {
        reveal(PoolWithTables::sound);
        reveal(PoolWithTables::window_sound);
    }
    assert(x.is_live(args, i, r));
    reveal(PoolWithTables::had_told);
}

/// The sum is that word.
pub(crate) proof fn lemma_says_had(a: Affine, had: ArrayIn, m: Mem, args: Args, pt: Point)
    requires
        says_had(a, had) && pt.len() == 4 && args.base.contains_key(had.buffer),
        element_bytes(m, had.begins(args), had.element, pt[0]) is Some,
    ensures
        eval_affine(m, args, pt, a) == Some(word_of(had, m, args, pt[0])),
{
    hide(eval_linear);
    reveal(says_had);
    assert(pt[0] + 0 == pt[0]);
    lemma_stands_at(had, a.words[0].1, (0, 0), 4, (m, args, pt));
    assert(eval_linear(args, pt, a.linear) == Some(0int));
    assert(sum_words(m, args, pt, a.words, 1) == Some(word_of(had, m, args, pt[0]))) by {
        reveal_with_fuel(sum_words, 2);
    }
}

/// By that word the members are the old positions that the row sees.
proof fn lemma_had_members(a: Affine, x: PoolWithTables, had: ArrayIn)
    requires
        affine_pinned(a, 1) && says_had(a, had),
        x.window matches Some(w) && w.had == Some(had),
    ensures
        count_term(a, x, old_positions(x)),
{
    hide(eval_affine);
    hide(affine_pinned);
    assert forall|m: Mem, args: Args, i: int, r: int|
        x.sound(m, args) && x.is_row(m, args, i, r) implies #[trigger] eval_affine(
        m,
        args,
        pin_point(i, 0, r),
        a,
    ) == Some(old_positions(x)(m, args, i, r)) by {
        let pt = pin_point(i, 0, r);
        assert(pt.len() == 4 && pt[0] == i);
        lemma_had_word(x, had, m, args, (i, r));
        lemma_says_had(a, had, m, args, pt);
    }
    reveal(count_term);
}

/// What the two counts are for a row and its request.
proof fn lemma_counts_at(x: PoolWithTables, m: Mem, args: Args, pt: Point)
    requires
        pt.len() == 4 && x.sound(m, args) && x.is_row(m, args, pt[0], pt[3]),
    ensures
        (x.window matches Some(w) ==> w.had is None) ==> members_wanted(x.window is Some).at(
            x,
            m,
            args,
            pt,
        ) == old_positions(x)(m, args, pt[0], pt[3]),
        count_wanted(x.window is Some).at(x, m, args, pt) == own_position_and_one(x)(
            m,
            args,
            pt[0],
            pt[3],
        ),
{
    let (members, count) = (members_wanted(x.window is Some), count_wanted(x.window is Some));
    lemma_six(members.six, pt);
    lemma_six(count.six, pt);
    lemma_words_add(members, x, m, args, (pt[0], pt[3]));
    lemma_words_add(count, x, m, args, (pt[0], pt[3]));
    assert(coordinate(pt, 0) == pt[0]);
    if x.window is Some {
        lemma_window_row(x, m, args, pt[0], pt[3]);
    }
}

/// The members' terms are the first of the two counts.
proof fn lemma_members(a: Affine, x: PoolWithTables)
    requires
        affine_pinned(a, 1) && is_sum(a, members_wanted(x.window is Some), x, 4),
        x.window matches Some(w) ==> w.had is None,
    ensures
        count_term(a, x, old_positions(x)),
{
    assert forall|m: Mem, args: Args, i: int, r: int|
        x.sound(m, args) && x.is_row(m, args, i, r) implies #[trigger] eval_affine(
        m,
        args,
        pin_point(i, 0, r),
        a,
    ) == Some(old_positions(x)(m, args, i, r)) by {
        let pt = pin_point(i, 0, r);
        assert(pt.len() == 4 && pt[0] == i && pt[3] == r);
        lemma_counts_at(x, m, args, pt);
        reveal(is_sum);
    }
    reveal(count_term);
}

/// And those of the operand's count the second.
proof fn lemma_count(a: Affine, x: PoolWithTables)
    requires
        affine_pinned(a, 1) && is_sum(a, count_wanted(x.window is Some), x, 4),
    ensures
        count_term(a, x, own_position_and_one(x)),
{
    assert forall|m: Mem, args: Args, i: int, r: int|
        x.sound(m, args) && x.is_row(m, args, i, r) implies #[trigger] eval_affine(
        m,
        args,
        pin_point(i, 0, r),
        a,
    ) == Some(own_position_and_one(x)(m, args, i, r)) by {
        let pt = pin_point(i, 0, r);
        assert(pt.len() == 4 && pt[0] == i && pt[3] == r);
        lemma_counts_at(x, m, args, pt);
        reveal(is_sum);
    }
    reveal(count_term);
}

// ---------------------------------------------------------------- The port
/// **The port reads the old rows of the pool's half, and the operand's count is theirs and the
/// request's rows up to this one.**
///
/// # Errors
/// The part of the port or of the count that is of another form, by its name.
pub(crate) fn check_paged_port(
    asked: Asked<'_>,
    port: &PortWire,
    count: &AffineWire,
    s: &PagedSeen,
    half: u64,
) -> (r: Result<(), No>)
    ensures
        r is Ok ==> forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) ==> shows_pool(
                read_port(*port),
                rd,
                s.rows(half as int),
            ) && pool_view(read_port(*port), rd, s.rows(half as int)),
        r is Ok ==> forall|k: KernelContract, p: nat|
            p < k.inputs.len() && #[trigger] k.inputs[p as int] == read_port(*port)
                ==> counts_own_rows(k, p, read_affine(*count), s.rows(half as int)),
{
    // The run that the port reads is one of the position's.
    let inside = match half.checked_add(1) {
        Some(n) => match n.checked_mul(s.dim) {
            Some(end) => match s.numbers() {
                Some(all) => end <= all as u64,
                None => false,
            },
            None => false,
        },
        None => false,
    };
    if !inside || s.page == 0 || s.page > i64::MAX as u64 {
        return Err("a pool of pages of another form");
    }
    let Some(pin) = &port.pin else {
        return Err("a port over a pool of pages without a pin");
    };
    check_view(asked, port, s, half)?;
    check_pin(pin, s, Ghost(half as int))?;
    let (members, up_to_own) = counts_wanted(s.window.is_some());
    let had = match &s.window {
        Some(w) => w.had,
        None => None,
    };
    let counted = match &had {
        Some(h) => counts_by_word(&port.members, h),
        None => is_count(&port.members, members, s, Ghost(half as int)),
    };
    if !counted {
        return Err("a port with other members than the positions from before this call");
    }
    if !is_count(count, up_to_own, s, Ghost(half as int)) {
        return Err("an operand that does not end at the row's own position");
    }
    proof {
        let (x, p) = (s.rows(half as int), read_port(*port));
        assert(p.pin == read_pin(Some(*pin)) && p.members == read_affine(port.members)) by {
            reveal(read_port);
        }
        match had {
            Some(h) => lemma_had_members(p.members, x, h.array()),
            None => lemma_members(p.members, x),
        }
        lemma_count(read_affine(*count), x);
        assert forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) implies shows_pool(p, rd, x) && pool_view(p, rd, x) by {
            lemma_view_shows(p, rd, x);
        }
        assert forall|k: KernelContract, n: nat|
            n < k.inputs.len() && #[trigger] k.inputs[n as int] == p implies counts_own_rows(
            k,
            n,
            read_affine(*count),
            x,
        ) by {
            lemma_count_term(k, n, read_affine(*count), x);
        }
    }
    Ok(())
}

} // verus!
