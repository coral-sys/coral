//! The sums of a port over a pool of pages in one form (`Terms`): a factor for each of the six
//! coordinates of its view, for the three words that the tables have of a request, its length, its
//! first row and the next one's, and for the three that a window has beside them. The order of
//! terms, words and conditions says nothing here, so nothing of it is asked.
use super::super::bytes::named::Lies;
use super::PagedSeen;
use crate::compose::formats::{bytes, has_words};
#[cfg(verus_keep_ghost)]
use crate::checked::pool::flat::{coordinate, is_simple, lemma_simple};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::{element_bytes, ByteReading},
    num::*,
    wire::*,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::ArrayIn,
    paged_port::{word_of, PagedWindow, PoolWithTables},
    words::{lemma_word_is_element, word_in},
};
use coral_plan_schema::data::{AffineWire, LinearWire, VarWire, WordWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way;
use vstd::prelude::*;

verus! {

/// What stands alone, and a factor for each of six coordinates.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Six {
    /// What stands alone.
    pub constant: i64,
    /// The row's factor.
    pub d0: i64,
    /// The position's.
    pub d1: i64,
    /// The number's.
    pub d2: i64,
    /// The request's.
    pub d3: i64,
    /// That of the entry in the request's list of pages.
    pub d4: i64,
    /// That of the place in the page.
    pub d5: i64,
}

/// A factor that is 0, 1 or -1 needs no multiplying.
pub(crate) proof fn lemma_six(f: Six, pt: Point)
    ensures
        is_simple(f.d0 as int, coordinate(pt, 0)) && is_simple(f.d1 as int, coordinate(pt, 1))
            && is_simple(f.d2 as int, coordinate(pt, 2)),
        is_simple(f.d3 as int, coordinate(pt, 3)) && is_simple(f.d4 as int, coordinate(pt, 4))
            && is_simple(f.d5 as int, coordinate(pt, 5)),
{
    lemma_simple(f.d0 as int, coordinate(pt, 0));
    lemma_simple(f.d1 as int, coordinate(pt, 1));
    lemma_simple(f.d2 as int, coordinate(pt, 2));
    lemma_simple(f.d3 as int, coordinate(pt, 3));
    lemma_simple(f.d4 as int, coordinate(pt, 4));
    lemma_simple(f.d5 as int, coordinate(pt, 5));
}

impl Six {
    /// What the coordinates add.
    pub(crate) open spec fn of_point(self, pt: Point) -> int {
        self.d0 * coordinate(pt, 0) + self.d1 * coordinate(pt, 1) + self.d2 * coordinate(pt, 2)
            + self.d3 * coordinate(pt, 3) + self.d4 * coordinate(pt, 4) + self.d5 * coordinate(
            pt,
            5,
        )
    }

    /// The sum.
    pub(crate) open spec fn at(self, pt: Point) -> int {
        self.constant + self.of_point(pt)
    }

    /// Whether the two are one.
    pub(crate) fn same(&self, other: &Six) -> (r: bool)
        ensures
            r ==> *self == *other,
    {
        self.constant == other.constant && self.d0 == other.d0 && self.d1 == other.d1 && self.d2
            == other.d2 && self.d3 == other.d3 && self.d4 == other.d4 && self.d5 == other.d5
    }

    /// With `n` times coordinate `d` more, of points of `rank` coordinates.
    fn and(self, n: i64, d: u64, rank: u64) -> (r: Option<Self>)
        requires
            d < rank <= 6,
        ensures
            r matches Some(f) ==> f.constant == self.constant && forall|pt: Point|
                pt.len() == rank ==> #[trigger] f.of_point(pt) == self.of_point(pt) + n
                    * pt[d as int],
    {
        let mut f = self;
        match d {
            0 => f.d0 = f.d0.checked_add(n)?,
            1 => f.d1 = f.d1.checked_add(n)?,
            2 => f.d2 = f.d2.checked_add(n)?,
            3 => f.d3 = f.d3.checked_add(n)?,
            4 => f.d4 = f.d4.checked_add(n)?,
            _ => f.d5 = f.d5.checked_add(n)?,
        }
        proof {
            assert forall|pt: Point| pt.len() == rank implies #[trigger] f.of_point(pt)
                == self.of_point(pt) + n * pt[d as int] by {
                let y = pt[d as int];
                lemma_mul_is_distributive_add_other_way(y, self.d0 as int, n as int);
                lemma_mul_is_distributive_add_other_way(y, self.d1 as int, n as int);
                lemma_mul_is_distributive_add_other_way(y, self.d2 as int, n as int);
                lemma_mul_is_distributive_add_other_way(y, self.d3 as int, n as int);
                lemma_mul_is_distributive_add_other_way(y, self.d4 as int, n as int);
                lemma_mul_is_distributive_add_other_way(y, self.d5 as int, n as int);
            }
        }
        Some(f)
    }
}

/// The sum by its factors, over points of `rank` coordinates. One that has a number of the launch
/// is none of these.
pub(crate) fn six(l: &LinearWire, rank: u64) -> (r: Option<Six>)
    requires
        rank <= 6,
    ensures
        r matches Some(f) ==> forall|args: Args, pt: Point|
            pt.len() == rank ==> #[trigger] eval_linear(args, pt, read_linear(*l)) == Some(
                f.at(pt),
            ),
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut f = Six { constant: l.constant, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    let ghost ts = read_linear(*l).terms;
    let mut i = 0;
    proof {
        assert forall|pt: Point| #[trigger] f.of_point(pt) == 0 by {
            lemma_six(f, pt);
        }
    }
    while i < l.terms.len()
        invariant
            i <= l.terms.len(),
            rank <= 6,
            f.constant == l.constant,
            ts == read_linear(*l).terms && ts.len() == l.terms.len(),
            forall|args: Args, pt: Point|
                pt.len() == rank ==> #[trigger] sum_terms(args, pt, ts, i as nat) == Some(
                    f.of_point(pt),
                ),
        decreases l.terms.len() - i,
    {
        let ghost was = f;
        let n = l.terms[i].0;
        let d = match &l.terms[i].1 {
            VarWire::Dim(d) => *d,
            _ => return None,
        };
        if d >= rank {
            return None;
        }
        f = f.and(n, d, rank)?;
        proof {
            assert(ts[i as int] == (n as int, Var::Dim(DimId(d as nat))));
            assert forall|args: Args, pt: Point| pt.len() == rank implies #[trigger] sum_terms(
                args,
                pt,
                ts,
                (i + 1) as nat,
            ) == Some(f.of_point(pt)) by {
                assert(sum_terms(args, pt, ts, i as nat) == Some(was.of_point(pt)));
            }
        }
        i += 1;
    }
    proof {
        reveal_with_fuel(sum_strides, 1);
    }
    Some(f)
}

/// **The word is entry `f` of the array**, where memory has it.
#[verifier::opaque]
pub(crate) open spec fn reads_entry(a: ArrayIn, w: Word, f: Six, rank: int) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        pt.len() == rank && args.base.contains_key(a.buffer) && element_bytes(
            m,
            a.begins(args),
            a.element,
            f.at(pt),
        ) is Some ==> #[trigger] word_value(m, args, pt, w) == Some(word_of(a, m, args, f.at(pt)))
}

/// The same factors with another constant.
proof fn lemma_moved(i: Six, f: Six, own: int, pt: Point)
    requires
        i.constant == f.constant + own,
        i.d0 == f.d0 && i.d1 == f.d1 && i.d2 == f.d2 && i.d3 == f.d3 && i.d4 == f.d4 && i.d5
            == f.d5,
    ensures
        i.at(pt) == f.at(pt) + own,
{
}

/// The word that lies `n` entries behind the array's first is its entry `n`.
pub(crate) proof fn lemma_word_at(
    a: ArrayIn,
    w: Word,
    m: Mem,
    args: Args,
    pt: Point,
    n: int,
    own: int,
)
    requires
        word_in(a.element) == Some(w.kind) && w.buffer == a.buffer,
        a.start == own * width(a.element),
        args.base.contains_key(a.buffer),
        eval_linear(args, pt, w.index) == Some(n + own),
        element_bytes(m, a.begins(args), a.element, n) is Some,
    ensures
        word_value(m, args, pt, w) == Some(word_of(a, m, args, n)),
{
    let (base, wide) = (args.base[a.buffer], width(a.element) as int);
    assert(word_width(w.kind) == wide && (wide == 1 || wide == 4 || wide == 8));
    assert(wide * (n + own) == own * wide + n * wide) by {
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(wide, n, own);
        vstd::arithmetic::mul::lemma_mul_is_commutative(wide, n);
        vstd::arithmetic::mul::lemma_mul_is_commutative(wide, own);
    }
    assert(addr_plus(base, wide * (n + own)) == addr_plus(a.begins(args), n * wide));
    lemma_word_is_element(
        ByteReading { codecs: arbitrary(), codec: arbitrary(), kernels: arbitrary() },
        a.element,
        w.kind,
        element_bytes(m, a.begins(args), a.element, n)->0,
    );
}

/// Which entry of the table a word is, counted from the table's first.
pub(crate) fn entry(t: &Lies, w: &WordWire, rank: u64) -> (r: Option<Six>)
    requires
        rank <= 6,
    ensures
        r matches Some(f) ==> reads_entry(t.array(), read_word(*w), f, rank as int),
{
    if w.buffer.0 != t.buffer.0 || !has_words(t.element, w.kind) || t.first < 0 {
        return None;
    }
    let i = six(&w.index, rank)?;
    let wide = bytes(t.element) as i64;
    let own = t.first / wide;
    if own.checked_mul(wide)? != t.first {
        return None;
    }
    let f = Six { constant: i.constant.checked_sub(own)?, ..i };
    proof {
        let a = t.array();
        assert forall|m: Mem, args: Args, pt: Point|
            pt.len() == rank && args.base.contains_key(a.buffer) && element_bytes(
                m,
                a.begins(args),
                a.element,
                f.at(pt),
            ) is Some implies #[trigger] word_value(m, args, pt, read_word(*w)) == Some(
            word_of(a, m, args, f.at(pt)),
        ) by {
            lemma_moved(i, f, own as int, pt);
            assert(eval_linear(args, pt, read_linear(w.index)) == Some(f.at(pt) + own));
            lemma_word_at(a, read_word(*w), m, args, pt, f.at(pt), own as int);
        }
        reveal(reads_entry);
    }
    Some(f)
}

/// A sum with the words of a point's request: so many times its length, its first row and the next
/// request's; and, through a window, its whole length, the pages that left, and the first position
/// that the point's row sees.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Terms {
    /// All but the words.
    pub six: Six,
    /// The factor of the request's length.
    pub lens: i64,
    /// That of its first row.
    pub first: i64,
    /// That of the next one's.
    pub next: i64,
    /// That of its whole length.
    pub whole: i64,
    /// That of the pages that it has given back.
    pub gone: i64,
    /// That of the first position that the row sees.
    pub low: i64,
}

/// Word `k` of row `i` and request `r`, in the order of the factors.
pub(crate) open spec fn the_word(
    x: PoolWithTables,
    k: int,
    m: Mem,
    args: Args,
    (i, r): (int, int),
) -> int {
    if k == 0 {
        word_of(x.lens, m, args, r)
    } else if k == 1 {
        x.first(m, args, r)
    } else if k == 2 {
        x.first(m, args, r + 1)
    } else if k == 3 {
        x.whole(m, args, r)
    } else if k == 4 {
        x.gone(m, args, r)
    } else {
        x.low(m, args, i)
    }
}

impl Terms {
    /// What the words add for row `i` and request `r`.
    #[verifier::opaque]
    pub(crate) open spec fn of_words(
        self,
        x: PoolWithTables,
        m: Mem,
        args: Args,
        at: (int, int),
    ) -> int {
        self.lens * the_word(x, 0, m, args, at) + self.first * the_word(x, 1, m, args, at)
            + self.next * the_word(x, 2, m, args, at) + self.whole * the_word(x, 3, m, args, at)
            + self.gone * the_word(x, 4, m, args, at) + self.low * the_word(x, 5, m, args, at)
    }

    /// The sum at a point.
    pub(crate) open spec fn at(self, x: PoolWithTables, m: Mem, args: Args, pt: Point) -> int {
        self.six.at(pt) + self.of_words(x, m, args, (pt[0], pt[3]))
    }

    /// Whether the two are one.
    pub(crate) fn same(&self, other: &Terms) -> (r: bool)
        ensures
            r ==> *self == *other,
    {
        self.six.same(&other.six) && self.lens == other.lens && self.first == other.first
            && self.next == other.next && self.whole == other.whole && self.gone == other.gone
            && self.low == other.low
    }

    /// With `n` times word `k` more.
    fn and_word(self, k: u8, n: i64) -> (r: Option<Self>)
        requires
            k < 6,
        ensures
            r matches Some(f) ==> f.six == self.six && forall|
                x: PoolWithTables,
                m: Mem,
                args: Args,
                at: (int, int),
            | #[trigger]
                f.of_words(x, m, args, at) == self.of_words(x, m, args, at) + n * the_word(
                    x,
                    k as int,
                    m,
                    args,
                    at,
                ),
    {
        let mut f = self;
        match k {
            0 => f.lens = f.lens.checked_add(n)?,
            1 => f.first = f.first.checked_add(n)?,
            2 => f.next = f.next.checked_add(n)?,
            3 => f.whole = f.whole.checked_add(n)?,
            4 => f.gone = f.gone.checked_add(n)?,
            _ => f.low = f.low.checked_add(n)?,
        }
        proof {
            reveal(Terms::of_words);
            assert forall|x: PoolWithTables, m: Mem, args: Args, at: (int, int)| #[trigger]
                f.of_words(x, m, args, at) == self.of_words(x, m, args, at) + n * the_word(
                    x,
                    k as int,
                    m,
                    args,
                    at,
                ) by {
                let v = the_word(x, k as int, m, args, at);
                lemma_mul_is_distributive_add_other_way(v, self.lens as int, n as int);
                lemma_mul_is_distributive_add_other_way(v, self.first as int, n as int);
                lemma_mul_is_distributive_add_other_way(v, self.next as int, n as int);
                lemma_mul_is_distributive_add_other_way(v, self.whole as int, n as int);
                lemma_mul_is_distributive_add_other_way(v, self.gone as int, n as int);
                lemma_mul_is_distributive_add_other_way(v, self.low as int, n as int);
            }
        }
        Some(f)
    }
}

/// The point has `rank` coordinates and names a row and a request that the tables have.
pub(crate) open spec fn of_request(
    x: PoolWithTables,
    m: Mem,
    args: Args,
    pt: Point,
    rank: int,
) -> bool {
    pt.len() == rank && x.sound(m, args) && x.names(args, pt[0], pt[3])
}

/// **The sum is these terms**, at each point that names a request, in memory whose tables are
/// whole.
#[verifier::opaque]
pub(crate) open spec fn is_sum(a: Affine, t: Terms, x: PoolWithTables, rank: int) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        of_request(x, m, args, pt, rank) ==> #[trigger] eval_affine(m, args, pt, a) == Some(
            t.at(x, m, args, pt),
        )
}

/// What whole tables have of a request.
pub(crate) proof fn lemma_words_there(x: PoolWithTables, m: Mem, args: Args, r: int)
    requires
        x.sound(m, args) && 0 <= r < x.requests,
    ensures
        args.base.contains_key(x.starts.buffer) && args.base.contains_key(x.lens.buffer)
            && args.base.contains_key(x.table.buffer),
        element_bytes(m, x.lens.begins(args), x.lens.element, r) is Some,
        element_bytes(m, x.starts.begins(args), x.starts.element, r) is Some,
        element_bytes(m, x.starts.begins(args), x.starts.element, r + 1) is Some,
{
    reveal(PoolWithTables::sound);
}

/// And what those of a window have of a live row and a live request.
proof fn lemma_window_there(
    (x, w): (PoolWithTables, PagedWindow),
    m: Mem,
    args: Args,
    (i, r): (int, int),
)
    requires
        x.sound(m, args) && x.window == Some(w) && x.names(args, i, r),
    ensures
        args.base.contains_key(w.low.buffer) && args.base.contains_key(w.first.buffer)
            && args.base.contains_key(w.whole.buffer),
        element_bytes(m, w.low.begins(args), w.low.element, i) is Some,
        element_bytes(m, w.first.begins(args), w.first.element, r) is Some,
        element_bytes(m, w.whole.begins(args), w.whole.element, r) is Some,
{
    reveal(PoolWithTables::sound);
    reveal(PoolWithTables::window_sound);
    assert(x.is_live(args, i, r));
}

/// Terms without a word add nothing.
proof fn lemma_no_words(t: Terms, x: PoolWithTables, m: Mem, args: Args, at: (int, int))
    requires
        t.lens == 0 && t.first == 0 && t.next == 0 && t.whole == 0 && t.gone == 0 && t.low == 0,
    ensures
        t.of_words(x, m, args, at) == 0,
{
    reveal(Terms::of_words);
    lemma_simple(0, the_word(x, 0, m, args, at));
    lemma_simple(0, the_word(x, 1, m, args, at));
    lemma_simple(0, the_word(x, 2, m, args, at));
    lemma_simple(0, the_word(x, 3, m, args, at));
    lemma_simple(0, the_word(x, 4, m, args, at));
    lemma_simple(0, the_word(x, 5, m, args, at));
}

/// The word is entry `coordinate d + more` of the array, where memory has it.
#[verifier::opaque]
pub(crate) open spec fn stands_at(a: ArrayIn, w: Word, (d, more): (int, int), rank: int) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        pt.len() == rank && args.base.contains_key(a.buffer) && element_bytes(
            m,
            a.begins(args),
            a.element,
            pt[d] + more,
        ) is Some ==> #[trigger] word_value(m, args, pt, w) == Some(
            word_of(a, m, args, pt[d] + more),
        )
}

/// It, at one point.
pub(crate) proof fn lemma_stands_at(
    a: ArrayIn,
    w: Word,
    (d, more): (int, int),
    rank: int,
    (m, args, pt): (Mem, Args, Point),
)
    requires
        stands_at(a, w, (d, more), rank) && pt.len() == rank && args.base.contains_key(a.buffer),
        element_bytes(m, a.begins(args), a.element, pt[d] + more) is Some,
    ensures
        word_value(m, args, pt, w) == Some(word_of(a, m, args, pt[d] + more)),
{
    reveal(stands_at);
}

/// Whether the word is entry `coordinate d + more` of the table, for the row's coordinate 0 or the
/// request's 3.
pub(crate) fn is_entry(t: &Lies, w: &WordWire, (d, more): (u64, i64), rank: u64) -> (r: bool)
    requires
        4 <= rank <= 6 && (d == 0 || d == 3),
    ensures
        r ==> stands_at(t.array(), read_word(*w), (d as int, more as int), rank as int),
{
    let Some(f) = entry(t, w, rank) else {
        return false;
    };
    let (d0, d3) = if d == 0 {
        (1, 0)
    } else {
        (0, 1)
    };
    if !f.same(&Six { constant: more, d0, d1: 0, d2: 0, d3, d4: 0, d5: 0 }) {
        return false;
    }
    proof {
        reveal(reads_entry);
        assert forall|pt: Point| pt.len() == rank implies #[trigger] f.at(pt) == pt[d as int]
            + more by {
            lemma_six(f, pt);
            assert(coordinate(pt, 0) == pt[0] && coordinate(pt, 3) == pt[3]);
        }
        assert forall|m: Mem, args: Args, pt: Point|
            pt.len() == rank && args.base.contains_key(t.array().buffer) && element_bytes(
                m,
                t.array().begins(args),
                t.element,
                pt[d as int] + more,
            ) is Some implies #[trigger] word_value(m, args, pt, read_word(*w)) == Some(
            word_of(t.array(), m, args, pt[d as int] + more),
        ) by {
            assert(f.at(pt) == pt[d as int] + more);
        }
        reveal(stands_at);
    }
    true
}

/// Which of the six words this is ([`the_word`]).
fn which_word(w: &WordWire, s: &PagedSeen, rank: u64, Ghost(h): Ghost<int>) -> (r: Option<u8>)
    requires
        4 <= rank <= 6,
    ensures
        r matches Some(k) ==> k < 6 && forall|m: Mem, args: Args, pt: Point|
            of_request(s.rows(h), m, args, pt, rank as int) ==> #[trigger] word_value(
                m,
                args,
                pt,
                read_word(*w),
            ) == Some(the_word(s.rows(h), k as int, m, args, (pt[0], pt[3]))),
{
    let ghost x = s.rows(h);
    let mut k: u8 = 6;
    if is_entry(&s.lens, w, (3, 0), rank) {
        k = 0;
    } else if is_entry(&s.starts, w, (3, 0), rank) {
        k = 1;
    } else if is_entry(&s.starts, w, (3, 1), rank) {
        k = 2;
    } else if let Some(own) = &s.window {
        if is_entry(&own.whole, w, (3, 0), rank) {
            k = 3;
        } else if is_entry(&own.first, w, (3, 0), rank) {
            k = 4;
        } else if is_entry(&own.low, w, (0, 0), rank) {
            k = 5;
        }
    }
    if k == 6 {
        return None;
    }
    proof {
        assert forall|m: Mem, args: Args, pt: Point|
            of_request(x, m, args, pt, rank as int) implies #[trigger] word_value(
            m,
            args,
            pt,
            read_word(*w),
        ) == Some(the_word(x, k as int, m, args, (pt[0], pt[3]))) by {
            let (of, at) = (read_word(*w), (m, args, pt));
            lemma_words_there(x, m, args, pt[3]);
            if k >= 3 {
                lemma_window_there((x, x.window->0), m, args, (pt[0], pt[3]));
            }
            if k == 0 {
                lemma_stands_at(x.lens, of, (3, 0), rank as int, at);
            } else if k == 1 {
                lemma_stands_at(x.starts, of, (3, 0), rank as int, at);
            } else if k == 2 {
                lemma_stands_at(x.starts, of, (3, 1), rank as int, at);
            } else if k == 3 {
                lemma_stands_at(x.window->0.whole, of, (3, 0), rank as int, at);
            } else if k == 4 {
                lemma_stands_at(x.window->0.first, of, (3, 0), rank as int, at);
            } else {
                lemma_stands_at(x.window->0.low, of, (0, 0), rank as int, at);
            }
        }
    }
    Some(k)
}

/// **The terms of a sum**, if it has no words but those that the tables have of a row and its
/// request.
pub(crate) fn terms_of(a: &AffineWire, s: &PagedSeen, rank: u64, Ghost(h): Ghost<int>) -> (r:
    Option<Terms>)
    requires
        4 <= rank <= 6,
    ensures
        r matches Some(t) ==> is_sum(read_affine(*a), t, s.rows(h), rank as int),
{
    let mut t = Terms {
        six: six(&a.linear, rank)?,
        lens: 0,
        first: 0,
        next: 0,
        whole: 0,
        gone: 0,
        low: 0,
    };
    let ghost (ws, x, all) = (read_affine(*a).words, s.rows(h), t.six);
    let mut i = 0;
    proof {
        assert forall|m: Mem, args: Args, at: (int, int)| #[trigger]
            t.of_words(x, m, args, at) == 0 by {
            lemma_no_words(t, x, m, args, at);
        }
    }
    while i < a.words.len()
        invariant
            i <= a.words.len(),
            4 <= rank <= 6,
            ws == read_affine(*a).words && ws.len() == a.words.len(),
            x == s.rows(h) && t.six == all,
            forall|m: Mem, args: Args, pt: Point|
                of_request(x, m, args, pt, rank as int) ==> #[trigger] sum_words(
                    m,
                    args,
                    pt,
                    ws,
                    i as nat,
                ) == Some(t.of_words(x, m, args, (pt[0], pt[3]))),
        decreases a.words.len() - i,
    {
        let ghost was = t;
        let k = which_word(&a.words[i].1, s, rank, Ghost(h))?;
        t = t.and_word(k, a.words[i].0)?;
        proof {
            let n = a.words@[i as int].0;
            assert(ws[i as int] == (n as int, read_word(a.words@[i as int].1)));
            assert forall|m: Mem, args: Args, pt: Point|
                of_request(x, m, args, pt, rank as int) implies #[trigger] sum_words(
                m,
                args,
                pt,
                ws,
                (i + 1) as nat,
            ) == Some(t.of_words(x, m, args, (pt[0], pt[3]))) by {
                let at = (pt[0], pt[3]);
                assert(sum_words(m, args, pt, ws, i as nat) == Some(was.of_words(x, m, args, at)));
                assert(word_value(m, args, pt, read_word(a.words@[i as int].1)) == Some(
                    the_word(x, k as int, m, args, at),
                ));
                assert(t.of_words(x, m, args, at) == was.of_words(x, m, args, at) + n * the_word(
                    x,
                    k as int,
                    m,
                    args,
                    at,
                ));
            }
        }
        i += 1;
    }
    proof {
        assert forall|m: Mem, args: Args, pt: Point|
            of_request(x, m, args, pt, rank as int) implies #[trigger] eval_affine(
            m,
            args,
            pt,
            read_affine(*a),
        ) == Some(t.at(x, m, args, pt)) by {
            assert(eval_linear(args, pt, read_affine(*a).linear) == Some(t.six.at(pt)));
            assert(sum_words(m, args, pt, ws, ws.len()) == Some(
                t.of_words(x, m, args, (pt[0], pt[3])),
            ));
        }
        reveal(is_sum);
    }
    Some(t)
}

} // verus!
