//! **The entries that rows which read alone have taken** (`taken` in
//! [`crate::emit::blocks::codes`]): what the text makes of the list of their places is the piece
//! that the attention over them asks (`piece_of_entries` in `block_entries`).
//!
//! The text fetches the whole pages of a row's request and takes the entries out of them by their
//! places. So place `j` of row `m` has the numbers of the pool's line that the page list names for
//! the entry of that place, and no mark where these are numbers; and the row sees it where the list
//! has an entry there and the row counts (`takes_listed`, by the calls alone).
//!
//! What the list has is asked in the words of a choice (`lists_its_entries`): each taken entry
//! once, in their order, and -1 elsewhere. Then the places that a row sees sum up to the closed
//! entries that it has taken, whatever is made of an entry (`lemma_taken_piece`). That a list of
//! the words' bits is such a list is `lemma_one_row_listed`.
#[cfg(verus_keep_ghost)]
use super::{
    attention::*,
    block_asks::*,
    block_attention::*,
    block_entries::*,
    block_lines::*,
    block_of_pages::line_is_numbers,
    block_rounds::*,
    block_softmax::*,
    block_step::*,
    entries_told::*,
    fronts::sums::deep,
    kept_bytes::*,
    last_pages::*,
    last_rows::*,
    places_of_truths::*,
    rows::*,
    truth_words::{lemma_opened, opened_by},
};
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Number, Order, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use coral_math::sum::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::{
    arithmetic::{div_mod::*, mul::*, power2::pow2},
    set_lib::set_int_range,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The sizes and the values
/// How much is taken, and how an entry lies.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct TakenSizes {
    /// Rows, each by itself.
    pub rows: u64,
    /// Places of a row's list.
    pub most: u64,
    /// Pages that a row brings.
    pub pages: u64,
    /// Entries of a page.
    pub page: u64,
    /// Bytes of an entry.
    pub wide: u64,
    /// So many of them are codes.
    pub codes: u64,
    /// So many codes have one power of two.
    pub group: u64,
}

impl TakenSizes {
    /// The entries of a row's pages.
    pub(crate) open spec fn own(self) -> u64 {
        (self.pages * self.page) as u64
    }

    /// The entries of all rows' pages.
    pub(crate) open spec fn all(self) -> u64 {
        (self.rows * self.own()) as u64
    }

    /// The turned numbers of an entry.
    pub(crate) open spec fn behind(self) -> u64 {
        (self.wide - self.codes) as u64
    }

    /// An i32 counts all entries.
    pub(crate) open spec fn fit(self) -> bool {
        &&& self.codes <= self.wide && self.pages * self.page <= u64::MAX
        &&& self.rows * self.own() <= i32::MAX
    }

    /// The places of the lists.
    pub(crate) open spec fn listed(self, element: Element) -> Ty {
        Ty { element, shape: seq![self.rows, self.most] }
    }

    /// The pages that are read.
    pub(crate) open spec fn read(self) -> PageSizes {
        PageSizes {
            groups: self.rows as int,
            rows: 1,
            window: 0,
            pages: self.pages as int,
            lists: ListSizes { requests: 0, listed: self.pages as int, page: self.page as int },
        }
    }

    /// The entries taken out, as kept rows.
    pub(crate) open spec fn kept(self) -> KeptSizes {
        KeptSizes {
            many: self.rows,
            places: self.most,
            wide: self.wide,
            codes: self.codes,
            group: self.group,
        }
    }
}

/// What the text is given.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct TakenValues {
    /// The pool's bytes, and its turned numbers.
    pub pools: (HloMeaning, HloMeaning),
    /// Lines of the pool.
    pub lines: int,
    /// `[rows, pages]`: the pages of each row's request.
    pub pages: HloMeaning,
    /// `[rows, most]`: the places of its entries, -1 for none.
    pub at: HloMeaning,
    /// `[rows, 1]`: whether the row asks at all.
    pub counts: HloMeaning,
}

// ---------------------------------------------------------------- The calls
/// The line, among all rows' pages, of the entry at each place.
pub(crate) open spec fn line_of_places(s: TakenSizes, at: HloMeaning) -> HloMeaning {
    let to = s.listed(Element::I32);
    means::binary(
        BinaryOperation::Add,
        means::binary(
            BinaryOperation::Multiply,
            means::iota(0, to),
            means::constant(Number::Int(s.own() as i64), to),
            to,
        ),
        means::binary(BinaryOperation::Maximum, at, means::constant(Number::Int(0), to), to),
        to,
    )
}

/// The entries taken out of the pages `fetched`, `[rows, own, wide]`.
pub(crate) open spec fn out_of_pages(
    s: TakenSizes,
    at: HloMeaning,
    (fetched, element, wide): (HloMeaning, Element, u64),
) -> HloMeaning {
    means::take_rows(
        means::reshape(fetched, Ty { element, shape: seq![s.all(), wide] }),
        line_of_places(s, at),
        Ty { element, shape: seq![s.rows, s.most, wide] },
    )
}

/// Which places of the lists have an entry.
pub(crate) open spec fn places_there(s: TakenSizes, at: HloMeaning) -> HloMeaning {
    let to = s.listed(Element::I32);
    means::compare(Order::Ge, at, means::constant(Number::Int(0), to), s.listed(Element::Bool))
}

/// Which places a row sees.
pub(crate) open spec fn seen_places(s: TakenSizes, x: TakenValues) -> HloMeaning {
    let on = s.listed(Element::Bool);
    means::reshape(
        means::select(
            means::broadcast(
                seq![0usize],
                means::reshape(x.counts, Ty { element: Element::Bool, shape: seq![s.rows] }),
                on,
            ),
            places_there(s, x.at),
            means::constant(Number::Int(0), on),
            on,
        ),
        Ty { element: Element::Bool, shape: seq![s.rows, 1, s.most] },
    )
}

// ---------------------------------------------------------------- What the calls make
/// **Place `j` of row `m`**: it is seen where the row counts and the list has an entry there; and
/// if that entry's page is one of the pool and the pool's line for it is numbers, the place has
/// these and no mark.
pub(crate) open spec fn place_taken(
    s: TakenSizes,
    x: TakenValues,
    q: PieceAt,
    (w, c): (RunStart, int),
    (m, j): (int, int),
) -> bool {
    let (n, counts) = (told_at((x.at)(w), c, (m, j)), told_at((x.counts)(w), c, (m, 0)));
    let page_of = told_at((x.pages)(w), c, (m, n->Int_0 / s.page as int));
    let line = page_of->Int_0 * s.page + n->Int_0 % s.page as int;
    let kept = lines_of_codes(x.pools, (s.wide, s.codes, s.group));
    &&& n is Int && is_truth(counts) ==> at3(q.sees, c, m, 0, j) == truth(
        counts == truth(true) && 0 <= n->Int_0,
    )
    &&& n is Int && 0 <= n->Int_0 < s.own() && page_of is Int && 0 <= page_of->Int_0 && (
    page_of->Int_0 + 1) * s.page <= x.lines && line_is_numbers(kept, (w, c), line, s.wide as int)
        ==> {
        &&& forall|e: int|
            0 <= e < s.wide ==> #[trigger] at3(q.keys, c, m, j, e) == (kept.number)(w, c, line, e)
        &&& q.marked matches Some(v) && at2(v, c, m, j) == HloNum::Int(0)
    }
}

/// **The piece has the entries of the lists.**
#[verifier::opaque]
pub(crate) open spec fn takes_listed(
    s: TakenSizes,
    x: TakenValues,
    piece: spec_fn(RunStart) -> PieceAt,
) -> bool {
    &&& forall|w: RunStart|
        (#[trigger] piece(w)).keys.ty.shape == seq![s.rows, s.most, s.wide] && piece(
            w,
        ).marked is Some
    &&& forall|w: RunStart, c: int, m: int, j: int|
        w.exact && 0 <= m < s.rows && 0 <= j < s.most ==> #[trigger] place_taken(
            s,
            x,
            piece(w),
            (w, c),
            (m, j),
        )
}

/// The line of the entry at a place, and that it is one.
proof fn lemma_line_of_place(
    s: TakenSizes,
    at: HloMeaning,
    (w, c): (RunStart, int),
    (m, j, n): (int, int, int),
)
    requires
        s.fit() && 0 <= m < s.rows && 0 <= j < s.most && 0 <= n < s.own(),
        told_at(at(w), c, (m, j)) == HloNum::Int(n),
    ensures
        told_at(line_of_places(s, at)(w), c, (m, j)) == HloNum::Int(m * s.own() + n),
        0 <= m * s.own() + n < s.all() && s.all() == s.rows * s.own(),
{
    let (own, i) = (s.own() as int, seq![m, j]);
    lemma_mul_nonnegative(m, own);
    lemma_mul_inequality(m + 1, s.rows as int, own);
    lemma_mul_is_distributive_add_other_way(own, m, 1);
    lemma_mul_inequality(1, s.rows as int, own);
    lemma_mul_inequality(1, own, s.rows as int);
    lemma_mul_is_commutative(own, s.rows as int);
    lemma_mul_basics(own);
    lemma_mul_basics(s.rows as int);
    let to = s.listed(Element::I32);
    assert((means::iota(0, to)(w).at)(c, i) == HloNum::Int(m)) by {
        reveal(converted);
    }
    assert((means::constant(Number::Int(s.own() as i64), to)(w).at)(c, i) == HloNum::Int(own) && (
    means::constant(Number::Int(0), to)(w).at)(c, i) == HloNum::Int(0)) by {
        reveal(number);
    }
    assert(two(BinaryOperation::Multiply, Element::I32, HloNum::Int(m), HloNum::Int(own))
        == HloNum::Int(m * own) && two(
        BinaryOperation::Maximum,
        Element::I32,
        HloNum::Int(n),
        HloNum::Int(0),
    ) == HloNum::Int(n) && two(
        BinaryOperation::Add,
        Element::I32,
        HloNum::Int(m * own),
        HloNum::Int(n),
    ) == HloNum::Int(m * own + n)) by {
        reveal(two);
        reveal(two_integers);
    }
}

/// What is taken out at a place is what the pages have at the entry of that place.
proof fn lemma_taken_out(
    s: TakenSizes,
    at: HloMeaning,
    (fetched, element, wide): (HloMeaning, Element, u64),
    (w, c): (RunStart, int),
    (m, j, n): (int, int, int),
    x: int,
)
    requires
        w.exact && s.fit() && 0 <= m < s.rows && 0 <= j < s.most && 0 <= n < s.own(),
        told_at(at(w), c, (m, j)) == HloNum::Int(n) && 0 <= x < wide,
        fetched(w).ty.shape == seq![s.rows, s.own(), wide],
    ensures
        deep(out_of_pages(s, at, (fetched, element, wide))(w), c, m, j, x) == deep(
            fetched(w),
            c,
            m,
            n,
            x,
        ),
{
    lemma_line_of_place(s, at, (w, c), (m, j, n));
    let (i, line) = (seq![m, j, x], m * s.own() + n);
    assert(i.take(2) =~= seq![m, j] && i.skip(2) =~= seq![x]);
    assert(seq![line] + seq![x] =~= seq![line, x]);
    lemma_one_list((s.rows, s.own(), wide), s.all(), (m, n, x));
}

/// The bytes that are taken out at a place are those of the pool's line.
proof fn lemma_bytes_of_line(
    s: TakenSizes,
    x: TakenValues,
    (pool, fetched, element, wide): (HloMeaning, HloMeaning, Element, u64),
    (w, c): (RunStart, int),
    (m, j, n): (int, int, int),
    page_of: int,
    b: int,
)
    requires
        w.exact && s.fit() && 0 < s.page && 0 <= m < s.rows && 0 <= j < s.most && 0 <= n < s.own(),
        told_at((x.at)(w), c, (m, j)) == HloNum::Int(n) && 0 <= b < wide,
        told_at((x.pages)(w), c, (m, n / s.page as int)) == HloNum::Int(page_of),
        0 <= page_of && (page_of + 1) * s.page <= x.lines,
        fetched(w).ty.shape == seq![s.rows, s.own(), wide],
        takes_pages(s.read(), (pool, wide as int, x.lines), x.pages, fetched),
    ensures
        at_place(out_of_pages(s, x.at, (fetched, element, wide)), w, c, m, j)(b) == of_line(
            pool,
            wide as int,
            (w, c),
            page_of * s.page + n % s.page as int,
        )(b),
{
    lemma_taken_out(s, x.at, (fetched, element, wide), (w, c), (m, j, n), b);
    assert(number_at(fetched(w), c, (m, n), b) == deep(fetched(w), c, m, n, b));
    reveal(takes_pages);
}

/// Of a pool with more lines the same is said for fewer.
pub(crate) proof fn lemma_fewer_lines(
    z: PageSizes,
    (array, wide, lines): (HloMeaning, int, int),
    (read, seen): (HloMeaning, HloMeaning),
    fewer: int,
)
    requires
        takes_pages(z, (array, wide, lines), read, seen) && fewer <= lines,
    ensures
        takes_pages(z, (array, wide, fewer), read, seen),
{
    reveal(takes_pages);
}

/// The fetched pages, and what was made of the entries taken out of them.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct TakenWay {
    /// The pages' bytes, and their turned numbers.
    pub fetched: (HloMeaning, HloMeaning),
    /// The entries as numbers.
    pub keys: HloMeaning,
    /// Which of them are marked.
    pub marked: HloMeaning,
}

impl TakenWay {
    /// The entries' bytes, taken out.
    pub(crate) open spec fn coded(self, s: TakenSizes, x: TakenValues) -> HloMeaning {
        out_of_pages(s, x.at, (self.fetched.0, Element::U8, s.wide))
    }

    /// Their turned numbers.
    pub(crate) open spec fn turned(self, s: TakenSizes, x: TakenValues) -> HloMeaning {
        out_of_pages(s, x.at, (self.fetched.1, Element::U16, s.behind()))
    }

    /// The calls that the text makes, and what is known of them.
    pub(crate) open spec fn comes_so(self, s: TakenSizes, x: TakenValues) -> bool {
        &&& s.fit() && 0 < s.page && s.kept().right()
        &&& takes_pages(s.read(), (x.pools.0, s.wide as int, x.lines), x.pages, self.fetched.0)
        &&& takes_pages(s.read(), (x.pools.1, s.behind() as int, x.lines), x.pages, self.fetched.1)
        &&& typed_as(
            self.fetched.0,
            Ty { element: Element::U8, shape: seq![s.rows, s.own(), s.wide] },
        )
        &&& typed_as(
            self.fetched.1,
            Ty { element: Element::U16, shape: seq![s.rows, s.own(), s.behind()] },
        )
        &&& typed_as(self.keys, Ty { element: Element::Bf16, shape: seq![s.rows, s.most, s.wide] })
        &&& makes_kept_rows(
            (self.keys, self.marked),
            (self.coded(s, x), self.turned(s, x)),
            s.kept(),
        )
    }

    /// The piece that it is.
    pub(crate) open spec fn piece(self, s: TakenSizes, x: TakenValues) -> spec_fn(
        RunStart,
    ) -> PieceAt {
        |w: RunStart|
            PieceAt {
                keys: (self.keys)(w),
                sees: seen_places(s, x)(w),
                marked: Some((self.marked)(w)),
            }
    }
}

/// Whether a place is seen.
proof fn lemma_place_seen(
    s: TakenSizes,
    x: TakenValues,
    (w, c): (RunStart, int),
    (m, j, n): (int, int, int),
)
    requires
        0 <= m < s.rows && 0 <= j < s.most && told_at((x.at)(w), c, (m, j)) == HloNum::Int(n),
        is_truth(told_at((x.counts)(w), c, (m, 0))) && typed_as(
            x.counts,
            Ty { element: Element::Bool, shape: seq![s.rows, 1] },
        ),
    ensures
        at3(seen_places(s, x)(w), c, m, 0, j) == truth(
            told_at((x.counts)(w), c, (m, 0)) == truth(true) && 0 <= n,
        ),
{
    let (of, on) = (s.listed(Element::I32), s.listed(Element::Bool));
    let counts = told_at((x.counts)(w), c, (m, 0));
    let line = means::reshape(x.counts, Ty { element: Element::Bool, shape: seq![s.rows] });
    let asks = means::broadcast(seq![0usize], line, on);
    let there = means::compare(Order::Ge, x.at, means::constant(Number::Int(0), of), on);
    let no = means::constant(Number::Int(0), on);
    let i = seq![m, j];
    // The row's word, at each of its places.
    assert((line(w).at)(c, seq![m]) == counts) by {
        reveal(typed_as);
        super::store::lemma_flat_one(s.rows, m);
        super::indices::lemma_two(s.rows, 1, m, 0);
        lemma_mul_basics(m);
    }
    assert(Seq::new(1, |d: int| i[seq![0usize][d] as int]) =~= seq![m]);
    assert((asks(w).at)(c, i) == counts);
    assert((there(w).at)(c, i) == truth(0 <= n) && (no(w).at)(c, i) == HloNum::Int(0)) by {
        reveal(number);
        reveal(compared);
    }
    let sees = means::select(asks, there, no, on);
    assert((sees(w).at)(c, i) == truth(counts == truth(true) && 0 <= n)) by {
        reveal(select);
    }
    assert(sees(w).ty == on) by {
        reveal(select);
    }
    // One row a group.
    lemma_mul_basics(s.most as int);
    super::moves::lemma_three(s.rows, 1, s.most, m, 0, j);
    super::indices::lemma_two(s.rows, s.most, m, j);
}

/// **What the calls make has the entries of the lists.**
pub(crate) proof fn lemma_takes_listed(s: TakenSizes, x: TakenValues, y: TakenWay)
    requires
        y.comes_so(s, x),
        typed_as(x.counts, Ty { element: Element::Bool, shape: seq![s.rows, 1] }),
    ensures
        takes_listed(s, x, y.piece(s, x)),
{
    let piece = y.piece(s, x);
    assert forall|w: RunStart, c: int, m: int, j: int|
        w.exact && 0 <= m < s.rows && 0 <= j < s.most implies #[trigger] place_taken(
        s,
        x,
        piece(w),
        (w, c),
        (m, j),
    ) by {
        let n = told_at((x.at)(w), c, (m, j));
        if n is Int && is_truth(told_at((x.counts)(w), c, (m, 0))) {
            lemma_place_seen(s, x, (w, c), (m, j, n->Int_0));
        }
        lemma_place_has_line(s, x, y, (w, c), (m, j));
    }
    assert forall|w: RunStart|
        (#[trigger] piece(w)).keys.ty.shape == seq![s.rows, s.most, s.wide] && piece(
            w,
        ).marked is Some by {
        reveal(typed_as);
    }
    reveal(takes_listed);
}

/// The numbers of one place.
proof fn lemma_place_has_line(
    s: TakenSizes,
    x: TakenValues,
    y: TakenWay,
    (w, c): (RunStart, int),
    (m, j): (int, int),
)
    requires
        y.comes_so(s, x) && w.exact && 0 <= m < s.rows && 0 <= j < s.most,
    ensures
        ({
            let n = told_at((x.at)(w), c, (m, j));
            let page_of = told_at((x.pages)(w), c, (m, n->Int_0 / s.page as int));
            let line = page_of->Int_0 * s.page + n->Int_0 % s.page as int;
            let kept = lines_of_codes(x.pools, (s.wide, s.codes, s.group));
            n is Int && 0 <= n->Int_0 < s.own() && page_of is Int && 0 <= page_of->Int_0 && (
            page_of->Int_0 + 1) * s.page <= x.lines && line_is_numbers(
                kept,
                (w, c),
                line,
                s.wide as int,
            ) ==> {
                &&& forall|e: int|
                    0 <= e < s.wide ==> #[trigger] at3((y.keys)(w), c, m, j, e) == (kept.number)(
                        w,
                        c,
                        line,
                        e,
                    )
                &&& at2((y.marked)(w), c, m, j) == HloNum::Int(0)
            }
        }),
{
    let n = told_at((x.at)(w), c, (m, j));
    let page_of = told_at((x.pages)(w), c, (m, n->Int_0 / s.page as int));
    let line = page_of->Int_0 * s.page + n->Int_0 % s.page as int;
    let (kept, z) = (lines_of_codes(x.pools, (s.wide, s.codes, s.group)), s.kept());
    if n is Int && 0 <= n->Int_0 < s.own() && page_of is Int && 0 <= page_of->Int_0 && (
    page_of->Int_0 + 1) * s.page <= x.lines && line_is_numbers(kept, (w, c), line, s.wide as int) {
        let (coded, turned) = (y.coded(s, x), y.turned(s, x));
        let of = (at_place(coded, w, c, m, j), at_place(turned, w, c, m, j));
        let (place, page) = ((m, j, n->Int_0), page_of->Int_0);
        let bytes = (x.pools.0, y.fetched.0, Element::U8, s.wide);
        let bits = (x.pools.1, y.fetched.1, Element::U16, s.behind());
        reveal(typed_as);
        assert forall|e: int| 0 <= e < s.wide implies #[trigger] kept_number(w, of, z, e) == (
        kept.number)(w, c, line, e) && kept_number(w, of, z, e) is Real by {
            lemma_groups_of_codes(z, (e, 0));
            if e < s.codes {
                let power = s.codes + e / s.group as int;
                lemma_bytes_of_line(s, x, bytes, (w, c), place, page, e);
                lemma_bytes_of_line(s, x, bytes, (w, c), place, page, power);
            } else {
                lemma_bytes_of_line(s, x, bits, (w, c), place, page, e - s.codes);
            }
            reveal(line_is_numbers);
            assert((kept.number)(w, c, line, e) is Real);
        }
        lemma_line_has_its_powers(w, of, z);
        assert(place_right((y.keys, y.marked), (coded, turned), z, w, (c, m, j))) by {
            reveal(makes_kept_rows);
        }
        assert(at2((y.marked)(w), c, m, j) == cell((y.marked)(w), c, m, j));
        assert forall|e: int| 0 <= e < s.wide implies #[trigger] at3((y.keys)(w), c, m, j, e) == (
        kept.number)(w, c, line, e) by {
            assert(kept_number(w, of, z, e) is Real);
            assert(deep((y.keys)(w), c, m, j, e) == kept_number(w, of, z, e));
        }
    }
}

// ---------------------------------------------------------------- Lists of a choice
/// Place `j` of row `m`'s list.
pub(crate) open spec fn listed_at(x: TakenValues, at: (RunStart, int), m: int) -> spec_fn(
    int,
) -> int {
    |j: int| told_at((x.at)(at.0), at.1, (m, j))->Int_0
}

/// **Row `m`'s list has each entry that row `t` has taken once, in their order, and -1
/// elsewhere.**
pub(crate) open spec fn lists_its_entries(
    s: TakenSizes,
    x: TakenValues,
    tr: Truths,
    at: (RunStart, int),
    m: int,
    t: int,
) -> bool {
    let n = listed_at(x, at, m);
    let many = 32 * tr.many;
    &&& forall|j: int| 0 <= j < s.most ==> (#[trigger] told_at((x.at)(at.0), at.1, (m, j))) is Int
    &&& forall|j: int|
        0 <= j < s.most && 0 <= #[trigger] n(j) ==> n(j) < many && tr.takes(at, t, n(j))
    &&& forall|i: int, j: int|
        0 <= i < j < s.most && 0 <= n(i) && 0 <= n(j) ==> #[trigger] n(i) < #[trigger] n(j)
    &&& forall|k: int| 0 <= k < many && #[trigger] tr.takes(at, t, k) ==> names(n, s.most as int, k)
}

/// The step's tables are right, `live` of its rows being there, and each group is of one request.
pub(crate) open spec fn is_a_step(
    a: BlocksAsked,
    l: RowsLaid,
    at: (RunStart, int),
    live: int,
) -> bool {
    StepAsks::Entries(a).lists_right(at, live) && of_one_request(
        l,
        StepAsks::Entries(a).call(at),
        at,
        live,
    )
}

/// **Each row that counts has such a list**, where the step's tables and what the row has taken are
/// right.
#[verifier::opaque]
pub(crate) open spec fn rows_listed(
    s: TakenSizes,
    x: TakenValues,
    a: BlocksAsked,
    l: RowsLaid,
) -> bool {
    a.taken matches Some(tr) && forall|at: (RunStart, int), live: int, m: int, closed: int|
        #![trigger StepAsks::Entries(a).lists_right(at, live), tr.right(at, l.row_at(at, (m, 0)), closed)]
        at.0.exact && is_a_step(a, l, at, live) && 0 <= m < s.rows && l.counts_at(at, (m, 0))
            && tr.right(at, l.row_at(at, (m, 0)), closed) ==> lists_its_entries(
            s,
            x,
            tr,
            at,
            m,
            l.row_at(at, (m, 0)),
        )
}

/// **Each row that counts has the pages that its request's list names**, where the step's tables
/// are right.
#[verifier::opaque]
pub(crate) open spec fn rows_have_pages(
    s: TakenSizes,
    x: TakenValues,
    a: BlocksAsked,
    l: RowsLaid,
) -> bool {
    forall|at: (RunStart, int), live: int, m: int, r: int, p: int|
        #![trigger StepAsks::Entries(a).lists_right(at, live), StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, 0)), r), told_at((x.pages)(at.0), at.1, (m, p))]
        at.0.exact && is_a_step(a, l, at, live) && 0 <= m < s.rows && l.counts_at(at, (m, 0))
            && StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, 0)), r) && 0 <= p < s.pages
            ==> told_at((x.pages)(at.0), at.1, (m, p)) == (a.far)(at.0, at.1).page_of(r, p)
}

/// The step's tables of entries are of these sizes, in each run on each chip.
#[verifier::opaque]
pub(crate) open spec fn tables_of_entries(s: TakenSizes, x: TakenValues, a: BlocksAsked) -> bool {
    forall|w: RunStart, c: int|
        #![trigger (a.far)(w, c)]
        {
            let far = (a.far)(w, c);
            far.chip == c && far.page == s.page && far.listed == s.pages && far.pages * s.page
                <= x.lines
        }
}

/// What a list of the truths says of one row that has no more than there are places.
proof fn lemma_list_there(
    of: (HloMeaning, HloMeaning),
    z: (u64, u64, u64),
    w: RunStart,
    (c, t): (int, int),
)
    requires
        lists_the_taken(of, z) && w.exact && 0 <= t < z.0,
        forall|p: int| 0 <= p < z.1 ==> (#[trigger] place_at((of.0)(w), c, t, p)) is Int,
        set_int_range(0, z.1 * 32).filter(
            |k: int| is_taken(opened_by(of.0, z.0, z.1)(w), c, t, k),
        ).len() <= z.2,
    ensures
        row_is_listed(opened_by(of.0, z.0, z.1)(w), (of.1)(w), (c, t), (z.1 * 32, z.2 as int)),
{
    reveal(lists_the_taken);
}

/// **A list of the bits that a row's words have set is such a list** ([`lists_the_taken`]):
/// row `m` of `words` has the words of the step's row `t`.
pub(crate) proof fn lemma_one_row_listed(
    s: TakenSizes,
    x: TakenValues,
    (tr, t): (Truths, int),
    (words, many): (HloMeaning, u64),
    at: (RunStart, int),
    (m, closed): (int, int),
)
    requires
        tr.many == many && tr.most <= s.most && at.0.exact && 0 <= m < s.rows,
        many * 32 <= u64::MAX && lists_the_taken((words, x.at), (s.rows, many, s.most)),
        tr.right(at, t, closed),
        forall|p: int|
            0 <= p < many ==> #[trigger] told_at(words(at.0), at.1, (m, p)) == at2(
                (tr.words)(at.0),
                at.1,
                t,
                p,
            ),
    ensures
        lists_its_entries(s, x, tr, at, m, t),
{
    let (w, c) = at;
    let on = opened_by(words, s.rows, many)(w);
    reveal(Truths::right);
    // A bit of the words is a truth of the row.
    assert forall|k: int| 0 <= k < 32 * many implies #[trigger] is_taken(on, c, m, k) == tr.takes(
        at,
        t,
        k,
    ) by {
        let (g, i) = (k / 32, k % 32);
        lemma_fundamental_div_mod(k, 32);
        let word = told_at(words(w), c, (m, g));
        assert(word == at2((tr.words)(w), c, t, g) && word is Int);
        lemma_opened(words, (s.rows, many), w, (c, m, g, i), word->Int_0);
        assert(cell(on, c, m, g * 32 + i) == (on.at)(c, seq![m, k]));
    }
    assert(set_int_range(0, many * 32).filter(|k: int| is_taken(on, c, m, k)) =~= tr.taken(at, t))
        by {
        assert forall|k: int| 0 <= k < 32 * many implies is_taken(on, c, m, k) == tr.takes(
            at,
            t,
            k,
        ) by {}
    }
    assert forall|p: int| 0 <= p < many implies (#[trigger] place_at(words(w), c, m, p)) is Int by {
        assert(place_at(words(w), c, m, p) == told_at(words(w), c, (m, p)));
        assert(at2((tr.words)(w), c, t, p) is Int);
    }
    let places = (x.at)(w);
    lemma_list_there((words, x.at), (s.rows, many, s.most), w, (c, m));
    let n = listed_at(x, at, m);
    assert forall|j: int| 0 <= j < s.most implies (#[trigger] told_at(
        places,
        c,
        (m, j),
    )) is Int by {
        assert(told_at(places, c, (m, j)) == place_at(places, c, m, j));
    }
    assert forall|j: int| 0 <= j < s.most && 0 <= #[trigger] n(j) implies n(j) < 32 * tr.many
        && tr.takes(at, t, n(j)) by {
        assert(n(j) == place_at(places, c, m, j)->Int_0);
        assert(is_taken(on, c, m, n(j)));
    }
    assert forall|i: int, j: int|
        0 <= i < j < s.most && 0 <= n(i) && 0 <= n(j) implies #[trigger] n(i) < #[trigger] n(j) by {
        assert(n(i) == place_at(places, c, m, i)->Int_0 && n(j) == place_at(
            places,
            c,
            m,
            j,
        )->Int_0);
    }
    assert forall|k: int| 0 <= k < 32 * tr.many && #[trigger] tr.takes(at, t, k) implies names(
        n,
        s.most as int,
        k,
    ) by {
        assert(is_taken(on, c, m, k));
        let j = choose|j: int|
            0 <= j < s.most && (#[trigger] place_at(places, c, m, j)) == HloNum::Int(k);
        assert(n(j) == k);
    }
}

// ---------------------------------------------------------------- The piece of a row
/// What a row sees at one of its places.
proof fn lemma_seen_is_entry(
    s: TakenSizes,
    x: TakenValues,
    (a, l, tr): (BlocksAsked, RowsLaid, Truths),
    q: PieceAt,
    (at, live): ((RunStart, int), int),
    (m, r, j): (int, int, int),
)
    requires
        s.fit() && at.0.exact && 0 < s.page && place_taken(s, x, q, at, (m, j)) && 0 <= m < s.rows
            && 0 <= j < s.most,
        a.entries == lines_of_codes(x.pools, (s.wide, s.codes, s.group)) && a.near.width == s.wide,
        l.counts == x.counts,
        tables_of_entries(s, x, a) && rows_have_pages(s, x, a, l),
        is_a_step(a, l, at, live) && l.counts_at(at, (m, 0)),
        StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, 0)), r),
        0 <= l.row_at(at, (m, 0)) < live && a.entries_known(at, r),
        lists_its_entries(s, x, tr, at, m, l.row_at(at, (m, 0))),
        tr.right(at, l.row_at(at, (m, 0)), (a.far)(at.0, at.1).has(l.row_at(at, (m, 0)))),
    ensures
        ({
            let n = listed_at(x, at, m)(j);
            &&& at3(q.sees, at.1, m, 0, j) == truth(0 <= n)
            &&& 0 <= n ==> {
                &&& n < (a.far)(at.0, at.1).has(l.row_at(at, (m, 0)))
                &&& forall|e: int|
                    0 <= e < s.wide ==> #[trigger] at3(q.keys, at.1, m, j, e) == a.number(
                        at,
                        r,
                        n,
                        e,
                    ) && a.number(at, r, n, e) is Real
                &&& q.marked matches Some(v) && at2(v, at.1, m, j) == HloNum::Int(0)
            }
        }),
{
    let ((w, c), t, far) = (at, l.row_at(at, (m, 0)), (a.far)(at.0, at.1));
    let n = listed_at(x, at, m)(j);
    assert(told_at((x.at)(w), c, (m, j)) == HloNum::Int(n));
    assert(told_at((l.counts)(w), c, (m, 0)) == truth(true));
    if 0 <= n {
        reveal(tables_of_entries);
        assert(tr.takes(at, t, n));
        assert(n < far.has(t)) by {
            reveal(Truths::right);
        }
        let p = n / s.page as int;
        assert(far.has(t) <= far.listed * far.page && (forall|p: int|
            0 <= p < far.listed ==> (#[trigger] far.page_of(r, p)) is Int && 0 <= far.page_of(
                r,
                p,
            )->Int_0 < far.pages)) by {
            reveal(EntryCall::right);
        }
        lemma_on_its_page(n, s.pages as int, s.page as int);
        assert(told_at((x.pages)(w), c, (m, p)) == far.page_of(r, p)) by {
            reveal(rows_have_pages);
        }
        lemma_mul_inequality(far.page_of(r, p)->Int_0 + 1, far.pages, s.page as int);
        let line = far.line(r, n);
        let page_of = told_at((x.pages)(w), c, (m, p))->Int_0;
        assert(n < s.own() && (page_of + 1) * s.page <= x.lines);
        assert(line == page_of * s.page + n % s.page as int);
        assert forall|e: int| 0 <= e < s.wide implies (#[trigger] (a.entries.number)(
            w,
            c,
            line,
            e,
        )) is Real by {
            reveal(BlocksAsked::entries_known);
            assert(a.number(at, r, n, e) is Real);
        }
        assert(line_is_numbers(a.entries, at, line, s.wide as int)) by {
            reveal(line_is_numbers);
        }
        assert forall|e: int| 0 <= e < s.wide implies #[trigger] at3(q.keys, c, m, j, e)
            == a.number(at, r, n, e) && a.number(at, r, n, e) is Real by {
            assert((a.entries.number)(w, c, line, e) is Real);
        }
    }
}

/// **One row's piece shows its entries.**
proof fn lemma_row_shows(
    s: TakenSizes,
    x: TakenValues,
    (a, l, tr): (BlocksAsked, RowsLaid, Truths),
    (z, q): (RoundSizes, PieceAt),
    (at, live): ((RunStart, int), int),
    (m, r): (int, int),
)
    requires
        s.fit() && at.0.exact && 0 < s.page && 0 <= m < s.rows && z.rows == 1 && z.places == s.most
            && z.width == s.wide,
        forall|j: int| 0 <= j < s.most ==> #[trigger] place_taken(s, x, q, at, (m, j)),
        a.entries == lines_of_codes(x.pools, (s.wide, s.codes, s.group)) && a.near.width == s.wide,
        a.taken == Some(tr) && l.counts == x.counts,
        tables_of_entries(s, x, a) && rows_have_pages(s, x, a, l),
        is_a_step(a, l, at, live) && l.counts_at(at, (m, 0)),
        StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, 0)), r),
        0 <= l.row_at(at, (m, 0)) < live && a.entries_known(at, r),
        lists_its_entries(s, x, tr, at, m, l.row_at(at, (m, 0))),
        tr.right(at, l.row_at(at, (m, 0)), (a.far)(at.0, at.1).has(l.row_at(at, (m, 0)))),
    ensures
        shows_its_entries(a, l, at, (m, 0, r), (z, q)),
{
    let ((w, c), t) = (at, l.row_at(at, (m, 0)));
    let (n, has) = (listed_at(x, at, m), (a.far)(w, c).has(t));
    assert forall|j: int| 0 <= j < s.most implies #[trigger] at3(q.sees, c, m, 0, j) == truth(
        0 <= n(j),
    ) && (0 <= n(j) ==> n(j) < has) by {
        assert(place_taken(s, x, q, at, (m, j)));
        lemma_seen_is_entry(s, x, (a, l, tr), q, (at, live), (m, r, j));
    }
    assert forall|j: int| 0 <= j < s.most && is_read(z, q, c, m, j) implies 0 <= #[trigger] n(
        j,
    ) by {
        let b = choose|b: int|
            0 <= b < z.rows && #[trigger] at3(q.sees, c, m, b, j) == HloNum::Int(1);
        assert(b == 0);
    }
    assert forall|j: int, e: int|
        0 <= j < z.places && 0 <= e < z.width && is_read(z, q, c, m, j) implies (#[trigger] at3(
        q.keys,
        c,
        m,
        j,
        e,
    )) is Real by {
        assert(0 <= n(j) && place_taken(s, x, q, at, (m, j)));
        lemma_seen_is_entry(s, x, (a, l, tr), q, (at, live), (m, r, j));
    }
    if q.marked is Some {
        assert forall|j: int| 0 <= j < z.places && is_read(z, q, c, m, j) implies #[trigger] at2(
            q.marked->0,
            c,
            m,
            j,
        ) == HloNum::Int(0) by {
            assert(0 <= n(j) && place_taken(s, x, q, at, (m, j)));
            lemma_seen_is_entry(s, x, (a, l, tr), q, (at, live), (m, r, j));
        }
    }
    assert forall|h: int, f: spec_fn(Tensor) -> real| #[trigger]
        shown(z, q, HeadAt { c, m, b: 0, h }).over(f) == over_its_entries(a, at, (t, r), f) by {
        lemma_row_sums_up(s, x, (a, l, tr), (z, q), (at, live), (m, r), (h, f));
    }
}

/// The sum over the row's places is the sum over its closed entries that it has taken.
proof fn lemma_row_sums_up(
    s: TakenSizes,
    x: TakenValues,
    (a, l, tr): (BlocksAsked, RowsLaid, Truths),
    (z, q): (RoundSizes, PieceAt),
    (at, live): ((RunStart, int), int),
    (m, r): (int, int),
    (h, f): (int, spec_fn(Tensor) -> real),
)
    requires
        s.fit() && at.0.exact && 0 < s.page && 0 <= m < s.rows && z.rows == 1 && z.places == s.most
            && z.width == s.wide,
        forall|j: int| 0 <= j < s.most ==> #[trigger] place_taken(s, x, q, at, (m, j)),
        a.entries == lines_of_codes(x.pools, (s.wide, s.codes, s.group)) && a.near.width == s.wide,
        a.taken == Some(tr) && l.counts == x.counts,
        tables_of_entries(s, x, a) && rows_have_pages(s, x, a, l),
        is_a_step(a, l, at, live) && l.counts_at(at, (m, 0)),
        StepAsks::Entries(a).call(at).is_row_of(l.row_at(at, (m, 0)), r),
        0 <= l.row_at(at, (m, 0)) < live && a.entries_known(at, r),
        lists_its_entries(s, x, tr, at, m, l.row_at(at, (m, 0))),
        tr.right(at, l.row_at(at, (m, 0)), (a.far)(at.0, at.1).has(l.row_at(at, (m, 0)))),
    ensures
        shown(z, q, HeadAt { c: at.1, m, b: 0, h }).over(f) == over_its_entries(
            a,
            at,
            (l.row_at(at, (m, 0)), r),
            f,
        ),
{
    let ((w, c), t) = (at, l.row_at(at, (m, 0)));
    let (n, has) = (listed_at(x, at, m), (a.far)(w, c).has(t));
    let taken = |k: int| a.reads(at, t, k);
    let made = |k: int| f(a.entry(at, r, k));
    let places = shown(z, q, HeadAt { c, m, b: 0, h });
    assert(has <= 32 * tr.many) by {
        reveal(Truths::right);
    }
    assert forall|j: int| 0 <= j < s.most && 0 <= #[trigger] n(j) implies n(j) < has && taken(
        n(j),
    ) by {
        assert(place_taken(s, x, q, at, (m, j)));
        lemma_seen_is_entry(s, x, (a, l, tr), q, (at, live), (m, r, j));
    }
    assert forall|k: int| 0 <= k < has && #[trigger] taken(k) implies names(
        n,
        s.most as int,
        k,
    ) by {
        assert(tr.takes(at, t, k));
    }
    lemma_gathered(n, s.most as int, taken, made, has);
    let by_place = |j: int|
        if 0 <= n(j) {
            made(n(j))
        } else {
            0real
        };
    let seen = |j: int|
        if (places.sees)(j) {
            f((places.key)(j))
        } else {
            0real
        };
    assert forall|j: int| 0 <= j < s.most implies #[trigger] seen(j) == by_place(j) by {
        assert(place_taken(s, x, q, at, (m, j)));
        lemma_seen_is_entry(s, x, (a, l, tr), q, (at, live), (m, r, j));
        assert((q.sees.at)(c, seq![m, 0, j]) == at3(q.sees, c, m, 0, j));
        if 0 <= n(j) {
            assert((places.key)(j) =~= a.entry(at, r, n(j))) by {
                assert forall|e: int| 0 <= e < s.wide implies #[trigger] (places.key)(j)[e]
                    == a.entry(at, r, n(j))[e] by {
                    assert(at3(q.keys, c, m, j, e) == a.number(at, r, n(j), e));
                }
            }
        }
    }
    lemma_sum_range_ext(seen, by_place, 0, s.most as int);
    let (by_truth, asked) = (
        |k: int|
            if taken(k) {
                made(k)
            } else {
                0real
            },
        |k: int|
            if a.reads(at, t, k) {
                f(a.entry(at, r, k))
            } else {
                0real
            },
    );
    lemma_sum_range_ext(by_truth, asked, 0, has);
}

/// **The piece of entries taken by their lists is the one that the attention asks**, for rows that
/// are laid alone.
pub(crate) proof fn lemma_taken_piece(
    s: TakenSizes,
    x: TakenValues,
    (a, l): (BlocksAsked, RowsLaid),
    z: RoundSizes,
    piece: spec_fn(RunStart) -> PieceAt,
)
    requires
        takes_listed(s, x, piece) && s.fit() && 0 < s.page,
        l.groups == s.rows && l.many == 1 && l.counts == x.counts,
        z.rows == 1 && z.width == s.wide && a.near.width == s.wide,
        a.entries == lines_of_codes(x.pools, (s.wide, s.codes, s.group)),
        tables_of_entries(s, x, a) && rows_have_pages(s, x, a, l) && rows_listed(s, x, a, l),
    ensures
        piece_of_entries(a, l, z, piece),
{
    let asks = StepAsks::Entries(a);
    assert forall|at: (RunStart, int), live: int, m: int, p: int, r: int|
        #![trigger of_one_request(l, asks.call(at), at, live), asks.call(at).is_row_of(l.row_at(at, (m, p)), r)]
        at.0.exact && asks.lists_right(at, live) && of_one_request(l, asks.call(at), at, live) && 0
            <= m < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)) && asks.call(
            at,
        ).is_row_of(l.row_at(at, (m, p)), r) && a.entries_known(at, r) && a.choice_known(
            at,
            r,
        ) implies shows_its_entries(
        a,
        l,
        at,
        (m, p, r),
        (with_places(z, piece(at.0)), piece(at.0)),
    ) by {
        assert(p == 0);
        let (q, t) = (piece(at.0), l.row_at(at, (m, 0)));
        assert(is_a_step(a, l, at, live));
        assert(a.taken is Some) by {
            reveal(rows_listed);
        }
        let tr = a.taken->0;
        let has = (a.far)(at.0, at.1).has(t);
        assert(0 <= t < live) by {
            reveal(of_one_request);
            assert(stands_with_the_first(l, asks.call(at), at, live, (m, 0)));
        }
        assert(tr.right(at, t, has)) by {
            reveal(BlocksAsked::choice_known);
        }
        assert(lists_its_entries(s, x, tr, at, m, t)) by {
            reveal(rows_listed);
        }
        assert(with_places(z, q).places == s.most && (forall|j: int|
            0 <= j < s.most ==> #[trigger] place_taken(s, x, q, at, (m, j)))) by {
            reveal(takes_listed);
        }
        lemma_row_shows(s, x, (a, l, tr), (with_places(z, q), q), (at, live), (m, r));
    }
    reveal(piece_of_entries);
}

} // verus!
