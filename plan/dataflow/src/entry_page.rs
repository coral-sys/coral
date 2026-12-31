//! Values in a page pool: **which page a request's table row names at entry `p`, when its oldest
//! pages have left.**
//!
//! A request's row of the page table lists the pages that it still holds, oldest first. Where a
//! store keeps every page, entry `p` is page `p` of the request. Where old pages leave, entry `p`
//! is page `p + first[s]`, and `first[s]` is one word a request: how many of its pages have left.
//! So position `x` of request `s` lies at entry `p`, in row `r` of that page, exactly where
//!
//! ```text
//! 0 <= r < rows   and   x == rows * (p + first[s]) + r          (`lies_at`)
//! ```
//!
//! This is said once. Every text of the values check that puts a position at an entry has one word
//! for it, `first[s]` times `rows`, with the sign of `rows * p` in that text (`left_words`). A
//! store that keeps every page names no such table (`None`), and the text has no such word
//! (`lemma_no_table`).
//!
//! Positions stay the request's own, counted from its first token. So names, lengths and counts do
//! not change, and a fact of one record and a fact of a later one speak of one position though they
//! find it at two entries (`coral_math::index::lemma_page_entry_moves`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::kv_terms::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::BufferIx;
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_is_distributive_add, lemma_mul_unary_negation};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The table of how many pages of each request have left: word `at + s` of buffer `buffer`.
#[derive(Clone, Copy)]
pub struct ReleasedPageCounts {
    /// The buffer.
    pub buffer: u64,
    /// The word of batched request 0.
    pub at: i64,
    /// The kind of its words.
    pub kind: WordKindData,
}

/// The word `first[pt[row]]`.
// verus-lint: allow(no-new-open-spec): one word, which the engine compares with its own table's
pub open spec fn released_count_word(f: ReleasedPageCounts, row: nat) -> Word {
    Word {
        buffer: BufferId(f.buffer as nat),
        index: Linear {
            constant: f.at as int,
            terms: seq![(1int, Var::Dim(DimId(row)))],
            stride_terms: seq![],
        },
        kind: f.kind.den(),
    }
}

/// **What the pages that have left add to a sum**: `k * first[pt[row]]`, and nothing where every
/// page stays.
// verus-lint: allow(no-new-open-spec): one word or none, which each text appends
pub open spec fn left_words(f: Option<ReleasedPageCounts>, k: int, row: nat) -> Seq<(int, Word)> {
    match f {
        None => seq![],
        Some(w) => seq![(k, released_count_word(w, row))],
    }
}

/// How many pages of request `s` have left; `None` where the word is not there.
// verus-lint: allow(no-new-open-spec): one word, or 0
pub open spec fn first_page(m: Mem, args: Args, f: Option<ReleasedPageCounts>, s: int) -> Option<
    int,
> {
    match f {
        None => Some(0),
        Some(w) => word_value(m, args, seq![s], released_count_word(w, 0)),
    }
}

/// **Position `x` lies in row `r` of the page that entry `p` names**, for a request of which
/// `first` pages have left.
// verus-lint: allow(no-new-open-spec): the one statement, which every place unfolds
pub open spec fn lies_at(rows: int, first: int, x: int, p: int, r: int) -> bool {
    0 <= r < rows && x == rows * (p + first) + r
}

/// The coordinates of a point: the position, the batched request, the entry and the row in the
/// page.
pub struct PlaceDims {
    /// The position.
    pub pos: nat,
    /// The batched request.
    pub row: nat,
    /// The entry.
    pub entry: nat,
    /// The row in the page.
    pub cell: nat,
}

/// `sign * (x - rows * (p + first[s]) - r)`: with the two signs, the guards that say `lies_at`.
// verus-lint: allow(no-new-open-spec): one term, compared whole
pub open spec fn place_guard(
    f: Option<ReleasedPageCounts>,
    rows: int,
    d: PlaceDims,
    sign: int,
) -> Affine {
    Affine {
        linear: Linear {
            constant: 0,
            terms: seq![
                (sign, Var::Dim(DimId(d.pos))),
                (-(sign * rows), Var::Dim(DimId(d.entry))),
                (-sign, Var::Dim(DimId(d.cell))),
            ],
            stride_terms: seq![],
        },
        words: left_words(f, -(sign * rows), d.row),
    }
}

/// The word `first[pt[row]]` as plan data.
pub fn first_word_data(f: &ReleasedPageCounts, row: u64) -> (r: WordData)
    ensures
        r.den() == released_count_word(*f, row as nat),
{
    let index = LinearData {
        constant: f.at,
        terms: vec![(1, VarData::Dim(row))],
        stride_terms: vec![],
    };
    let r = WordData { buffer: BufferIx(f.buffer), index, kind: f.kind };
    proof {
        assert(r.den().index.terms =~= released_count_word(*f, row as nat).index.terms);
        assert(r.den().index.stride_terms =~= released_count_word(
            *f,
            row as nat,
        ).index.stride_terms);
    }
    r
}

/// `left_words` as plan data.
pub fn left_words_x(f: &Option<ReleasedPageCounts>, k: i64, row: u64) -> (r: Vec<(i64, WordData)>)
    ensures
        r@.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())) == left_words(
            *f,
            k as int,
            row as nat,
        ),
{
    let mut r: Vec<(i64, WordData)> = Vec::new();
    if let Some(w) = f {
        r.push((k, first_word_data(w, row)));
    }
    proof {
        assert(r@.map_values(|w: (i64, WordData)| (w.0 as int, w.1.den())) =~= left_words(
            *f,
            k as int,
            row as nat,
        ));
    }
    r
}

/// `place_guard` as plan data, for coordinates `d` (the position, the batched request, the entry,
/// the row in the page); `down`: with the sign -1.
pub fn place_guard_data(
    f: &Option<ReleasedPageCounts>,
    rows: i64,
    d: (u64, u64, u64, u64),
    down: bool,
) -> (r: AffineData)
    requires
        rows > 0,
    ensures
        r.den() == place_guard(
            *f,
            rows as int,
            PlaceDims { pos: d.0 as nat, row: d.1 as nat, entry: d.2 as nat, cell: d.3 as nat },
            if down {
                -1
            } else {
                1
            },
        ),
{
    let (s, n) = if down {
        (-1i64, rows)
    } else {
        (1i64, -rows)
    };
    let terms = vec![(s, VarData::Dim(d.0)), (n, VarData::Dim(d.2)), (-s, VarData::Dim(d.3))];
    let r = AffineData {
        linear: LinearData { constant: 0, terms, stride_terms: vec![] },
        words: left_words_x(f, n, d.1),
    };
    proof {
        let g = place_guard(
            *f,
            rows as int,
            PlaceDims { pos: d.0 as nat, row: d.1 as nat, entry: d.2 as nat, cell: d.3 as nat },
            s as int,
        );
        assert(1 * rows == rows && (-1) * rows == -rows);
        assert(-(s * rows) == n);
        assert(r.den().linear.terms =~= g.linear.terms);
        assert(r.den().linear.stride_terms =~= g.linear.stride_terms);
    }
    r
}

/// The table of the first guard that has the shape of a place guard with a word. Only a guess: the
/// checks compare whole guards.
pub fn find_released_page_counts(gs: &Vec<AffineData>) -> (r: Option<ReleasedPageCounts>) {
    let mut k: usize = 0;
    while k < gs.len()
        decreases gs@.len() - k,
    {
        let a = &gs[k];
        if a.linear.terms.len() == 3 && a.words.len() == 1 {
            let w = &a.words[0].1;
            return Some(
                ReleasedPageCounts { buffer: w.buffer.0, at: w.index.constant, kind: w.kind },
            );
        }
        k += 1;
    }
    None
}

// ---------------------------------------------------------------- One word more
/// A sum of words reads the first `n` alike in a longer list.
proof fn lemma_first_words(
    m: Mem,
    args: Args,
    pt: Point,
    ws: Seq<(int, Word)>,
    more: Seq<(int, Word)>,
    n: nat,
)
    requires
        n <= ws.len(),
    ensures
        sum_words(m, args, pt, ws + more, n) == sum_words(m, args, pt, ws, n),
    decreases n,
{
    if n > 0 {
        lemma_first_words(m, args, pt, ws, more, (n - 1) as nat);
        assert((ws + more)[n - 1] == ws[n - 1]);
    }
}

/// **No table, no word**: the text stays as it is.
pub proof fn lemma_no_table(ws: Seq<(int, Word)>, k: int, row: nat)
    ensures
        ws + left_words(None, k, row) == ws,
{
    assert(ws + left_words(None, k, row) =~= ws);
}

/// One word more at the end of a list.
proof fn lemma_word_more(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, kw: (int, Word))
    ensures
        sum_words(m, args, pt, ws + seq![kw], ws.len() + 1) == match (
            sum_words(m, args, pt, ws, ws.len()),
            word_value(m, args, pt, kw.1),
        ) {
            (Some(v), Some(y)) => Some(v + kw.0 * y),
            _ => None::<int>,
        },
{
    lemma_first_words(m, args, pt, ws, seq![kw], ws.len());
    assert((ws + seq![kw])[ws.len() as int] == kw);
}

/// The word of a point is its batched request's.
pub proof fn lemma_first_word(m: Mem, args: Args, pt: Point, f: ReleasedPageCounts, row: nat)
    requires
        row < pt.len(),
    ensures
        word_value(m, args, pt, released_count_word(f, row)) == first_page(
            m,
            args,
            Some(f),
            pt[row as int],
        ),
{
    let q = seq![pt[row as int]];
    lemma_lin1(args, pt, f.at as int, (1, row));
    lemma_lin1(args, q, f.at as int, (1, 0));
    lemma_word_eq(m, args, (pt, released_count_word(f, row)), (q, released_count_word(f, 0)));
}

/// **What the one word does to any text**: the value is the text's plus `k` times the pages that
/// have left, and there is one exactly where the text and the word have one.
pub proof fn lemma_left_words(
    m: Mem,
    args: Args,
    pt: Point,
    a: Affine,
    f: Option<ReleasedPageCounts>,
    k: int,
    row: nat,
)
    requires
        row < pt.len(),
    ensures
        eval_affine(
            m,
            args,
            pt,
            Affine { linear: a.linear, words: a.words + left_words(f, k, row) },
        ) == match (eval_affine(m, args, pt, a), first_page(m, args, f, pt[row as int])) {
            (Some(v), Some(y)) => Some(v + k * y),
            _ => None::<int>,
        },
{
    // Hidden: 333,490 with it, 411,050 without (dearest of four seeds).
    hide(word_value);
    hide(eval_linear);
    hide(sum_words);
    match f {
        None => {
            lemma_no_table(a.words, k, row);
            assert(k * 0 == 0);
        },
        Some(w) => {
            lemma_first_word(m, args, pt, w, row);
            lemma_word_more(m, args, pt, a.words, (k, released_count_word(w, row)));
        },
    }
}

/// The value of a place guard.
pub proof fn lemma_place_guard(
    m: Mem,
    args: Args,
    pt: Point,
    f: Option<ReleasedPageCounts>,
    rows: int,
    d: PlaceDims,
    sign: int,
)
    requires
        d.pos < pt.len() && d.row < pt.len() && d.entry < pt.len() && d.cell < pt.len(),
    ensures
        eval_affine(m, args, pt, place_guard(f, rows, d, sign)) == match first_page(
            m,
            args,
            f,
            pt[d.row as int],
        ) {
            Some(y) => Some(
                sign * pt[d.pos as int] - (sign * rows) * (pt[d.entry as int] + y) - sign
                    * pt[d.cell as int],
            ),
            None => None::<int>,
        },
{
    let g = place_guard(f, rows, d, sign);
    let (k, p) = (sign * rows, pt[d.entry as int]);
    let a = Affine { linear: g.linear, words: seq![] };
    lemma_lin3(args, pt, 0, ((sign, d.pos), (-k, d.entry), (-sign, d.cell)));
    lemma_aff_w0(m, args, pt, g.linear);
    lemma_left_words(m, args, pt, a, f, -k, d.row);
    assert(a.words + g.words =~= g.words);
    lemma_mul_unary_negation(k, p);
    lemma_mul_unary_negation(sign, pt[d.cell as int]);
    if let Some(y) = first_page(m, args, f, pt[d.row as int]) {
        lemma_mul_unary_negation(k, y);
        lemma_mul_is_distributive_add(k, p, y);
    }
}

// ---------------------------------------------------------------- What it means
/// **The two guards say `lies_at`**, at a point whose row in the page is one: each has a value
/// exactly where the word has one, and both hold exactly where the position lies there.
pub proof fn lemma_guards_say(
    m: Mem,
    args: Args,
    pt: Point,
    f: Option<ReleasedPageCounts>,
    rows: int,
    d: PlaceDims,
)
    requires
        d.pos < pt.len() && d.row < pt.len() && d.entry < pt.len() && d.cell < pt.len(),
        0 <= pt[d.cell as int] < rows,
    ensures
        eval_affine(m, args, pt, place_guard(f, rows, d, 1)) is Some <==> first_page(
            m,
            args,
            f,
            pt[d.row as int],
        ) is Some,
        eval_affine(m, args, pt, place_guard(f, rows, d, -1)) is Some <==> first_page(
            m,
            args,
            f,
            pt[d.row as int],
        ) is Some,
        ((eval_affine(m, args, pt, place_guard(f, rows, d, 1)) matches Some(v) && v >= 0) && (
        eval_affine(m, args, pt, place_guard(f, rows, d, -1)) matches Some(v) && v >= 0)) <==> (
        first_page(m, args, f, pt[d.row as int]) matches Some(y) && lies_at(
            rows,
            y,
            pt[d.pos as int],
            pt[d.entry as int],
            pt[d.cell as int],
        )),
{
    lemma_place_guard(m, args, pt, f, rows, d, 1);
    lemma_place_guard(m, args, pt, f, rows, d, -1);
    if let Some(y) = first_page(m, args, f, pt[d.row as int]) {
        let z = pt[d.entry as int] + y;
        lemma_mul_unary_negation(rows, z);
        assert(1 * rows == rows && (-1) * rows == -rows);
    }
}

} // verus!
