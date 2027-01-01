//! **The two families of the cache write's `Apart` fact, as the numbers that their terms stand
//! for**, and the fact's shape, which is checked once for each plan.
//!
//! - The right family: the cached positions that a request had before the step, `r + C * bt[s, p]`
//!   for each position below the request's old length. Entry `p` of its row of the block table is
//!   its page `p`, or, where old pages leave the front of the table, page `first[s] + p`
//!   (`KvIds::first`). A page that has left may belong to another request, and no fact speaks of
//!   it.
//! - The left family: the cached positions that this step writes, each named by the slot word of
//!   its token.
//!
//! That no cached position is in both is `cells_apart::lemma_kv_fact_cells`, from the cells that
//! the record was checked with.
#![allow(
    clippy::vec_init_then_push,
    clippy::len_zero,
    clippy::question_mark,
    reason = "verified exec code keeps the forms Verus has specifications for"
)]
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        dead_code,
        reason = "ghost structs, read only by specs and proofs, erased by plain cargo"
    )
)]
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::affines_den;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::names_slots;
#[cfg(verus_keep_ghost)]
use {
    super::page_words::{buffer_word, lemma_buffer_word, old_length, table_word},
    super::Upload,
    coral_spec::execution::memory::{
        eval_affine, eval_linear, guards_defined, guards_hold, in_box, sum_strides, sum_terms,
        sum_words, var_val, word_value, Affine, Args, BufferId, DimId, Family, Linear, Mem,
        MemAssert, Point, Var, Word,
    },
    vstd::arithmetic::mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add, lemma_mul_nonnegative,
    },
};
use coral_plan_ir::data::{AffineData, AssertData, FamilyData, LinearData, VarData, WordData};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_units::paged_read::TableAt;
use coral_spec::execution::memory::ParamId;
use super::page_words::PageTables;
use coral_plan_analysis::int_pass::int_fact_eq;
use vstd::prelude::*;

pub mod cells_apart;
pub mod slot_fact;

verus! {

/// A family is defined over its box at the upload's end: every guard evaluates, and so does the
/// value where they hold.
#[verifier::opaque]
pub open spec fn family_defined(up: Upload, f: Family) -> bool {
    forall|pt: Point| #[trigger]
        in_box(up.args@, pt, f.rank, f.bounds) ==> guards_defined(up.end@, up.args@, pt, f.guards)
            && (guards_hold(up.end@, up.args@, pt, f.guards) ==> eval_affine(
            up.end@,
            up.args@,
            pt,
            f.value,
        ) is Some)
}

// ---------------------------------------------------------------- The cache write's fact, as its
// terms are written
/// A linear term: constant `c` and the terms `ts`, no stride terms.
pub closed spec fn lin(c: int, ts: Seq<(int, Var)>) -> Linear {
    Linear { constant: c, terms: ts, stride_terms: Seq::empty() }
}

/// Coordinate `k`.
pub closed spec fn dim(k: nat) -> Var {
    Var::Dim(DimId(k))
}

/// The word of buffer `b` of kind `kind` at index `idx`.
pub closed spec fn buffer_word_term(b: BufferIx, idx: Linear, kind: WordKindData) -> Word {
    Word { buffer: BufferId(b.0 as nat), index: idx, kind: kind.den() }
}

/// `coef` times the first page that a batched request still lists, as one more word of a guard; the
/// request is coordinate `d`. No word where a store keeps all pages.
pub closed spec fn first_page_words(
    first: Option<TableAt>,
    kind: WordKindData,
    coef: int,
    d: nat,
) -> Seq<(int, Word)> {
    match first {
        Some(f) => seq![
            (coef, buffer_word_term(BufferIx(f.buf), lin(f.at as int, seq![(1, dim(d))]), kind)),
        ],
        None => Seq::empty(),
    }
}

/// The first page that batched request `s` still lists, as the staged words say it; page 0 where a
/// store keeps all pages.
// verus-lint: allow(no-new-open-spec): one word, or none
pub open spec fn first_page(
    m: Mem,
    args: Args,
    first: Option<TableAt>,
    kind: WordKindData,
    s: int,
) -> Option<int> {
    match first {
        Some(f) => table_word(m, args, f, kind, s),
        None => Some(0),
    }
}

/// **The right family of the cache write's `Apart` fact** (of `kv_store`, by `slots_of`): point
/// `(s, p, r)` over `[S, W, C]`, guard `-1 - C p - r + len[s] - T[s+1] + T[s] >= 0`, value
/// `r + C * bt[W s + p]`. With `first` the guard has `- C * first[s]` too (`kv_store_slid`).
pub closed spec fn kv_right_family(
    t: PageTables,
    reqs: ParamId,
    c: int,
    first: Option<TableAt>,
) -> Family {
    Family {
        rank: 3,
        bounds: seq![
            lin(0, seq![(1, Var::Param(reqs))]),
            lin(t.width, Seq::empty()),
            lin(c, Seq::empty()),
        ],
        guards: seq![kv_guard(t, c, first)],
        value: kv_value(t, c),
    }
}

/// The right family's guard: `-1 - C p - r + len[s] - T[s+1] + T[s]`, and `- C * first[s]` where
/// there is one.
pub closed spec fn kv_guard(t: PageTables, c: int, first: Option<TableAt>) -> Affine {
    Affine {
        linear: lin(-1, seq![(-c, dim(1)), (-1, dim(2))]),
        words: seq![
            (
                1,
                buffer_word_term(
                    BufferIx(t.lens.buf),
                    lin(t.lens.at as int, seq![(1, dim(0))]),
                    t.kind,
                ),
            ),
            (
                -1,
                buffer_word_term(
                    BufferIx(t.starts.buf),
                    lin(t.starts.at + 1, seq![(1, dim(0))]),
                    t.kind,
                ),
            ),
            (
                1,
                buffer_word_term(
                    BufferIx(t.starts.buf),
                    lin(t.starts.at as int, seq![(1, dim(0))]),
                    t.kind,
                ),
            ),
        ] + first_page_words(first, t.kind, -c, 0),
    }
}

/// The right family's value: `r + C * bt[W s + p]`.
pub closed spec fn kv_value(t: PageTables, c: int) -> Affine {
    Affine {
        linear: lin(0, seq![(1, dim(2))]),
        words: seq![
            (c, buffer_word_term(t.block, lin(0, seq![(t.width, dim(0)), (1, dim(1))]), t.kind)),
        ],
    }
}

/// The words that the right family reads are there at the upload's end: the lengths of the batched
/// requests, their starts (one more), their first pages, and the whole block table.
pub closed spec fn kv_words_there(up: Upload, t: PageTables, first: Option<TableAt>) -> bool {
    &&& forall|i: int|
        0 <= i < t.rows ==> #[trigger] table_word(up.end@, up.args@, t.lens, t.kind, i) is Some
    &&& forall|i: int|
        0 <= i <= t.rows ==> #[trigger] table_word(up.end@, up.args@, t.starts, t.kind, i) is Some
    &&& forall|i: int|
        0 <= i < t.rows ==> #[trigger] first_page(up.end@, up.args@, first, t.kind, i) is Some
    &&& forall|i: int|
        0 <= i < t.width * t.rows ==> #[trigger] buffer_word(
            up.end@,
            up.args@,
            t.block,
            t.kind,
            i,
        ) is Some
}

/// A linear term with one term and no stride terms evaluates to its constant plus that term.
proof fn lemma_linear_one_term(args: Args, pt: Point, l: Linear, x0: int)
    requires
        l.terms.len() == 1,
        l.stride_terms.len() == 0,
        var_val(args, pt, l.terms[0].1) == Some(x0),
    ensures
        eval_linear(args, pt, l) == Some(l.constant + l.terms[0].0 * x0),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

/// A linear term with two terms and no stride terms evaluates to its constant plus both.
proof fn lemma_linear_two_terms(args: Args, pt: Point, l: Linear, x0: int, x1: int)
    requires
        l.terms.len() == 2,
        l.stride_terms.len() == 0,
        var_val(args, pt, l.terms[0].1) == Some(x0),
        var_val(args, pt, l.terms[1].1) == Some(x1),
    ensures
        eval_linear(args, pt, l) == Some(l.constant + l.terms[0].0 * x0 + l.terms[1].0 * x1),
{
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    assert(sum_terms(args, pt, l.terms, 0) == Some(0int));
    assert(sum_terms(args, pt, l.terms, 1) == Some(l.terms[0].0 * x0));
    assert(sum_strides(args, pt, l.stride_terms, 0) == Some(0int));
}

/// One loaded word: `sum_words` over a single word is its coefficient times the word.
proof fn lemma_sum_one_word(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, x0: int)
    requires
        ws.len() == 1,
        word_value(m, args, pt, ws[0].1) == Some(x0),
    ensures
        sum_words(m, args, pt, ws, 1) == Some(ws[0].0 * x0),
{
    reveal_with_fuel(sum_words, 2);
}

/// One more loaded word, at the end.
proof fn lemma_sum_words_last(
    m: Mem,
    args: Args,
    pt: Point,
    ws: Seq<(int, Word)>,
    n: nat,
    s: int,
    x: int,
)
    requires
        n < ws.len(),
        sum_words(m, args, pt, ws, n) == Some(s),
        word_value(m, args, pt, ws[n as int].1) == Some(x),
    ensures
        sum_words(m, args, pt, ws, n + 1) == Some(s + ws[n as int].0 * x),
{
    reveal_with_fuel(sum_words, 2);
}

/// Three loaded words, the first of `ws`: `sum_words` over them is the sum of each coefficient
/// times its word.
proof fn lemma_sum_three_words(
    m: Mem,
    args: Args,
    pt: Point,
    ws: Seq<(int, Word)>,
    x0: int,
    x1: int,
    x2: int,
)
    requires
        ws.len() >= 3,
        word_value(m, args, pt, ws[0].1) == Some(x0),
        word_value(m, args, pt, ws[1].1) == Some(x1),
        word_value(m, args, pt, ws[2].1) == Some(x2),
    ensures
        sum_words(m, args, pt, ws, 3) == Some(ws[0].0 * x0 + ws[1].0 * x1 + ws[2].0 * x2),
{
    reveal_with_fuel(sum_words, 4);
}

/// A point of the right family's box: its coordinates are in range, and so is its block-table
/// index.
proof fn lemma_kv_right_box(
    c: int,
    up: Upload,
    t: PageTables,
    reqs: ParamId,
    first: Option<TableAt>,
    pt: Point,
)
    requires
        c > 0,
        up.args@.ints.contains_key(reqs),
        up.args@.ints[reqs] <= t.rows,
        in_box(up.args@, pt, 3, kv_right_family(t, reqs, c, first).bounds),
    ensures
        pt.len() == 3,
        0 <= pt[0] < t.rows && 0 <= pt[1] < t.width && 0 <= pt[2] < c,
        0 <= t.width * pt[0] + pt[1] < t.width * t.rows,
{
    let f = kv_right_family(t, reqs, c, first);
    let args = up.args@;
    let (r, j) = (pt[0], pt[1]);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    lemma_linear_one_term(args, pt, f.bounds[0], args.ints[reqs]);
    assert(eval_linear(args, pt, f.bounds[0]) == Some(args.ints[reqs]));
    assert(eval_linear(args, pt, f.bounds[1]) == Some(t.width));
    assert(eval_linear(args, pt, f.bounds[2]) == Some(c));
    lemma_mul_inequality(r + 1, t.rows, t.width);
    lemma_mul_is_distributive_add(t.width, r, 1);
    lemma_mul_is_commutative(t.width, r + 1);
    lemma_mul_is_commutative(t.width, t.rows);
    lemma_mul_nonnegative(t.width, r);
}

/// The word `b[c0 + s]` at a point whose first coordinate is `s`: the buffer's word `c0 + s`.
proof fn lemma_kv_word_at(m: Mem, args: Args, pt: Point, b: BufferIx, kind: WordKindData, c0: int)
    requires
        pt.len() >= 1,
    ensures
        word_value(m, args, pt, buffer_word_term(b, lin(c0, seq![(1int, dim(0))]), kind))
            == buffer_word(m, args, b, kind, c0 + pt[0]),
{
    let l = lin(c0, seq![(1int, dim(0))]);
    lemma_linear_one_term(args, pt, l, pt[0]);
    lemma_buffer_word(m, args, pt, l, b, kind, c0 + pt[0]);
}

/// Three loaded words with coefficients `1, -1, 1`, the first of `ws`: their sum is `x0 - x1 + x2`.
proof fn lemma_sum_words_signed(
    m: Mem,
    args: Args,
    pt: Point,
    ws: Seq<(int, Word)>,
    x0: int,
    x1: int,
    x2: int,
)
    requires
        ws.len() >= 3,
        ws[0].0 == 1 && ws[1].0 == -1 && ws[2].0 == 1,
        word_value(m, args, pt, ws[0].1) == Some(x0),
        word_value(m, args, pt, ws[1].1) == Some(x1),
        word_value(m, args, pt, ws[2].1) == Some(x2),
    ensures
        sum_words(m, args, pt, ws, 3) == Some(x0 - x1 + x2),
{
    lemma_sum_three_words(m, args, pt, ws, x0, x1, x2);
    lemma_mul_basics(x0);
    lemma_mul_is_distributive_add(x1, -1, 1);
    lemma_mul_basics(x1);
    lemma_mul_basics(x2);
}

/// The right family's guard words, as written: `len[s]`, `-T[s+1]`, `T[s]`, and `-C * first[s]`
/// where there is one.
proof fn lemma_kv_guard_words(t: PageTables, c: int, first: Option<TableAt>)
    ensures
        kv_guard(t, c, first).words.len() == if first is Some {
            4int
        } else {
            3int
        },
        first matches Some(f) ==> kv_guard(t, c, first).words[3] == (
            -c,
            buffer_word_term(BufferIx(f.buf), lin(f.at as int, seq![(1int, dim(0))]), t.kind),
        ),
        kv_guard(t, c, first).words[0] == (
            1int,
            buffer_word_term(
                BufferIx(t.lens.buf),
                lin(t.lens.at as int, seq![(1int, dim(0))]),
                t.kind,
            ),
        ),
        kv_guard(t, c, first).words[1] == (
            -1int,
            buffer_word_term(
                BufferIx(t.starts.buf),
                lin(t.starts.at + 1, seq![(1int, dim(0))]),
                t.kind,
            ),
        ),
        kv_guard(t, c, first).words[2] == (
            1int,
            buffer_word_term(
                BufferIx(t.starts.buf),
                lin(t.starts.at as int, seq![(1int, dim(0))]),
                t.kind,
            ),
        ),
{
}

/// The right family's guard words at an in-range point: the request's length less its tokens in
/// this step, which is its old length, less the cells of the pages that have left.
proof fn lemma_kv_right_guard_words(
    c: int,
    up: Upload,
    t: PageTables,
    first: Option<TableAt>,
    pt: Point,
)
    requires
        pt.len() == 3,
        table_word(up.end@, up.args@, t.lens, t.kind, pt[0]) is Some,
        table_word(up.end@, up.args@, t.starts, t.kind, pt[0] + 1) is Some,
        table_word(up.end@, up.args@, t.starts, t.kind, pt[0]) is Some,
        first_page(up.end@, up.args@, first, t.kind, pt[0]) is Some,
    ensures
        sum_words(
            up.end@,
            up.args@,
            pt,
            kv_guard(t, c, first).words,
            kv_guard(t, c, first).words.len(),
        ) == Some(
            old_length(up, t, pt[0]) - c * first_page(
                up.end@,
                up.args@,
                first,
                t.kind,
                pt[0],
            )->Some_0,
        ),
{
    hide(kv_guard);
    // The three words' values come from the lemmas below; how a word is read and how words add up
    // stay hidden.
    hide(word_value);
    hide(sum_words);
    lemma_kv_guard_words(t, c, first);
    let g = kv_guard(t, c, first);
    let (m, args, r) = (up.end@, up.args@, pt[0]);
    lemma_kv_word_at(m, args, pt, BufferIx(t.lens.buf), t.kind, t.lens.at as int);
    lemma_kv_word_at(m, args, pt, BufferIx(t.starts.buf), t.kind, t.starts.at + 1);
    lemma_kv_word_at(m, args, pt, BufferIx(t.starts.buf), t.kind, t.starts.at as int);
    let wl = table_word(m, args, t.lens, t.kind, r)->Some_0;
    let wn = table_word(m, args, t.starts, t.kind, r + 1)->Some_0;
    let ws = table_word(m, args, t.starts, t.kind, r)->Some_0;
    lemma_sum_words_signed(m, args, pt, g.words, wl, wn, ws);
    match first {
        Some(f) => {
            let x = table_word(m, args, f, t.kind, r)->Some_0;
            lemma_kv_word_at(m, args, pt, BufferIx(f.buf), t.kind, f.at as int);
            lemma_sum_words_last(m, args, pt, g.words, 3, wl - wn + ws, x);
            vstd::arithmetic::mul::lemma_mul_unary_negation(c, x);
        },
        None => {
            lemma_mul_basics(c);
        },
    }
}

/// The right family's guard, linear part: `-1 - C p - r`.
proof fn lemma_kv_right_guard_linear(
    c: int,
    up: Upload,
    t: PageTables,
    first: Option<TableAt>,
    pt: Point,
)
    requires
        pt.len() == 3,
    ensures
        eval_linear(up.args@, pt, kv_guard(t, c, first).linear) == Some(-1 - c * pt[1] - pt[2]),
{
    let g = kv_guard(t, c, first);
    let j = pt[1];
    lemma_linear_two_terms(up.args@, pt, g.linear, j, pt[2]);
    lemma_mul_is_distributive_add(j, -c, c);
    lemma_mul_basics(j);
    lemma_mul_is_commutative(-c, j);
    lemma_mul_is_commutative(c, j);
}

/// The right family's guard at an in-range point: the request's old length less one, less the
/// position, which counts the pages that have left.
proof fn lemma_kv_right_guard(c: int, up: Upload, t: PageTables, first: Option<TableAt>, pt: Point)
    requires
        pt.len() == 3,
        table_word(up.end@, up.args@, t.lens, t.kind, pt[0]) is Some,
        table_word(up.end@, up.args@, t.starts, t.kind, pt[0] + 1) is Some,
        table_word(up.end@, up.args@, t.starts, t.kind, pt[0]) is Some,
        first_page(up.end@, up.args@, first, t.kind, pt[0]) is Some,
    ensures
        eval_affine(up.end@, up.args@, pt, kv_guard(t, c, first)) == Some(
            old_length(up, t, pt[0]) - 1 - c * first_page(
                up.end@,
                up.args@,
                first,
                t.kind,
                pt[0],
            )->Some_0 - c * pt[1] - pt[2],
        ),
{
    lemma_kv_right_guard_words(c, up, t, first, pt);
    lemma_kv_right_guard_linear(c, up, t, first, pt);
}

/// The right family's value at an in-range point: the position in the page plus `C` times the
/// page's block word.
proof fn lemma_kv_right_value(c: int, up: Upload, t: PageTables, pt: Point)
    requires
        pt.len() == 3,
        buffer_word(up.end@, up.args@, t.block, t.kind, t.width * pt[0] + pt[1]) is Some,
    ensures
        eval_affine(up.end@, up.args@, pt, kv_value(t, c)) == Some(
            pt[2] + c * buffer_word(
                up.end@,
                up.args@,
                t.block,
                t.kind,
                t.width * pt[0] + pt[1],
            )->Some_0,
        ),
{
    let v = kv_value(t, c);
    let args = up.args@;
    let m = up.end@;
    let (r, j, e) = (pt[0], pt[1], pt[2]);
    let lb = v.words[0].1.index;
    lemma_linear_two_terms(args, pt, lb, r, j);
    lemma_buffer_word(m, args, pt, lb, t.block, t.kind, t.width * r + j);
    let wb = buffer_word(m, args, t.block, t.kind, t.width * r + j)->Some_0;
    lemma_sum_one_word(m, args, pt, v.words, wb);
    lemma_linear_one_term(args, pt, v.linear, e);
    let one = v.linear.terms[0].0;
    assert(one == 1 && v.linear.constant == 0);
    lemma_mul_basics(e);
    assert(one * e == e);
    assert(eval_linear(args, pt, v.linear) == Some(e));
    assert(sum_words(m, args, pt, v.words, 1) == Some(c * wb));
}

/// At one point of the right family's box, its guard and value as the words give them.
proof fn lemma_kv_right_point(
    c: int,
    up: Upload,
    t: PageTables,
    reqs: ParamId,
    first: Option<TableAt>,
    pt: Point,
)
    requires
        c > 0,
        kv_words_there(up, t, first),
        up.args@.ints.contains_key(reqs),
        up.args@.ints[reqs] <= t.rows,
        in_box(up.args@, pt, 3, kv_right_family(t, reqs, c, first).bounds),
    ensures
        ({
            let f = kv_right_family(t, reqs, c, first);
            let (r, j, e) = (pt[0], pt[1], pt[2]);
            &&& 0 <= r < t.rows && 0 <= j < t.width && 0 <= e < c
            &&& buffer_word(up.end@, up.args@, t.block, t.kind, t.width * r + j) is Some
            &&& first_page(up.end@, up.args@, first, t.kind, r) is Some
            &&& eval_affine(up.end@, up.args@, pt, f.guards[0]) == Some(
                old_length(up, t, r) - 1 - c * first_page(
                    up.end@,
                    up.args@,
                    first,
                    t.kind,
                    r,
                )->Some_0 - c * j - e,
            )
            &&& eval_affine(up.end@, up.args@, pt, f.value) == Some(
                e + c * buffer_word(up.end@, up.args@, t.block, t.kind, t.width * r + j)->Some_0,
            )
        }),
{
    lemma_kv_right_box(c, up, t, reqs, first, pt);
    assert(buffer_word(up.end@, up.args@, t.block, t.kind, t.width * pt[0] + pt[1]) is Some);
    assert(table_word(up.end@, up.args@, t.lens, t.kind, pt[0]) is Some);
    assert(table_word(up.end@, up.args@, t.starts, t.kind, pt[0] + 1) is Some);
    assert(table_word(up.end@, up.args@, t.starts, t.kind, pt[0]) is Some);
    assert(first_page(up.end@, up.args@, first, t.kind, pt[0]) is Some);
    lemma_kv_right_guard(c, up, t, first, pt);
    lemma_kv_right_value(c, up, t, pt);
}

// ---------------------------------------------------------------- The left family, and the fact as
// a whole
/// Where the cache write's fact reads: the page tables, the slot table and its word kind, and the
/// parameters that count the batch tokens and the batched requests.
pub ghost struct KvApartAt {
    /// The block table, lengths and starts, and the store.
    pub t: PageTables,
    /// The slot table.
    pub slots: TableAt,
    /// The slot words' kind.
    pub slot_kind: WordKindData,
    /// The parameter `N`, which counts the batch tokens.
    pub token_count_param: ParamId,
    /// The parameter `S`, which counts the batched requests.
    pub reqs: ParamId,
}

/// **The left family of the cache write's `Apart` fact** (of `kv_store`, by `slots_of`): point
/// `(t)` over `[N]`, guard `slot[t] >= 0`, value `slot[t]`.
pub closed spec fn kv_left_family(at: KvApartAt) -> Family {
    let w = Affine {
        linear: lin(0, Seq::empty()),
        words: seq![
            (
                1,
                buffer_word_term(
                    BufferIx(at.slots.buf),
                    lin(at.slots.at as int, seq![(1, dim(0))]),
                    at.slot_kind,
                ),
            ),
        ],
    };
    Family {
        rank: 1,
        bounds: seq![lin(0, seq![(1, Var::Param(at.token_count_param))])],
        guards: seq![w],
        value: w,
    }
}

/// The slot words of the batch tokens are there at the upload's end.
pub closed spec fn kv_slots_there(up: Upload, at: KvApartAt) -> bool {
    &&& up.args@.ints.contains_key(at.token_count_param)
    &&& forall|i: int|
        0 <= i < up.args@.ints[at.token_count_param] ==> #[trigger] table_word(
            up.end@,
            up.args@,
            at.slots,
            at.slot_kind,
            i,
        ) is Some
}

/// At a point of the left family's box, its value (the slot word) is there.
proof fn lemma_kv_left_point(up: Upload, at: KvApartAt, pt: Point)
    requires
        kv_slots_there(up, at),
        in_box(up.args@, pt, 1, kv_left_family(at).bounds),
    ensures
        eval_affine(up.end@, up.args@, pt, kv_left_family(at).value) is Some,
{
    let f = kv_left_family(at);
    let args = up.args@;
    let m = up.end@;
    lemma_linear_one_term(args, pt, f.bounds[0], args.ints[at.token_count_param]);
    let t = pt[0];
    assert(0 <= t < args.ints[at.token_count_param]);
    lemma_kv_word_at(m, args, pt, BufferIx(at.slots.buf), at.slot_kind, at.slots.at as int);
    let ws = table_word(m, args, at.slots, at.slot_kind, t)->Some_0;
    lemma_sum_one_word(m, args, pt, f.value.words, ws);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(args, pt, f.value.linear) == Some(0int));
}

/// **The left family is defined over its box** once the slot words of the batch tokens are there.
pub proof fn lemma_kv_left_defined(up: Upload, at: KvApartAt)
    requires
        kv_slots_there(up, at),
    ensures
        family_defined(up, kv_left_family(at)),
{
    let f = kv_left_family(at);
    let args = up.args@;
    let m = up.end@;
    reveal(family_defined);
    assert forall|pt: Point| #[trigger] in_box(args, pt, f.rank, f.bounds) implies guards_defined(
        m,
        args,
        pt,
        f.guards,
    ) && (guards_hold(m, args, pt, f.guards) ==> eval_affine(m, args, pt, f.value) is Some) by {
        lemma_kv_left_point(up, at, pt);
        assert(f.guards[0] == f.value);
    }
}

// ---------------------------------------------------------------- The fact's shape, checked once a
// plan
/// The ids that the cache write's fact names: the slot table and its kind, the parameters that
/// count the batch tokens and the batched requests, the lengths, starts and block buffers with
/// their kind, the block table's width and the cells of a page.
#[derive(Clone, Copy)]
pub struct KvIds {
    /// The slot table.
    pub slots: TableAt,
    /// The slot words' kind.
    pub slot_kind: WordKindData,
    /// The parameter `N`, which counts the batch tokens.
    pub token_count_param: ParamIx,
    /// The parameter `S`, which counts the batched requests.
    pub reqs: ParamIx,
    /// The lengths table.
    pub lens: TableAt,
    /// The starts table.
    pub starts: TableAt,
    /// The block-table buffer.
    pub block: BufferIx,
    /// The kind of the lengths, starts and block words.
    pub kind: WordKindData,
    /// The page words in a row of the block table.
    pub width: i64,
    /// How many cells a page has.
    pub cells: i64,
    /// The first page that each batched request still lists, where old pages leave the front of the
    /// table; words of `kind`. `None`: the store keeps all pages.
    pub first: Option<TableAt>,
}

/// The fact that the ids name: the left and right families of `kv_store` over them, or those of
/// `kv_store_slid` where the ids have first pages.
pub closed spec fn kv_fact(ids: KvIds) -> MemAssert {
    let t = PageTables {
        store: 0,
        block: ids.block,
        lens: ids.lens,
        starts: ids.starts,
        kind: ids.kind,
        rows: 0,
        width: ids.width as int,
    };
    let at = KvApartAt {
        t,
        slots: ids.slots,
        slot_kind: ids.slot_kind,
        token_count_param: ParamId(ids.token_count_param.0 as nat),
        reqs: ParamId(ids.reqs.0 as nat),
    };
    MemAssert::Apart {
        left: kv_left_family(at),
        right: kv_right_family(t, ParamId(ids.reqs.0 as nat), ids.cells as int, ids.first),
    }
}

/// **A cache fact is an `Apart` fact and has one set of ids**: two that give one fact name the same
/// block, width, requests bound, lengths, kind of words and cells of a page, and the same first
/// pages.
pub proof fn lemma_kv_same(a: KvIds, b: KvIds)
    requires
        kv_fact(a) == kv_fact(b),
    ensures
        kv_fact(a) is Apart && names_slots(kv_fact(a)),
        a.block == b.block && a.width == b.width && a.reqs == b.reqs && a.kind == b.kind && a.cells
            == b.cells,
        a.lens == b.lens && a.first == b.first,
{
    let (x, y) = (kv_fact(a)->Apart_right, kv_fact(b)->Apart_right);
    let l = kv_fact(a)->Apart_left;
    assert(l.guards =~= seq![l.value]);
    assert(x.bounds[0].terms[0] == y.bounds[0].terms[0]);
    assert(x.bounds[2].constant == y.bounds[2].constant);
    assert(x.value.words[0] == y.value.words[0]);
    assert(x.value.words[0].1.index.terms[0] == y.value.words[0].1.index.terms[0]);
    assert(x.guards[0].words[0] == y.guards[0].words[0]);
    // There is one more word or none; and the word gives its buffer and where it starts there.
    assert(x.guards[0].words.len() == 3 + first_page_words(
        a.first,
        a.kind,
        -(a.cells as int),
        0,
    ).len());
    assert(y.guards[0].words.len() == 3 + first_page_words(
        b.first,
        b.kind,
        -(b.cells as int),
        0,
    ).len());
    if a.first is Some {
        assert(x.guards[0].words[3] == y.guards[0].words[3]);
        assert(x.guards[0].words[3].1.index.constant == a.first->Some_0.at
            && y.guards[0].words[3].1.index.constant == b.first->Some_0.at);
    }
}

/// **A token of the cache fact's left family, and its slot word**: the point lies below the
/// parameter that counts the batch tokens, and the family's value there is the token's word of the
/// slot table.
pub proof fn lemma_kv_token(m: Mem, args: Args, ids: KvIds, t: int, v: int)
    requires
        args.ints.contains_key(ParamId(ids.token_count_param.0 as nat)),
        in_box(args, seq![t], kv_fact(ids)->Apart_left.rank, kv_fact(ids)->Apart_left.bounds),
        eval_affine(m, args, seq![t], kv_fact(ids)->Apart_left.value) == Some(v),
    ensures
        0 <= t < args.ints[ParamId(ids.token_count_param.0 as nat)],
        table_word(m, args, ids.slots, ids.slot_kind, t) == Some(v),
{
    let f = kv_fact(ids)->Apart_left;
    let pt = seq![t];
    lemma_linear_one_term(
        args,
        pt,
        f.bounds[0],
        args.ints[ParamId(ids.token_count_param.0 as nat)],
    );
    lemma_kv_word_at(m, args, pt, BufferIx(ids.slots.buf), ids.slot_kind, ids.slots.at as int);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    assert(eval_linear(args, pt, f.value.linear) == Some(0int));
    let w = table_word(m, args, ids.slots, ids.slot_kind, t);
    if w is Some {
        lemma_sum_one_word(m, args, pt, f.value.words, w->Some_0);
        let one = f.value.words[0].0;
        assert(one == 1);
        vstd::arithmetic::mul::lemma_mul_basics(w->Some_0);
        assert(one * w->Some_0 == w->Some_0);
    } else {
        assert(sum_words(m, args, pt, f.value.words, 1) is None) by {
            reveal_with_fuel(sum_words, 2);
        }
    }
}

/// `c + coef * x`, one term, as plan data.
fn build_linear_one_term(c: i64, coef: i64, x: VarData) -> (l: LinearData)
    ensures
        l.den() == lin(c as int, seq![(coef as int, x.den())]),
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    terms.push((coef, x));
    let l = LinearData { constant: c, terms, stride_terms: Vec::new() };
    proof {
        assert(l.den().terms =~= seq![(coef as int, x.den())]);
        assert(l.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    }
    l
}

/// `c + param_only_args * x0 + a1 * x1`, as plan data.
fn build_linear_two_terms(c: i64, a0: i64, x0: VarData, a1: i64, x1: VarData) -> (l: LinearData)
    ensures
        l.den() == lin(c as int, seq![(a0 as int, x0.den()), (a1 as int, x1.den())]),
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    terms.push((a0, x0));
    terms.push((a1, x1));
    let l = LinearData { constant: c, terms, stride_terms: Vec::new() };
    proof {
        assert(l.den().terms =~= seq![(a0 as int, x0.den()), (a1 as int, x1.den())]);
        assert(l.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    }
    l
}

/// The constant `c`, as plan data.
fn build_linear_constant(c: i64) -> (l: LinearData)
    ensures
        l.den() == lin(c as int, Seq::empty()),
{
    let l = LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() };
    proof {
        assert(l.den().terms =~= Seq::<(int, Var)>::empty());
        assert(l.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    }
    l
}

/// The left family's guard and value `slot[t]`, as plan data.
fn build_slot_guard(ids: &KvIds) -> (a: AffineData)
    ensures
        a.den() == kv_left_family(
            KvApartAt {
                t: PageTables {
                    store: 0,
                    block: ids.block,
                    lens: ids.lens,
                    starts: ids.starts,
                    kind: ids.kind,
                    rows: 0,
                    width: ids.width as int,
                },
                slots: ids.slots,
                slot_kind: ids.slot_kind,
                token_count_param: ParamId(ids.token_count_param.0 as nat),
                reqs: ParamId(ids.reqs.0 as nat),
            },
        ).value,
{
    let slot = WordData {
        buffer: BufferIx(ids.slots.buf),
        index: build_linear_one_term(ids.slots.at, 1, VarData::Dim(0)),
        kind: ids.slot_kind,
    };
    let mut lw: Vec<(i64, WordData)> = Vec::new();
    lw.push((1, slot));
    let a = AffineData { linear: build_linear_constant(0), words: lw };
    proof {
        assert(a.den().words =~= seq![
            (
                1int,
                buffer_word_term(
                    BufferIx(ids.slots.buf),
                    lin(ids.slots.at as int, seq![(1int, dim(0))]),
                    ids.slot_kind,
                ),
            ),
        ]);
    }
    a
}

/// The word with a batched request's first page, as plan data; the request is coordinate `d`.
fn build_first_page_word(f: &TableAt, kind: WordKindData, d: u64) -> (w: WordData)
    ensures
        w.den() == buffer_word_term(
            BufferIx(f.buf),
            lin(f.at as int, seq![(1, dim(d as nat))]),
            kind,
        ),
{
    WordData {
        buffer: BufferIx(f.buf),
        index: build_linear_one_term(f.at, 1, VarData::Dim(d)),
        kind,
    }
}

/// The left family of the cache write's fact over `ids`, as plan data.
fn build_kv_left(ids: &KvIds) -> (f: FamilyData)
    ensures
        f.den() == kv_fact(*ids)->Apart_left,
{
    let mut lb: Vec<LinearData> = Vec::new();
    lb.push(build_linear_one_term(0, 1, VarData::Param(ids.token_count_param)));
    let mut lg: Vec<AffineData> = Vec::new();
    lg.push(build_slot_guard(ids));
    let lguard = build_slot_guard(ids);
    let left = FamilyData { rank: 1, bounds: lb, guards: lg, value: lguard };
    proof {
        let f = kv_fact(*ids);
        assert(left.den().bounds =~= f->Apart_left.bounds);
        assert(left.den().value == f->Apart_left.value);
        assert(left.den().guards =~= f->Apart_left.guards);
    }
    left
}

/// The guard of the right family of the cache write's fact over `ids`, as plan data.
fn build_kv_right_guard(ids: &KvIds) -> (g: AffineData)
    requires
        ids.cells > i64::MIN,
        ids.starts.at < i64::MAX,
    ensures
        g.den() == kv_fact(*ids)->Apart_right.guards[0],
{
    let len = WordData {
        buffer: BufferIx(ids.lens.buf),
        index: build_linear_one_term(ids.lens.at, 1, VarData::Dim(0)),
        kind: ids.kind,
    };
    let t_next = WordData {
        buffer: BufferIx(ids.starts.buf),
        index: build_linear_one_term(ids.starts.at + 1, 1, VarData::Dim(0)),
        kind: ids.kind,
    };
    let t_s = WordData {
        buffer: BufferIx(ids.starts.buf),
        index: build_linear_one_term(ids.starts.at, 1, VarData::Dim(0)),
        kind: ids.kind,
    };
    let mut gw: Vec<(i64, WordData)> = Vec::new();
    gw.push((1, len));
    gw.push((-1, t_next));
    gw.push((1, t_s));
    if let Some(f) = &ids.first {
        gw.push((-ids.cells, build_first_page_word(f, ids.kind, 0)));
    }
    let rguard = AffineData {
        linear: build_linear_two_terms(-1, -ids.cells, VarData::Dim(1), -1, VarData::Dim(2)),
        words: gw,
    };
    proof {
        let f = kv_fact(*ids);
        assert(rguard.den().words =~= f->Apart_right.guards[0].words);
    }
    rguard
}

/// The right family of the cache write's fact over `ids`, as plan data.
fn build_kv_right(ids: &KvIds) -> (f: FamilyData)
    requires
        ids.cells > i64::MIN,
        ids.starts.at < i64::MAX,
    ensures
        f.den() == kv_fact(*ids)->Apart_right,
{
    let bt = WordData {
        buffer: ids.block,
        index: build_linear_two_terms(0, ids.width, VarData::Dim(0), 1, VarData::Dim(1)),
        kind: ids.kind,
    };
    let rguard = build_kv_right_guard(ids);
    let mut vw: Vec<(i64, WordData)> = Vec::new();
    vw.push((ids.cells, bt));
    let rvalue = AffineData { linear: build_linear_one_term(0, 1, VarData::Dim(2)), words: vw };
    let mut rb: Vec<LinearData> = Vec::new();
    rb.push(build_linear_one_term(0, 1, VarData::Param(ids.reqs)));
    rb.push(build_linear_constant(ids.width));
    rb.push(build_linear_constant(ids.cells));
    let mut rg: Vec<AffineData> = Vec::new();
    rg.push(rguard);
    let right = FamilyData { rank: 3, bounds: rb, guards: rg, value: rvalue };
    proof {
        let f = kv_fact(*ids);
        assert(right.den().bounds =~= f->Apart_right.bounds);
        assert(right.den().guards =~= f->Apart_right.guards);
        assert(right.den().value.words =~= f->Apart_right.value.words);
        assert(right.den().value == f->Apart_right.value);
    }
    right
}

/// **The cache write's fact over `ids`, as plan data**: exactly that of `kv_store` or
/// `kv_store_slid`.
pub fn kv_fact_data(ids: &KvIds) -> (a: AssertData)
    requires
        ids.cells > i64::MIN,
        ids.starts.at < i64::MAX,
    ensures
        a.den() == kv_fact(*ids),
{
    let left = build_kv_left(ids);
    let right = build_kv_right(ids);
    let a = AssertData::Apart { left, right };
    proof {
        reveal(AssertData::den);
        assert(a.den() == kv_fact(*ids));
    }
    a
}

/// Whether `a` may be an `Apart` fact that names the cached positions of a write (`names_slots`):
/// its first family has one guard, whose constant is that of the family's value. So a guard such as
/// `slot >= 1` does not count.
pub fn may_name_slots(a: &AssertData) -> (r: bool)
    ensures
        !r ==> !names_slots(a.den()),
{
    proof {
        reveal(AssertData::den);
    }
    match a {
        AssertData::Apart { left, .. } => {
            proof {
                if names_slots(a.den()) {
                    let l = left.den();
                    assert(l.guards == affines_den(left.guards@) && l.guards[0] == l.value);
                    assert(l.guards[0] == left.guards@[0].den());
                }
            }
            left.guards.len() == 1 && left.guards[0].linear.constant == left.value.linear.constant
        },
        _ => false,
    }
}

/// The parameter of a linear term that has exactly one term, a parameter, and no stride terms.
fn one_param(l: &LinearData) -> (p: Option<ParamIx>) {
    if l.terms.len() == 1 && l.stride_terms.len() == 0 {
        match &l.terms[0].1 {
            VarData::Param(p) => Some(*p),
            _ => None,
        }
    } else {
        None
    }
}

/// **Whether `fact` has the cache write's shape.** Reads the ids from the fact itself (the engine
/// names no table), builds the fact of `kv_store` or `kv_store_slid` over them and compares word
/// for word. `Some(ids)` means that the fact is `kv_fact(ids)`.
pub fn read_kv_ids(fact: &AssertData) -> (r: Option<KvIds>)
    ensures
        r matches Some(ids) ==> fact.den() == kv_fact(ids),
{
    match fact {
        AssertData::Apart { left, right } => {
            if left.bounds.len() != 1 || left.value.words.len() != 1 || right.bounds.len() != 3
                || right.guards.len() != 1 || (right.guards[0].words.len() != 3
                && right.guards[0].words.len() != 4) || right.value.words.len() != 1 {
                return None;
            }
            let live = match one_param(&left.bounds[0]) {
                Some(p) => p,
                None => return None,
            };
            let reqs = match one_param(&right.bounds[0]) {
                Some(p) => p,
                None => return None,
            };
            let cells = right.bounds[2].constant;
            let lens = TableAt {
                buf: right.guards[0].words[0].1.buffer.0,
                at: right.guards[0].words[0].1.index.constant,
            };
            let starts = TableAt {
                buf: right.guards[0].words[2].1.buffer.0,
                at: right.guards[0].words[2].1.index.constant,
            };
            if cells == i64::MIN || starts.at == i64::MAX {
                return None;
            }
            // A fourth word can only be the request's first page: anything else does not compare
            // equal below.

            let first = if right.guards[0].words.len() == 4 {
                Some(
                    TableAt {
                        buf: right.guards[0].words[3].1.buffer.0,
                        at: right.guards[0].words[3].1.index.constant,
                    },
                )
            } else {
                None
            };
            let ids = KvIds {
                slots: TableAt {
                    buf: left.value.words[0].1.buffer.0,
                    at: left.value.words[0].1.index.constant,
                },
                slot_kind: left.value.words[0].1.kind,
                token_count_param: live,
                reqs,
                lens,
                starts,
                block: right.value.words[0].1.buffer,
                kind: right.guards[0].words[0].1.kind,
                width: right.bounds[1].constant,
                cells,
                first,
            };
            let expected = kv_fact_data(&ids);
            if int_fact_eq(fact, &expected) {
                Some(ids)
            } else {
                None
            }
        },
        _ => None,
    }
}

} // verus!
