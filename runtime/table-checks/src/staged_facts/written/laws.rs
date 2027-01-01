//! **What the words of a written block say of one another.** A law is an inequality over words of
//! the block that holds for each `d` of a range, such as `starts[d + 1] - starts[d] >= 0`.
//!
//! An upload states facts about the block's words. Each follows from what the writer wrote, so no
//! step looks at a word for it. Verified startup shows this once for a plan, in two halves. A
//! table's writer gives laws over its own words, each proved for every block that the writer may
//! leave ([`IndexedLaw`], [`DistinctLaw`]). A fact is then matched with one of them, number by
//! number (`fact_by`), so it holds in every memory that has the block where the upload leaves it
//! (`lemma_fact_by`, `lemma_once_by`). A fact that no law gives is evaluated on each finished block
//! (`uploads::ask_facts`).
//!
//! A new fact in a new plan costs one law: its numbers and one small lemma.
#![allow(
    non_shorthand_field_patterns,
    reason = "the verus! macro writes a field pattern `x` out as `x: x`"
)]
use super::super::record_uploads::BlockUpload;
#[cfg(verus_keep_ghost)]
use super::super::{
    eval::params_are,
    fact_in,
    page_words::lemma_buffer_word,
    record_check::{block_in, parts_inside},
    record_uploads::upload_ends,
    record_writer::{lies_in, placed},
};
#[cfg(verus_keep_ghost)]
use super::lemma_placed_word;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, word_of};
use coral_plan_ir::data::{kind_width, AffineData, AssertData, LinearData, VarData, WordData};
use coral_plan_ir::terms::kind_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::{
    data::{affines_den, linears_den},
    ids::BufferIx,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Env};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    eval_affine, eval_linear, guards_defined, guards_hold, holds, in_box, sum_strides, sum_terms,
    sum_words, var_val, word_value, word_width, Affine, Args, Linear, Mem, MemAssert, Names, Point,
    Var,
};
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
#[cfg(verus_keep_ghost)]
pub use coral_plan_dataflow::guarded_words::{by_value, names_param_of};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The numbers of a term
/// The sum `c + d * (the row) + k * (parameter p)`, where `by` is `(k, p)`.
#[derive(Clone, Copy)]
pub struct IndexSum {
    /// The number.
    pub c: i64,
    /// How often the row counts.
    pub d: i64,
    /// A parameter, and how often it counts.
    pub by: Option<(i64, u64)>,
}

/// The value at row `d`.
// verus-lint: allow(no-new-open-spec): one sum
pub open spec fn sum_value(s: IndexSum, params: Seq<i64>, d: int) -> int {
    s.c + s.d * d + by_value(params, s.by)
}

/// The row of a point: its first coordinate, or 0 where it has none.
// verus-lint: allow(no-new-open-spec): one lookup
pub open spec fn item_of(q: Point) -> int {
    if q.len() > 0 {
        q[0]
    } else {
        0
    }
}

/// `l` has the value of `s` at every point of `dims` coordinates.
#[verifier::opaque]
pub open spec fn reads(l: Linear, dims: nat, s: IndexSum) -> bool {
    forall|params: Seq<i64>, args: Args, q: Point|
        #![trigger params_are(params, args), eval_linear(args, q, l)]
        params_are(params, args) && names_param_of(params, s.by) && q.len() == dims ==> eval_linear(
            args,
            q,
            l,
        ) == Some(sum_value(s, params, item_of(q)))
}

/// Whether two sums are the same.
fn same_sum(a: &IndexSum, b: &IndexSum) -> (r: bool)
    ensures
        r ==> *a == *b,
{
    a.c == b.c && a.d == b.d && match (a.by, b.by) {
        (None, None) => true,
        (Some(x), Some(y)) => x.0 == y.0 && x.1 == y.1,
        _ => false,
    }
}

/// The first `n` terms of `l` add up to `s`, without the constant of `s`.
spec fn terms_read(l: Linear, n: nat, rank: nat, s: IndexSum) -> bool {
    forall|params: Seq<i64>, args: Args, q: Point|
        #![trigger params_are(params, args), sum_terms(args, q, l.terms, n)]
        params_are(params, args) && names_param_of(params, s.by) && q.len() == rank ==> sum_terms(
            args,
            q,
            l.terms,
            n,
        ) == Some(sum_value(s, params, item_of(q)) - s.c)
}

/// One term more: `next` is `s` with the factor `k` for the row or for parameter `p`, which `s` did
/// not have.
proof fn lemma_term_read(l: Linear, n: nat, rank: nat, s: IndexSum, next: IndexSum)
    requires
        n < l.terms.len(),
        terms_read(l, n, rank, s),
        ({
            let (k, v) = l.terms[n as int];
            ||| v == Var::Dim(coral_spec::execution::memory::DimId(0)) && rank > 0 && s.d == 0
                && next == (IndexSum { d: next.d, ..s }) && next.d == k
            ||| s.by is None && next == (IndexSum { by: next.by, ..s }) && (next.by matches Some(p)
                && p.0 == k && v == Var::Param(coral_spec::execution::memory::ParamId(p.1 as nat)))
        }),
    ensures
        terms_read(l, n + 1, rank, next),
{
    let (k, v) = l.terms[n as int];
    assert forall|params: Seq<i64>, args: Args, q: Point|
        #![trigger params_are(params, args), sum_terms(args, q, l.terms, n + 1)]
        params_are(params, args) && names_param_of(params, next.by) && q.len()
            == rank implies sum_terms(args, q, l.terms, n + 1) == Some(
        sum_value(next, params, item_of(q)) - next.c,
    ) by {
        reveal(params_are);
        assert(sum_terms(args, q, l.terms, n) == Some(sum_value(s, params, item_of(q)) - s.c));
        lemma_mul_basics(item_of(q));
        let y = if v is Dim {
            q[0]
        } else {
            params[next.by->Some_0.1 as int] as int
        };
        assert(var_val(args, q, v) == Some(y));
        assert(sum_terms(args, q, l.terms, n + 1) == Some(
            sum_value(s, params, item_of(q)) - s.c + k * y,
        ));
    }
}

/// `l` as a sum; `None` if it has another form.
fn sum_of(l: &LinearData, rank: usize) -> (r: Option<IndexSum>)
    ensures
        r matches Some(s) ==> reads(l.den(), rank as nat, s) && s.c == l.constant,
{
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut s = IndexSum { c: l.constant, d: 0, by: None };
    let mut j: usize = 0;
    proof {
        assert forall|params: Seq<i64>, args: Args, q: Point|
            #![trigger params_are(params, args), sum_terms(args, q, l.den().terms, 0)]
            params_are(params, args) && names_param_of(params, s.by) && q.len()
                == rank implies sum_terms(args, q, l.den().terms, 0) == Some(
            sum_value(s, params, item_of(q)) - s.c,
        ) by {
            lemma_mul_basics(item_of(q));
        }
    }
    while j < l.terms.len()
        invariant
            j <= l.terms@.len() == l.den().terms.len(),
            s.c == l.constant,
            terms_read(l.den(), j as nat, rank as nat, s),
        decreases l.terms@.len() - j,
    {
        let (k, v) = &l.terms[j];
        let next = match v {
            VarData::Dim(0) if rank > 0 && s.d == 0 => IndexSum { d: *k, ..s },
            VarData::Param(p) if s.by.is_none() => IndexSum { by: Some((*k, p.0)), ..s },
            _ => return None,
        };
        proof {
            assert(l.den().terms[j as int] == (*k as int, v.den()));
            lemma_term_read(l.den(), j as nat, rank as nat, s, next);
        }
        s = next;
        j += 1;
    }
    proof {
        reveal(reads);
        assert(l.den().stride_terms.len() == 0);
        assert forall|params: Seq<i64>, args: Args, q: Point|
            #![trigger params_are(params, args), eval_linear(args, q, l.den())]
            params_are(params, args) && names_param_of(params, s.by) && q.len()
                == rank implies eval_linear(args, q, l.den()) == Some(
            sum_value(s, params, item_of(q)),
        ) by {
            assert(sum_terms(args, q, l.den().terms, l.den().terms.len()) == Some(
                sum_value(s, params, item_of(q)) - s.c,
            ));
            assert(sum_strides(args, q, l.den().stride_terms, 0) == Some(0int));
        }
    }
    Some(s)
}

// ---------------------------------------------------------------- Laws
/// A word that belongs to a row: word `at` of a table of `room` words of kind `kind`, which begins
/// at byte `from` of the block.
#[derive(Clone, Copy)]
pub struct WordPlace {
    /// The table's first byte in the block.
    pub from: usize,
    /// The kind of its words.
    pub kind: WordKindData,
    /// How many words it has.
    pub room: u32,
    /// Which word, at row `d`.
    pub at: IndexSum,
}

/// The word at row `d`.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills
pub open spec fn place_word(b: Seq<u8>, params: Seq<i64>, p: WordPlace, d: int) -> int {
    word_of(b, column_at(p.from, p.kind, p.room as int), sum_value(p.at, params, d))
}

/// The word at row `d` is one of the table's.
// verus-lint: allow(no-new-open-spec): a range
pub open spec fn place_fits(params: Seq<i64>, p: WordPlace, d: int) -> bool {
    names_param_of(params, p.at.by) && 0 <= sum_value(p.at, params, d) < p.room
}

/// A sum of words, each with a factor, plus a number, the row and a parameter.
pub struct IndexedWordSum {
    /// The part without words.
    pub sum: IndexSum,
    /// The words, and how often each counts.
    pub words: Vec<(i64, WordPlace)>,
}

/// The sum of the first `n` words at row `d`, each with its factor.
// verus-lint: allow(bytes, no-new-open-spec): a sum over a list, unfolded a word at a time
pub open spec fn words_value(
    b: Seq<u8>,
    params: Seq<i64>,
    ws: Seq<(i64, WordPlace)>,
    d: int,
    n: nat,
) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        words_value(b, params, ws, d, (n - 1) as nat) + ws[n - 1].0 * place_word(
            b,
            params,
            ws[n - 1].1,
            d,
        )
    }
}

/// The line at row `d`.
// verus-lint: allow(bytes, no-new-open-spec): one sum over the block's words
pub open spec fn line_value(b: Seq<u8>, params: Seq<i64>, l: IndexedWordSum, d: int) -> int {
    sum_value(l.sum, params, d) + words_value(b, params, l.words@, d, l.words@.len())
}

/// At row `d` the line's parameter exists and all its words lie in their tables.
#[verifier::opaque]
pub open spec fn line_fits(params: Seq<i64>, l: IndexedWordSum, d: int) -> bool {
    &&& names_param_of(params, l.sum.by)
    &&& forall|i: int| 0 <= i < l.words@.len() ==> place_fits(params, (#[trigger] l.words@[i]).1, d)
}

/// The line can be read at row `d` and is not below 0 there.
// verus-lint: allow(bytes, no-new-open-spec): the term that `law_holds` is matched on
pub open spec fn line_true(b: Seq<u8>, params: Seq<i64>, l: IndexedWordSum, d: int) -> bool {
    line_fits(params, l, d) && line_value(b, params, l, d) >= 0
}

/// **A law: `line` is not below 0 at each row of `0 .. rows`.** `rows` does not depend on the row.
pub struct IndexedLaw {
    /// How many rows it speaks of.
    pub count: IndexSum,
    /// What is not below 0.
    pub line: IndexedWordSum,
}

/// The law is true of block `b` under `params`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn law_holds(b: Seq<u8>, params: Seq<i64>, l: IndexedLaw) -> bool {
    &&& names_param_of(params, l.count.by)
    &&& forall|d: int|
        0 <= d < sum_value(l.count, params, 0) ==> #[trigger] line_true(b, params, l.line, d)
}

/// **`line` has a different value at each row of `0 .. rows`**, or at each of those where it is not
/// below 0 (`live`).
pub struct DistinctLaw {
    /// How many rows it speaks of.
    pub count: IndexSum,
    /// What has a different value at each.
    pub line: IndexedWordSum,
    /// A row whose value is below 0 does not count.
    pub live: bool,
}

/// Row `d` counts.
// verus-lint: allow(bytes, no-new-open-spec): a range and a comparison
pub open spec fn counts(b: Seq<u8>, params: Seq<i64>, o: DistinctLaw, d: int) -> bool {
    0 <= d < sum_value(o.count, params, 0) && (o.live ==> line_value(b, params, o.line, d) >= 0)
}

/// The statement `o` is true of block `b` under `params`.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn once_holds(b: Seq<u8>, params: Seq<i64>, o: DistinctLaw) -> bool {
    &&& names_param_of(params, o.count.by)
    &&& forall|d: int|
        0 <= d < sum_value(o.count, params, 0) ==> #[trigger] line_fits(params, o.line, d)
    &&& forall|d: int, x: int| #[trigger]
        counts(b, params, o, d) && #[trigger] counts(b, params, o, x) && d != x ==> line_value(
            b,
            params,
            o.line,
            d,
        ) != line_value(b, params, o.line, x)
}

// ---------------------------------------------------------------- A fact is a law
/// Word `w` of a fact, over points of `dims` coordinates, is `p`'s word at the point's row, where
/// upload `u` leaves the block.
#[verifier::opaque]
pub open spec fn word_is(w: WordData, dims: nat, p: WordPlace, u: BlockUpload) -> bool {
    &&& w.kind.den() == p.kind.den()
    &&& i64::MIN <= w.index.constant - p.at.c <= i64::MAX
    &&& reads(w.index.den(), dims, IndexSum { c: w.index.constant, ..p.at })
    &&& exists|i: int|
        0 <= i < upload_ends(u).len() && {
            let (e, w0) = (#[trigger] upload_ends(u)[i], w.index.constant - p.at.c);
            &&& e.buffer == w.buffer && w0 >= 0 && p.from == e.start + w0 * word_width(p.kind.den())
            &&& p.from + p.room * word_width(p.kind.den()) <= e.end
        }
}

/// `w` is `p`'s word, decided.
fn is_word(w: &WordData, rank: usize, p: &WordPlace, u: &BlockUpload) -> (r: bool)
    ensures
        r ==> word_is(*w, rank as nat, *p, *u),
{
    let Some(s) = sum_of(&w.index, rank) else { return false };
    let Some(w0) = w.index.constant.checked_sub(p.at.c) else { return false };
    if !same_sum(&s, &IndexSum { c: w.index.constant, ..p.at }) || !kind_eq(&w.kind, &p.kind) || w0
        < 0 {
        return false;
    }
    let width = kind_width(&p.kind);
    let (Some(off), Some(len)) = (
        (w0 as u64).checked_mul(width),
        (p.room as u64).checked_mul(width),
    ) else { return false };
    let own = if w.buffer.0 == u.dev.0 {
        0usize
    } else if w.buffer.0 == u.slot.0 {
        1usize
    } else {
        return false;
    };
    let (from, start, end) = (p.from as u64, u.part.start as u64, u.part.end as u64);
    if from < start || from - start != off || end < from || end - from < len {
        return false;
    }
    proof {
        reveal(word_is);
        assert(upload_ends(*u)[own as int].buffer == w.buffer);
    }
    true
}

/// Term `a` of a fact is line `l` at the point's row, plus a number that is not below 0.
#[verifier::opaque]
pub open spec fn affine_is(a: AffineData, dims: nat, l: IndexedWordSum, u: BlockUpload) -> bool {
    &&& a.linear.constant >= l.sum.c && reads(
        a.linear.den(),
        dims,
        IndexSum { c: a.linear.constant, ..l.sum },
    )
    &&& a.words@.len() == l.words@.len()
    &&& forall|i: int|
        0 <= i < a.words@.len() ==> (#[trigger] a.words@[i]).0 == l.words@[i].0 && word_is(
            a.words@[i].1,
            dims,
            l.words@[i].1,
            u,
        )
}

/// `affine_is`, decided.
pub(super) fn is_affine(a: &AffineData, rank: usize, l: &IndexedWordSum, u: &BlockUpload) -> (r:
    bool)
    ensures
        r ==> affine_is(*a, rank as nat, *l, *u),
{
    let Some(s) = sum_of(&a.linear, rank) else { return false };
    if a.linear.constant < l.sum.c || !same_sum(&s, &IndexSum { c: a.linear.constant, ..l.sum })
        || a.words.len() != l.words.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len() == l.words@.len(),
            forall|j: int|
                0 <= j < i ==> (#[trigger] a.words@[j]).0 == l.words@[j].0 && word_is(
                    a.words@[j].1,
                    rank as nat,
                    l.words@[j].1,
                    *u,
                ),
        decreases a.words@.len() - i,
    {
        if a.words[i].0 != l.words[i].0 || !is_word(&a.words[i].1, rank, &l.words[i].1, u) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(affine_is);
    }
    true
}

/// A guard of a fact reads one word, which the law also has, so it can be read wherever the law
/// holds. What the guard says is not needed: the law holds without it.
#[verifier::opaque]
pub open spec fn guard_reads(
    a: AffineData,
    dims: nat,
    ws: Seq<(i64, WordPlace)>,
    u: BlockUpload,
) -> bool {
    &&& reads(a.linear.den(), dims, IndexSum { c: a.linear.constant, d: 0, by: None })
        && a.words@.len() == 1
    &&& exists|i: int| 0 <= i < ws.len() && word_is(a.words@[0].1, dims, (#[trigger] ws[i]).1, u)
}

/// `guard_reads`, decided.
fn is_guard(a: &AffineData, rank: usize, ws: &[(i64, WordPlace)], u: &BlockUpload) -> (r: bool)
    ensures
        r ==> guard_reads(*a, rank as nat, ws@, *u),
{
    let Some(s) = sum_of(&a.linear, rank) else { return false };
    if !same_sum(&s, &IndexSum { c: a.linear.constant, d: 0, by: None }) || a.words.len() != 1 {
        return false;
    }
    let mut i: usize = 0;
    while i < ws.len()
        invariant
            a.words@.len() == 1,
            reads(a.linear.den(), rank as nat, IndexSum { c: a.linear.constant, d: 0, by: None }),
        decreases ws@.len() - i,
    {
        if is_word(&a.words[0].1, rank, &ws[i].1, u) {
            proof {
                reveal(guard_reads);
                assert(word_is(a.words@[0].1, rank as nat, ws@[i as int].1, *u));
            }
            return true;
        }
        i += 1;
    }
    false
}

/// The points of a fact are rows of the law: either one coordinate below the law's count or a
/// smaller one, or no coordinate at all, and the law has a row 0 whatever the parameters are.
#[verifier::opaque]
pub open spec fn box_is(bounds: Seq<LinearData>, dims: nat, counts: IndexSum) -> bool {
    &&& bounds.len() == dims && counts.d == 0
    &&& dims == 0 && counts.by is None && counts.c >= 1 || dims == 1 && bounds[0].constant
        <= counts.c && reads(bounds[0].den(), 1, IndexSum { c: bounds[0].constant, ..counts })
}

/// `box_is`, decided.
pub(super) fn is_box(bounds: &[LinearData], rank: u64, counts: &IndexSum) -> (r: bool)
    ensures
        r ==> box_is(bounds@, rank as nat, *counts) && rank <= 1,
{
    proof {
        reveal(box_is);
    }
    if bounds.len() as u64 != rank || counts.d != 0 {
        return false;
    }
    if rank == 0 {
        return counts.by.is_none() && counts.c >= 1;
    }
    if rank != 1 || bounds[0].constant > counts.c {
        return false;
    }
    match sum_of(&bounds[0], 1) {
        Some(s) => same_sum(&s, &IndexSum { c: bounds[0].constant, ..*counts }),
        None => false,
    }
}

/// **Fact `a` follows from law `l`**: it speaks of the same rows or fewer, and asks the same of the
/// line or less.
#[verifier::opaque]
pub open spec fn fact_by(a: AssertData, l: IndexedLaw, u: BlockUpload) -> bool {
    a matches AssertData::AllHold { rank, bounds, guards, conclusion } && {
        &&& box_is(bounds@, rank as nat, l.count) && affine_is(conclusion, rank as nat, l.line, u)
        &&& forall|i: int|
            0 <= i < guards@.len() ==> guard_reads(
                #[trigger] guards@[i],
                rank as nat,
                l.line.words@,
                u,
            )
    }
}

/// `fact_by`, decided. `false` does not mean that the fact is false: another law may give it.
pub fn is_fact(a: &AssertData, l: &IndexedLaw, u: &BlockUpload) -> (r: bool)
    ensures
        r ==> fact_by(*a, *l, *u),
{
    let AssertData::AllHold { rank, bounds, guards, conclusion } = a else { return false };
    if !is_box(bounds.as_slice(), *rank, &l.count) || !is_affine(
        conclusion,
        *rank as usize,
        &l.line,
        u,
    ) {
        return false;
    }
    let mut i: usize = 0;
    while i < guards.len()
        invariant
            i <= guards@.len() && *rank <= 1,
            forall|j: int|
                0 <= j < i ==> guard_reads(#[trigger] guards@[j], *rank as nat, l.line.words@, *u),
        decreases guards@.len() - i,
    {
        if !is_guard(&guards[i], *rank as usize, l.line.words.as_slice(), u) {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(fact_by);
    }
    true
}

/// **Fact `a` follows from `o`**: it speaks of the same rows or fewer, and no two of them have the
/// same value. Where values below 0 do not count, the fact's one guard is that value.
#[verifier::opaque]
pub open spec fn once_by(a: AssertData, o: DistinctLaw, u: BlockUpload) -> bool {
    a matches AssertData::Distinct { rank, bounds, guards, value } && {
        &&& rank == 1 && box_is(bounds@, 1, o.count) && value.linear.constant == o.line.sum.c
            && affine_is(value, 1, o.line, u)
        &&& once_guards(guards@, o, u)
    }
}

/// The guards of such a fact: its value where values below 0 do not count, otherwise none.
// verus-lint: allow(no-new-open-spec): a choice between one guard and none
pub open spec fn once_guards(gs: Seq<AffineData>, o: DistinctLaw, u: BlockUpload) -> bool {
    if o.live {
        gs.len() == 1 && gs[0].linear.constant == o.line.sum.c && affine_is(gs[0], 1, o.line, u)
    } else {
        gs.len() == 0
    }
}

/// `once_by`, decided.
pub fn is_once(a: &AssertData, o: &DistinctLaw, u: &BlockUpload) -> (r: bool)
    ensures
        r ==> once_by(*a, *o, *u),
{
    let AssertData::Distinct { rank, bounds, guards, value } = a else { return false };
    if *rank != 1 || !is_box(bounds.as_slice(), 1, &o.count) || value.linear.constant
        != o.line.sum.c || !is_affine(value, 1, &o.line, u) {
        return false;
    }
    let guarded = if o.live {
        guards.len() == 1 && guards[0].linear.constant == o.line.sum.c && is_affine(
            &guards[0],
            1,
            &o.line,
            u,
        )
    } else {
        guards.is_empty()
    };
    proof {
        reveal(once_by);
    }
    guarded
}

// ---------------------------------------------------------------- From a law to the fact, in a
// memory
/// A word of a fact has the value of the block's word, where the upload leaves it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_word_read(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    q: Point,
    w: (WordData, WordPlace),
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        word_is(w.0, q.len(), w.1, u) && place_fits(params, w.1, item_of(q)),
    ensures
        word_value(ma.0, ma.1, q, w.0.den()) == Some(place_word(b, params, w.1, item_of(q))),
{
    reveal(word_is);
    let (w, p, at) = (w.0, w.1, sum_value(w.1.at, params, item_of(q)));
    let i = choose|i: int|
        0 <= i < upload_ends(u).len() && {
            let (e, w0) = (#[trigger] upload_ends(u)[i], w.index.constant - p.at.c);
            &&& e.buffer == w.buffer && w0 >= 0 && p.from == e.start + w0 * word_width(p.kind.den())
            &&& p.from + p.room * word_width(p.kind.den()) <= e.end
        };
    let w0 = w.index.constant - p.at.c;
    let t = TableAt { buf: w.buffer.0, at: w0 as i64 };
    assert(placed(upload_ends(u), t, p.kind, p.room as int, p.from as int)) by {
        reveal(placed);
        assert(lies_in(upload_ends(u)[i], t, p.kind, p.room as int, p.from as int));
    }
    lemma_placed_word(
        ma.0,
        ma.1,
        upload_ends(u),
        b,
        t,
        column_at(p.from, p.kind, p.room as int),
        at,
    );
    assert(eval_linear(ma.1, q, w.index.den()) == Some(w0 + at)) by {
        reveal(reads);
    }
    lemma_buffer_word(ma.0, ma.1, q, w.index.den(), BufferIx(w.buffer.0), p.kind, w0 + at);
}

/// The first `n` words of a term add up to the same as the line's.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_words_read(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    q: Point,
    al: (AffineData, IndexedWordSum),
    n: nat,
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        affine_is(al.0, q.len(), al.1, u) && line_fits(params, al.1, item_of(q)),
        n <= al.1.words@.len(),
    ensures
        sum_words(ma.0, ma.1, q, al.0.den().words, n) == Some(
            words_value(b, params, al.1.words@, item_of(q), n),
        ),
    decreases n,
{
    if n > 0 {
        lemma_words_read(ma, b, params, u, q, al, (n - 1) as nat);
        reveal(affine_is);
        reveal(line_fits);
        let (x, y) = (al.0.words@[n - 1], al.1.words@[n - 1]);
        lemma_word_read(ma, b, params, u, q, (x.1, y.1));
        assert(al.0.den().words[n - 1] == (x.0 as int, x.1.den()));
    }
}

/// A term of a fact has its line's value plus the difference of their numbers.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(super) proof fn lemma_line_read(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    q: Point,
    al: (AffineData, IndexedWordSum),
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        affine_is(al.0, q.len(), al.1, u) && line_fits(params, al.1, item_of(q)),
    ensures
        eval_affine(ma.0, ma.1, q, al.0.den()) == Some(
            line_value(b, params, al.1, item_of(q)) + (al.0.linear.constant - al.1.sum.c),
        ),
        al.0.linear.constant >= al.1.sum.c,
{
    lemma_words_read(ma, b, params, u, q, al, al.1.words@.len());
    reveal(affine_is);
    reveal(line_fits);
    assert(eval_linear(ma.1, q, al.0.linear.den()) == Some(
        sum_value(IndexSum { c: al.0.linear.constant, ..al.1.sum }, params, item_of(q)),
    )) by {
        reveal(reads);
    }
}

/// A guard whose word the law has can be read.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_guard_read(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    q: Point,
    gl: (AffineData, IndexedWordSum),
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        guard_reads(gl.0, q.len(), gl.1.words@, u) && line_fits(params, gl.1, item_of(q)),
    ensures
        eval_affine(ma.0, ma.1, q, gl.0.den()) is Some,
{
    reveal(guard_reads);
    reveal(line_fits);
    let (g, ws) = (gl.0, gl.1.words@);
    let i = choose|i: int|
        0 <= i < ws.len() && word_is(g.words@[0].1, q.len(), (#[trigger] ws[i]).1, u);
    lemma_word_read(ma, b, params, u, q, (g.words@[0].1, ws[i].1));
    assert(eval_linear(ma.1, q, g.linear.den()) is Some) by {
        reveal(reads);
    }
    assert(g.den().words[0] == (g.words@[0].0 as int, g.words@[0].1.den()) && g.den().words.len()
        == 1);
    assert(sum_words(ma.0, ma.1, q, g.den().words, 0) == Some(0int));
    assert(sum_words(ma.0, ma.1, q, g.den().words, 1) is Some);
}

/// A point of a fact's box is one of the law's rows.
pub(super) proof fn lemma_box_item(
    args: Args,
    params: Seq<i64>,
    q: Point,
    bounds: Seq<LinearData>,
    rank: nat,
    counts: IndexSum,
)
    requires
        params_are(params, args) && names_param_of(params, counts.by),
        box_is(bounds, rank, counts) && in_box(args, q, rank, linears_den(bounds)),
    ensures
        q.len() == rank && 0 <= item_of(q) < sum_value(counts, params, 0),
{
    reveal(box_is);
    if rank == 1 {
        reveal(reads);
        assert(linears_den(bounds)[0] == bounds[0].den());
        lemma_mul_basics(item_of(q));
        assert(eval_linear(args, q, linears_den(bounds)[0]) == Some(
            sum_value(IndexSum { c: bounds[0].constant, ..counts }, params, item_of(q)),
        ));
    }
}

/// **A law of the block is the fact, in every memory that has the block where the upload leaves
/// it.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_fact_by(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    a: AssertData,
    l: IndexedLaw,
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        fact_by(a, l, u) && law_holds(b, params, l),
    ensures
        fact_in(ma.0, ma.1, a),
{
    reveal(fact_by);
    reveal(law_holds);
    reveal(fact_in);
    reveal(AssertData::den);
    if let AssertData::AllHold { rank, bounds, guards, conclusion } = a {
        let gs = affines_den(guards@);
        assert forall|q: Point| #[trigger]
            in_box(ma.1, q, rank as nat, linears_den(bounds@)) implies guards_defined(
            ma.0,
            ma.1,
            q,
            gs,
        ) && (eval_affine(ma.0, ma.1, q, conclusion.den()) matches Some(c) && c >= 0) by {
            lemma_box_item(ma.1, params, q, bounds@, rank as nat, l.count);
            assert(line_true(b, params, l.line, item_of(q)));
            lemma_line_read(ma, b, params, u, q, (conclusion, l.line));
            assert forall|i: int| 0 <= i < gs.len() implies (#[trigger] eval_affine(
                ma.0,
                ma.1,
                q,
                gs[i],
            )) is Some by {
                assert(gs[i] == guards@[i].den());
                assert(guard_reads(guards@[i], rank as nat, l.line.words@, u));
                lemma_guard_read(ma, b, params, u, q, (guards@[i], l.line));
            }
        }
    }
}

/// The value of a fact that no two points share, at a point, is the line's value at the point's
/// row.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_once_value(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    x: (Seq<LinearData>, AffineData, DistinctLaw),
    q: Point,
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        box_is(x.0, 1, x.2.count) && affine_is(x.1, 1, x.2.line, u) && x.1.linear.constant
            == x.2.line.sum.c,
        once_holds(b, params, x.2) && in_box(ma.1, q, 1, linears_den(x.0)),
    ensures
        q.len() == 1 && q[0] == item_of(q) && 0 <= item_of(q) < sum_value(x.2.count, params, 0),
        eval_affine(ma.0, ma.1, q, x.1.den()) == Some(line_value(b, params, x.2.line, item_of(q))),
{
    let o = x.2;
    assert(names_param_of(params, o.count.by)) by {
        reveal(once_holds);
    }
    lemma_box_item(ma.1, params, q, x.0, 1, o.count);
    assert(line_fits(params, o.line, item_of(q))) by {
        reveal(once_holds);
    }
    lemma_line_read(ma, b, params, u, q, (x.1, o.line));
}

/// If the guards of such a fact hold at a point, the point's row counts. The guards can always be
/// read.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_once_guard(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    x: (Seq<LinearData>, Seq<AffineData>, DistinctLaw),
    q: Point,
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        box_is(x.0, 1, x.2.count) && once_guards(x.1, x.2, u),
        once_holds(b, params, x.2) && in_box(ma.1, q, 1, linears_den(x.0)),
    ensures
        guards_defined(ma.0, ma.1, q, affines_den(x.1)),
        guards_hold(ma.0, ma.1, q, affines_den(x.1)) ==> counts(b, params, x.2, item_of(q)),
{
    let (bounds, guards, o) = x;
    if o.live {
        lemma_once_value(ma, b, params, u, (bounds, guards[0], o), q);
        assert(affines_den(guards)[0] == guards[0].den() && affines_den(guards).len() == 1);
    } else {
        assert(names_param_of(params, o.count.by)) by {
            reveal(once_holds);
        }
        lemma_box_item(ma.1, params, q, bounds, 1, o.count);
        assert(affines_den(guards).len() == 0);
    }
}

/// At point `q` the guards and the value `gv.1` can be read.
#[verifier::opaque]
spec fn point_read(ma: (Mem, Args), q: Point, gv: (Seq<Affine>, Affine)) -> bool {
    guards_defined(ma.0, ma.1, q, gv.0) && eval_affine(ma.0, ma.1, q, gv.1) is Some
}

/// If the guards hold at both points `q` and `x`, their values differ.
#[verifier::opaque]
spec fn points_apart(ma: (Mem, Args), q: Point, x: Point, gv: (Seq<Affine>, Affine)) -> bool {
    guards_hold(ma.0, ma.1, q, gv.0) && guards_hold(ma.0, ma.1, x, gv.0) ==> eval_affine(
        ma.0,
        ma.1,
        q,
        gv.1,
    ) != eval_affine(ma.0, ma.1, x, gv.1)
}

/// Point `q` is row `q[0]`: it has that row's value, and the row counts if its guards hold.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
spec fn point_is(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    o: DistinctLaw,
    q: Point,
    gv: (Seq<Affine>, Affine),
) -> bool {
    &&& q.len() == 1 && q[0] == item_of(q) && guards_defined(ma.0, ma.1, q, gv.0)
    &&& guards_hold(ma.0, ma.1, q, gv.0) ==> counts(b, params, o, item_of(q))
    &&& eval_affine(ma.0, ma.1, q, gv.1) == Some(line_value(b, params, o.line, item_of(q)))
}

/// Each point of the box is its row.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_once_point(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    y: (Seq<LinearData>, Seq<AffineData>, AffineData, DistinctLaw),
    q: Point,
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        box_is(y.0, 1, y.3.count) && affine_is(y.2, 1, y.3.line, u) && y.2.linear.constant
            == y.3.line.sum.c && once_guards(y.1, y.3, u),
        once_holds(b, params, y.3) && in_box(ma.1, q, 1, linears_den(y.0)),
    ensures
        point_is(ma, b, params, y.3, q, (affines_den(y.1), y.2.den())),
{
    lemma_once_value(ma, b, params, u, (y.0, y.2, y.3), q);
    lemma_once_guard(ma, b, params, u, (y.0, y.1, y.3), q);
    reveal(point_is);
}

/// Two different points are apart, since the line has a different value at each row that counts.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
proof fn lemma_once_pair(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    o: DistinctLaw,
    qx: (Point, Point),
    gv: (Seq<Affine>, Affine),
)
    requires
        once_holds(b, params, o) && qx.0 != qx.1,
        point_is(ma, b, params, o, qx.0, gv) && point_is(ma, b, params, o, qx.1, gv),
    ensures
        points_apart(ma, qx.0, qx.1, gv),
{
    hide(guards_hold);
    hide(guards_defined);
    hide(eval_affine);
    reveal(point_is);
    reveal(points_apart);
    let (q, x) = qx;
    if item_of(q) == item_of(x) {
        assert(q =~= x);
    }
    if counts(b, params, o, item_of(q)) && counts(b, params, o, item_of(x)) {
        assert(line_value(b, params, o.line, item_of(q)) != line_value(
            b,
            params,
            o.line,
            item_of(x),
        )) by {
            reveal(once_holds);
        }
    }
}

/// A fact that no two points have the same value holds if it can be read at each point and each two
/// points are apart. `y`: the fact's bounds, guards and value.
proof fn lemma_distinct_in(
    ma: (Mem, Args),
    a: AssertData,
    y: (Seq<LinearData>, Seq<AffineData>, AffineData),
)
    requires
        a matches AssertData::Distinct { rank, bounds, guards, value } && rank == 1 && bounds@
            == y.0 && guards@ == y.1 && value == y.2,
        forall|q: Point| #[trigger]
            in_box(ma.1, q, 1, linears_den(y.0)) ==> point_read(
                ma,
                q,
                (affines_den(y.1), y.2.den()),
            ),
        forall|q: Point, x: Point| #[trigger]
            in_box(ma.1, q, 1, linears_den(y.0)) && #[trigger] in_box(ma.1, x, 1, linears_den(y.0))
                && q != x ==> points_apart(ma, q, x, (affines_den(y.1), y.2.den())),
    ensures
        fact_in(ma.0, ma.1, a),
{
    let (bs, gs, v) = (linears_den(y.0), affines_den(y.1), y.2.den());
    assert(a.den() == MemAssert::Distinct { rank: 1, bounds: bs, guards: gs, value: v }) by {
        reveal(AssertData::den);
    }
    assert forall|q: Point| #[trigger] in_box(ma.1, q, 1, bs) implies guards_defined(
        ma.0,
        ma.1,
        q,
        gs,
    ) && eval_affine(ma.0, ma.1, q, v) is Some by {
        assert(point_read(ma, q, (gs, v)));
        reveal(point_read);
    }
    assert forall|q: Point, x: Point| #[trigger]
        in_box(ma.1, q, 1, bs) && #[trigger] in_box(ma.1, x, 1, bs) && q != x && guards_hold(
            ma.0,
            ma.1,
            q,
            gs,
        ) && guards_hold(ma.0, ma.1, x, gs) implies eval_affine(ma.0, ma.1, q, v) != eval_affine(
        ma.0,
        ma.1,
        x,
        v,
    ) by {
        assert(points_apart(ma, q, x, (gs, v)));
        reveal(points_apart);
    }
    reveal(fact_in);
}

/// **A law that no two rows have the same value is the fact, in every memory that has the block
/// where the upload leaves it.**
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_once_by(
    ma: (Mem, Args),
    b: Seq<u8>,
    params: Seq<i64>,
    u: BlockUpload,
    a: AssertData,
    o: DistinctLaw,
)
    requires
        block_in(ma.0, ma.1, upload_ends(u), b) && parts_inside(upload_ends(u), b.len() as int)
            && params_are(params, ma.1),
        once_by(a, o, u) && once_holds(b, params, o),
    ensures
        fact_in(ma.0, ma.1, a),
{
    hide(in_box);
    reveal(once_by);
    if let AssertData::Distinct { rank, bounds, guards, value } = a {
        let (bs, gv) = (linears_den(bounds@), (affines_den(guards@), value.den()));
        let y = (bounds@, guards@, value, o);
        assert forall|q: Point| #[trigger] in_box(ma.1, q, 1, bs) implies point_read(ma, q, gv) by {
            lemma_once_point(ma, b, params, u, y, q);
            reveal(point_is);
            reveal(point_read);
        }
        assert forall|q: Point, x: Point| #[trigger]
            in_box(ma.1, q, 1, bs) && #[trigger] in_box(ma.1, x, 1, bs) && q
                != x implies points_apart(ma, q, x, gv) by {
            lemma_once_point(ma, b, params, u, y, q);
            lemma_once_point(ma, b, params, u, y, x);
            lemma_once_pair(ma, b, params, o, (q, x), gv);
        }
        lemma_distinct_in(ma, a, (bounds@, guards@, value));
    }
}

} // verus!
