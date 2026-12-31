//! Stored values in a page pool: **an entry fact reads the rows before the record's own.**
//!
//! A record adds rows to a request's kept values. What its entry says is stored is the rows from
//! before: position `x` of batched request `s` with
//! `lens[s] - starts[s + 1] + starts[s] - 1 - x >= 0`, where `lens[s]` is the row's length after
//! the record and `starts[s + 1] - starts[s]` the number of rows it adds (**the old-rows guard**).
//! Where one row stands for `n` positions, `x` is the last of them. Each other guard of such a fact
//! reads coordinates only (`reads_from`). That every plan's entry facts have this form is
//! `kept_cells_check`'s to ask.
//!
//! So where the three words have values, all guards have one at every point of the box, also at
//! points that no request has, and a point they let through has its position below the row's old
//! length (`lemma_rows_from`).
//!
//! Where old pages have left, the guards that find the position's page load one word more, how many
//! (`entry_page`). Such a guard has a value where that word has one (`reads_from`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus has a specification for push"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use crate::entry_page::{first_word_data, ReleasedPageCounts};
#[cfg(verus_keep_ghost)]
use crate::entry_page::{first_page, released_count_word, lemma_first_word};
use crate::kept_covers::*;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
use coral_plan_ir::facts::word_eq;
use coral_plan_ir::terms::{affine_eq, linear_below};
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;

verus! {

// ---------------------------------------------------------------- The statement
/// What the old-rows guard of an entry fact names.
#[derive(Clone, Copy)]
pub struct ReadGuard {
    /// The coordinates, the batched request's bound, and the lengths.
    pub len: RowGuard,
    /// The buffer of the starts.
    pub starts: u64,
    /// The word of it that is batched request 0's start, counted in words of the lengths' kind.
    pub starts_at: i64,
}

/// The word that is the start of batched request `pt[row] + more`.
// verus-lint: allow(no-new-open-spec): one word, which the engine compares with its own table's
pub open spec fn start_word(g: ReadGuard, more: int) -> Word {
    Word {
        buffer: BufferId(g.starts as nat),
        index: Linear {
            constant: g.starts_at + more,
            terms: seq![(1int, Var::Dim(DimId(g.len.row as nat)))],
            stride_terms: seq![],
        },
        kind: g.len.kind.den(),
    }
}

/// `lens[s] - starts[s + 1] + starts[s] - 1 - closing_place(n, i)`, where one row stands for `n`
/// positions: with `n = 1`, less 1 and the position `i`.
pub closed spec fn old_guard(g: ReadGuard) -> Affine {
    Affine {
        linear: Linear {
            constant: -(g.len.places as int),
            terms: seq![(-(g.len.places as int), Var::Dim(DimId(g.len.pos as nat)))],
            stride_terms: seq![],
        },
        words: seq![
            (1int, length_word(g.len)),
            (-1int, start_word(g, 1)),
            (1int, start_word(g, 0)),
        ],
    }
}

/// `l` reads coordinates of the box with bounds `bs` only, and not `row`.
#[verifier::opaque]
pub open spec fn reads_box(l: Linear, row: u64, bs: Seq<Linear>) -> bool {
    skips(l, row) && forall|t: int|
        0 <= t < l.terms.len() ==> ((#[trigger] l.terms[t]).1 matches Var::Dim(x) ==> x.0
            < bs.len())
}

/// `a` loads the pages that have left and nothing else, and reads coordinates of the box only, not
/// the batched request.
// verus-lint: allow(no-new-open-spec): one word and one opaque fact
pub open spec fn loads_first(
    a: Affine,
    f: Option<ReleasedPageCounts>,
    row: u64,
    bs: Seq<Linear>,
) -> bool {
    f matches Some(w) && a.words.len() == 1 && a.words[0].1 == released_count_word(w, row as nat)
        && reads_box(a.linear, row, bs)
}

/// The old-rows guard is one of `gs`; each other reads coordinates only and not the batched
/// request, but for the one word `first`.
#[verifier::opaque]
pub open spec fn guards_from(
    gs: Seq<Affine>,
    g: ReadGuard,
    f: Option<ReleasedPageCounts>,
    bs: Seq<Linear>,
) -> bool {
    &&& gs.contains(old_guard(g))
    &&& forall|k: int|
        0 <= k < gs.len() ==> #[trigger] gs[k] == old_guard(g) || (gs[k].words.len() == 0
            && reads_box(gs[k].linear, g.len.row, bs)) || loads_first(gs[k], f, g.len.row, bs)
}

/// **Entry fact `a` reads the rows before the record's own**, on the pages that its request still
/// lists.
#[verifier::opaque]
pub open spec fn reads_from(a: MemAssert, g: ReadGuard, f: Option<ReleasedPageCounts>) -> bool {
    a matches MemAssert::Stores { view, .. } && view.bounds.len() == view.rank && bounds_plain(
        view.bounds,
        g.len,
    ) && guards_from(view.guards, g, f, view.bounds)
}

// ---------------------------------------------------------------- What it gives
/// **An old-rows guard says what it names**: two that are one guard have the same coordinates and
/// the same tables.
pub proof fn lemma_read_names(g: ReadGuard, h: ReadGuard)
    requires
        old_guard(g) == old_guard(h),
    ensures
        g.len.pos == h.len.pos && g.len.places == h.len.places && g.len.row == h.len.row
            && g.len.buffer == h.len.buffer && g.len.at == h.len.at,
        g.len.kind.den() == h.len.kind.den() && g.starts == h.starts && g.starts_at == h.starts_at,
{
    let (a, b) = (old_guard(g), old_guard(h));
    assert(a.linear.terms[0] == b.linear.terms[0]);
    assert(a.words[0] == b.words[0] && a.words[2] == b.words[2]);
    assert(length_word(g.len).index.terms[0] == length_word(h.len).index.terms[0]);
}

/// An old-rows guard loads words and counts down from them by the position.
pub proof fn lemma_old_guard_counts(g: ReadGuard)
    ensures
        old_guard(g).words.len() == 3 && old_guard(g).linear.terms.len() == 1,
        old_guard(g).linear.terms[0] == (-(g.len.places as int), Var::Dim(DimId(g.len.pos as nat))),
{
}

/// One more word of a sum.
proof fn lemma_one_word(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat, r: int, x: int)
    requires
        n < ws.len(),
        sum_words(m, args, pt, ws, n) == Some(r),
        word_value(m, args, pt, ws[n as int].1) == Some(x),
    ensures
        ws[n as int].0 == 1 ==> sum_words(m, args, pt, ws, n + 1) == Some(r + x),
        ws[n as int].0 == -1 ==> sum_words(m, args, pt, ws, n + 1) == Some(r - x),
{
    assert(sum_words(m, args, pt, ws, n + 1) == Some(r + ws[n as int].0 * x));
    assert(1 * x == x && -1 * x == -x);
}

/// The old-rows guard's value.
pub(crate) proof fn lemma_old_guard(
    m: Mem,
    args: Args,
    pt: Point,
    g: ReadGuard,
    n: int,
    hi: int,
    lo: int,
)
    requires
        g.len.pos < pt.len(),
        word_value(m, args, pt, length_word(g.len)) == Some(n),
        word_value(m, args, pt, start_word(g, 1)) == Some(hi),
        word_value(m, args, pt, start_word(g, 0)) == Some(lo),
    ensures
        eval_affine(m, args, pt, old_guard(g)) == Some(
            n - (hi - lo) - 1 - closing_place(g.len.places as int, pt[g.len.pos as int]),
        ),
{
    let a = old_guard(g);
    let ws = a.words;
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    let (k, i) = (g.len.places as int, pt[g.len.pos as int]);
    vstd::arithmetic::mul::lemma_mul_unary_negation(k, i);
    assert(a.linear.terms[0] == (-k, Var::Dim(DimId(g.len.pos as nat))));
    assert(eval_linear(args, pt, a.linear) == Some(-k - k * i));
    assert(ws[0] == (1int, length_word(g.len)) && ws[1] == (-1int, start_word(g, 1)) && ws[2] == (
        1int,
        start_word(g, 0),
    ));
    assert(sum_words(m, args, pt, ws, 0) == Some(0int));
    lemma_one_word(m, args, pt, ws, 0, 0, n);
    lemma_one_word(m, args, pt, ws, 1, n, hi);
    lemma_one_word(m, args, pt, ws, 2, n - hi, lo);
}

/// A term that reads coordinates of the box has a value at each of its points.
pub proof fn lemma_reads_box(l: Linear, row: u64, bs: Seq<Linear>, args: Args, pt: Point, n: nat)
    requires
        reads_box(l, row, bs),
        pt.len() == bs.len(),
        n <= l.terms.len(),
    ensures
        sum_terms(args, pt, l.terms, n) is Some,
        n == l.terms.len() ==> eval_linear(args, pt, l) is Some,
    decreases n,
{
    reveal(reads_box);
    reveal(skips);
    reveal_with_fuel(sum_strides, 1);
    if n > 0 {
        lemma_reads_box(l, row, bs, args, pt, (n - 1) as nat);
        assert(l.terms[n - 1].1 is Dim);
    }
}

/// A guard with the one word `first` has a value where the word has one.
proof fn lemma_loads_first(
    b: Affine,
    f: Option<ReleasedPageCounts>,
    row: u64,
    bs: Seq<Linear>,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        loads_first(b, f, row, bs),
        pt.len() == bs.len() && row < pt.len(),
        first_page(m, args, f, pt[row as int]) is Some,
    ensures
        eval_affine(m, args, pt, b) is Some,
{
    lemma_reads_box(b.linear, row, bs, args, pt, b.linear.terms.len());
    lemma_first_word(m, args, pt, f->Some_0, row as nat);
    reveal_with_fuel(sum_words, 2);
}

/// **What the reader's guards say.** Where the row's length and the two starts have the values `w`
/// (the length, the next row's start, the row's start), and the number of pages that have left is
/// there, every guard of the entry fact has a value at `pt`, any point of its box; and if they hold
/// there, the position that names the point's row is below the length before the record.
pub proof fn lemma_rows_from(
    a: MemAssert,
    g: ReadGuard,
    f: Option<ReleasedPageCounts>,
    m: Mem,
    args: Args,
    pt: Point,
    w: (int, int, int),
)
    requires
        reads_from(a, g, f),
        a matches MemAssert::Stores { view, .. } && in_box(args, pt, view.rank, view.bounds),
        word_value(m, args, pt, length_word(g.len)) == Some(w.0),
        word_value(m, args, pt, start_word(g, 1)) == Some(w.1),
        word_value(m, args, pt, start_word(g, 0)) == Some(w.2),
        first_page(m, args, f, pt[g.len.row as int]) is Some,
    ensures
        g.len.pos < pt.len() && g.len.row < pt.len(),
        a matches MemAssert::Stores { view, .. } && guards_defined(m, args, pt, view.guards) && (
        guards_hold(m, args, pt, view.guards) ==> closing_place(
            g.len.places as int,
            pt[g.len.pos as int],
        ) < w.0 - (w.1 - w.2)),
{
    reveal(reads_from);
    reveal(guards_from);
    if let MemAssert::Stores { view, .. } = a {
        let gs = view.guards;
        assert(g.len.pos < pt.len() && g.len.row < pt.len()) by {
            reveal(bounds_plain);
        }
        lemma_old_guard(m, args, pt, g, w.0, w.1, w.2);
        assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            gs[k],
        )) is Some by {
            let b = gs[k];
            if b != old_guard(g) {
                if b.words.len() == 0 {
                    lemma_reads_box(
                        b.linear,
                        g.len.row,
                        view.bounds,
                        args,
                        pt,
                        b.linear.terms.len(),
                    );
                    reveal_with_fuel(sum_words, 1);
                } else {
                    lemma_loads_first(b, f, g.len.row, view.bounds, m, args, pt);
                }
            }
        }
        if guards_hold(m, args, pt, gs) {
            let k = choose|k: int| 0 <= k < gs.len() && gs[k] == old_guard(g);
            assert(eval_affine(m, args, pt, gs[k]) is Some);
        }
    }
}

// ---------------------------------------------------------------- The check
pub(crate) fn check_reads_box(l: &LinearData, row: u64, bs: &Vec<LinearData>) -> (r: bool)
    ensures
        r ==> reads_box(l.den(), row, linears_den(bs@)),
{
    if !check_skips(l, row) || !linear_below(l, bs.len() as u64) {
        return false;
    }
    proof {
        reveal(reads_box);
    }
    true
}

/// One word whose index is `at + pt[row]`.
fn row_word(buffer: u64, at: i64, row: u64, kind: WordKindData) -> (w: WordData)
    ensures
        w.den() == (Word {
            buffer: BufferId(buffer as nat),
            index: Linear {
                constant: at as int,
                terms: seq![(1int, Var::Dim(DimId(row as nat)))],
                stride_terms: seq![],
            },
            kind: kind.den(),
        }),
{
    let mut ix: Vec<(i64, VarData)> = Vec::new();
    ix.push((1, VarData::Dim(row)));
    let w = WordData {
        buffer: BufferIx(buffer),
        index: LinearData { constant: at, terms: ix, stride_terms: Vec::new() },
        kind,
    };
    proof {
        let l = w.den().index;
        assert(l.terms =~= seq![(1int, Var::Dim(DimId(row as nat)))]);
        assert(l.stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    }
    w
}

/// The old-rows guard as plan data; `None` when a word's number passes an `i64`.
pub fn old_guard_data(g: ReadGuard) -> (r: Option<AffineData>)
    ensures
        r matches Some(a) ==> a.den() == old_guard(g),
{
    let next = g.starts_at.checked_add(1)?;
    let mut ts: Vec<(i64, VarData)> = Vec::new();
    let down = -(g.len.places as i64);
    ts.push((down, VarData::Dim(g.len.pos)));
    let mut ws: Vec<(i64, WordData)> = Vec::new();
    ws.push((1, row_word(g.len.buffer, g.len.at, g.len.row, g.len.kind)));
    ws.push((-1, row_word(g.starts, next, g.len.row, g.len.kind)));
    ws.push((1, row_word(g.starts, g.starts_at, g.len.row, g.len.kind)));
    let a = AffineData {
        linear: LinearData { constant: down, terms: ts, stride_terms: Vec::new() },
        words: ws,
    };
    proof {
        let (d, e) = (a.den(), old_guard(g));
        assert(d.linear.terms =~= e.linear.terms);
        assert(d.linear.stride_terms =~= e.linear.stride_terms);
        assert(d.words =~= e.words);
    }
    Some(a)
}

/// What the first guard that loads three words names, if it has the old-rows guard's shape. Only a
/// guess: `check_guards_from` compares the whole guard.
pub fn read_guard(v: &ViewData) -> (r: Option<ReadGuard>)
    ensures
        r matches Some(g) ==> 0 < g.len.places,
{
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            k <= v.guards@.len(),
        decreases v.guards@.len() - k,
    {
        let a = &v.guards[k];
        if a.words.len() == 3 && a.linear.terms.len() == 1 && a.words[0].1.index.terms.len() == 1 {
            let (w, s) = (&a.words[0].1, &a.words[2].1);
            if let (VarData::Dim(pos), VarData::Dim(row), Some(places)) = (
                &a.linear.terms[0].1,
                &w.index.terms[0].1,
                find_positions_per_stored_row(a.linear.terms[0].0),
            ) {
                if *row < v.bounds.len() as u64 && v.bounds[*row as usize].terms.len() == 1 {
                    if let VarData::Param(p) = &v.bounds[*row as usize].terms[0].1 {
                        let len = RowGuard {
                            pos: *pos,
                            places,
                            row: *row,
                            reqs: p.0,
                            buffer: w.buffer.0,
                            at: w.index.constant,
                            kind: w.kind,
                        };
                        return Some(
                            ReadGuard { len, starts: s.buffer.0, starts_at: s.index.constant },
                        );
                    }
                }
            }
        }
        k += 1;
    }
    None
}

/// `loads_first`, computed.
fn check_loads_first(
    a: &AffineData,
    f: &Option<ReleasedPageCounts>,
    row: u64,
    bs: &Vec<LinearData>,
) -> (r: bool)
    ensures
        r ==> loads_first(a.den(), *f, row, linears_den(bs@)),
{
    match f {
        Some(w) => a.words.len() == 1 && word_eq(&a.words[0].1, &first_word_data(w, row))
            && check_reads_box(&a.linear, row, bs),
        None => false,
    }
}

fn check_guards_from(
    gs: &Vec<AffineData>,
    g: ReadGuard,
    f: &Option<ReleasedPageCounts>,
    bs: &Vec<LinearData>,
) -> (r: bool)
    ensures
        r ==> guards_from(affines_den(gs@), g, *f, linears_den(bs@)),
{
    let old = match old_guard_data(g) {
        Some(a) => a,
        None => return false,
    };
    let mut found = false;
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len(),
            old.den() == old_guard(g),
            found ==> affines_den(gs@).contains(old_guard(g)),
            forall|i: int|
                0 <= i < k ==> #[trigger] affines_den(gs@)[i] == old_guard(g) || (affines_den(
                    gs@,
                )[i].words.len() == 0 && reads_box(
                    affines_den(gs@)[i].linear,
                    g.len.row,
                    linears_den(bs@),
                )) || loads_first(affines_den(gs@)[i], *f, g.len.row, linears_den(bs@)),
        decreases gs@.len() - k,
    {
        let a = &gs[k];
        assert(affines_den(gs@)[k as int] == a.den());
        let plain = a.words.is_empty() && check_reads_box(&a.linear, g.len.row, bs);
        let known = plain || check_loads_first(a, f, g.len.row, bs);
        if !known {
            if !affine_eq(a, &old) {
                return false;
            }
            found = true;
        }
        k += 1;
    }
    proof {
        reveal(guards_from);
    }
    found
}

/// The old-rows guard by which entry fact `a` reads the rows before the record's own, its pages
/// counted from the table `f`; `None`: it is not known to.
pub fn reads_from_x(a: &AssertData, f: &Option<ReleasedPageCounts>) -> (r: Option<ReadGuard>)
    ensures
        r matches Some(g) ==> 0 < g.len.places && reads_from(a.den(), g, *f),
{
    let v = match a {
        AssertData::Stores { view, .. } => view,
        _ => return None,
    };
    let g = read_guard(v)?;
    if v.bounds.len() as u64 != v.rank || !check_bounds_plain(&v.bounds, g.len)
        || !check_guards_from(&v.guards, g, f, &v.bounds) {
        return None;
    }
    proof {
        reveal(AssertData::den);
        reveal(ViewData::den);
        reveal(reads_from);
        assert(reads_from(a.den(), g, *f));
    }
    Some(g)
}

} // verus!
