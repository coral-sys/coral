//! Which facts are about a value in a page pool (`paged`), and **the length guard** of such a fact
//! at a plan's exit: `lens[s] - 1 - x >= 0`, position `x` of batched request `s` lies below the
//! row's length.
//!
//! A value may be kept once in `n` positions (`RowGuard::places`). Row `i` of it then stands for
//! the `n` positions `n * i .. n * i + n`, is named by the last of them
//! (`coral_math::blocks::closing_place`) and counts where that one lies below the length:
//! `lens[s] - 1 - (n * i + n - 1) >= 0`. With `n = 1`, row `i` is position `i`.
//!
//! Which coordinate is the batched request, which the position, and where the lengths lie, is read
//! off the guard (`RowGuard`). The guard of an entry fact, on the rows before the record's own, is
//! in `kept_reads`. What the two facts say of the pool's cells, whole and in the same places, is
//! `kept_cells_kind`'s.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus reads a push, not the vec macro"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::same_cells;
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
use coral_plan_ir::terms::affine_eq;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;

verus! {

// ---------------------------------------------------------------- The statement
/// What the length guard of an exit fact names.
#[derive(Clone, Copy)]
pub struct RowGuard {
    /// The coordinate of the cached position in the request: of the position, where each has a row.
    pub pos: u64,
    /// The positions that one cached position stands for.
    pub places: u32,
    /// The coordinate of the batched request.
    pub row: u64,
    /// The parameter that bounds the batched request.
    pub reqs: u64,
    /// The buffer of the lengths.
    pub buffer: u64,
    /// The word of it that is batched request 0's length.
    pub at: i64,
    /// The kind of its words.
    pub kind: WordKindData,
}

/// The word that is the length of batched request `pt[g.row]`.
// verus-lint: allow(no-new-open-spec): one word, which the engine compares with its own table's
pub open spec fn length_word(g: RowGuard) -> Word {
    Word {
        buffer: BufferId(g.buffer as nat),
        index: Linear {
            constant: g.at as int,
            terms: seq![(1int, Var::Dim(DimId(g.row as nat)))],
            stride_terms: seq![],
        },
        kind: g.kind.den(),
    }
}

/// `lens[s] - 1 - closing_place(n, i)`, as `lens[s] - n - n * i`.
pub closed spec fn length_guard(g: RowGuard) -> Affine {
    Affine {
        linear: Linear {
            constant: -(g.places as int),
            terms: seq![(-(g.places as int), Var::Dim(DimId(g.pos as nat)))],
            stride_terms: seq![],
        },
        words: seq![(1int, length_word(g))],
    }
}

/// `l` reads coordinates only, and not `row`.
#[verifier::opaque]
pub open spec fn skips(l: Linear, row: u64) -> bool {
    &&& l.stride_terms.len() == 0
    &&& forall|t: int|
        0 <= t < l.terms.len() ==> ((#[trigger] l.terms[t]).1 matches Var::Dim(x) && x.0 != row)
}

/// The bounds are constants, but for the batched request's, which is the parameter `g.reqs`.
#[verifier::opaque]
pub open spec fn bounds_plain(bs: Seq<Linear>, g: RowGuard) -> bool {
    &&& g.row < bs.len() && g.pos < bs.len() && g.pos != g.row
    &&& bs[g.row as int] == Linear {
        constant: 0,
        terms: seq![(1int, Var::Param(ParamId(g.reqs as nat)))],
        stride_terms: seq![],
    }
    &&& forall|k: int|
        0 <= k < bs.len() && k != g.row ==> (#[trigger] bs[k]).terms.len() == 0
            && bs[k].stride_terms.len() == 0
}

/// `l` reads two coordinates of the point, or more.
#[verifier::opaque]
pub open spec fn two_coordinates(l: Linear) -> bool {
    exists|i: int, j: int|
        0 <= i < j < l.terms.len() && (#[trigger] l.terms[i]).1 is Dim && (
        #[trigger] l.terms[j]).1 is Dim
}

/// **Word `w` names a page**: its place in the table reads two coordinates of the point, the
/// batched request and the page's number in the row's request. A word that the batched request
/// alone finds, such as a length, names none, whatever parameter it reads beside it.
// verus-lint: allow(no-new-open-spec): the index of one word, by which the check tells a page's
pub open spec fn names_page(w: Word) -> bool {
    two_coordinates(w.index)
}

/// Some cell lies where a page's word says.
#[verifier::opaque]
pub open spec fn in_pages(cs: Seq<Cell>) -> bool {
    exists|c: int, w: int|
        0 <= c < cs.len() && 0 <= w < cs[c].offset.words.len() && names_page(
            (#[trigger] cs[c].offset.words[w]).1,
        )
}

/// A page table finds the cells of `a`.
// verus-lint: allow(no-new-open-spec): which facts the check judges
pub open spec fn paged(a: AssertData) -> bool {
    a matches AssertData::Stores { view, .. } && in_pages(cells_den(view.cells@))
}

// ---------------------------------------------------------------- What it gives
/// A fact whose cells' places read no word is not paged, by what it denotes.
pub proof fn lemma_plain_not_paged(a: AssertData)
    requires
        a.den() matches MemAssert::Stores { view, .. } && forall|c: int|
            0 <= c < view.cells.len() ==> (#[trigger] view.cells[c]).offset.words.len() == 0,
    ensures
        !paged(a),
{
    reveal(AssertData::den);
    reveal(ViewData::den);
    if paged(a) {
        let c = lemma_paged_word(a);
        let v = a->Stores_view;
        let d = v.den();
        assert(a.den()->Stores_view == d);
        assert(d.cells[c].offset.words.len() == 0);
        assert(d.cells[c] == v.cells@[c].den());
        assert(v.cells@[c].den().offset.words.len() == v.cells@[c].offset.words@.len());
    }
}

/// A paged fact has a cell whose place reads a word.
pub proof fn lemma_paged_word(a: AssertData) -> (c: int)
    requires
        paged(a),
    ensures
        a matches AssertData::Stores { view, .. } && 0 <= c < view.cells@.len()
            && view.cells@[c].offset.words@.len() > 0,
{
    reveal(in_pages);
    let cs = a->Stores_view.cells@;
    let ds = cells_den(cs);
    let (c, w) = choose|c: int, w: int|
        0 <= c < ds.len() && 0 <= w < ds[c].offset.words.len() && names_page(
            (#[trigger] ds[c].offset.words[w]).1,
        );
    assert(ds[c] == cs[c].den());
    assert(cs[c].den().offset.words.len() == cs[c].offset.words@.len());
    c
}

/// Facts in the same cells are paged alike.
pub proof fn lemma_same_paged(a: AssertData, b: AssertData)
    requires
        paged(a),
        same_cells(a.den(), b.den()),
    ensures
        paged(b),
{
    reveal(AssertData::den);
    reveal(ViewData::den);
    if !(b is Stores) {
        assert(!(b.den() is Stores));
    }
    assert(a.den()->Stores_view == a->Stores_view.den() && b.den()->Stores_view
        == b->Stores_view.den());
}

/// A length guard loads one word and counts down from it by the position.
pub proof fn lemma_length_guard_counts(g: RowGuard)
    ensures
        length_guard(g).words.len() == 1 && length_guard(g).linear.terms.len() == 1,
{
}

/// The length guard's value: the row's length, less one, less the position that names the cached
/// position.
pub(crate) proof fn lemma_length_guard(m: Mem, args: Args, pt: Point, g: RowGuard)
    requires
        g.pos < pt.len(),
        word_value(m, args, pt, length_word(g)) is Some,
    ensures
        eval_affine(m, args, pt, length_guard(g)) == Some(
            word_value(m, args, pt, length_word(g))->Some_0 - 1 - closing_place(
                g.places as int,
                pt[g.pos as int],
            ),
        ),
{
    let a = length_guard(g);
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 2);
    let (n, i) = (g.places as int, pt[g.pos as int]);
    vstd::arithmetic::mul::lemma_mul_unary_negation(n, i);
    assert(a.linear.terms[0] == (-n, Var::Dim(DimId(g.pos as nat))));
    assert(a.words[0] == (1int, length_word(g)));
    let x = word_value(m, args, pt, length_word(g))->Some_0;
    assert(sum_terms(args, pt, a.linear.terms, 0) == Some(0int) && sum_words(
        m,
        args,
        pt,
        a.words,
        0,
    ) == Some(0int));
    assert(sum_terms(args, pt, a.linear.terms, 1) == Some(-(n * i)));
    assert(a.words[0].0 == 1 && a.words[0].1 == length_word(g));
    assert(sum_words(m, args, pt, a.words, 1) == Some(0 + a.words[0].0 * x));
    assert(1 * x == x);
    assert(eval_linear(args, pt, a.linear) == Some(-n - n * i));
}

/// Where the length guard has a value, the length is there.
pub(crate) proof fn lemma_length_there(m: Mem, args: Args, pt: Point, g: RowGuard)
    requires
        eval_affine(m, args, pt, length_guard(g)) is Some,
    ensures
        word_value(m, args, pt, length_word(g)) is Some,
{
    reveal_with_fuel(sum_words, 2);
    assert(length_guard(g).words[0].1 == length_word(g));
}

/// **A length guard says what it names**: two that are one guard have the same coordinates, the
/// same positions a row and the same table.
pub proof fn lemma_guard_names(g: RowGuard, h: RowGuard)
    requires
        length_guard(g) == length_guard(h),
    ensures
        g.pos == h.pos && g.places == h.places && g.row == h.row && g.buffer == h.buffer && g.at
            == h.at && g.kind.den() == h.kind.den(),
{
    let (a, b) = (length_guard(g), length_guard(h));
    assert(a.linear.terms[0] == b.linear.terms[0]);
    assert(a.words[0] == b.words[0]);
    assert(length_word(g).index.terms[0] == length_word(h).index.terms[0]);
}

// ---------------------------------------------------------------- Where every page stays
// ---------------------------------------------------------------- The check
pub(crate) fn check_skips(l: &LinearData, row: u64) -> (r: bool)
    ensures
        r ==> skips(l.den(), row),
{
    if !l.stride_terms.is_empty() {
        return false;
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|i: int|
                0 <= i < t ==> ((#[trigger] l.den().terms[i]).1 matches Var::Dim(x) && x.0 != row),
        decreases l.terms@.len() - t,
    {
        match l.terms[t].1 {
            VarData::Dim(x) if x != row => {},
            _ => return false,
        }
        assert(l.den().terms[t as int] == (
            l.terms@[t as int].0 as int,
            l.terms@[t as int].1.den(),
        ));
        t += 1;
    }
    proof {
        reveal(skips);
    }
    true
}

/// The length guard as plan data.
pub fn length_data(g: RowGuard) -> (a: AffineData)
    ensures
        a.den() == length_guard(g),
{
    let mut ts: Vec<(i64, VarData)> = Vec::new();
    let down = -(g.places as i64);
    ts.push((down, VarData::Dim(g.pos)));
    let mut ix: Vec<(i64, VarData)> = Vec::new();
    ix.push((1, VarData::Dim(g.row)));
    let index = LinearData { constant: g.at, terms: ix, stride_terms: Vec::new() };
    let w = WordData { buffer: BufferIx(g.buffer), index, kind: g.kind };
    let mut ws: Vec<(i64, WordData)> = Vec::new();
    ws.push((1, w));
    let a = AffineData {
        linear: LinearData { constant: down, terms: ts, stride_terms: Vec::new() },
        words: ws,
    };
    proof {
        let d = a.den();
        let e = length_guard(g);
        assert(d.linear.terms =~= e.linear.terms);
        assert(d.linear.stride_terms =~= e.linear.stride_terms);
        assert(w.den().index.terms =~= length_word(g).index.terms);
        assert(w.den().index.stride_terms =~= length_word(g).index.stride_terms);
        assert(d.words =~= e.words);
    }
    a
}

/// The positions that one cached position stands for, by the coefficient with which a guard counts
/// down.
pub(crate) fn find_positions_per_stored_row(down: i64) -> (r: Option<u32>)
    ensures
        r matches Some(n) ==> 0 < n && down == -(n as int),
{
    if down < 0 && down > -0x1_0000_0000 {
        Some((-down) as u32)
    } else {
        None
    }
}

/// What the first guard that loads a word names, if it has the length guard's shape and the bound
/// of its row is a parameter. Only a guess: whoever asks compares the whole guard.
pub fn row_guard(v: &ViewData) -> (r: Option<RowGuard>)
    ensures
        r matches Some(g) ==> 0 < g.places,
{
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            k <= v.guards@.len(),
        decreases v.guards@.len() - k,
    {
        let a = &v.guards[k];
        if a.words.len() == 1 && a.linear.terms.len() == 1 && a.words[0].1.index.terms.len() == 1 {
            let w = &a.words[0].1;
            if let (VarData::Dim(pos), VarData::Dim(row), Some(places)) = (
                &a.linear.terms[0].1,
                &w.index.terms[0].1,
                find_positions_per_stored_row(a.linear.terms[0].0),
            ) {
                if *row < v.bounds.len() as u64 && v.bounds[*row as usize].terms.len() == 1 {
                    if let VarData::Param(p) = &v.bounds[*row as usize].terms[0].1 {
                        return Some(
                            RowGuard {
                                pos: *pos,
                                places,
                                row: *row,
                                reqs: p.0,
                                buffer: w.buffer.0,
                                at: w.index.constant,
                                kind: w.kind,
                            },
                        );
                    }
                }
            }
        }
        k += 1;
    }
    None
}

pub(crate) fn check_bounds_plain(bs: &Vec<LinearData>, g: RowGuard) -> (r: bool)
    ensures
        r ==> bounds_plain(linears_den(bs@), g),
{
    if g.row >= bs.len() as u64 || g.pos >= bs.len() as u64 || g.pos == g.row {
        return false;
    }
    let b = &bs[g.row as usize];
    if b.constant != 0 || b.terms.len() != 1 || !b.stride_terms.is_empty() || b.terms[0].0 != 1 {
        return false;
    }
    match b.terms[0].1 {
        VarData::Param(p) if p.0 == g.reqs => {},
        _ => return false,
    }
    let ghost want = Linear {
        constant: 0,
        terms: seq![(1int, Var::Param(ParamId(g.reqs as nat)))],
        stride_terms: seq![],
    };
    assert(b.den().terms =~= want.terms && b.den().stride_terms =~= want.stride_terms);
    let mut k: usize = 0;
    while k < bs.len()
        invariant
            k <= bs@.len(),
            forall|i: int|
                0 <= i < k && i != g.row ==> (#[trigger] linears_den(bs@)[i]).terms.len() == 0
                    && linears_den(bs@)[i].stride_terms.len() == 0,
        decreases bs@.len() - k,
    {
        if k as u64 != g.row && !(bs[k].terms.is_empty() && bs[k].stride_terms.is_empty()) {
            return false;
        }
        assert(linears_den(bs@)[k as int] == bs@[k as int].den());
        k += 1;
    }
    proof {
        reveal(bounds_plain);
        assert(linears_den(bs@)[g.row as int] == b.den());
    }
    true
}

/// `a` is one of `es`.
pub(crate) fn among(a: &AffineData, es: &Vec<AffineData>) -> (r: bool)
    ensures
        r ==> affines_den(es@).contains(a.den()),
{
    let mut i: usize = 0;
    while i < es.len()
        invariant
            i <= es@.len(),
        decreases es@.len() - i,
    {
        if affine_eq(a, &es[i]) {
            assert(affines_den(es@)[i as int] == a.den());
            return true;
        }
        i += 1;
    }
    false
}

/// `two_coordinates`, decided.
fn check_two_coordinates(l: &LinearData) -> (r: bool)
    ensures
        r == two_coordinates(l.den()),
{
    let ts = &l.terms;
    let ghost ds = l.den().terms;
    let ghost mut at: int = -1;
    let mut seen = false;
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            *ts == l.terms && ds == l.den().terms && i <= ts@.len(),
            seen ==> 0 <= at < i && ds[at].1 is Dim,
            forall|k: int| 0 <= k < i && (#[trigger] ds[k]).1 is Dim ==> seen && k == at,
        decreases ts@.len() - i,
    {
        assert(ds[i as int].1 == ts@[i as int].1.den());
        if matches!(ts[i].1, VarData::Dim(_)) {
            if seen {
                proof {
                    assert(ds[at].1 is Dim && ds[i as int].1 is Dim);
                    reveal(two_coordinates);
                }
                return true;
            }
            proof {
                at = i as int;
            }
            seen = true;
        }
        i += 1;
    }
    proof {
        reveal(two_coordinates);
    }
    false
}

/// Whether a word of the cell names a page.
fn check_cell_names_page(c: &CellData) -> (r: bool)
    ensures
        r == exists|w: int|
            0 <= w < c.den().offset.words.len() && names_page(
                (#[trigger] c.den().offset.words[w]).1,
            ),
{
    let ws = &c.offset.words;
    let ghost ds = c.den().offset.words;
    let mut w: usize = 0;
    while w < ws.len()
        invariant
            *ws == c.offset.words && ds == c.den().offset.words && w <= ws@.len(),
            forall|i: int| 0 <= i < w ==> !names_page((#[trigger] ds[i]).1),
        decreases ws@.len() - w,
    {
        assert(ds[w as int].1 == ws@[w as int].1.den());
        if check_two_coordinates(&ws[w].1.index) {
            return true;
        }
        w += 1;
    }
    false
}

/// One such cell is enough.
proof fn lemma_page_cell(cs: Seq<CellData>, c: int)
    requires
        0 <= c < cs.len(),
        exists|w: int|
            0 <= w < cs[c].den().offset.words.len() && names_page(
                (#[trigger] cs[c].den().offset.words[w]).1,
            ),
    ensures
        in_pages(cells_den(cs)),
{
    let ds = cells_den(cs);
    assert(ds[c] == cs[c].den());
    let w = choose|w: int|
        0 <= w < cs[c].den().offset.words.len() && names_page(
            (#[trigger] cs[c].den().offset.words[w]).1,
        );
    assert(names_page(ds[c].offset.words[w].1));
    reveal(in_pages);
}

fn check_in_pages(cs: &Vec<CellData>) -> (r: bool)
    ensures
        r == in_pages(cells_den(cs@)),
{
    let ghost ds = cells_den(cs@);
    let mut c: usize = 0;
    while c < cs.len()
        invariant
            ds == cells_den(cs@) && c <= cs@.len(),
            forall|i: int, w: int|
                0 <= i < c && 0 <= w < ds[i].offset.words.len() ==> !names_page(
                    (#[trigger] ds[i].offset.words[w]).1,
                ),
        decreases cs@.len() - c,
    {
        assert(ds[c as int] == cs@[c as int].den());
        if check_cell_names_page(&cs[c]) {
            proof {
                lemma_page_cell(cs@, c as int);
            }
            return true;
        }
        c += 1;
    }
    proof {
        reveal(in_pages);
    }
    false
}

/// Whether a page table finds the cells of `a` (`paged`).
pub fn paged_x(a: &AssertData) -> (r: bool)
    ensures
        r == paged(*a),
{
    match a {
        AssertData::Stores { view, .. } => check_in_pages(&view.cells),
        _ => false,
    }
}

} // verus!
