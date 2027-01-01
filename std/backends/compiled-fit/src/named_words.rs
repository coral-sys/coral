//! **The words that say which numbers a copy has are read by its event** (`words_named`): those
//! that its cells' places and its guards are made of, at both of its ends.
//!
//! What a program copies depends on these words, so an event that does not name them would let two
//! runs of one program differ by a byte that nobody speaks of. A word is one entry of a table for
//! each row. The check compares it as data with a read of the event: the read's cell is the word at
//! each row, and the event reads as many rows as the plan lets the copy have.
use crate::misfit::ProgramMisfit;
use crate::named::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The variable reads no coordinate but the row.
// verus-lint: allow(no-new-open-spec): a term that the check compares field by field
pub open spec fn only_row(v: Var) -> bool {
    match v {
        Var::Dim(d) => d.0 == 0,
        Var::Param(_) => true,
        Var::ItemDiv(_) | Var::ItemMod(_) => false,
    }
}

/// Term `by` is `k` times term `t`, which reads no coordinate but the row.
// verus-lint: allow(no-new-open-spec): a term that the check compares field by field
pub open spec fn term_by(by: (int, Var), t: (int, Var), k: int) -> bool {
    by == (k * t.0, t.1) && only_row(t.1)
}

/// The terms `by` are `k` times the terms `ts`, which read no coordinate but the row.
#[verifier::opaque]
pub open spec fn terms_by(by: Seq<(int, Var)>, ts: Seq<(int, Var)>, k: int) -> bool {
    by.len() == ts.len() && forall|i: int| 0 <= i < ts.len() ==> term_by(#[trigger] by[i], ts[i], k)
}

/// **Cell `r` is word `w` at each row**: the same buffer, as wide as the word, and as many bytes
/// from its start as the entries before the word have.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn cell_is_word(r: Cell, w: Word) -> bool {
    let (k, at, index) = (word_width(w.kind) as int, r.offset.linear, w.index);
    &&& r.buffer == w.buffer && r.dtype.width == word_width(w.kind) && r.offset.words.len() == 0
    &&& at.stride_terms.len() == 0 && index.stride_terms.len() == 0
    &&& at.constant == k * index.constant && terms_by(at.terms, index.terms, k)
}

/// View `r` has `rows` rows, no guard, and at least one point in each.
#[verifier::opaque]
pub open spec fn plain_rows(r: View, rows: int) -> bool {
    &&& 0 < r.rank && r.bounds.len() == r.rank && r.guards.len() == 0 && r.bounds[0] == lin_c(rows)
    &&& forall|k: int|
        1 <= k < r.rank ==> #[trigger] r.bounds[k] == lin_c(r.bounds[k].constant) && 0
            < r.bounds[k].constant
}

/// **Read `r` has word `w` at each row of view `v`**, which has as many as parameter `p` says.
#[verifier::opaque]
pub open spec fn reads_word(v: ViewData, w: Word, r: ViewData, p: int) -> bool {
    &&& 0 < v.den().bounds.len() && v.den().rank == v.den().bounds.len() && v.den().bounds[0]
        == row_count(p)
    &&& r.den().cells.len() == 1 && cell_is_word(r.den().cells[0], w)
    &&& plain_rows(r.den(), rows_of(r))
}

/// Some read of the event has word `w` at every row that `v` may have.
#[verifier::opaque]
pub open spec fn word_named(params: Seq<(i64, i64)>, v: ViewData, w: Word, e: EventData) -> bool {
    exists|i: int, p: int|
        0 <= i < e.reads@.len() && #[trigger] reads_word(v, w, e.reads@[i], p) && at_most(
            params,
            p,
            rows_of(e.reads@[i]),
        )
}

/// Every word of `a` is named.
#[verifier::opaque]
pub open spec fn affine_words_named(
    params: Seq<(i64, i64)>,
    v: ViewData,
    a: Affine,
    e: EventData,
) -> bool {
    forall|n: int| 0 <= n < a.words.len() ==> word_named(params, v, (#[trigger] a.words[n]).1, e)
}

/// **Every word that says which numbers `v` has is one that the event reads**: those of its guards
/// and those of the places of its cells.
#[verifier::opaque]
pub open spec fn words_named(params: Seq<(i64, i64)>, v: ViewData, e: EventData) -> bool {
    &&& forall|g: int|
        0 <= g < v.den().guards.len() ==> affine_words_named(
            params,
            v,
            #[trigger] v.den().guards[g],
            e,
        )
    &&& forall|c: int|
        0 <= c < v.den().cells.len() ==> affine_words_named(
            params,
            v,
            (#[trigger] v.den().cells[c]).offset,
            e,
        )
    &&& forall|c: int|
        0 <= c < v.den().write_units.len() ==> affine_words_named(
            params,
            v,
            (#[trigger] v.den().write_units[c]).offset,
            e,
        )
}

// ---------------------------------------------------------------- What it gives
/// Terms that read the row alone have `k` times their sum at another point of that row.
proof fn lemma_terms_by(
    args: Args,
    pt: Point,
    at: Point,
    k: int,
    ts: Seq<(int, Var)>,
    by: Seq<(int, Var)>,
    n: nat,
)
    requires
        n <= ts.len() && terms_by(by, ts, k),
        0 < pt.len() && 0 < at.len() && pt[0] == at[0],
        sum_terms(args, pt, ts, n) is Some,
    ensures
        sum_terms(args, at, by, n) == Some(k * sum_terms(args, pt, ts, n)->Some_0),
    decreases n,
{
    reveal(terms_by);
    reveal_with_fuel(sum_terms, 1);
    if n > 0 {
        lemma_terms_by(args, pt, at, k, ts, by, (n - 1) as nat);
        assert(term_by(by[n - 1], ts[n - 1], k));
        assert(var_val(args, at, ts[n - 1].1) == var_val(args, pt, ts[n - 1].1));
        let (r, c) = (sum_terms(args, pt, ts, (n - 1) as nat)->Some_0, ts[n - 1].0);
        let x = var_val(args, pt, ts[n - 1].1)->Some_0;
        lemma_mul_is_distributive_add(k, r, c * x);
        lemma_mul_is_associative(k, c, x);
    } else {
        lemma_mul_basics(k);
    }
}

/// The read's cell has the word's address at each point of the word's row.
proof fn lemma_word_place(m: Mem, args: Args, pt: Point, at: Point, r: Cell, w: Word)
    requires
        cell_is_word(r, w),
        0 < pt.len() && 0 < at.len() && pt[0] == at[0],
        word_addr(args, pt, w) is Some,
    ensures
        cell_addr(m, args, at, r) == word_addr(args, pt, w),
{
    reveal(terms_by);
    let k = word_width(w.kind) as int;
    lemma_terms_by(args, pt, at, k, w.index.terms, r.offset.linear.terms, w.index.terms.len());
    reveal_with_fuel(sum_strides, 1);
    assert(sum_words(m, args, at, r.offset.words, 0) == Some(0int)) by {
        reveal_with_fuel(sum_words, 1);
    }
    let s = sum_terms(args, pt, w.index.terms, w.index.terms.len())->Some_0;
    lemma_mul_is_distributive_add(k, w.index.constant, s);
}

/// Each byte of a named word is one that the event reads, whatever the memory.
proof fn lemma_word_bytes(
    at: At,
    params: Seq<(i64, i64)>,
    v: ViewData,
    w: Word,
    e: EventData,
    x: Addr,
)
    requires
        word_named(params, v, w, e) && kept_within(at.args, params),
        in_box(at.args, at.pt, v.den().rank, v.den().bounds),
        word_bytes(at.args, at.pt, w).contains(x),
    ensures
        views_footprint(at.m, at.args, e.den().reads).contains(x),
{
    let At { m, args, pt } = at;
    reveal(plain_rows);
    reveal(word_named);
    let (i, p) = choose|i: int, p: int|
        0 <= i < e.reads@.len() && #[trigger] reads_word(v, w, e.reads@[i], p) && at_most(
            params,
            p,
            rows_of(e.reads@[i]),
        );
    let r = e.reads@[i];
    reveal(reads_word);
    lemma_kept_at(args, params, p);
    lemma_param_value(args, pt, 0, p);
    assert(eval_linear(args, pt, v.den().bounds[0]) is Some);
    let read = r.den();
    let point = Seq::new(
        read.rank,
        |k: int|
            if k == 0 {
                pt[0]
            } else {
                0
            },
    );
    assert(in_box(args, point, read.rank, read.bounds)) by {
        assert forall|k: int|
            #![trigger eval_linear(args, point, read.bounds[k])]
            0 <= k < read.rank implies match eval_linear(args, point, read.bounds[k]) {
            Some(b) => 0 <= point[k] < b,
            None => false,
        } by {
            lemma_const_at(args, point, read.bounds[k].constant);
        }
    }
    lemma_word_place(m, args, pt, point, read.cells[0], w);
    assert(cell_bytes(m, args, point, read.cells[0]).contains(x));
    assert(cells_bytes(m, args, point, read.cells).contains(x));
    assert(view_footprint(m, args, read).contains(x));
    assert(e.den().reads[i] == read && e.den().reads.len() == e.reads@.len()) by {
        reveal(EventData::den);
    }
}

/// Each byte of the words of `a` is one that the event reads.
proof fn lemma_affine_bytes(
    at: At,
    params: Seq<(i64, i64)>,
    v: ViewData,
    a: Affine,
    e: EventData,
    x: Addr,
)
    requires
        affine_words_named(params, v, a, e) && kept_within(at.args, params),
        in_box(at.args, at.pt, v.den().rank, v.den().bounds),
        affine_reads(at.args, at.pt, a).contains(x),
    ensures
        views_footprint(at.m, at.args, e.den().reads).contains(x),
{
    let At { m, args, pt } = at;
    reveal(affine_words_named);
    let n = choose|n: int|
        0 <= n < a.words.len() && #[trigger] word_bytes(args, pt, a.words[n].1).contains(x);
    lemma_word_bytes(at, params, v, a.words[n].1, e, x);
}

/// **Each byte that says which numbers the view has is one that the event reads**, at every point
/// of its box: a guard's word is read to know whether the point counts.
pub(crate) proof fn lemma_words_named(
    m: Mem,
    args: Args,
    params: Seq<(i64, i64)>,
    v: ViewData,
    e: EventData,
    pt: Point,
    x: Addr,
)
    requires
        words_named(params, v, e) && kept_within(args, params),
        in_box(args, pt, v.den().rank, v.den().bounds),
        guards_reads(args, pt, v.den().guards).contains(x) || cells_reads(
            args,
            pt,
            v.den().cells,
        ).contains(x) || cells_reads(args, pt, v.den().write_units).contains(x),
    ensures
        views_footprint(m, args, e.den().reads).contains(x),
{
    reveal(words_named);
    let (gs, cs, us) = (v.den().guards, v.den().cells, v.den().write_units);
    if guards_reads(args, pt, gs).contains(x) {
        let g = choose|g: int|
            0 <= g < gs.len() && #[trigger] affine_reads(args, pt, gs[g]).contains(x);
        lemma_affine_bytes(At { m, args, pt }, params, v, gs[g], e, x);
    } else if cells_reads(args, pt, cs).contains(x) {
        let c = choose|c: int|
            0 <= c < cs.len() && #[trigger] affine_reads(args, pt, cs[c].offset).contains(x);
        lemma_affine_bytes(At { m, args, pt }, params, v, cs[c].offset, e, x);
    } else {
        let c = choose|c: int|
            0 <= c < us.len() && #[trigger] affine_reads(args, pt, us[c].offset).contains(x);
        lemma_affine_bytes(At { m, args, pt }, params, v, us[c].offset, e, x);
    }
}

/// The same of all index words of the view, over its box.
pub(crate) proof fn lemma_index_words(
    m: Mem,
    args: Args,
    params: Seq<(i64, i64)>,
    v: ViewData,
    e: EventData,
    x: Addr,
)
    requires
        words_named(params, v, e) && kept_within(args, params),
        view_index_words(args, v.den()).contains(x),
    ensures
        views_footprint(m, args, e.den().reads).contains(x),
{
    let d = v.den();
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, d.rank, d.bounds) && (guards_reads(args, pt, d.guards).contains(x)
            || cells_reads(args, pt, d.cells).contains(x) || cells_reads(
            args,
            pt,
            d.write_units,
        ).contains(x));
    lemma_words_named(m, args, params, v, e, pt, x);
}

// ---------------------------------------------------------------- The check
/// `only_row`, decided.
fn is_only_row(v: &VarData) -> (r: bool)
    ensures
        r == only_row(v.den()),
{
    match v {
        VarData::Dim(d) => *d == 0,
        VarData::Param(_) => true,
        VarData::ItemDiv(_) | VarData::ItemMod(_) => false,
    }
}

/// How many bytes a word of this kind has.
fn width_of(kind: &WordKindData) -> (r: u8)
    ensures
        r == word_width(kind.den()),
{
    match kind {
        WordKindData::U8 => 1,
        WordKindData::U32 | WordKindData::I32 => 4,
        WordKindData::U64 | WordKindData::I64 => 8,
    }
}

/// Whether `a` is `k * b`, for the width `k` of a word: 1, 4 or 8.
fn is_times(a: i64, k: u8, b: i64) -> (r: bool)
    ensures
        r ==> a == k * b,
{
    let b = b as i128;
    match k {
        1 => a as i128 == b,
        4 => a as i128 == 4 * b,
        8 => a as i128 == 8 * b,
        _ => false,
    }
}

/// `cell_is_word`, soundly.
fn check_cell_is_word(r: &CellData, w: &WordData) -> (ok: bool)
    ensures
        ok ==> cell_is_word(r.den(), w.den()),
{
    let (k, at) = (width_of(&w.kind), &r.offset.linear);
    if r.buffer.0 != w.buffer.0 || r.width != k as u64 || !r.offset.words.is_empty() {
        return false;
    }
    if !at.stride_terms.is_empty() || !w.index.stride_terms.is_empty() || !is_times(
        at.constant,
        k,
        w.index.constant,
    ) || at.terms.len() != w.index.terms.len() {
        return false;
    }
    let ghost (x, y) = (at.den().terms, w.index.den().terms);
    let mut i: usize = 0;
    while i < at.terms.len()
        invariant
            i <= at.terms@.len() && at.terms@.len() == w.index.terms@.len(),
            x == at.den().terms && y == w.index.den().terms,
            forall|j: int| 0 <= j < i ==> term_by(#[trigger] x[j], y[j], k as int),
        decreases at.terms@.len() - i,
    {
        let (s, t) = (&at.terms[i], &w.index.terms[i]);
        if !is_times(s.0, k, t.0) || !var_eq(&s.1, &t.1) || !is_only_row(&t.1) {
            return false;
        }
        assert(x[i as int] == (s.0 as int, s.1.den()) && y[i as int] == (t.0 as int, t.1.den()));
        assert(term_by(x[i as int], y[i as int], k as int));
        i += 1;
    }
    assert(terms_by(x, y, k as int)) by {
        reveal(terms_by);
    }
    assert(terms_by(
        r.den().offset.linear.terms,
        w.den().index.terms,
        word_width(w.den().kind) as int,
    ));
    true
}

/// `plain_rows`, soundly.
fn check_plain_rows(r: &ViewData) -> (ok: bool)
    ensures
        ok ==> r.bounds@.len() > 0 && plain_rows(r.den(), rows_of(*r)),
{
    let n = r.bounds.len();
    if n == 0 || r.rank != n as u64 || !r.guards.is_empty() || !check_is_constant_linear(
        &r.bounds[0],
        r.bounds[0].constant as i128,
    ) {
        return false;
    }
    proof {
        reveal(ViewData::den);
    }
    let mut k: usize = 1;
    while k < n
        invariant
            1 <= k <= n && n == r.bounds@.len(),
            forall|j: int|
                1 <= j < k ==> (#[trigger] r.bounds@[j]).den() == lin_c(
                    r.bounds@[j].constant as int,
                ) && 0 < r.bounds@[j].constant,
        decreases n - k,
    {
        let b = &r.bounds[k];
        if b.constant <= 0 || !check_is_constant_linear(b, b.constant as i128) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(plain_rows);
    }
    true
}

/// `word_named`, soundly.
fn check_word_named(params: &Vec<(i64, i64)>, v: &ViewData, w: &WordData, e: &EventData) -> (ok:
    bool)
    ensures
        ok ==> word_named(params@, *v, w.den(), *e),
{
    if v.bounds.is_empty() || v.rank != v.bounds.len() as u64 {
        return false;
    }
    let Some(p) = one_param(&v.bounds[0], 0) else {
        return false;
    };
    let Some(limit) = limit_of(params, p) else {
        return false;
    };
    let mut i: usize = 0;
    while i < e.reads.len()
        invariant
            i <= e.reads@.len(),
            v.bounds@.len() > 0 && v.rank == v.bounds@.len(),
            v.bounds@[0].den() == row_count(p as int),
            p < params@.len() && params@[p as int].1 == limit,
        decreases e.reads@.len() - i,
    {
        let r = &e.reads[i];
        if r.cells.len() == 1 && check_cell_is_word(&r.cells[0], w) && check_plain_rows(r) && limit
            <= r.bounds[0].constant {
            proof {
                assert(reads_word(*v, w.den(), *r, p as int)) by {
                    reveal(reads_word);
                    reveal(ViewData::den);
                }
                reveal(word_named);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// `affine_words_named`, soundly.
fn check_affine_words(params: &Vec<(i64, i64)>, v: &ViewData, a: &AffineData, e: &EventData) -> (ok:
    bool)
    ensures
        ok ==> affine_words_named(params@, *v, a.den(), *e),
{
    let mut n: usize = 0;
    while n < a.words.len()
        invariant
            n <= a.words@.len(),
            forall|j: int|
                0 <= j < n ==> word_named(params@, *v, (#[trigger] a.den().words[j]).1, *e),
        decreases a.words@.len() - n,
    {
        if !check_word_named(params, v, &a.words[n].1, e) {
            return false;
        }
        assert(a.den().words[n as int].1 == a.words@[n as int].1.den());
        n += 1;
    }
    proof {
        reveal(affine_words_named);
    }
    true
}

/// The words of the places of `cells`, asked of the event.
fn check_cells_words(
    params: &Vec<(i64, i64)>,
    v: &ViewData,
    cells: &Vec<CellData>,
    e: &EventData,
) -> (ok: bool)
    ensures
        ok ==> forall|c: int|
            0 <= c < cells@.len() ==> affine_words_named(
                params@,
                *v,
                (#[trigger] cells@[c]).offset.den(),
                *e,
            ),
{
    let mut c: usize = 0;
    while c < cells.len()
        invariant
            c <= cells@.len(),
            forall|j: int|
                0 <= j < c ==> affine_words_named(
                    params@,
                    *v,
                    (#[trigger] cells@[j]).offset.den(),
                    *e,
                ),
        decreases cells@.len() - c,
    {
        if !check_affine_words(params, v, &cells[c].offset, e) {
            return false;
        }
        c += 1;
    }
    true
}

/// Whether `words_named`.
///
/// # Errors
/// A word that the event does not read.
pub fn check_words_named(params: &Vec<(i64, i64)>, v: &ViewData, e: &EventData) -> (r: Result<
    (),
    ProgramMisfit,
>)
    ensures
        r is Ok ==> words_named(params@, *v, *e),
{
    let mut g: usize = 0;
    while g < v.guards.len()
        invariant
            g <= v.guards@.len(),
            forall|j: int|
                0 <= j < g ==> affine_words_named(params@, *v, (#[trigger] v.guards@[j]).den(), *e),
        decreases v.guards@.len() - g,
    {
        if !check_affine_words(params, v, &v.guards[g], e) {
            return Err(ProgramMisfit::CopyWordUnread);
        }
        g += 1;
    }
    if !check_cells_words(params, v, &v.cells, e) || !check_cells_words(
        params,
        v,
        &v.write_units,
        e,
    ) {
        return Err(ProgramMisfit::CopyWordUnread);
    }
    proof {
        reveal(words_named);
        reveal(ViewData::den);
        assert forall|g: int| 0 <= g < v.den().guards.len() implies affine_words_named(
            params@,
            *v,
            #[trigger] v.den().guards[g],
            *e,
        ) by {
            assert(v.den().guards[g] == v.guards@[g].den());
        }
        assert forall|c: int| 0 <= c < v.den().cells.len() implies affine_words_named(
            params@,
            *v,
            (#[trigger] v.den().cells[c]).offset,
            *e,
        ) by {
            assert(v.den().cells[c].offset == v.cells@[c].offset.den());
        }
        assert forall|c: int| 0 <= c < v.den().write_units.len() implies affine_words_named(
            params@,
            *v,
            (#[trigger] v.den().write_units[c]).offset,
            *e,
        ) by {
            assert(v.den().write_units[c].offset == v.write_units@[c].offset.den());
        }
    }
    Ok(())
}

} // verus!
