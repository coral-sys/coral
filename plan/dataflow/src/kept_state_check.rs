//! **One fact about a state, or one write into it, decided** (`state_fact_x`, `unit_view_x`): that
//! it has the form of a value in a unit of its own (`kept_unit::unit_form`), with the words of the
//! plan's tables. The unit's numbers come out: where its bytes start, how many it has, how many of
//! them are elements.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#![allow(
    clippy::vec_init_then_push,
    reason = "Verus reads a push, not the vec macro"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#[cfg(verus_keep_ghost)]
use crate::kept_cells::{mixed, of_element};
#[cfg(verus_keep_ghost)]
use crate::kept_cells_alike::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_page::number;
use crate::kept_state::{RowStarts, StateWords};
#[cfg(verus_keep_ghost)]
use crate::kept_state::*;
#[cfg(verus_keep_ghost)]
use crate::kept_unit::*;
#[cfg(verus_keep_ghost)]
use crate::kept_unit_kind::has_guards;
#[cfg(verus_keep_ghost)]
use crate::reach_values_entry::dims_below;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::PagedCacheLayout;
use crate::kept_cache_writes::PagedCacheLayoutData;
use crate::values_kv_x::KvPoolLayoutData;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::word_eq;
use coral_plan_ir::ids::*;
use coral_plan_ir::terms::{affine_eq, linear_eq};
use coral_plan_analysis::ranges::{linear_range, Ivl};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{in_ranges, params_in, val_in, within};
use coral_plan_units::paged_read::TableAt;
use coral_spec::execution::memory::TargetName;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The tables' words, as plan data
/// `step_word`, as plan data; `None`: the place is no number of the plan's.
fn step_word_data(t: TableAt, kind: WordKindData, step: u32, next: i64) -> (r: Option<WordData>)
    ensures
        r matches Some(w) ==> w.den() == step_word(t, kind, step as int, next as int),
{
    let at = t.at.checked_add(next)?;
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    terms.push((step as i64, VarData::Dim(0)));
    let w = WordData {
        buffer: BufferIx(t.buf),
        index: LinearData { constant: at, terms, stride_terms: Vec::new() },
        kind,
    };
    proof {
        assert(w.den().index.terms =~= seq![(step as int, Var::Dim(DimId(0)))]);
        assert(w.den().index.stride_terms =~= seq![]);
    }
    Some(w)
}

/// `row_word`, as plan data; `None`: the place is no number of the plan's.
pub(crate) fn request_word_data(t: TableAt, kind: WordKindData, next: i64) -> (r: Option<WordData>)
    ensures
        r matches Some(w) ==> w.den() == row_word(t, kind, next as int),
{
    step_word_data(t, kind, 1, next)
}

/// `state_after_word`, as plan data; `None`: the place is no number of the plan's.
pub(crate) fn to_word_data(t: &StateWords, j: u32) -> (r: Option<WordData>)
    ensures
        r matches Some(w) ==> w.den() == state_after_word(*t, j as int),
{
    if t.cut.is_some() {
        // Two parts, so a larger number names no word.
        if j > 1 {
            return None;
        }
        let next = if j == 0 {
            0
        } else {
            t.rows as i64
        };
        proof {
            vstd::arithmetic::mul::lemma_mul_basics(t.rows as int);
        }
        return request_word_data(t.copy.1, t.kind, next);
    }
    step_word_data(t.copy.1, t.kind, t.keeps, j as i64)
}

/// A number and at most one word, `by` times.
fn build_number_and_word(c: i64, by: i64, w: Option<WordData>) -> (r: AffineData)
    ensures
        w matches Some(x) ==> r.den() == (Affine {
            linear: number(c as int),
            words: seq![(by as int, x.den())],
        }),
        w is None ==> r.den() == plain(c as int),
{
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let ghost given = w;
    if let Some(x) = w {
        words.push((by, x));
    }
    let r = AffineData {
        linear: LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() },
        words,
    };
    proof {
        assert(r.den().linear.terms =~= seq![] && r.den().linear.stride_terms =~= seq![]);
        match given {
            Some(x) => assert(r.den().words =~= seq![(by as int, x.den())]),
            None => assert(r.den().words =~= seq![]),
        }
    }
    r
}

/// The batched request's place plus `c`, as plan data.
fn build_request_index_plus(c: i64) -> (r: AffineData)
    ensures
        r.den() == (Affine {
            linear: Linear { constant: c as int, ..row_term().linear },
            words: seq![],
        }),
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    terms.push((1, VarData::Dim(0)));
    let r = AffineData {
        linear: LinearData { constant: c, terms, stride_terms: Vec::new() },
        words: Vec::new(),
    };
    proof {
        assert(r.den().linear.terms =~= seq![(1int, Var::Dim(DimId(0)))]
            && r.den().linear.stride_terms =~= seq![] && r.den().words =~= seq![]);
    }
    r
}

/// `last_token` by a table at its place in buffer `b`, as plan data.
fn last_token_data(b: u64, starts: RowStarts) -> (r: Option<AffineData>)
    ensures
        r matches Some(a) ==> a.den() == last_token(
            match starts {
                Some(s) => Some((TableAt { buf: b, at: s.0.at }, s.1)),
                None => None,
            },
        ),
{
    match starts {
        Some(s) => {
            let w = request_word_data(TableAt { buf: b, at: s.0.at }, s.1, 1)?;
            Some(build_number_and_word(-1, 1, Some(w)))
        },
        None => Some(build_request_index_plus(0)),
    }
}

/// The token row that a fact names, as plan data: the batched request's first in the inbox for an
/// entry fact (`after` is `None`), `left_token` in the GPU's copy for exit fact `after`.
fn build_named_token(t: &StateWords, after: Option<u32>) -> (r: Option<AffineData>)
    ensures
        r matches Some(a) ==> a.den() == match after {
            Some(j) => left_token(*t, j as int),
            None => first_token(t.starts),
        },
{
    if let (Some(j), Some(cut)) = (after, t.cut) {
        return last_token_data(
            t.copy.1.buf,
            if j == 0 {
                Some(cut)
            } else {
                t.starts
            },
        );
    }
    let last = match after {
        Some(j) => t.keeps == 1 || t.pieces && j as u64 + 1 == t.keeps as u64,
        None => false,
    };
    let j = match after {
        Some(j) if !last => j as i64,
        _ => 0,
    };
    let starts = match t.starts {
        Some(s) if after.is_some() => Some((TableAt { buf: t.copy.1.buf, at: s.0.at }, s.1)),
        s => s,
    };
    match starts {
        Some(s) => {
            let w = request_word_data(
                s.0,
                s.1,
                if last {
                    1
                } else {
                    0
                },
            )?;
            Some(
                build_number_and_word(
                    if last {
                        -1
                    } else {
                        j
                    },
                    1,
                    Some(w),
                ),
            )
        },
        None => Some(build_request_index_plus(j)),
    }
}

/// `c + next - own`, as plan data.
fn build_state_words_apart(c: i64, next: WordData, own: WordData) -> (r: AffineData)
    ensures
        r.den() == (Affine {
            linear: number(c as int),
            words: seq![(1int, next.den()), (-1int, own.den())],
        }),
{
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let ghost (n, o) = (next.den(), own.den());
    words.push((1, next));
    words.push((-1, own));
    let r = AffineData {
        linear: LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() },
        words,
    };
    proof {
        assert(r.den().linear.terms =~= seq![] && r.den().linear.stride_terms =~= seq![]);
        assert(r.den().words =~= seq![(1int, n), (-1int, o)]);
    }
    r
}

/// The one guard of `write_guards` in a plan with states on the way, if there is any, as plan data.
fn find_cut_guard(t: &StateWords, j: u32) -> (r: Option<Option<AffineData>>)
    requires
        t.cut is Some,
    ensures
        r matches Some(g) ==> write_guards(*t, j as int) =~= match g {
            Some(a) => seq![a.den()],
            None => Seq::empty(),
        },
{
    if j > 0 {
        return Some(None);
    }
    let unit = to_word_data(t, 0)?;
    Some(Some(build_number_and_word(-1, 1, Some(unit))))
}

/// `mid_prompt_state_guard` by the GPU's copy, as plan data.
fn mid_prompt_state_guard_data(t: &StateWords) -> (r: Option<AffineData>)
    ensures
        r matches Some(a) ==> t.cut is Some && a.den() == mid_prompt_state_guard(
            sent_cut(*t),
            sent_starts(*t),
        ),
{
    let (c, s) = (t.cut?, t.starts?);
    let own = request_word_data(TableAt { buf: t.copy.1.buf, at: s.0.at }, s.1, 0)?;
    let next = request_word_data(TableAt { buf: t.copy.1.buf, at: c.0.at }, c.1, 1)?;
    Some(build_state_words_apart(-1, next, own))
}

/// `runs_step` in the GPU's copy, as plan data; `None` also where the plan has no table of row
/// starts.
fn runs_step_data(t: &StateWords, j: u32) -> (r: Option<AffineData>)
    ensures
        r matches Some(a) ==> a.den() == runs_step(sent_starts(*t), j as int),
{
    let s = t.starts?;
    let own = request_word_data(TableAt { buf: t.copy.1.buf, at: s.0.at }, s.1, 0)?;
    let next = request_word_data(TableAt { buf: t.copy.1.buf, at: s.0.at }, s.1, 1)?;
    Some(build_state_words_apart(-(j as i64) - 1, next, own))
}

/// `runs_few` for `few`, else `runs_many`, in the GPU's copy, as plan data; `None` also where the
/// plan has no table of row starts.
fn build_runs_few_or_many(t: &StateWords, few: bool) -> (r: Option<AffineData>)
    requires
        t.keeps > 0,
    ensures
        r matches Some(a) ==> a.den() == if few {
            runs_few(*t)
        } else {
            runs_many(*t)
        },
{
    let s = t.starts?;
    let at = TableAt { buf: t.copy.1.buf, at: s.0.at };
    let (next, own, has) = (
        request_word_data(at, s.1, 1)?,
        request_word_data(at, s.1, 0)?,
        request_word_data(t.copy.2, t.has_kind, 0)?,
    );
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let ghost (n, o, h) = (next.den(), own.den(), has.den());
    if few {
        words.push((1, own));
        words.push((t.keeps as i64, has));
        words.push((-1, next));
    } else {
        words.push((1, next));
        words.push((-1, own));
        words.push((1 - t.keeps as i64, has));
    }
    let r = AffineData {
        linear: LinearData {
            constant: if few {
                0
            } else {
                -1
            },
            terms: Vec::new(),
            stride_terms: Vec::new(),
        },
        words,
    };
    proof {
        assert(r.den().linear.terms =~= seq![] && r.den().linear.stride_terms =~= seq![]);
        if few {
            assert(r.den().words =~= seq![(1int, o), (t.keeps as int, h), (-1int, n)]);
        } else {
            assert(r.den().words =~= seq![(1int, n), (-1int, o), (1 - t.keeps, h)]);
        }
    }
    Some(r)
}

/// The guards of `left_guards`, as plan data, where a batched request leaves several states and
/// none on the way.
fn left_guards_of(t: &StateWords, j: u32) -> (r: Option<Vec<AffineData>>)
    requires
        t.keeps > 1 && t.cut is None,
    ensures
        r matches Some(gs) ==> affines_den(gs@) == left_guards(*t, j as int),
{
    let mut gs: Vec<AffineData> = Vec::new();
    if t.pieces && j as u64 + 1 == t.keeps as u64 {
        gs.push(build_runs_few_or_many(t, false)?);
    } else {
        gs.push(runs_step_data(t, j)?);
        if t.pieces {
            gs.push(build_runs_few_or_many(t, true)?);
        }
    }
    assert(affines_den(gs@) =~= left_guards(*t, j as int));
    Some(gs)
}

/// The guard is one of the view's.
fn check_has_guard(v: &ViewData, g: &AffineData) -> (r: bool)
    ensures
        r ==> v.den().guards.contains(g.den()),
{
    let mut i: usize = 0;
    while i < v.guards.len()
        decreases v.guards@.len() - i,
    {
        if affine_eq(&v.guards[i], g) {
            assert(i < v.den().guards.len() && v.den().guards[i as int] == g.den()) by {
                reveal(ViewData::den);
            }
            return true;
        }
        i += 1;
    }
    false
}

/// The view has the guards of `write_guards`: it writes a batched request's state `j` for the rows
/// of which exit fact `j` speaks.
pub(crate) fn check_has_write_guards(v: &ViewData, t: &StateWords, j: u32) -> (r: bool)
    ensures
        r ==> has_guards(v.den(), write_guards(*t, j as int)),
{
    proof {
        reveal(has_guards);
        lemma_left_terms(*t, j as int);
    }
    if t.cut.is_some() {
        return match find_cut_guard(t, j) {
            Some(Some(g)) => check_has_guard(v, &g),
            Some(None) => true,
            None => false,
        };
    }
    if t.keeps == 1 {
        return true;
    }
    if t.keeps == 0 {
        return false;
    }
    let gs = match left_guards_of(t, j) {
        Some(gs) => gs,
        None => return false,
    };
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len() && affines_den(gs@) == left_guards(*t, j as int),
            forall|k: int|
                0 <= k < i ==> v.den().guards.contains(#[trigger] left_guards(*t, j as int)[k]),
        decreases gs@.len() - i,
    {
        if !check_has_guard(v, &gs[i]) {
            return false;
        }
        assert(affines_den(gs@)[i as int] == gs@[i as int].den());
        i += 1;
    }
    assert(left_guards(*t, j as int).len() == gs@.len());
    true
}

/// `left_guards`, decided.
fn check_left_guards(gs: &Vec<AffineData>, t: &StateWords, j: u32) -> (r: bool)
    ensures
        r ==> affines_den(gs@) == left_guards(*t, j as int),
{
    if t.cut.is_some() {
        // The last states of a plan with states on the way are of every row.
        let g = match find_cut_guard(t, j) {
            Some(Some(g)) => g,
            Some(None) => {
                assert(gs@.len() == 0 ==> affines_den(gs@) =~= Seq::<Affine>::empty());
                return gs.is_empty();
            },
            None => return false,
        };
        let way = match mid_prompt_state_guard_data(t) {
            Some(way) => way,
            None => return false,
        };
        let ok = gs.len() == 2 && affine_eq(&gs[0], &g) && affine_eq(&gs[1], &way);
        proof {
            let guard_list = write_guards(*t, j as int);
            assert(guard_list.len() == 1 && guard_list[0] == g.den());
            assert(guard_list[0] == names_unit(*t));
            if ok {
                assert(affines_den(gs@)[0] == gs@[0].den() && affines_den(gs@)[1] == gs@[1].den());
                assert(affines_den(gs@) =~= left_guards(*t, j as int));
            }
        }
        return ok;
    }
    if t.keeps == 1 {
        assert(gs@.len() == 0 ==> affines_den(gs@) =~= Seq::<Affine>::empty());
        return gs.is_empty();
    }
    if t.keeps == 0 {
        return false;
    }
    let want = match left_guards_of(t, j) {
        Some(want) => want,
        None => return false,
    };
    if gs.len() != want.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len() == want@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] gs@[k]).den() == want@[k].den(),
        decreases gs@.len() - i,
    {
        if !affine_eq(&gs[i], &want[i]) {
            return false;
        }
        i += 1;
    }
    assert(affines_den(gs@) =~= affines_den(want@));
    true
}

// ---------------------------------------------------------------- Terms of the element
/// Every variable of the term is a coordinate after the first and below `rank`.
pub(crate) fn check_unit_element_terms(l: &LinearData, rank: u64) -> (r: bool)
    ensures
        r ==> element_terms(l.den(), unit_elements()) && dims_below(l.den(), rank as nat),
{
    if !l.stride_terms.is_empty() {
        return false;
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|i: int|
                0 <= i < t ==> ((#[trigger] l.den().terms[i]).1 matches Var::Dim(x) && 0 < x.0
                    < rank),
        decreases l.terms@.len() - t,
    {
        let behind = match l.terms[t].1 {
            VarData::Dim(x) => 0 < x && x < rank,
            _ => false,
        };
        if !behind {
            return false;
        }
        assert(l.den().terms[t as int] == (
            l.terms@[t as int].0 as int,
            l.terms@[t as int].1.den(),
        ));
        t += 1;
    }
    proof {
        reveal(element_terms);
        reveal(dims_below);
    }
    true
}

// ---------------------------------------------------------------- The box
/// The coordinates after the batched request have numbers for bounds, and `ds` are their ranges.
#[verifier::opaque]
spec fn bounds_ranged(bs: Seq<LinearData>, ds: Seq<Ivl>, n: int) -> bool {
    &&& ds.len() == n && 0 < n <= bs.len() && ds[0] == (0i64, 0i64)
    &&& forall|i: int|
        1 <= i < n ==> is_plain(#[trigger] bs[i]) && ds[i].0 == 0 && ds[i].1 == bs[i].constant - 1
}

/// A number above 0, with no variable.
// verus-lint: allow(no-new-open-spec): the fields of one term
pub open spec fn is_plain(l: LinearData) -> bool {
    l.terms@.len() == 0 && l.stride_terms@.len() == 0 && 0 < l.constant
}

/// Such a term is its number.
pub(crate) proof fn lemma_plain(l: LinearData)
    requires
        is_plain(l),
    ensures
        l.den() == number(l.constant as int),
{
    assert(l.den().terms =~= seq![] && l.den().stride_terms =~= seq![]);
}

/// One range more.
proof fn lemma_range_more(bs: Seq<LinearData>, ds: Seq<Ivl>, n: int, d: Ivl)
    requires
        bounds_ranged(bs, ds, n) && 1 <= n < bs.len(),
        is_plain(bs[n]) && d.0 == 0 && d.1 == bs[n].constant - 1,
    ensures
        bounds_ranged(bs, ds.push(d), n + 1),
{
    let es = ds.push(d);
    assert(ds.len() == n && ds[0] == (0i64, 0i64)) by {
        reveal(bounds_ranged);
    }
    assert(es.len() == n + 1 && es[0] == ds[0] && es[n] == d);
    assert forall|i: int| 1 <= i < n + 1 implies is_plain(#[trigger] bs[i]) && es[i].0 == 0
        && es[i].1 == bs[i].constant - 1 by {
        if i < n {
            assert(es[i] == ds[i]);
            reveal(bounds_ranged);
        }
    }
    reveal(bounds_ranged);
}

/// The bound of the batched requests: parameter `live`.
fn check_live_requests_bound(b: &LinearData, live: u64) -> (r: bool)
    ensures
        r ==> b.den() == (Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(ParamId(live as nat)))],
            stride_terms: seq![],
        }),
{
    let mut terms: Vec<(i64, VarData)> = Vec::new();
    terms.push((1, VarData::Param(ParamIx(live))));
    let want = LinearData { constant: 0, terms, stride_terms: Vec::new() };
    proof {
        assert(want.den().terms =~= seq![(1int, Var::Param(ParamId(live as nat)))]
            && want.den().stride_terms =~= seq![]);
    }
    linear_eq(b, &want)
}

/// The ranges of the coordinates, if the view's box has the form.
fn find_coordinate_ranges(v: &ViewData, live: u64) -> (r: Option<Vec<Ivl>>)
    ensures
        r matches Some(ds) ==> v.bounds@.len() == v.rank && bounds_ranged(
            v.bounds@,
            ds@,
            v.rank as int,
        ) && v.bounds@[0].den() == (Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(ParamId(live as nat)))],
            stride_terms: seq![],
        }),
{
    let n = v.bounds.len();
    if n == 0 || n as u64 != v.rank || !check_live_requests_bound(&v.bounds[0], live) {
        return None;
    }
    let mut ds: Vec<Ivl> = Vec::new();
    ds.push((0, 0));
    assert(bounds_ranged(v.bounds@, ds@, 1)) by {
        reveal(bounds_ranged);
    }
    let mut i: usize = 1;
    while i < n
        invariant
            n == v.bounds@.len() && 1 <= i <= n,
            bounds_ranged(v.bounds@, ds@, i as int),
        decreases n - i,
    {
        let b = &v.bounds[i];
        if b.constant <= 0 || !b.terms.is_empty() || !b.stride_terms.is_empty() {
            return None;
        }
        let ghost was = ds@;
        let d: Ivl = (0, b.constant - 1);
        proof {
            assert(is_plain(*b) && v.bounds@[i as int] == *b);
            lemma_range_more(v.bounds@, was, i as int, d);
        }
        ds.push(d);
        i += 1;
    }
    Some(ds)
}

// ---------------------------------------------------------------- One view
/// The view with the cells `cs`, as a fact.
// verus-lint: allow(no-new-open-spec): one fact put together
pub open spec fn view_fact(
    v: ViewData,
    cs: Seq<CellData>,
    target: TargetName,
    c: PagedCacheLayoutData,
    unit: Word,
    live: u64,
) -> UnitFact {
    UnitFact {
        a: MemAssert::Stores { view: View { cells: cells_den(cs), ..v.den() }, target },
        c: c.den(),
        unit,
        reqs: ParamId(live as nat),
    }
}

/// A point of the box has its element inside the unit.
proof fn lemma_view_fits(v: ViewData, f: UnitFact, l: LinearData, ds: Seq<Ivl>, s: Ivl)
    requires
        f.a matches MemAssert::Stores { view, .. } && view.rank == v.rank && view.bounds
            == linears_den(v.bounds@) && view.cells.len() == 1 && view.cells[0].offset.linear
            == l.den(),
        bounds_ranged(v.bounds@, ds, v.rank as int) && v.bounds@.len() == v.rank,
        element_terms(l.den(), unit_elements()),
        forall|args: Args, pt: Point| #[trigger]
            in_ranges(args, pt, Seq::<Ivl>::empty(), ds) ==> val_in(
                eval_linear(args, pt, l.den()),
                s,
            ),
        l.constant <= s.0 && s.1 - l.constant + f.c.layout.cell_type.width
            <= f.c.layout.elements_per_row * f.c.layout.cell_type.width,
    ensures
        unit_fits(f),
{
    let (view, els) = (f.a->Stores_view, unit_elements());
    assert forall|args: Args, pt: Point| #[trigger]
        in_box(args, pt, view.rank, view.bounds) implies (eval_linear(
        args,
        pt,
        place_in_unit(f),
    ) matches Some(at) && 0 <= at && at + f.c.layout.cell_type.width <= f.c.layout.elements_per_row
        * f.c.layout.cell_type.width) by {
        let z = pt.update(0, 0);
        assert(mixed(pt, z, els) =~= z);
        assert(eval_linear(args, pt, l.den()) == eval_linear(args, z, l.den())) by {
            lemma_of_element(l.den(), els);
            reveal(of_element);
        }
        assert(in_ranges(args, z, Seq::<Ivl>::empty(), ds)) by {
            reveal(in_ranges);
            reveal(params_in);
            reveal(bounds_ranged);
            assert forall|d: int| 0 <= d < ds.len() implies within(#[trigger] z[d], ds[d]) by {
                if d > 0 {
                    assert(view.bounds[d] == v.bounds@[d].den());
                    lemma_plain(v.bounds@[d]);
                    assert(eval_linear(args, pt, view.bounds[d]) is Some);
                    reveal_with_fuel(sum_terms, 1);
                    reveal_with_fuel(sum_strides, 1);
                }
            }
        }
        assert(val_in(eval_linear(args, z, l.den()), s));
        reveal(element_terms);
        reveal_with_fuel(sum_strides, 1);
    }
    reveal(unit_fits);
}

/// How many elements a unit has, by the byte places of its first and its last one: `None` where the
/// elements do not fill whole numbers of `w` bytes, or do not lie inside the unit.
fn count_unit_elements(first: i64, s: Ivl, w: u64, bytes: i64) -> (r: Option<i64>)
    ensures
        r matches Some(ne) ==> 0 < ne && 0 < w <= i64::MAX && 0 <= first <= s.0 && s.1 - first + w
            <= ne * w && first + ne * w <= bytes,
{
    if w == 0 || w > i64::MAX as u64 || first < 0 || s.0 < first || s.1 < s.0 {
        return None;
    }
    let last = s.1.checked_sub(first)?;
    let wide = w as i64;
    if last % wide != 0 || s.1 > bytes || bytes - s.1 < wide {
        return None;
    }
    let ne = last / wide + 1;
    proof {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(last as int, wide as int);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(
            wide as int,
            last as int / wide as int,
            1,
        );
        vstd::arithmetic::mul::lemma_mul_is_commutative(wide as int, last as int / wide as int);
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(last as int, wide as int);
    }
    Some(ne)
}

/// Units of `c.layout.page_bytes` bytes with their elements inside lie apart.
proof fn lemma_units_apart(c: PagedCacheLayout)
    requires
        c.rows_per_page == 1 && c.layout.row_bytes == c.layout.page_bytes && 0
            < c.layout.cell_type.width && 0 <= c.layout.elements_per_row && 0 <= c.base && c.base
            + c.layout.elements_per_row * c.layout.cell_type.width <= c.layout.page_bytes,
    ensures
        cells_apart(c),
{
    vstd::arithmetic::mul::lemma_mul_basics(c.layout.row_bytes);
    assert(c.layout.row_bytes * (c.rows_per_page - 1) == 0);
    reveal(cells_apart);
}

/// **The units that the view's one cell lies in**, by the word `unit` of its batched request;
/// `None`: the view has not the form. `cs`: its cells, or its write units.
pub fn unit_view_x(
    v: &ViewData,
    cs: &Vec<CellData>,
    unit: &WordData,
    live: u64,
    Ghost(target): Ghost<TargetName>,
) -> (r: Option<PagedCacheLayoutData>)
    ensures
        r matches Some(c) ==> {
            let f = view_fact(*v, cs@, target, c, unit.den(), live);
            c.wf() && unit_box(f) && unit_cell(f) && unit_fits(f)
        },
{
    let ds = find_coordinate_ranges(v, live)?;
    if cs.len() != 1 || cs[0].offset.words.len() != 1 {
        return None;
    }
    let (o, w) = (&cs[0].offset, cs[0].width);
    let (first, bytes) = (o.linear.constant, o.words[0].0);
    if !word_eq(&o.words[0].1, unit) || !check_request_index_terms(&unit.index)
        || !check_unit_element_terms(&o.linear, v.rank) {
        return None;
    }
    let none: Vec<Ivl> = Vec::new();
    let s = linear_range(&o.linear, &none, &ds)?;
    let ne = count_unit_elements(first, s, w, bytes)?;
    let c = PagedCacheLayoutData {
        layout: KvPoolLayoutData {
            pool: cs[0].buffer,
            cell_width_bytes: w,
            page_bytes: bytes,
            row_bytes: bytes,
            elements_per_row: ne,
            first_row_offset: first,
        },
        rows_per_page: 1,
        places: 1,
    };
    proof {
        let f = view_fact(*v, cs@, target, c, unit.den(), live);
        reveal(ViewData::den);
        assert(none@ =~= Seq::<Ivl>::empty());
        assert(f.a->Stores_view.cells =~= seq![cs@[0].den()]);
        assert(unit_box(f)) by {
            reveal(unit_box);
            reveal(bounds_ranged);
            assert forall|i: int| 1 <= i < v.rank implies #[trigger] f.a->Stores_view.bounds[i]
                == number(f.a->Stores_view.bounds[i].constant) && 0
                < f.a->Stores_view.bounds[i].constant by {
                assert(f.a->Stores_view.bounds[i] == v.bounds@[i].den());
                lemma_plain(v.bounds@[i]);
            }
        }
        assert(unit_cell(f)) by {
            assert(o.den().words =~= seq![(bytes as int, unit.den())]);
            assert(c.den().layout.elements_per_row * c.den().layout.cell_type.width == ne * w);
            lemma_units_apart(c.den());
            reveal(unit_cell);
        }
        lemma_view_fits(*v, f, o.linear, ds@, s);
    }
    Some(c)
}

/// The word's place is read off the batched request.
pub(crate) fn check_request_index_terms(l: &LinearData) -> (r: bool)
    ensures
        r ==> row_terms(l.den()),
{
    if !l.stride_terms.is_empty() {
        return false;
    }
    let mut t: usize = 0;
    while t < l.terms.len()
        invariant
            t <= l.terms@.len(),
            forall|i: int|
                0 <= i < t ==> match (#[trigger] l.den().terms[i]).1 {
                    Var::Dim(d) => d.0 == 0,
                    Var::Param(_) => true,
                    _ => false,
                },
        decreases l.terms@.len() - t,
    {
        match l.terms[t].1 {
            VarData::Dim(0) | VarData::Param(_) => {},
            _ => return false,
        }
        assert(l.den().terms[t as int] == (
            l.terms@[t as int].0 as int,
            l.terms@[t as int].1.den(),
        ));
        t += 1;
    }
    proof {
        reveal(row_terms);
    }
    true
}

// ---------------------------------------------------------------- One fact
/// The fact about a state, with the unit's numbers `c` and the plan's words `t`: exit fact `after`
/// of a batched request's states, or an entry fact.
// verus-lint: allow(no-new-open-spec): one fact put together
pub open spec fn state_fact(
    a: MemAssert,
    c: PagedCacheLayoutData,
    t: StateWords,
    after: Option<u32>,
) -> UnitFact {
    let unit = match after {
        Some(j) => state_after_word(t, j as int),
        None => state_before_word(t),
    };
    UnitFact { a, c: c.den(), unit, reqs: ParamId(t.live as nat) }
}

/// The fact names its unit, its batched requests and its step by the tables.
// verus-lint: allow(no-new-open-spec): one of two predicates that stay opaque
pub open spec fn said_by_tables(f: UnitFact, t: StateWords, after: Option<u32>) -> bool {
    match after {
        Some(j) => leaves_by_tables(f, t, j as int),
        None => reads_by_tables(f, t),
    }
}

/// A row's word is read off the batched request, and so are the terms made of one.
proof fn lemma_row_terms(t: TableAt, kind: WordKindData, step: int, next: int, c: int, by: int)
    ensures
        row_terms(step_word(t, kind, step, next).index),
        row_affine(plain(c)) && row_affine(
            Affine { linear: number(c), words: seq![(by, step_word(t, kind, step, next))] },
        ),
        row_affine(Affine { linear: Linear { constant: c, ..row_term().linear }, words: seq![] }),
{
    reveal(row_terms);
    reveal(row_affine);
}

/// The two guards of a plan that takes pieces read words of the batched request alone.
proof fn lemma_piece_terms(t: StateWords)
    ensures
        row_affine(runs_few(t)) && row_affine(runs_many(t)),
{
    lemma_row_terms(t.from, t.kind, 1, 0, -1, 1);
    reveal(row_affine);
    reveal(row_terms);
}

/// The guard and the name of exit fact `j` are read off the batched request.
proof fn lemma_left_terms(t: StateWords, j: int)
    ensures
        row_affine(left_token(t, j)),
        forall|k: int|
            0 <= k < left_guards(t, j).len() ==> row_affine(#[trigger] left_guards(t, j)[k]),
        forall|k: int|
            0 <= k < write_guards(t, j).len() ==> row_affine(#[trigger] write_guards(t, j)[k]),
{
    lemma_row_terms(t.from, t.kind, 1, 0, 0, 1);
    lemma_row_terms(t.from, t.kind, 1, 0, j, 1);
    lemma_row_terms(t.from, t.kind, 1, 0, -j, 1);
    lemma_row_terms(t.from, t.kind, 1, 0, -1, 1);
    lemma_piece_terms(t);
    if let Some(s) = sent_starts(t) {
        lemma_row_terms(s.0, s.1, 1, 1, -1, 1);
        lemma_row_terms(s.0, s.1, 1, 0, j, 1);
        let g = runs_step(sent_starts(t), j);
        assert(row_affine(g)) by {
            reveal(row_affine);
            reveal(row_terms);
        }
    }
    if let Some(c) = sent_cut(t) {
        lemma_row_terms(c.0, c.1, 1, 1, -1, 1);
        lemma_row_terms(t.copy.1, t.kind, 1, 0 * t.rows, -1, 1);
        assert(row_affine(names_unit(t)));
        assert(row_affine(plain(-1)) && row_affine(
            mid_prompt_state_guard(sent_cut(t), sent_starts(t)),
        )) by {
            reveal(row_affine);
            reveal(row_terms);
        }
    }
}

/// The guards and the key by the tables are the batched request's.
proof fn lemma_named_by_tables(f: UnitFact, t: StateWords, after: Option<u32>)
    requires
        said_by_tables(f, t, after),
        f.a matches MemAssert::Stores { view, target } && target.element.words.len() == 0
            && element_terms(target.element.linear, unit_elements()) && dims_below(
            target.element.linear,
            view.rank,
        ) && element_terms(view.lane, unit_elements()),
    ensures
        unit_named(f),
{
    reveal(reads_by_tables);
    reveal(leaves_by_tables);
    lemma_row_terms(t.has, t.has_kind, 1, 0, -1, 1);
    lemma_row_terms(t.has, t.has_kind, 1, 0, -2, 1);
    lemma_row_terms(t.has, t.has_kind, 1, 0, -3, 1);
    lemma_row_terms(t.from, t.kind, 1, 0, 0, 1);
    lemma_row_terms(t.from, t.kind, 1, 0, t.last as int, -1);
    assert(row_affine(has_guard(t)));
    if let Some(s) = t.starts {
        lemma_row_terms(s.0, s.1, 1, 0, 0, 1);
    }
    if let Some(j) = after {
        lemma_left_terms(t, j as int);
    }
    assert(row_affine(first_token(t.starts)));
    assert(row_affine(plain(-3)) && row_affine(plain(-2)));
    reveal(unit_named);
}

/// The guards of an entry fact: that the row has a state, and, if they are there, the two that say
/// that its unit is one of the store's.
fn check_entry_state_guards(gs: &Vec<AffineData>, has: WordData, t: &StateWords) -> (r: bool)
    requires
        has.den() == row_word(t.has, t.has_kind, 0),
    ensures
        r ==> affines_den(gs@) == seq![has_guard(*t)] || affines_den(gs@) == seq![has_guard(*t)]
            + unit_guards(*t),
{
    let (low, high) = match (
        request_word_data(t.from, t.kind, 0),
        request_word_data(t.from, t.kind, 0),
    ) {
        (Some(low), Some(high)) => (low, high),
        _ => return false,
    };
    let has = build_number_and_word(-1, 1, Some(has));
    if gs.len() == 0 || !affine_eq(&gs[0], &has) {
        return false;
    }
    if gs.len() == 1 {
        assert(affines_den(gs@) =~= seq![has_guard(*t)]);
        return true;
    }
    let (low, high) = (
        build_number_and_word(0, 1, Some(low)),
        build_number_and_word(t.last, -1, Some(high)),
    );
    if gs.len() != 3 || !affine_eq(&gs[1], &low) || !affine_eq(&gs[2], &high) {
        return false;
    }
    assert(affines_den(gs@) =~= seq![has_guard(*t)] + unit_guards(*t));
    true
}

/// The guards, the key and the element of the fact are the tables' and the coordinates'.
fn check_said_by_tables(a: &AssertData, t: &StateWords, after: Option<u32>) -> (r: bool)
    ensures
        r ==> forall|c: PagedCacheLayoutData|
            {
                let f = #[trigger] state_fact(a.den(), c, *t, after);
                unit_named(f) && said_by_tables(f, *t, after)
            },
{
    let (v, g) = match a {
        AssertData::Stores { view, target } => (view, target),
        _ => return false,
    };
    let (has, index) = match (
        request_word_data(t.has, t.has_kind, 0),
        build_named_token(t, after),
    ) {
        (Some(has), Some(index)) => (has, index),
        _ => return false,
    };
    let group = build_number_and_word(
        if after.is_some() {
            -2
        } else {
            -3
        },
        1,
        None,
    );
    let guarded = match after {
        Some(j) => check_left_guards(&v.guards, t, j),
        None => check_entry_state_guards(&v.guards, has, t),
    };
    if !guarded || !affine_eq(&g.group, &group) || !affine_eq(&g.index, &index)
        || !g.element.words.is_empty() || !check_unit_element_terms(&g.element.linear, v.rank)
        || !check_unit_element_terms(&v.lane, v.rank) {
        return false;
    }
    proof {
        assert(a.den() == MemAssert::Stores { view: v.den(), target: g.den() }) by {
            reveal(AssertData::den);
        }
        reveal(ViewData::den);
        assert forall|c: PagedCacheLayoutData|
            {
                let f = #[trigger] state_fact(a.den(), c, *t, after);
                unit_named(f) && said_by_tables(f, *t, after)
            } by {
            let f = state_fact(a.den(), c, *t, after);
            assert(said_by_tables(f, *t, after)) by {
                reveal(leaves_by_tables);
                reveal(reads_by_tables);
            }
            lemma_named_by_tables(f, *t, after);
        }
    }
    true
}

/// **The units that a fact about a state lies in**, if it has the form, with the plan's words `t`:
/// exit fact `after`, or an entry fact.
pub fn state_fact_x(a: &AssertData, t: &StateWords, after: Option<u32>) -> (r: Option<
    PagedCacheLayoutData,
>)
    ensures
        r matches Some(c) ==> {
            let f = state_fact(a.den(), c, *t, after);
            c.wf() && unit_form(f) && said_by_tables(f, *t, after)
        },
{
    let (v, g) = match a {
        AssertData::Stores { view, target } => (view, target),
        _ => return None,
    };
    if !check_said_by_tables(a, t, after) {
        return None;
    }
    let unit = match after {
        Some(j) => to_word_data(t, j)?,
        None => request_word_data(t.from, t.kind, 0)?,
    };
    let c = unit_view_x(v, &v.cells, &unit, t.live, Ghost(g.den()))?;
    proof {
        let f = state_fact(a.den(), c, *t, after);
        assert(f == view_fact(*v, v.cells@, g.den(), c, unit.den(), t.live)) by {
            reveal(AssertData::den);
            reveal(ViewData::den);
        }
    }
    Some(c)
}

} // verus!
