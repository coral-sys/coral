//! **A value that a request keeps in a unit of its own** (`UnitFact`): a recurrent state, or an
//! auxiliary input of a request. A fact about it has a point for each batched request and element:
//! the row's word names the unit, the other coordinates say the element. So its entry fact and its
//! exit fact speak of one pair a batched request, the unit and the step, where the row's guards
//! hold (`lemma_unit_speaks`), and where the two find one unit they say the same of it
//! (`lemma_unit_states`).
//!
//! Which words name the unit and the step, and which guard says that a row has an older value at
//! all, are the fact's own. The session holds them against the words that its store gave.
#[cfg(verus_keep_ghost)]
use crate::kept_cells::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_alike::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_page::number;
#[cfg(verus_keep_ghost)]
use crate::reach_values_entry::dims_below;
use crate::kept_cache_writes::PagedCacheLayout;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{lemma_range_in, cached_position_bytes};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Terms of the batched request
/// Batched request `r`, as a point.
// verus-lint: allow(no-new-open-spec): one point, which the session computes with
pub open spec fn row_at(r: int) -> Point {
    seq![r]
}

/// `l` reads the batched request and the record's parameters, and no element.
#[verifier::opaque]
pub open spec fn row_terms(l: Linear) -> bool {
    l.stride_terms.len() == 0 && forall|t: int|
        0 <= t < l.terms.len() ==> match (#[trigger] l.terms[t]).1 {
            Var::Dim(d) => d.0 == 0,
            Var::Param(_) => true,
            _ => false,
        }
}

/// So do its words.
#[verifier::opaque]
pub open spec fn row_affine(a: Affine) -> bool {
    row_terms(a.linear) && forall|k: int|
        0 <= k < a.words.len() ==> row_terms((#[trigger] a.words[k]).1.index)
}

/// Its sum is the row's.
proof fn lemma_row_sum(l: Linear, args: Args, pt: Point, n: nat)
    requires
        row_terms(l),
        0 < pt.len() && n <= l.terms.len(),
    ensures
        sum_terms(args, pt, l.terms, n) == sum_terms(args, row_at(pt[0]), l.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_row_sum(l, args, pt, (n - 1) as nat);
        reveal(row_terms);
        let t = l.terms[n - 1];
        assert(var_val(args, pt, t.1) == var_val(args, row_at(pt[0]), t.1));
    }
}

/// So it has the row's value at every point of the row.
proof fn lemma_row_linear(l: Linear, args: Args, pt: Point)
    requires
        row_terms(l),
        0 < pt.len(),
    ensures
        eval_linear(args, pt, l) == eval_linear(args, row_at(pt[0]), l),
{
    lemma_row_sum(l, args, pt, l.terms.len());
    reveal(row_terms);
    reveal_with_fuel(sum_strides, 1);
}

/// A word that the row alone names is the row's.
proof fn lemma_row_word(m: Mem, args: Args, pt: Point, w: Word)
    requires
        row_terms(w.index),
        0 < pt.len(),
    ensures
        word_value(m, args, pt, w) == word_value(m, args, row_at(pt[0]), w),
{
    lemma_row_linear(w.index, args, pt);
}

/// Its words' sum.
proof fn lemma_row_words(a: Affine, m: Mem, args: Args, pt: Point, n: nat)
    requires
        row_affine(a),
        0 < pt.len() && n <= a.words.len(),
    ensures
        sum_words(m, args, pt, a.words, n) == sum_words(m, args, row_at(pt[0]), a.words, n),
    decreases n,
{
    if n > 0 {
        lemma_row_words(a, m, args, pt, (n - 1) as nat);
        assert(row_terms(a.words[n - 1].1.index)) by {
            reveal(row_affine);
        }
        lemma_row_word(m, args, pt, a.words[n - 1].1);
    }
}

/// **A term of the batched request has the row's value at every point of the row.**
pub(crate) proof fn lemma_row_affine(a: Affine, m: Mem, args: Args, pt: Point)
    requires
        row_affine(a),
        0 < pt.len(),
    ensures
        eval_affine(m, args, pt, a) == eval_affine(m, args, row_at(pt[0]), a),
{
    lemma_row_words(a, m, args, pt, a.words.len());
    assert(row_terms(a.linear)) by {
        reveal(row_affine);
    }
    lemma_row_linear(a.linear, args, pt);
}

// ---------------------------------------------------------------- The form of the fact
/// The coordinates that say the element: all but the batched request.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn unit_elements() -> Elements {
    |i: int| i != 0
}

/// A fact about a value in a unit of its own, with what a check reads off it.
pub ghost struct UnitFact {
    /// The fact.
    pub a: MemAssert,
    /// The units of its buffer: one cell each.
    pub c: PagedCacheLayout,
    /// The word that names a batched request's unit.
    pub unit: Word,
    /// The parameter that counts the batched requests.
    pub reqs: ParamId,
}

/// Where the element lies in its unit.
// verus-lint: allow(no-new-open-spec): the term without its constant
pub open spec fn place_in_unit(f: UnitFact) -> Linear {
    Linear { constant: 0, ..f.a->Stores_view.cells[0].offset.linear }
}

/// The box: a point for each batched request, and as many of the other coordinates as numbers of
/// the plan say.
#[verifier::opaque]
pub open spec fn unit_box(f: UnitFact) -> bool {
    f.a matches MemAssert::Stores { view, .. } && {
        &&& 0 < view.rank && view.bounds.len() == view.rank
        &&& view.bounds[0] == (Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(f.reqs))],
            stride_terms: seq![],
        })
        &&& forall|i: int|
            1 <= i < view.rank ==> #[trigger] view.bounds[i] == number(view.bounds[i].constant) && 0
                < view.bounds[i].constant
    }
}

/// The guards and the key are read off the batched request, the element and the lane off the other
/// coordinates.
#[verifier::opaque]
pub open spec fn unit_named(f: UnitFact) -> bool {
    f.a matches MemAssert::Stores { view, target } && {
        &&& forall|k: int| 0 <= k < view.guards.len() ==> row_affine(#[trigger] view.guards[k])
        &&& row_affine(target.group) && row_affine(target.index)
        &&& target.element.words.len() == 0 && element_terms(target.element.linear, unit_elements())
            && dims_below(target.element.linear, view.rank)
        &&& element_terms(view.lane, unit_elements())
    }
}

/// Its one cell lies in the unit that the row's word names, at a place that the element says.
#[verifier::opaque]
pub open spec fn unit_cell(f: UnitFact) -> bool {
    f.a matches MemAssert::Stores { view, .. } && {
        let (o, c) = (view.cells[0].offset, f.c);
        &&& view.cells.len() == 1 && view.cells[0].buffer == c.layout.pool && view.cells[0].dtype
            == c.layout.cell_type && o.linear.constant == c.base
        &&& element_terms(o.linear, unit_elements())
        &&& o.words == seq![(c.layout.page_bytes, f.unit)] && row_terms(f.unit.index)
        &&& c.rows_per_page == 1 && 0 < c.layout.elements_per_row && cells_apart(c)
    }
}

/// Every element of the box lies whole inside its unit.
#[verifier::opaque]
pub open spec fn unit_fits(f: UnitFact) -> bool {
    f.a matches MemAssert::Stores { view, .. } && forall|args: Args, pt: Point| #[trigger]
        in_box(args, pt, view.rank, view.bounds) ==> (eval_linear(
            args,
            pt,
            place_in_unit(f),
        ) matches Some(at) && 0 <= at && at + f.c.layout.cell_type.width
            <= f.c.layout.elements_per_row * f.c.layout.cell_type.width)
}

/// **The form of a fact about a value in a unit of its own.**
// verus-lint: allow(no-new-open-spec): four predicates that each stay opaque
pub open spec fn unit_form(f: UnitFact) -> bool {
    unit_box(f) && unit_named(f) && unit_cell(f) && unit_fits(f)
}

// ---------------------------------------------------------------- What it speaks of
/// The guards hold for batched request `r`: it has such a value.
// verus-lint: allow(no-new-open-spec): the guards at one point, which the session computes with
pub open spec fn row_counts(f: UnitFact, m: Mem, args: Args, r: int) -> bool {
    guards_hold(m, args, row_at(r), f.a->Stores_view.guards)
}

/// Batched request `r` has the value of pair `p`: its unit, and the key of the step.
#[verifier::opaque]
pub open spec fn unit_pair(f: UnitFact, m: Mem, args: Args, r: int, p: (int, ItemKey)) -> bool {
    let t = f.a->Stores_target;
    &&& 0 <= r < args.ints[f.reqs] && row_counts(f, m, args, r)
    &&& word_value(m, args, row_at(r), f.unit) == Some(p.0)
    &&& eval_affine(m, args, row_at(r), t.group) == Some(p.1.group) && eval_affine(
        m,
        args,
        row_at(r),
        t.index,
    ) == Some(p.1.index)
}

/// Some batched request has it.
#[verifier::opaque]
pub open spec fn unit_listed(f: UnitFact, m: Mem, args: Args, p: (int, ItemKey)) -> bool {
    exists|r: int| #[trigger] unit_pair(f, m, args, r, p)
}

/// **The list of the fact**: one pair for each batched request that has a value.
// verus-lint: allow(no-new-open-spec): the list by its one pair
pub open spec fn unit_list(f: UnitFact) -> PairList {
    |m: Mem, args: Args| ISet::new(|p: (int, ItemKey)| unit_listed(f, m, args, p))
}

/// The words of batched request `r` are written: each guard has a value, and where they hold so
/// have the unit and the key.
#[verifier::opaque]
pub open spec fn row_there(f: UnitFact, m: Mem, args: Args, r: int) -> bool {
    let t = f.a->Stores_target;
    &&& guards_defined(m, args, row_at(r), f.a->Stores_view.guards)
    &&& row_counts(f, m, args, r) ==> (word_value(m, args, row_at(r), f.unit) matches Some(u) && 0
        <= u) && eval_affine(m, args, row_at(r), t.group) is Some && eval_affine(
        m,
        args,
        row_at(r),
        t.index,
    ) is Some
}

/// Every batched request of the record is.
#[verifier::opaque]
pub open spec fn rows_there(f: UnitFact, m: Mem, args: Args) -> bool {
    forall|r: int| 0 <= r < args.ints[f.reqs] ==> #[trigger] row_there(f, m, args, r)
}

/// **Where a record can be**: the words of its batched requests are written, and the store has its
/// address.
// verus-lint: allow(no-new-open-spec): the place by its rows
pub open spec fn unit_place(f: UnitFact) -> RecordPlace {
    |m: Mem, args: Args|
        args.ints.contains_key(f.reqs) && args.base.contains_key(f.c.layout.pool) && rows_there(
            f,
            m,
            args,
        )
}

// ---------------------------------------------------------------- One point
/// Unit `u` is cell `u`, and starts where it does.
proof fn lemma_unit_start(c: PagedCacheLayout, u: int)
    requires
        c.rows_per_page == 1,
    ensures
        cell_start(c, u) == c.base + c.layout.page_bytes * u,
{
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(u, 1, u, 0);
    vstd::arithmetic::mul::lemma_mul_basics(c.layout.row_bytes);
}

/// Where the cell of a point lies.
pub(crate) proof fn lemma_unit_offset(f: UnitFact, m: Mem, args: Args, pt: Point)
    requires
        unit_cell(f),
        0 < pt.len(),
    ensures
        eval_affine(m, args, pt, f.a->Stores_view.cells[0].offset) == match (
            eval_linear(args, pt, place_in_unit(f)),
            word_value(m, args, row_at(pt[0]), f.unit),
        ) {
            (Some(at), Some(u)) => Some(cell_start(f.c, u) + at),
            _ => None,
        },
{
    let (o, c) = (f.a->Stores_view.cells[0].offset, f.c);
    reveal(unit_cell);
    lemma_row_word(m, args, pt, f.unit);
    if word_value(m, args, pt, f.unit) is Some {
        lemma_unit_start(c, word_value(m, args, pt, f.unit)->Some_0);
    }
    reveal_with_fuel(sum_words, 2);
    assert(o.words.len() == 1 && o.words[0] == (c.layout.page_bytes, f.unit));
}

/// The batched request of a point of the box is one of the record's.
pub(crate) proof fn lemma_box_row(f: UnitFact, args: Args, pt: Point)
    requires
        unit_box(f),
        in_box(args, pt, f.a->Stores_view.rank, f.a->Stores_view.bounds),
    ensures
        0 < pt.len() && 0 <= pt[0] && args.ints.contains_key(f.reqs) && pt[0] < args.ints[f.reqs],
{
    reveal(unit_box);
    let b = f.a->Stores_view.bounds[0];
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    assert(b.terms.len() == 1 && b.terms[0] == (1int, Var::Param(f.reqs)));
    assert(eval_linear(args, pt, b) is Some);
}

/// The guards and the key of a point are the batched request's.
pub(crate) proof fn lemma_point_row(f: UnitFact, x: CellPoint)
    requires
        unit_named(f),
        0 < x.pt.len(),
    ensures
        guards_defined(x.m, x.args, x.pt, f.a->Stores_view.guards) == guards_defined(
            x.m,
            x.args,
            row_at(x.pt[0]),
            f.a->Stores_view.guards,
        ),
        guards_hold(x.m, x.args, x.pt, f.a->Stores_view.guards) == row_counts(
            f,
            x.m,
            x.args,
            x.pt[0],
        ),
        key_at(f.a, x) == key_at(f.a, CellPoint { pt: row_at(x.pt[0]), ..x }),
{
    reveal(unit_named);
    let (gs, t, q) = (f.a->Stores_view.guards, f.a->Stores_target, row_at(x.pt[0]));
    assert forall|k: int| 0 <= k < gs.len() implies eval_affine(x.m, x.args, x.pt, #[trigger] gs[k])
        == eval_affine(x.m, x.args, q, gs[k]) by {
        lemma_row_affine(gs[k], x.m, x.args, x.pt);
    }
    lemma_row_affine(t.group, x.m, x.args, x.pt);
    lemma_row_affine(t.index, x.m, x.args, x.pt);
}

/// A sum over coordinates that the point has, has a value.
proof fn lemma_dims_sum(l: Linear, args: Args, pt: Point, n: nat)
    requires
        element_terms(l, unit_elements()) && dims_below(l, pt.len()),
        n <= l.terms.len(),
    ensures
        sum_terms(args, pt, l.terms, n) is Some,
    decreases n,
{
    if n > 0 {
        lemma_dims_sum(l, args, pt, (n - 1) as nat);
        reveal(element_terms);
        reveal(dims_below);
        assert(l.terms[n - 1].1 is Dim);
    }
}

/// The element of a point of the box has a value.
pub(crate) proof fn lemma_element_there(f: UnitFact, m: Mem, args: Args, pt: Point)
    requires
        unit_named(f),
        pt.len() == f.a->Stores_view.rank,
    ensures
        eval_affine(m, args, pt, f.a->Stores_target.element) is Some,
{
    reveal(unit_named);
    let e = f.a->Stores_target.element;
    lemma_dims_sum(e.linear, args, pt, e.linear.terms.len());
    reveal(element_terms);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// A cell at `y` bytes from the start of unit `u`, with its end inside, lies in the unit.
proof fn lemma_cell_in_unit(x: CellPoint, cell: Cell, c: PagedCacheLayout, u: int, y: int)
    requires
        x.args.base.contains_key(c.layout.pool) && cell.buffer == c.layout.pool && cell.dtype
            == c.layout.cell_type,
        eval_affine(x.m, x.args, x.pt, cell.offset) == Some(cell_start(c, u) + y),
        0 <= y && y + c.layout.cell_type.width <= c.layout.elements_per_row
            * c.layout.cell_type.width,
    ensures
        cell_addr(x.m, x.args, x.pt, cell) is Some,
        cell_bytes(x.m, x.args, x.pt, cell).subset_of(cached_position_bytes(x.args, c, u)),
{
    let (base, o) = (x.args.base[c.layout.pool], cell_start(c, u));
    assert(cell_bytes(x.m, x.args, x.pt, cell) == byte_range(
        addr_plus(base, o + y),
        c.layout.cell_type.width,
    ));
    assert(cached_position_bytes(x.args, c, u) == byte_range(
        addr_plus(base, o),
        (c.layout.elements_per_row * c.layout.cell_type.width) as nat,
    ));
    lemma_range_in(
        base,
        o,
        y,
        c.layout.cell_type.width,
        c.layout.elements_per_row * c.layout.cell_type.width,
    );
}

/// What the fact says of its one cell.
pub(crate) proof fn lemma_unit_cell_is(f: UnitFact)
    requires
        unit_box(f) && unit_cell(f),
    ensures
        f.a matches MemAssert::Stores { view, .. } && view.cells.len() == 1 && view.cells[0].buffer
            == f.c.layout.pool && view.cells[0].dtype == f.c.layout.cell_type,
        0 < f.c.layout.cell_type.width,
{
    reveal(unit_box);
    reveal(unit_cell);
    reveal(cells_apart);
}

/// The element of a point of the box lies inside its unit.
pub(crate) proof fn lemma_element_inside(f: UnitFact, args: Args, pt: Point)
    requires
        unit_fits(f),
        in_box(args, pt, f.a->Stores_view.rank, f.a->Stores_view.bounds),
    ensures
        eval_linear(args, pt, place_in_unit(f)) matches Some(y) && 0 <= y && y
            + f.c.layout.cell_type.width <= f.c.layout.elements_per_row
            * f.c.layout.cell_type.width,
{
    reveal(unit_fits);
}

/// A counting point whose one cell lies in cell `v` finds it.
proof fn lemma_one_cell_finds(a: MemAssert, c: PagedCacheLayout, x: CellPoint, v: int)
    requires
        a matches MemAssert::Stores { view, .. } && {
            &&& in_box(x.args, x.pt, view.rank, view.bounds) && guards_hold(
                x.m,
                x.args,
                x.pt,
                view.guards,
            )
            &&& view.cells.len() == 1 && view.cells[0].buffer == c.layout.pool && 0
                < view.cells[0].dtype.width
            &&& cell_addr(x.m, x.args, x.pt, view.cells[0]) is Some && cell_bytes(
                x.m,
                x.args,
                x.pt,
                view.cells[0],
            ).subset_of(cached_position_bytes(x.args, c, v))
        },
        0 <= v,
    ensures
        finds(a, c, x, v),
{
    reveal(finds);
}

/// A point of a batched request that has a value finds the row's unit.
proof fn lemma_unit_found(f: UnitFact, x: CellPoint, u: int)
    requires
        unit_form(f),
        in_box(x.args, x.pt, f.a->Stores_view.rank, f.a->Stores_view.bounds) && row_counts(
            f,
            x.m,
            x.args,
            x.pt[0],
        ),
        x.args.base.contains_key(f.c.layout.pool),
        word_value(x.m, x.args, row_at(x.pt[0]), f.unit) == Some(u) && 0 <= u,
    ensures
        finds(f.a, f.c, x, u),
{
    lemma_box_row(f, x.args, x.pt);
    lemma_point_row(f, x);
    lemma_unit_offset(f, x.m, x.args, x.pt);
    lemma_element_inside(f, x.args, x.pt);
    lemma_unit_cell_is(f);
    lemma_cell_in_unit(
        x,
        f.a->Stores_view.cells[0],
        f.c,
        u,
        eval_linear(x.args, x.pt, place_in_unit(f))->Some_0,
    );
    lemma_one_cell_finds(f.a, f.c, x, u);
}

/// **A point that finds unit `v` is of a batched request whose word is `v`**, and lies at the
/// unit's start and the element's place.
pub(crate) proof fn lemma_found_unit(f: UnitFact, x: CellPoint, v: int)
    requires
        unit_form(f),
        finds(f.a, f.c, x, v),
    ensures
        in_box(x.args, x.pt, f.a->Stores_view.rank, f.a->Stores_view.bounds) && 0 < x.pt.len()
            && row_counts(f, x.m, x.args, x.pt[0]),
        word_value(x.m, x.args, row_at(x.pt[0]), f.unit) == Some(v),
        eval_linear(x.args, x.pt, place_in_unit(f)) matches Some(at) && eval_affine(
            x.m,
            x.args,
            x.pt,
            f.a->Stores_view.cells[0].offset,
        ) == Some(cell_start(f.c, v) + at),
{
    let (view, c) = (f.a->Stores_view, f.c);
    reveal(finds);
    lemma_box_row(f, x.args, x.pt);
    lemma_point_row(f, x);
    lemma_unit_offset(f, x.m, x.args, x.pt);
    let cell = view.cells[0];
    assert(cell_addr(x.m, x.args, x.pt, cell) is Some);
    let o = eval_affine(x.m, x.args, x.pt, cell.offset)->Some_0;
    let u = word_value(x.m, x.args, row_at(x.pt[0]), f.unit)->Some_0;
    assert(cell.dtype == c.layout.cell_type && 0 < c.layout.elements_per_row && cells_apart(c)) by {
        reveal(unit_cell);
    }
    let lo = addr_plus(x.args.base[c.layout.pool], o);
    assert(cell_bytes(x.m, x.args, x.pt, cell).contains(lo));
    assert(cached_position_bytes(x.args, c, v).contains(lo));
    assert(cell_start(c, u) <= o < cell_start(c, u) + c.layout.elements_per_row
        * c.layout.cell_type.width) by {
        reveal(unit_fits);
    }
    lemma_one_cell(c, u, v, o);
}

// ---------------------------------------------------------------- What the fact speaks of
/// A point of batched request `r`: the first element.
proof fn lemma_first_point(f: UnitFact, args: Args, r: int) -> (pt: Point)
    requires
        unit_box(f),
        args.ints.contains_key(f.reqs) && 0 <= r < args.ints[f.reqs],
    ensures
        in_box(args, pt, f.a->Stores_view.rank, f.a->Stores_view.bounds) && 0 < pt.len() && pt[0]
            == r,
{
    reveal(unit_box);
    let view = f.a->Stores_view;
    let pt = Seq::new(
        view.rank,
        |i: int|
            if i == 0 {
                r
            } else {
                0
            },
    );
    assert forall|k: int|
        #![trigger eval_linear(args, pt, view.bounds[k])]
        0 <= k < view.rank implies match eval_linear(args, pt, view.bounds[k]) {
        Some(b) => 0 <= pt[k] < b,
        None => false,
    } by {
        let b = view.bounds[k];
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        if k == 0 {
            assert(b.terms.len() == 1 && b.terms[0] == (1int, Var::Param(f.reqs)));
        } else {
            assert(b == number(b.constant) && 0 < b.constant);
        }
    }
    pt
}

/// A point that counts is on the list.
proof fn lemma_point_listed(f: UnitFact, x: CellPoint)
    requires
        unit_form(f) && unit_place(f)(x.m, x.args),
        in_box(x.args, x.pt, f.a->Stores_view.rank, f.a->Stores_view.bounds) && guards_hold(
            x.m,
            x.args,
            x.pt,
            f.a->Stores_view.guards,
        ),
    ensures
        exists|v: int| #[trigger]
            finds(f.a, f.c, x, v) && key_at(f.a, x) is Some && unit_list(f)(x.m, x.args).contains(
                (v, key_at(f.a, x)->Some_0),
            ),
{
    lemma_box_row(f, x.args, x.pt);
    lemma_point_row(f, x);
    let r = x.pt[0];
    assert(row_there(f, x.m, x.args, r)) by {
        reveal(rows_there);
    }
    reveal(row_there);
    let u = word_value(x.m, x.args, row_at(r), f.unit)->Some_0;
    lemma_unit_found(f, x, u);
    let p = (u, key_at(f.a, x)->Some_0);
    assert(unit_pair(f, x.m, x.args, r, p)) by {
        reveal(unit_pair);
    }
    assert(unit_listed(f, x.m, x.args, p)) by {
        reveal(unit_listed);
    }
}

/// A pair on the list has a point.
proof fn lemma_listed_point(f: UnitFact, m: Mem, args: Args, p: (int, ItemKey)) -> (x: CellPoint)
    requires
        unit_form(f) && unit_place(f)(m, args),
        unit_list(f)(m, args).contains(p),
    ensures
        x.m == m && x.args == args && finds(f.a, f.c, x, p.0) && key_at(f.a, x) == Some(p.1),
{
    reveal(unit_listed);
    let r = choose|r: int| #[trigger] unit_pair(f, m, args, r, p);
    reveal(unit_pair);
    let x = CellPoint { m, args, pt: lemma_first_point(f, args, r) };
    lemma_point_row(f, x);
    assert(row_there(f, m, args, r)) by {
        reveal(rows_there);
    }
    reveal(row_there);
    lemma_unit_found(f, x, p.0);
    x
}

/// **The fact speaks of exactly one pair for each batched request that has a value**, wherever a
/// record can be.
pub proof fn lemma_unit_speaks(f: UnitFact)
    requires
        unit_form(f),
    ensures
        speaks_of(f.a, f.c, unit_place(f), unit_list(f)),
{
    let (a, c, w, l, view) = (f.a, f.c, unit_place(f), unit_list(f), f.a->Stores_view);
    assert(a is Stores) by {
        reveal(unit_box);
    }
    assert forall|x: CellPoint|
        w(x.m, x.args) && #[trigger] in_box(x.args, x.pt, view.rank, view.bounds) implies {
        &&& guards_defined(x.m, x.args, x.pt, view.guards) && eval_affine(
            x.m,
            x.args,
            x.pt,
            a->Stores_target.element,
        ) is Some
        &&& guards_hold(x.m, x.args, x.pt, view.guards) ==> exists|v: int| #[trigger]
            finds(a, c, x, v) && key_at(a, x) is Some && l(x.m, x.args).contains(
                (v, key_at(a, x)->Some_0),
            )
    } by {
        lemma_box_row(f, x.args, x.pt);
        lemma_point_row(f, x);
        assert(row_there(f, x.m, x.args, x.pt[0])) by {
            reveal(rows_there);
        }
        reveal(row_there);
        lemma_element_there(f, x.m, x.args, x.pt);
        if guards_hold(x.m, x.args, x.pt, view.guards) {
            lemma_point_listed(f, x);
        }
    }
    assert forall|m: Mem, args: Args, p: (int, ItemKey)|
        w(m, args) && #[trigger] l(m, args).contains(p) implies exists|x: CellPoint|
        x.m == m && x.args == args && #[trigger] finds(a, c, x, p.0) && key_at(a, x) == Some(
            p.1,
        ) by {
        let x = lemma_listed_point(f, m, args, p);
    }
    reveal(speaks_of);
    reveal(speaks_within);
}

// ---------------------------------------------------------------- The exit fact states whole units
/// The two facts are about one node's value, element by element at the same place of the unit,
/// decoded alike. Their words may differ: one names the unit that is read, the other the one
/// written.
#[verifier::opaque]
pub open spec fn same_unit_value(a1: MemAssert, a0: MemAssert) -> bool {
    match (a1, a0) {
        (
            MemAssert::Stores { view: v1, target: t1 },
            MemAssert::Stores { view: v0, target: t0 },
        ) => {
            &&& t1.node == t0.node && t1.element == t0.element && v1.codec == v0.codec && v1.lane
                == v0.lane
            &&& v1.rank == v0.rank && forall|i: int|
                1 <= i < v1.rank ==> #[trigger] v1.bounds[i] == v0.bounds[i]
            &&& v1.cells[0].offset.linear == v0.cells[0].offset.linear
        },
        _ => false,
    }
}

/// Its cells lie by the element, at their unit's start.
pub(crate) proof fn lemma_unit_laid_out(f: UnitFact)
    requires
        unit_form(f),
    ensures
        laid_out(f.a, f.c, unit_elements(), seq![place_in_unit(f)]),
{
    let (els, place) = (unit_elements(), seq![place_in_unit(f)]);
    reveal(unit_cell);
    assert(element_terms(place[0], els)) by {
        reveal(element_terms);
    }
    lemma_of_element(place[0], els);
    assert forall|x: CellPoint, v: int, k: int|
        #![trigger finds(f.a, f.c, x, v), place[k]]
        finds(f.a, f.c, x, v) && 0 <= k < place.len() implies (eval_linear(
        x.args,
        x.pt,
        place[k],
    ) matches Some(at) && eval_affine(x.m, x.args, x.pt, f.a->Stores_view.cells[k].offset) == Some(
        cell_start(f.c, v) + at,
    )) by {
        lemma_found_unit(f, x, v);
    }
    reveal(laid_out);
}

/// The element of `p1` in the batched request of `z` is in the box too.
pub(crate) proof fn lemma_mixed_box(f1: UnitFact, f0: UnitFact, x1: CellPoint, z: CellPoint)
    requires
        unit_box(f1) && unit_box(f0) && same_unit_value(f1.a, f0.a),
        in_box(x1.args, x1.pt, f1.a->Stores_view.rank, f1.a->Stores_view.bounds) && in_box(
            z.args,
            z.pt,
            f0.a->Stores_view.rank,
            f0.a->Stores_view.bounds,
        ),
    ensures
        in_box(
            z.args,
            mixed(x1.pt, z.pt, unit_elements()),
            f0.a->Stores_view.rank,
            f0.a->Stores_view.bounds,
        ),
{
    reveal(unit_box);
    reveal(same_unit_value);
    let (b1, b0, q) = (
        f1.a->Stores_view.bounds,
        f0.a->Stores_view.bounds,
        mixed(x1.pt, z.pt, unit_elements()),
    );
    assert forall|k: int|
        #![trigger eval_linear(z.args, q, b0[k])]
        0 <= k < q.len() implies match eval_linear(z.args, q, b0[k]) {
        Some(b) => 0 <= q[k] < b,
        None => false,
    } by {
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        if k == 0 {
            assert(b0[0].terms.len() == 1 && b0[0].terms[0] == (1int, Var::Param(f0.reqs)));
            assert(eval_linear(z.args, z.pt, b0[0]) is Some);
        } else {
            assert(b1[k] == b0[k] && b0[k] == number(b0[k].constant));
            assert(eval_linear(x1.args, x1.pt, b1[k]) is Some);
        }
    }
}

/// Any element that the entry fact asks of a unit is at a point of the exit fact that finds the
/// unit.
proof fn lemma_unit_whole(f1: UnitFact, f0: UnitFact)
    requires
        unit_form(f1) && unit_form(f0) && f1.c == f0.c && same_unit_value(f1.a, f0.a),
    ensures
        whole_cells(f1.a, f0.a, f0.c, unit_elements(), seq![place_in_unit(f0)]),
{
    let (c, els, place) = (f0.c, unit_elements(), seq![place_in_unit(f0)]);
    assert(f1.a is Stores && f0.a is Stores) by {
        reveal(unit_box);
    }
    assert forall|x1: CellPoint, z: CellPoint, v: int| #[trigger]
        finds(f1.a, c, x1, v) && #[trigger] finds(f0.a, c, z, v) implies {
        let (x0, v0) = (CellPoint { pt: mixed(x1.pt, z.pt, els), ..z }, f0.a->Stores_view);
        &&& x1.pt.len() == z.pt.len() && in_box(x0.args, x0.pt, v0.rank, v0.bounds) && guards_hold(
            x0.m,
            x0.args,
            x0.pt,
            v0.guards,
        )
        &&& key_at(f0.a, x0) == key_at(f0.a, z)
        &&& forall|k: int|
            0 <= k < place.len() ==> (eval_linear(x0.args, x0.pt, #[trigger] place[k]) matches Some(
                at,
            ) && eval_affine(x0.m, x0.args, x0.pt, v0.cells[k].offset) == Some(
                cell_start(c, v) + at,
            ))
    } by {
        let x0 = CellPoint { pt: mixed(x1.pt, z.pt, els), ..z };
        lemma_found_unit(f1, x1, v);
        lemma_found_unit(f0, z, v);
        assert(x1.pt.len() == z.pt.len()) by {
            reveal(same_unit_value);
        }
        lemma_mixed_box(f1, f0, x1, z);
        assert(x0.pt[0] == z.pt[0]);
        lemma_point_row(f0, x0);
        lemma_point_row(f0, z);
        lemma_unit_offset(f0, x0.m, x0.args, x0.pt);
        assert(eval_linear(x0.args, x0.pt, place[0]) is Some) by {
            reveal(unit_fits);
        }
    }
    reveal(whole_cells);
}

/// The two facts are about one value, decoded alike.
proof fn lemma_unit_value(f1: UnitFact, f0: UnitFact)
    requires
        unit_form(f1) && unit_form(f0) && f1.c == f0.c && same_unit_value(f1.a, f0.a),
    ensures
        same_value(f1.a, f0.a, unit_elements()),
{
    reveal(unit_named);
    reveal(unit_cell);
    reveal(same_unit_value);
    lemma_of_element(f1.a->Stores_target.element.linear, unit_elements());
    lemma_of_element(f1.a->Stores_view.lane, unit_elements());
    reveal(same_value);
}

/// **An exit fact about a value in a unit states all of it**: each element that an entry fact asks
/// of a unit that the exit fact speaks of, at the same bytes, under the exit fact's own name.
pub proof fn lemma_unit_states(f1: UnitFact, f0: UnitFact)
    requires
        unit_form(f1) && unit_form(f0) && f1.c == f0.c && same_unit_value(f1.a, f0.a),
    ensures
        states_cells(f1.a, f0.a, f0.c),
{
    let (c, els, place) = (f0.c, unit_elements(), seq![place_in_unit(f0)]);
    lemma_unit_laid_out(f1);
    assert(place_in_unit(f1) == place_in_unit(f0)) by {
        reveal(same_unit_value);
    }
    lemma_unit_value(f1, f0);
    lemma_unit_whole(f1, f0);
    lemma_states_cells(f1.a, f0.a, c, els, place);
}

} // verus!
