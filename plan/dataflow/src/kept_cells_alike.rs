//! **A page's exit fact states whole cells** (`kept_cells::states_cells`): where a page's exit fact
//! finds a cell that an entry fact finds too, it states each element that the entry fact asks, at
//! the same bytes, under the same name. From `same_cells`, which `kept_stated` compares, and
//! `page_form` of both.
//!
//! Two things more are asked (`kept_cells_kind::reads_page`). The element and the lane are read off
//! the element's coordinate alone (`element_alone`): one that moved with the batched request or the
//! position would be another element in the writer's record. And the cells of the store lie apart
//! (`cells_apart`), so a byte says its cell.
#[cfg(verus_keep_ghost)]
use crate::kept_cells::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_page::*;
#[cfg(verus_keep_ghost)]
use crate::kept_covers::*;
#[cfg(verus_keep_ghost)]
use crate::kept_named::*;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::same_cells;
#[cfg(verus_keep_ghost)]
use crate::kv_terms::*;
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_value_layout::{lemma_cached_positions_order, value_fits_page};
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{
    cache_kept, lemma_paged_box, lemma_paged_cell, lemma_paged_offset, cached_position_bytes,
    PagedCacheLayout,
};
#[cfg(verus_keep_ghost)]
use crate::values_kv::lemma_box5;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Terms of the element
/// `l` is made of coordinates that say the element.
#[verifier::opaque]
pub open spec fn element_terms(l: Linear, els: Elements) -> bool {
    l.stride_terms.len() == 0 && forall|t: int|
        0 <= t < l.terms.len() ==> ((#[trigger] l.terms[t]).1 matches Var::Dim(d) && els(
            d.0 as int,
        ))
}

/// Its sum is one at two points with the same element.
proof fn lemma_element_sum(
    l: Linear,
    els: Elements,
    args: (Args, Args),
    p1: Point,
    z: Point,
    n: nat,
)
    requires
        element_terms(l, els),
        p1.len() == z.len() && n <= l.terms.len(),
    ensures
        sum_terms(args.0, p1, l.terms, n) == sum_terms(args.1, mixed(p1, z, els), l.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_element_sum(l, els, args, p1, z, (n - 1) as nat);
        reveal(element_terms);
        assert(l.terms[n - 1].1 is Dim);
    }
}

/// So it reads the element only.
pub proof fn lemma_of_element(l: Linear, els: Elements)
    requires
        element_terms(l, els),
    ensures
        of_element(l, els),
{
    assert forall|args1: Args, args0: Args, p1: Point, z: Point|
        p1.len() == z.len() implies #[trigger] eval_linear(args1, p1, l) == #[trigger] eval_linear(
        args0,
        mixed(p1, z, els),
        l,
    ) by {
        lemma_element_sum(l, els, (args1, args0), p1, z, l.terms.len());
        reveal(element_terms);
        reveal_with_fuel(sum_strides, 1);
    }
    reveal(of_element);
}

// ---------------------------------------------------------------- The cells of a paged store
/// The coordinate of a page fact's element.
// verus-lint: allow(no-new-open-spec): one number
pub open spec fn page_elements() -> Elements {
    |i: int| i == 1
}

/// Where an element lies in its cell.
// verus-lint: allow(no-new-open-spec): one term
pub open spec fn element_place(c: PagedCacheLayout) -> Linear {
    Linear {
        constant: 0,
        terms: seq![(c.layout.cell_type.width as int, Var::Dim(DimId(1)))],
        stride_terms: seq![],
    }
}

/// The cells of the store lie apart: a row's elements fit it, and the rows of a page fit the page
/// (`paged_value_layout::value_fits_page`).
#[verifier::opaque]
pub open spec fn cells_apart(c: PagedCacheLayout) -> bool {
    value_fits_page(c.layout.page_bytes, cache_kept(c))
}

/// The fact's element and lane are read off the element's coordinate alone.
#[verifier::opaque]
pub open spec fn element_alone(a: MemAssert) -> bool {
    a matches MemAssert::Stores { view, target } && element_terms(
        target.element.linear,
        page_elements(),
    ) && element_terms(view.lane, page_elements())
}

/// A place in two cells: they are one.
pub(crate) proof fn lemma_one_cell(c: PagedCacheLayout, u: int, v: int, at: int)
    requires
        cells_apart(c) && 0 < c.layout.elements_per_row,
        cell_start(c, u) <= at < cell_start(c, u) + c.layout.elements_per_row
            * c.layout.cell_type.width,
        cell_start(c, v) <= at < cell_start(c, v) + c.layout.elements_per_row
            * c.layout.cell_type.width,
    ensures
        u == v,
{
    reveal(cells_apart);
    let (p, q) = (
        (u / c.rows_per_page, u % c.rows_per_page),
        (v / c.rows_per_page, v % c.rows_per_page),
    );
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(u, c.rows_per_page);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(v, c.rows_per_page);
    vstd::arithmetic::div_mod::lemma_mod_bound(u, c.rows_per_page);
    vstd::arithmetic::div_mod::lemma_mod_bound(v, c.rows_per_page);
    if p.0 < q.0 || (p.0 == q.0 && p.1 < q.1) {
        lemma_cached_positions_order(c.layout.page_bytes, cache_kept(c), p, q);
    } else if q.0 < p.0 || q.1 < p.1 {
        lemma_cached_positions_order(c.layout.page_bytes, cache_kept(c), q, p);
    }
}

// ---------------------------------------------------------------- One point
/// Where the one cell of a page fact lies, by its request's row of the block table.
pub(crate) proof fn lemma_offset(f: PageFact, m: Mem, args: Args, pt: Point)
    requires
        page_form(f) && pt.len() == 5,
    ensures
        f.a is Stores && f.a->Stores_view.cells.len() == 1 && f.a->Stores_view.cells[0].dtype
            == f.c.layout.cell_type && f.a->Stores_view.cells[0].buffer == f.c.layout.pool,
        eval_affine(m, args, pt, f.a->Stores_view.cells[0].offset) == match page_of(
            m,
            args,
            f.k,
            pt[2],
            pt[3],
        ) {
            Some(q) => Some(
                f.c.base + f.c.layout.row_bytes * pt[4] + f.c.layout.cell_type.width * pt[1]
                    + f.c.layout.page_bytes * q,
            ),
            None => None,
        },
{
    let view = f.a->Stores_view;
    lemma_paged_offset(m, args, f.a, f.c, pt);
    assert(f.a is Stores && view.cells[0].offset.words[0].1 == page_word(f.k)) by {
        lemma_paged_box(f.a, f.c);
        lemma_paged_cell(f.a, f.c);
        lemma_fact_cached_positions(f);
    }
    lemma_point_page(m, args, f.k, pt);
}

/// A point that finds cell `v` lies in it.
proof fn lemma_lies_in(f: PageFact, x: CellPoint, v: int) -> (at: int)
    requires
        page_form(f) && cells_apart(f.c),
        finds(f.a, f.c, x, v),
    ensures
        f.a is Stores && point_ok(x.m, x.args, f.a->Stores_view, x.pt),
        eval_affine(x.m, x.args, x.pt, f.a->Stores_view.cells[0].offset) == Some(at),
        cell_start(f.c, v) <= at < cell_start(f.c, v) + f.c.layout.elements_per_row
            * f.c.layout.cell_type.width,
{
    let (view, c) = (f.a->Stores_view, f.c);
    reveal(finds);
    let cell = view.cells[0];
    let at = eval_affine(x.m, x.args, x.pt, cell.offset)->Some_0;
    let lo = addr_plus(x.args.base[c.layout.pool], at);
    assert(cell_bytes(x.m, x.args, x.pt, cell).contains(lo));
    assert(cached_position_bytes(x.args, c, v).contains(lo));
    assert(0 < c.layout.elements_per_row * c.layout.cell_type.width) by {
        assert(0 < c.layout.elements_per_row) by {
            reveal(page_exact);
        }
        assert(0 < c.layout.cell_type.width) by {
            reveal(cells_apart);
        }
        vstd::arithmetic::mul::lemma_mul_strictly_positive(
            c.layout.elements_per_row,
            c.layout.cell_type.width as int,
        );
    }
    at
}

/// The element of a point is one of a row's.
proof fn lemma_element_in(f: PageFact, args: Args, pt: Point)
    requires
        page_form(f) && f.a is Stores,
        in_box(args, pt, f.a->Stores_view.rank, f.a->Stores_view.bounds),
    ensures
        pt.len() == 5 && 0 <= pt[1] < f.c.layout.elements_per_row,
{
    lemma_paged_box(f.a, f.c);
    lemma_box5(args, pt, f.a->Stores_view.bounds);
    lemma_lin0(args, pt, f.c.layout.elements_per_row);
}

/// What a point that finds cell `v` is: row `pt[4]` of the page in its request's row of the block
/// table, and its bytes lie at the cell's start and the element's place.
pub(crate) proof fn lemma_found_at(f: PageFact, x: CellPoint, v: int)
    requires
        page_form(f) && f.c.rows_per_page == f.k.rows && cells_apart(f.c),
        finds(f.a, f.c, x, v),
    ensures
        x.pt.len() == 5 && page_of(x.m, x.args, f.k, x.pt[2], x.pt[3]) is Some && 0 <= x.pt[1]
            < f.c.layout.elements_per_row,
        eval_affine(x.m, x.args, x.pt, f.a->Stores_view.cells[0].offset) == Some(
            cell_start(f.c, v) + f.c.layout.cell_type.width * x.pt[1],
        ),
{
    let (c, pt, w) = (f.c, x.pt, f.c.layout.cell_type.width as int);
    let at = lemma_lies_in(f, x, v);
    lemma_element_in(f, x.args, pt);
    lemma_offset(f, x.m, x.args, pt);
    let g = page_of(x.m, x.args, f.k, pt[2], pt[3])->Some_0;
    let u = c.rows_per_page * g + pt[4];
    assert(u / c.rows_per_page == g && u % c.rows_per_page == pt[4]) by {
        lemma_fact_point(f, x);
        vstd::arithmetic::mul::lemma_mul_is_commutative(c.rows_per_page, g);
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(u, c.rows_per_page, g, pt[4]);
    }
    assert(at == cell_start(c, u) + w * pt[1]);
    assert(0 <= w * pt[1] && w * pt[1] < c.layout.elements_per_row * w) by {
        assert(0 < w) by {
            reveal(cells_apart);
        }
        coral_math::index::lemma_table_entry(w, pt[1], 0, c.layout.elements_per_row);
        vstd::arithmetic::mul::lemma_mul_is_commutative(w, c.layout.elements_per_row);
    }
    assert(u == v) by {
        assert(0 < c.layout.elements_per_row);
        lemma_one_cell(c, u, v, at);
    }
}

/// A bound of the box has one value at every point.
proof fn lemma_bound_elsewhere(f: PageFact, args: Args, pt: Point, q: Point, i: int)
    requires
        page_form(f) && 0 <= i < f.a->Stores_view.bounds.len(),
    ensures
        eval_linear(args, pt, f.a->Stores_view.bounds[i]) == eval_linear(
            args,
            q,
            f.a->Stores_view.bounds[i],
        ),
{
    let (b, g) = (f.a->Stores_view.bounds[i], len_of(f.n));
    assert(i != 2 ==> b.terms.len() == 0 && b.stride_terms.len() == 0) by {
        reveal(counts_cached_positions);
        reveal(bounds_plain);
    }
    if i == 2 {
        assert(b == Linear {
            constant: 0,
            terms: seq![(1int, Var::Param(ParamId(g.reqs as nat)))],
            stride_terms: seq![],
        }) by {
            reveal(counts_cached_positions);
            reveal(bounds_plain);
        }
        lemma_param_bound(args, pt, g.reqs);
        lemma_param_bound(args, q, g.reqs);
    }
}

/// Another element of the same cell is in the fact's box.
proof fn lemma_box_elsewhere(f: PageFact, args: Args, pt: Point, e: int)
    requires
        page_form(f) && f.a is Stores && 0 <= e < f.c.layout.elements_per_row,
        in_box(args, pt, f.a->Stores_view.rank, f.a->Stores_view.bounds),
    ensures
        in_box(args, pt.update(1, e), f.a->Stores_view.rank, f.a->Stores_view.bounds),
{
    let (bs, q) = (f.a->Stores_view.bounds, pt.update(1, e));
    assert(eval_linear(args, q, bs[1]) == Some(f.c.layout.elements_per_row)) by {
        lemma_paged_box(f.a, f.c);
        lemma_lin0(args, q, f.c.layout.elements_per_row);
    }
    assert forall|i: int|
        #![trigger eval_linear(args, q, bs[i])]
        0 <= i < bs.len() implies match eval_linear(args, q, bs[i]) {
        Some(b) => 0 <= q[i] < b,
        None => false,
    } by {
        lemma_bound_elsewhere(f, args, pt, q, i);
        assert(eval_linear(args, pt, bs[i]) is Some);
    }
}

/// Where an exit fact's guards hold, the length of the point's request is there.
proof fn lemma_count_there(f: PageFact, m: Mem, args: Args, pt: Point)
    requires
        counts_cached_positions(f.a, f.n) && f.n is All && pt.len() == 5,
        guards_hold(m, args, pt, f.a->Stores_view.guards),
    ensures
        upto(m, args, f.n, pt[2]) is Some,
{
    let (gs, g, r) = (f.a->Stores_view.guards, f.n->All_0, request_page_point(pt[2], 0));
    assert(gs.contains(count_guard(f.n)) && g.row == 2) by {
        reveal(counts_cached_positions);
    }
    let i = choose|i: int| 0 <= i < gs.len() && gs[i] == count_guard(f.n);
    assert(eval_affine(m, args, pt, gs[i]) is Some);
    lemma_length_there(m, args, pt, g);
    lemma_lin1(args, pt, g.at as int, (1, 2));
    lemma_lin1(args, r, g.at as int, (1, 2));
}

/// The count of an exit fact does not read the element.
proof fn lemma_count_elsewhere(f: PageFact, m: Mem, args: Args, pt: Point, e: int)
    requires
        counts_cached_positions(f.a, f.n) && f.n is All && pt.len() == 5,
        guards_hold(m, args, pt, f.a->Stores_view.guards),
    ensures
        eval_affine(m, args, pt.update(1, e), count_guard(f.n)) == eval_affine(
            m,
            args,
            pt,
            count_guard(f.n),
        ),
{
    lemma_count_there(f, m, args, pt);
    assert(len_of(f.n).row == 2 && len_of(f.n).pos == 0) by {
        reveal(counts_cached_positions);
    }
    lemma_count_guard(m, args, f.n, pt);
    lemma_count_guard(m, args, f.n, pt.update(1, e));
}

/// So the exit fact's guards hold there too.
proof fn lemma_guards_elsewhere(f: PageFact, m: Mem, args: Args, pt: Point, e: int)
    requires
        page_form(f) && f.n is All && pt.len() == 5,
        guards_hold(m, args, pt, f.a->Stores_view.guards),
    ensures
        guards_hold(m, args, pt.update(1, e), f.a->Stores_view.guards),
{
    let (gs, q) = (f.a->Stores_view.guards, pt.update(1, e));
    lemma_count_elsewhere(f, m, args, pt, e);
    lemma_page_guard_at(m, args, pt, f.k, f.first, 1);
    lemma_page_guard_at(m, args, q, f.k, f.first, 1);
    lemma_page_guard_at(m, args, pt, f.k, f.first, -1);
    lemma_page_guard_at(m, args, q, f.k, f.first, -1);
    assert forall|i: int| 0 <= i < gs.len() implies #[trigger] eval_affine(m, args, q, gs[i])
        == eval_affine(m, args, pt, gs[i]) by {
        reveal(page_exact);
    }
}

// ---------------------------------------------------------------- The two facts
/// A page fact is laid out by cells.
proof fn lemma_page_laid_out(f: PageFact)
    requires
        page_form(f) && f.c.rows_per_page == f.k.rows && cells_apart(f.c),
    ensures
        laid_out(f.a, f.c, page_elements(), seq![element_place(f.c)]),
{
    let (els, place) = (page_elements(), seq![element_place(f.c)]);
    lemma_paged_box(f.a, f.c);
    lemma_paged_offset(arbitrary(), arbitrary(), f.a, f.c, request_page_point(0, 0));
    assert(of_element(place[0], els)) by {
        assert(element_terms(place[0], els)) by {
            reveal(element_terms);
        }
        lemma_of_element(place[0], els);
    }
    assert forall|x: CellPoint, v: int, k: int|
        #![trigger finds(f.a, f.c, x, v), place[k]]
        finds(f.a, f.c, x, v) && 0 <= k < place.len() implies (eval_linear(
        x.args,
        x.pt,
        place[k],
    ) matches Some(at) && eval_affine(x.m, x.args, x.pt, f.a->Stores_view.cells[k].offset) == Some(
        cell_start(f.c, v) + at,
    )) by {
        lemma_found_at(f, x, v);
        lemma_lin1(x.args, x.pt, 0, (f.c.layout.cell_type.width as int, 1));
    }
    reveal(laid_out);
}

/// Another element of the point's cell lies as far from it as the elements are apart.
proof fn lemma_offset_elsewhere(f: PageFact, z: CellPoint, e: int)
    requires
        page_form(f) && z.pt.len() == 5,
        eval_affine(z.m, z.args, z.pt, f.a->Stores_view.cells[0].offset) is Some,
    ensures
        eval_affine(z.m, z.args, z.pt.update(1, e), f.a->Stores_view.cells[0].offset) == Some(
            eval_affine(z.m, z.args, z.pt, f.a->Stores_view.cells[0].offset)->Some_0
                - f.c.layout.cell_type.width * z.pt[1] + f.c.layout.cell_type.width * e,
        ),
{
    lemma_offset(f, z.m, z.args, z.pt);
    lemma_offset(f, z.m, z.args, z.pt.update(1, e));
}

/// Where another element of the cell that a point finds lies.
proof fn lemma_place_elsewhere(f: PageFact, z: CellPoint, v: int, e: int)
    requires
        page_form(f) && f.c.rows_per_page == f.k.rows && cells_apart(f.c),
        finds(f.a, f.c, z, v),
    ensures
        z.pt.len() == 5,
        eval_affine(z.m, z.args, z.pt.update(1, e), f.a->Stores_view.cells[0].offset) == Some(
            cell_start(f.c, v) + f.c.layout.cell_type.width * e,
        ),
{
    lemma_found_at(f, z, v);
    lemma_offset_elsewhere(f, z, e);
}

/// An exit fact that finds a cell has a point at each element of it, under the same key.
pub(crate) proof fn lemma_point_elsewhere(f: PageFact, z: CellPoint, v: int, e: int)
    requires
        page_form(f) && f.n is All && f.c.rows_per_page == f.k.rows && cells_apart(f.c),
        finds(f.a, f.c, z, v) && 0 <= e < f.c.layout.elements_per_row,
    ensures
        ({
            let (x, view) = (CellPoint { pt: z.pt.update(1, e), ..z }, f.a->Stores_view);
            &&& z.pt.len() == 5 && in_box(x.args, x.pt, view.rank, view.bounds) && guards_hold(
                x.m,
                x.args,
                x.pt,
                view.guards,
            ) && key_at(f.a, x) == key_at(f.a, z)
            &&& eval_affine(x.m, x.args, x.pt, view.cells[0].offset) == Some(
                cell_start(f.c, v) + f.c.layout.cell_type.width * e,
            )
        }),
{
    let (q, view) = (z.pt.update(1, e), f.a->Stores_view);
    lemma_place_elsewhere(f, z, v, e);
    assert(in_box(z.args, q, view.rank, view.bounds)) by {
        let at = lemma_lies_in(f, z, v);
        lemma_box_elsewhere(f, z.args, z.pt, e);
    }
    assert(guards_hold(z.m, z.args, q, view.guards)) by {
        let at = lemma_lies_in(f, z, v);
        lemma_guards_elsewhere(f, z.m, z.args, z.pt, e);
    }
    lemma_point_key(f.a, positions_covered(f.n), z);
    lemma_point_key(f.a, positions_covered(f.n), CellPoint { pt: q, ..z });
}

/// Any element that the entry fact asks of a cell is at a point of the exit fact that finds the
/// cell.
proof fn lemma_page_whole(f1: PageFact, f0: PageFact)
    requires
        page_form(f1) && page_form(f0) && f1.c == f0.c && f0.n is All,
        f1.c.rows_per_page == f1.k.rows && f0.c.rows_per_page == f0.k.rows && cells_apart(f0.c),
    ensures
        whole_cells(f1.a, f0.a, f0.c, page_elements(), seq![element_place(f0.c)]),
{
    let (c, els, place, w) = (
        f0.c,
        page_elements(),
        seq![element_place(f0.c)],
        f0.c.layout.cell_type.width as int,
    );
    assert(f1.a is Stores && f0.a is Stores) by {
        lemma_paged_box(f1.a, c);
        lemma_paged_box(f0.a, c);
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
        let e = x1.pt[1];
        lemma_found_at(f1, x1, v);
        lemma_point_elsewhere(f0, z, v, e);
        assert(mixed(x1.pt, z.pt, els) =~= z.pt.update(1, e));
        lemma_lin1(z.args, z.pt.update(1, e), 0, (w, 1));
    }
    reveal(whole_cells);
}

/// The two facts are about one value, decoded alike.
proof fn lemma_page_value(f1: PageFact, f0: PageFact)
    requires
        page_form(f1) && same_cells(f1.a, f0.a) && element_alone(f1.a),
    ensures
        same_value(f1.a, f0.a, page_elements()),
{
    reveal(element_alone);
    assert(f1.a->Stores_target.element.words.len() == 0) by {
        reveal(fact_found);
    }
    lemma_of_element(f1.a->Stores_target.element.linear, page_elements());
    lemma_of_element(f1.a->Stores_view.lane, page_elements());
    reveal(same_value);
}

/// **A page's exit fact states whole cells**: each element that an entry fact asks of a cell that
/// the exit fact speaks of, at the same bytes, under the exit fact's own name.
pub proof fn lemma_page_states(f1: PageFact, f0: PageFact)
    requires
        page_form(f1) && page_form(f0) && f1.c == f0.c && f0.n is All,
        same_cells(f1.a, f0.a) && element_alone(f1.a) && cells_apart(f0.c),
    ensures
        states_cells(f1.a, f0.a, f0.c),
{
    let (c, els, place) = (f0.c, page_elements(), seq![element_place(f0.c)]);
    lemma_paged_box(f1.a, c);
    lemma_paged_box(f0.a, c);
    lemma_fact_cached_positions(f1);
    lemma_fact_cached_positions(f0);
    lemma_page_laid_out(f1);
    lemma_page_value(f1, f0);
    lemma_page_whole(f1, f0);
    lemma_states_cells(f1.a, f0.a, c, els, place);
}

} // verus!
