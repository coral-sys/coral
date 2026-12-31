//! **A copy reads a state by the numbers of its record**: the entry fact of a plan that copies a
//! unit of a store of states off the card, against the same state's facts in the plans that serve.
//! The twin of `page_copies`, for a value in a unit of its own.
//!
//! The states are kept by every plan (`kept_states`): each plan that serves finds a request's unit
//! by the word of its row in the batch. A plan that copies has no such table. A parameter of its
//! record says which unit of the buffer it is, another at which step of the request the state
//! stands (`CopyAt`), and the fact speaks of that unit and of no other. So it needs no store of its
//! own: the units are the same, their keys are the same, and an earlier record of any plan left
//! them (`lemma_device_state_kept`).
//!
//! What the check compares: the fact is the state's own entry fact with one row, no guard, and the
//! parameter in the place of the row's word (`device_state_form`). Its other coordinates, its
//! element, its lane and its format are that fact's, term for term.
//!
//! That the unit of the record holds that step is not said here: the session says it of each record
//! (coral-runtime-execution, `session/copied_values_sourced.rs`).
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::restored_unit::{restores_unit, by_number, device_unit_cells};
#[cfg(verus_keep_ghost)]
use crate::kept_cells::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_alike::*;
#[cfg(verus_keep_ghost)]
use crate::kept_cells_page::number;
use crate::page_copies::{by_param_x, param_of, placed_by_param_x, CopyAt};
#[cfg(verus_keep_ghost)]
use crate::page_copies::{
    by_param, int_at, lemma_device_unit_cell, lemma_sum_step, device_unit_list, device_unit_pair,
    device_unit_place, numbers_there, param, placed_by_param, sum_of,
};
#[cfg(verus_keep_ghost)]
use crate::kept_state::state_kept;
use crate::kept_stated::check_same_buffers;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{leaves, same_buffer, same_buffers};
#[cfg(verus_keep_ghost)]
use crate::kept_states::{plan_copies, plan_words, read_kept};
use crate::kept_states::StateRead;
#[cfg(verus_keep_ghost)]
use crate::kept_unit::*;
#[cfg(verus_keep_ghost)]
use crate::kept_unit_kind::*;
#[cfg(verus_keep_ghost)]
use crate::kv_terms::{lemma_aff_w0, lemma_lin0};
use crate::kept_cache_writes::PagedCacheLayoutData;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{cached_position_bytes, PagedCacheLayout};
#[cfg(verus_keep_ghost)]
use crate::values_kv::lemma_view_parts;
use crate::values_kv_x::{constant_data, linear_data};
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_graph_ir::steps::*;
use coral_plan_ir::terms::{affine_eq, linear_eq};
use coral_plan_units::bindings::node_eq;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::is_param;
use coral_plan_units::key_forms::check_is_param;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Refused: a fact of one row that names its request by a parameter is no whole state that a plan
/// that serves reads (`values` = the entry fact's index).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_COPY_STATE: &'static str =
    "an entry fact of one row that finds its place by the record's parameters is not one whole recurrent state that another plan reads";

// ---------------------------------------------------------------- The form
/// The fact is about a state that a copy reads: it names its row and its place by parameters, and
/// has one row. (With more it is about a page: `page_copies::page_by_params`.)
#[verifier::opaque]
pub open spec fn state_by_params(a: AssertData) -> bool {
    by_param(a) && placed_by_param(a) && (a matches AssertData::Stores { view, .. }
        && view.bounds@.len() > 0 && view.bounds@[0].constant == 1)
}

/// **The fact reads one unit of `c`, whole**: the unit that parameter `k.device_unit` says, under
/// the request's number in the batch (`k.row`) and the position `k.first`; and it is the value of
/// the state's fact `e`, with the same coordinates but for the row, the same element, lane and
/// format.
#[verifier::opaque]
pub open spec fn device_state_form(
    a: MemAssert,
    e: MemAssert,
    c: PagedCacheLayout,
    k: CopyAt,
) -> bool {
    match (a, e) {
        (MemAssert::Stores { view: v, target: t }, MemAssert::Stores { view: w, target: s }) => {
            &&& 0 < v.rank && v.rank == w.rank && v.bounds.len() == v.rank && v.bounds[0] == number(
                1,
            ) && v.guards.len() == 0
            &&& forall|i: int| 1 <= i < v.rank ==> #[trigger] v.bounds[i] == w.bounds[i]
            &&& v.cells.len() == 1 && w.cells.len() == 1 && v.cells[0].buffer == c.layout.pool
                && v.cells[0].dtype == c.layout.cell_type && v.cells[0].offset.words.len() == 0
            &&& v.cells[0].offset.linear == with_unit(w.cells[0].offset.linear, c, k)
            &&& t.group.linear == sum_of(0, seq![(1int, param(k.row))]) && t.group.words.len() == 0
            &&& t.index.linear == sum_of(
                0,
                seq![(1int, param(k.first)), (1int, Var::Dim(DimId(0)))],
            ) && t.index.words.len() == 0
            &&& t.node == s.node && t.element == s.element && v.codec == w.codec && v.lane == w.lane
        },
        _ => false,
    }
}

/// The place `l` in a unit, in the unit that the record's number says.
// verus-lint: allow(no-new-open-spec): one term more
pub open spec fn with_unit(l: Linear, c: PagedCacheLayout, k: CopyAt) -> Linear {
    Linear {
        constant: l.constant,
        terms: l.terms.push((c.layout.page_bytes, param(k.device_unit))),
        stride_terms: l.stride_terms,
    }
}

/// **What the plans say of a state that a copy reads**: the state's kind (`unit_kind`), but that
/// this record finds it by its numbers.
// verus-lint: allow(no-new-open-spec): the state's kind with two fields of its own
pub open spec fn device_state_kind(f: UnitFacts, k: CopyAt) -> KeptKind {
    KeptKind {
        starts: device_unit_place(f.entry.c, k),
        reads: device_unit_list(f.entry.c, k),
        ..unit_kind(f)
    }
}

// ---------------------------------------------------------------- One point
/// A sum has the value of its first terms, whatever stands after them.
pub(crate) proof fn lemma_sum_front(
    args: Args,
    pt: Point,
    ts: Seq<(int, Var)>,
    x: (int, Var),
    n: nat,
)
    requires
        n <= ts.len(),
    ensures
        sum_terms(args, pt, ts.push(x), n) == sum_terms(args, pt, ts, n),
    decreases n,
{
    if n > 0 {
        lemma_sum_front(args, pt, ts, x, (n - 1) as nat);
        assert(ts.push(x)[n - 1] == ts[n - 1]);
    }
}

/// What the form of the state's fact says of its one cell.
proof fn lemma_state_cell(f: UnitFact)
    requires
        unit_form(f),
    ensures
        f.a is Stores && f.c.rows_per_page == 1 && 0 < f.c.layout.elements_per_row && 0
            < f.c.layout.cell_type.width && cells_apart(f.c),
        element_terms(f.a->Stores_view.cells[0].offset.linear, unit_elements()) && element_terms(
            place_in_unit(f),
            unit_elements(),
        ),
        f.a->Stores_view.cells[0].offset.linear.constant == f.c.base,
{
    lemma_unit_cell_is(f);
    reveal(unit_cell);
    reveal(element_terms);
}

/// Where the fact's cell lies: at the start of the record's unit, and as far into it as the element
/// says.
proof fn lemma_device_state_offset(a: MemAssert, f: UnitFact, k: CopyAt, x: CellPoint)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f),
        x.args.ints.contains_key(ParamId(k.device_unit as nat)),
    ensures
        eval_affine(x.m, x.args, x.pt, a->Stores_view.cells[0].offset) == match eval_linear(
            x.args,
            x.pt,
            place_in_unit(f),
        ) {
            Some(at) => Some(cell_start(f.c, int_at(x.args, k.device_unit)) + at),
            None => None,
        },
{
    lemma_state_cell(f);
    reveal(device_state_form);
    let (c, g) = (f.c, int_at(x.args, k.device_unit));
    let (o, l, p) = (
        a->Stores_view.cells[0].offset,
        f.a->Stores_view.cells[0].offset.linear,
        place_in_unit(f),
    );
    let n = l.terms.len();
    assert(l.stride_terms.len() == 0) by {
        reveal(element_terms);
    }
    lemma_sum_front(x.args, x.pt, l.terms, (c.layout.page_bytes, param(k.device_unit)), n);
    assert(o.linear.terms[n as int] == (c.layout.page_bytes, param(k.device_unit)) && var_val(
        x.args,
        x.pt,
        param(k.device_unit),
    ) == Some(g));
    assert(sum_strides(x.args, x.pt, l.stride_terms, 0) == Some(0int));
    if sum_terms(x.args, x.pt, l.terms, n) is Some {
        lemma_sum_step(
            x.args,
            x.pt,
            o.linear.terms,
            n + 1,
            sum_terms(x.args, x.pt, l.terms, n)->Some_0,
            g,
        );
    }
    assert(o.words =~= seq![]);
    lemma_aff_w0(x.m, x.args, x.pt, o.linear);
    lemma_device_unit_cell(c, g, 0);
    assert(c.rows_per_page * g + 0 == g);
    vstd::arithmetic::mul::lemma_mul_basics(c.layout.row_bytes);
}

/// Without the record's number the place has no value.
proof fn lemma_device_state_number(a: MemAssert, f: UnitFact, k: CopyAt, x: CellPoint)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f),
        eval_affine(x.m, x.args, x.pt, a->Stores_view.cells[0].offset) is Some,
    ensures
        x.args.ints.contains_key(ParamId(k.device_unit as nat)),
{
    reveal(device_state_form);
    let (o, l) = (a->Stores_view.cells[0].offset, f.a->Stores_view.cells[0].offset.linear);
    let n = o.linear.terms.len();
    assert(o.linear.terms[n - 1] == (f.c.layout.page_bytes, param(k.device_unit)) && n
        == l.terms.len() + 1);
    assert(sum_terms(x.args, x.pt, o.linear.terms, n) is Some);
    assert(var_val(x.args, x.pt, param(k.device_unit)) is Some);
}

/// The key of a point: the request's number in the batch, and the position that the record says.
proof fn lemma_device_state_key(a: MemAssert, f: UnitFact, k: CopyAt, x: CellPoint)
    requires
        device_state_form(a, f.a, f.c, k) && numbers_there(x.args, f.c, k) && 0 < x.pt.len()
            && x.pt[0] == 0,
    ensures
        key_at(a, x) == Some(device_unit_pair(x.args, f.c, k, 0).1),
{
    reveal(device_state_form);
    reveal(numbers_there);
    let (g, i) = (a->Stores_target.group, a->Stores_target.index);
    assert(sum_terms(x.args, x.pt, g.linear.terms, 0) == Some(0int) && sum_terms(
        x.args,
        x.pt,
        i.linear.terms,
        0,
    ) == Some(0int));
    lemma_sum_step(x.args, x.pt, g.linear.terms, 1, 0, int_at(x.args, k.row));
    lemma_sum_step(x.args, x.pt, i.linear.terms, 1, 0, int_at(x.args, k.first));
    lemma_sum_step(x.args, x.pt, i.linear.terms, 2, int_at(x.args, k.first), x.pt[0]);
    assert(sum_strides(x.args, x.pt, g.linear.stride_terms, 0) == Some(0int));
    assert(g.words =~= seq![] && i.words =~= seq![]);
    lemma_aff_w0(x.m, x.args, x.pt, g.linear);
    lemma_aff_w0(x.m, x.args, x.pt, i.linear);
}

/// The arguments of a record with `r + 1` batched requests, for the box of a state's fact.
pub(crate) closed spec fn with_rows(args: Args, f: UnitFact, r: int) -> Args {
    Args { ints: args.ints.insert(f.reqs, r + 1), ..args }
}

/// A point of the fact's box is one of the state's fact, in a record with one batched request; and
/// the box has row 0 alone.
pub(crate) proof fn lemma_device_state_box(
    a: MemAssert,
    f: UnitFact,
    k: CopyAt,
    args: Args,
    pt: Point,
)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f) && in_box(
            args,
            pt,
            a->Stores_view.rank,
            a->Stores_view.bounds,
        ),
    ensures
        pt.len() == a->Stores_view.rank && pt.len() == f.a->Stores_view.rank && 0 < pt.len()
            && pt[0] == 0,
        in_box(with_rows(args, f, 0), pt, f.a->Stores_view.rank, f.a->Stores_view.bounds),
{
    reveal(device_state_form);
    reveal(unit_box);
    let (b1, b0, to) = (a->Stores_view.bounds, f.a->Stores_view.bounds, with_rows(args, f, 0));
    lemma_lin0(args, pt, 1);
    assert(eval_linear(args, pt, b1[0]) == Some(1int));
    assert forall|i: int|
        #![trigger eval_linear(to, pt, b0[i])]
        0 <= i < pt.len() implies match eval_linear(to, pt, b0[i]) {
        Some(b) => 0 <= pt[i] < b,
        None => false,
    } by {
        assert(eval_linear(args, pt, b1[i]) is Some);
        if i == 0 {
            let l = b0[0];
            assert(l.terms.len() == 1 && l.terms[0] == (1int, Var::Param(f.reqs))
                && l.stride_terms.len() == 0 && l.constant == 0);
            assert(to.ints[f.reqs] == 1 && var_val(to, pt, l.terms[0].1) == Some(1int));
            assert(sum_terms(to, pt, l.terms, 0) == Some(0int));
            lemma_sum_step(to, pt, l.terms, 1, 0, 1);
            assert(sum_strides(to, pt, l.stride_terms, 0) == Some(0int));
            assert(eval_linear(to, pt, l) == Some(1int));
        } else {
            let n = b0[i].constant;
            assert(b1[i] == b0[i] && b0[i] == number(n));
            lemma_lin0(args, pt, n);
            lemma_lin0(to, pt, n);
        }
    }
}

/// The element's place reads no parameter: it lies inside the unit in every record.
proof fn lemma_device_state_inside(a: MemAssert, f: UnitFact, k: CopyAt, args: Args, pt: Point)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f) && in_box(
            args,
            pt,
            a->Stores_view.rank,
            a->Stores_view.bounds,
        ),
    ensures
        eval_linear(args, pt, place_in_unit(f)) matches Some(at) && 0 <= at && at
            + f.c.layout.cell_type.width <= f.c.layout.elements_per_row
            * f.c.layout.cell_type.width,
{
    let to = with_rows(args, f, 0);
    lemma_device_state_box(a, f, k, args, pt);
    lemma_element_inside(f, to, pt);
    lemma_state_cell(f);
    lemma_of_element(place_in_unit(f), unit_elements());
    assert(mixed(pt, pt, unit_elements()) =~= pt);
    reveal(of_element);
    assert(eval_linear(args, pt, place_in_unit(f)) == eval_linear(
        to,
        mixed(pt, pt, unit_elements()),
        place_in_unit(f),
    ));
}

/// **A point of the fact finds the record's unit.**
pub(crate) proof fn lemma_device_state_finds(a: MemAssert, f: UnitFact, k: CopyAt, x: CellPoint)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f) && numbers_there(x.args, f.c, k),
        in_box(x.args, x.pt, a->Stores_view.rank, a->Stores_view.bounds),
    ensures
        finds(a, f.c, x, int_at(x.args, k.device_unit)),
{
    let c = f.c;
    lemma_state_cell(f);
    lemma_device_state_inside(a, f, k, x.args, x.pt);
    assert(x.args.ints.contains_key(ParamId(k.device_unit as nat)) && 0 <= int_at(
        x.args,
        k.device_unit,
    ) && x.args.base.contains_key(c.layout.pool)) by {
        reveal(numbers_there);
    }
    lemma_device_state_offset(a, f, k, x);
    let v = int_at(x.args, k.device_unit);
    assert(a->Stores_view.cells.len() == 1 && a->Stores_view.cells[0].buffer == c.layout.pool
        && a->Stores_view.cells[0].dtype == c.layout.cell_type && a->Stores_view.guards.len() == 0
        && a is Stores) by {
        reveal(device_state_form);
    }
    let cell = a->Stores_view.cells[0];
    assert(cell_addr(x.m, x.args, x.pt, cell) is Some && cell_bytes(
        x.m,
        x.args,
        x.pt,
        cell,
    ).subset_of(cached_position_bytes(x.args, c, v)));
    reveal(finds);
}

/// Each point of the fact is of the record's unit.
proof fn lemma_device_state_within(a: MemAssert, f: UnitFact, k: CopyAt)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f),
    ensures
        speaks_within(a, f.c, device_unit_place(f.c, k), device_unit_list(f.c, k)),
{
    let (c, w, l) = (f.c, device_unit_place(f.c, k), device_unit_list(f.c, k));
    lemma_state_cell(f);
    assert(a is Stores && a->Stores_view.guards.len() == 0 && a->Stores_target.element
        == f.a->Stores_target.element) by {
        reveal(device_state_form);
    }
    let view = a->Stores_view;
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
        lemma_device_state_box(a, f, k, x.args, x.pt);
        lemma_element_there(f, x.m, x.args, x.pt);
        lemma_device_state_finds(a, f, k, x);
        lemma_device_state_key(a, f, k, x);
        let p = device_unit_pair(x.args, c, k, 0);
        assert(p.0 == int_at(x.args, k.device_unit));
        assert(finds(a, c, x, p.0) && l(x.m, x.args).contains((p.0, key_at(a, x)->Some_0)));
    }
    reveal(speaks_within);
}

/// The record's unit has a point of the fact, whichever record it is.
proof fn lemma_device_state_reached(
    a: MemAssert,
    f: UnitFact,
    k: CopyAt,
    m: Mem,
    args: Args,
    p: (int, ItemKey),
) -> (x: CellPoint)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f),
        device_unit_place(f.c, k)(m, args) && device_unit_list(f.c, k)(m, args).contains(p),
    ensures
        x.m == m && x.args == args && finds(a, f.c, x, p.0) && key_at(a, x) == Some(p.1),
{
    let c = f.c;
    let r = choose|r: int|
        0 <= r < c.rows_per_page && p == #[trigger] device_unit_pair(args, c, k, r);
    assert(c.rows_per_page == 1) by {
        lemma_state_cell(f);
    }
    assert(r == 0 && p.0 == int_at(args, k.device_unit));
    let x = CellPoint { m, args, pt: lemma_device_state_first(a, f, k, args) };
    lemma_device_state_finds(a, f, k, x);
    lemma_device_state_key(a, f, k, x);
    x
}

/// **The fact speaks of exactly the record's unit.**
pub proof fn lemma_device_state_speaks(a: MemAssert, f: UnitFact, k: CopyAt)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f),
    ensures
        speaks_of(a, f.c, device_unit_place(f.c, k), device_unit_list(f.c, k)),
{
    let (c, w, l) = (f.c, device_unit_place(f.c, k), device_unit_list(f.c, k));
    lemma_device_state_within(a, f, k);
    assert forall|m: Mem, args: Args, p: (int, ItemKey)|
        w(m, args) && #[trigger] l(m, args).contains(p) implies exists|x: CellPoint|
        x.m == m && x.args == args && #[trigger] finds(a, c, x, p.0) && key_at(a, x) == Some(
            p.1,
        ) by {
        let x = lemma_device_state_reached(a, f, k, m, args, p);
        assert(finds(a, c, x, p.0));
    }
    reveal(speaks_of);
}

/// The first element of the box.
pub(crate) proof fn lemma_device_state_first(
    a: MemAssert,
    f: UnitFact,
    k: CopyAt,
    args: Args,
) -> (pt: Point)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f),
    ensures
        in_box(args, pt, a->Stores_view.rank, a->Stores_view.bounds) && 0 < pt.len() && pt[0] == 0,
{
    reveal(device_state_form);
    reveal(unit_box);
    let view = a->Stores_view;
    let pt = Seq::new(view.rank, |i: int| 0int);
    assert forall|i: int|
        #![trigger eval_linear(args, pt, view.bounds[i])]
        0 <= i < view.rank implies match eval_linear(args, pt, view.bounds[i]) {
        Some(b) => 0 <= pt[i] < b,
        None => false,
    } by {
        let b = view.bounds[i];
        if i > 0 {
            assert(b == f.a->Stores_view.bounds[i]);
        }
        assert(b == number(b.constant) && 0 < b.constant);
        lemma_lin0(args, pt, b.constant);
    }
    pt
}

// ---------------------------------------------------------------- Against a state's exit fact
/// **A point that finds unit `v` lies in the record's unit, which is `v`**, at the element's place.
pub(crate) proof fn lemma_device_state_found(
    a: MemAssert,
    f: UnitFact,
    k: CopyAt,
    x: CellPoint,
    v: int,
)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f) && finds(a, f.c, x, v),
    ensures
        in_box(x.args, x.pt, a->Stores_view.rank, a->Stores_view.bounds),
        eval_linear(x.args, x.pt, place_in_unit(f)) matches Some(at) && eval_affine(
            x.m,
            x.args,
            x.pt,
            a->Stores_view.cells[0].offset,
        ) == Some(cell_start(f.c, v) + at),
        x.args.ints.contains_key(ParamId(k.device_unit as nat)) && int_at(x.args, k.device_unit)
            == v,
{
    let c = f.c;
    lemma_state_cell(f);
    let cell = a->Stores_view.cells[0];
    assert(in_box(x.args, x.pt, a->Stores_view.rank, a->Stores_view.bounds) && cell_addr(
        x.m,
        x.args,
        x.pt,
        cell,
    ) is Some && cell_bytes(x.m, x.args, x.pt, cell).subset_of(cached_position_bytes(x.args, c, v))
        && cell.buffer == c.layout.pool && cell.dtype == c.layout.cell_type) by {
        reveal(finds);
        reveal(device_state_form);
    }
    lemma_device_state_number(a, f, k, x);
    lemma_device_state_offset(a, f, k, x);
    lemma_device_state_inside(a, f, k, x.args, x.pt);
    let o = eval_affine(x.m, x.args, x.pt, cell.offset)->Some_0;
    let lo = addr_plus(x.args.base[c.layout.pool], o);
    assert(cell_bytes(x.m, x.args, x.pt, cell).contains(lo));
    assert(cached_position_bytes(x.args, c, v).contains(lo));
    lemma_one_cell(c, int_at(x.args, k.device_unit), v, o);
}

/// The two facts are laid out by the same units, are about one value, and the exit fact has every
/// element of a unit.
proof fn lemma_device_state_whole(a: MemAssert, f: UnitFact, k: CopyAt, g: UnitFact)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f),
        unit_form(g) && g.c == f.c && same_unit_value(f.a, g.a),
    ensures
        whole_cells(a, g.a, f.c, unit_elements(), seq![place_in_unit(g)]),
{
    let (c, els, place) = (f.c, unit_elements(), seq![place_in_unit(g)]);
    lemma_state_cell(g);
    assert(a is Stores) by {
        reveal(device_state_form);
    }
    assert forall|x1: CellPoint, z: CellPoint, v: int| #[trigger]
        finds(a, c, x1, v) && #[trigger] finds(g.a, c, z, v) implies {
        let (x0, v0) = (CellPoint { pt: mixed(x1.pt, z.pt, els), ..z }, g.a->Stores_view);
        &&& x1.pt.len() == z.pt.len() && in_box(x0.args, x0.pt, v0.rank, v0.bounds) && guards_hold(
            x0.m,
            x0.args,
            x0.pt,
            v0.guards,
        )
        &&& key_at(g.a, x0) == key_at(g.a, z)
        &&& forall|j: int|
            0 <= j < place.len() ==> (eval_linear(x0.args, x0.pt, #[trigger] place[j]) matches Some(
                at,
            ) && eval_affine(x0.m, x0.args, x0.pt, v0.cells[j].offset) == Some(
                cell_start(c, v) + at,
            ))
    } by {
        let x0 = CellPoint { pt: mixed(x1.pt, z.pt, els), ..z };
        lemma_device_state_found(a, f, k, x1, v);
        lemma_device_state_box(a, f, k, x1.args, x1.pt);
        lemma_found_unit(g, z, v);
        let one = CellPoint { args: with_rows(x1.args, f, 0), ..x1 };
        assert(x1.pt.len() == z.pt.len()) by {
            reveal(same_unit_value);
        }
        lemma_mixed_box(f, g, one, z);
        assert(x0.pt[0] == z.pt[0]);
        lemma_point_row(g, x0);
        lemma_point_row(g, z);
        lemma_unit_offset(g, x0.m, x0.args, x0.pt);
        lemma_element_inside(g, x0.args, x0.pt);
    }
    reveal(whole_cells);
}

/// The fact is laid out by the record's unit, as the state's facts are by theirs.
proof fn lemma_device_state_laid(a: MemAssert, f: UnitFact, k: CopyAt)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f),
    ensures
        laid_out(a, f.c, unit_elements(), seq![place_in_unit(f)]),
{
    let (c, els, place) = (f.c, unit_elements(), seq![place_in_unit(f)]);
    lemma_state_cell(f);
    lemma_of_element(place[0], els);
    assert(a is Stores && a->Stores_view.cells.len() == 1) by {
        reveal(device_state_form);
    }
    assert forall|x: CellPoint, v: int, j: int|
        #![trigger finds(a, c, x, v), place[j]]
        finds(a, c, x, v) && 0 <= j < place.len() implies (eval_linear(
        x.args,
        x.pt,
        place[j],
    ) matches Some(at) && eval_affine(x.m, x.args, x.pt, a->Stores_view.cells[j].offset) == Some(
        cell_start(c, v) + at,
    )) by {
        lemma_device_state_found(a, f, k, x, v);
    }
    reveal(laid_out);
}

/// **Each element that the fact asks of a unit, a state's exit fact that speaks of the unit
/// states**, at the same bytes and under its own name.
proof fn lemma_device_state_states(a: MemAssert, f: UnitFact, k: CopyAt, g: UnitFact)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f),
        unit_form(g) && g.c == f.c && same_unit_value(f.a, g.a),
    ensures
        states_cells(a, g.a, f.c),
{
    let (c, els, place) = (f.c, unit_elements(), seq![place_in_unit(g)]);
    lemma_state_cell(f);
    lemma_state_cell(g);
    lemma_unit_cell_is(g);
    assert(place_in_unit(f) == place_in_unit(g)) by {
        reveal(same_unit_value);
    }
    lemma_device_state_laid(a, f, k);
    assert(same_value(a, g.a, els)) by {
        reveal(unit_named);
        reveal(device_state_form);
        reveal(same_unit_value);
        lemma_of_element(g.a->Stores_target.element.linear, els);
        lemma_of_element(g.a->Stores_view.lane, els);
        reveal(same_value);
    }
    lemma_device_state_whole(a, f, k, g);
    lemma_states_cells(a, g.a, c, els, place);
}

// ---------------------------------------------------------------- Against a state that came back
/// The point has an element of the state's box, whatever its row.
#[verifier::opaque]
spec fn element_of(f: UnitFact, pt: Point) -> bool {
    let view = f.a->Stores_view;
    0 < view.rank && pt.len() == view.rank && forall|i: int|
        1 <= i < view.rank ==> 0 <= #[trigger] pt[i] < view.bounds[i].constant
}

/// Fact `a` asks for elements of the state that `f` reads, by the state's own place in a unit: a
/// plan that serves does, and so does one that copies the state off the card.
#[verifier::opaque]
spec fn asks_state(a: MemAssert, f: UnitFact) -> bool {
    &&& laid_out(a, f.c, unit_elements(), seq![place_in_unit(f)]) && same_value(
        a,
        f.a,
        unit_elements(),
    )
    &&& forall|x: CellPoint, v: int| #[trigger] finds(a, f.c, x, v) ==> element_of(f, x.pt)
}

/// A point of the state's box has one.
proof fn lemma_element_of(f: UnitFact, args: Args, pt: Point)
    requires
        unit_form(f) && in_box(args, pt, f.a->Stores_view.rank, f.a->Stores_view.bounds),
    ensures
        element_of(f, pt),
{
    reveal(unit_box);
    let view = f.a->Stores_view;
    assert forall|i: int| 1 <= i < view.rank implies 0 <= #[trigger] pt[i]
        < view.bounds[i].constant by {
        let b = view.bounds[i];
        assert(b == number(b.constant));
        lemma_lin0(args, pt, b.constant);
        assert(eval_linear(args, pt, view.bounds[i]) is Some);
    }
    reveal(element_of);
}

/// A state's fact is about its own value.
proof fn lemma_own_value(f: UnitFact)
    requires
        unit_form(f),
    ensures
        same_value(f.a, f.a, unit_elements()),
{
    reveal(unit_box);
    reveal(unit_named);
    lemma_of_element(f.a->Stores_target.element.linear, unit_elements());
    lemma_of_element(f.a->Stores_view.lane, unit_elements());
    reveal(same_value);
}

/// So is a fact that says the state by its record's numbers.
proof fn lemma_device_state_value(a: MemAssert, f: UnitFact, k: CopyAt)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f),
    ensures
        same_value(a, f.a, unit_elements()) && same_value(f.a, a, unit_elements()),
{
    lemma_own_value(f);
    lemma_unit_cell_is(f);
    reveal(device_state_form);
    reveal(same_value);
}

/// What a plan that serves asks.
proof fn lemma_state_asks(f: UnitFact)
    requires
        unit_form(f),
    ensures
        asks_state(f.a, f),
{
    lemma_unit_laid_out(f);
    lemma_own_value(f);
    assert forall|x: CellPoint, v: int| #[trigger] finds(f.a, f.c, x, v) implies element_of(
        f,
        x.pt,
    ) by {
        lemma_found_unit(f, x, v);
        lemma_element_of(f, x.args, x.pt);
    }
    reveal(asks_state);
}

/// What a plan that copies the state off the card asks.
proof fn lemma_device_state_asks(a: MemAssert, f: UnitFact, k: CopyAt)
    requires
        device_state_form(a, f.a, f.c, k) && unit_form(f),
    ensures
        asks_state(a, f),
{
    lemma_device_state_laid(a, f, k);
    lemma_device_state_value(a, f, k);
    assert forall|x: CellPoint, v: int| #[trigger] finds(a, f.c, x, v) implies element_of(
        f,
        x.pt,
    ) by {
        lemma_device_state_found(a, f, k, x, v);
        lemma_device_state_box(a, f, k, x.args, x.pt);
        lemma_element_of(f, with_rows(x.args, f, 0), x.pt);
    }
    reveal(asks_state);
}

/// The box of a fact by a record's numbers has every element, in row 0.
proof fn lemma_device_state_boxed(e: MemAssert, f: UnitFact, k: CopyAt, args: Args, pt: Point)
    requires
        device_state_form(e, f.a, f.c, k) && unit_form(f) && element_of(f, pt) && pt[0] == 0,
    ensures
        in_box(args, pt, e->Stores_view.rank, e->Stores_view.bounds),
{
    reveal(device_state_form);
    reveal(unit_box);
    reveal(element_of);
    let (b1, b0) = (e->Stores_view.bounds, f.a->Stores_view.bounds);
    assert forall|i: int|
        #![trigger eval_linear(args, pt, b1[i])]
        0 <= i < pt.len() implies match eval_linear(args, pt, b1[i]) {
        Some(b) => 0 <= pt[i] < b,
        None => false,
    } by {
        if i == 0 {
            lemma_lin0(args, pt, 1);
        } else {
            assert(b1[i] == b0[i] && b0[i] == number(b0[i].constant) && 0 <= pt[i]
                < b0[i].constant);
            lemma_lin0(args, pt, b0[i].constant);
        }
    }
}

/// Its key does not read the element.
proof fn lemma_device_state_key_elsewhere(
    e: MemAssert,
    f: UnitFact,
    k: CopyAt,
    z: CellPoint,
    q: Point,
)
    requires
        device_state_form(e, f.a, f.c, k) && 0 < q.len() && 0 < z.pt.len() && q[0] == z.pt[0],
    ensures
        key_at(e, CellPoint { pt: q, ..z }) == key_at(e, z),
{
    reveal(device_state_form);
    let (g, i) = (e->Stores_target.group, e->Stores_target.index);
    reveal_with_fuel(sum_terms, 3);
    assert(var_val(z.args, q, param(k.row)) == var_val(z.args, z.pt, param(k.row)) && var_val(
        z.args,
        q,
        param(k.first),
    ) == var_val(z.args, z.pt, param(k.first)));
    assert(var_val(z.args, q, Var::Dim(DimId(0))) == var_val(z.args, z.pt, Var::Dim(DimId(0))));
    assert(g.words =~= seq![] && i.words =~= seq![]);
    lemma_aff_w0(z.m, z.args, z.pt, g.linear);
    lemma_aff_w0(z.m, z.args, q, g.linear);
    lemma_aff_w0(z.m, z.args, z.pt, i.linear);
    lemma_aff_w0(z.m, z.args, q, i.linear);
}

/// The element of `x1` in the unit of `z`: it is a point of the fact, under its key, at the
/// element's place.
proof fn lemma_restored_beside(
    e: MemAssert,
    f: UnitFact,
    k: CopyAt,
    p1: Point,
    z: CellPoint,
    v: int,
)
    requires
        device_state_form(e, f.a, f.c, k) && unit_form(f) && element_of(f, p1) && finds(
            e,
            f.c,
            z,
            v,
        ),
    ensures
        ({
            let (x0, v0) = (
                CellPoint { pt: mixed(p1, z.pt, unit_elements()), ..z },
                e->Stores_view,
            );
            &&& p1.len() == z.pt.len() && in_box(x0.args, x0.pt, v0.rank, v0.bounds) && guards_hold(
                x0.m,
                x0.args,
                x0.pt,
                v0.guards,
            )
            &&& key_at(e, x0) == key_at(e, z)
            &&& eval_linear(x0.args, x0.pt, place_in_unit(f)) matches Some(at) && eval_affine(
                x0.m,
                x0.args,
                x0.pt,
                v0.cells[0].offset,
            ) == Some(cell_start(f.c, v) + at)
        }),
{
    let x0 = CellPoint { pt: mixed(p1, z.pt, unit_elements()), ..z };
    lemma_device_state_found(e, f, k, z, v);
    lemma_device_state_box(e, f, k, z.args, z.pt);
    assert(p1.len() == z.pt.len() && x0.pt.len() == z.pt.len() && x0.pt[0] == 0 && element_of(
        f,
        x0.pt,
    )) by {
        reveal(element_of);
    }
    lemma_device_state_boxed(e, f, k, x0.args, x0.pt);
    lemma_device_state_inside(e, f, k, x0.args, x0.pt);
    lemma_device_state_offset(e, f, k, x0);
    lemma_device_state_key_elsewhere(e, f, k, z, x0.pt);
    assert(e->Stores_view.guards.len() == 0) by {
        reveal(device_state_form);
    }
}

/// **A state that came back is stated whole**: each element that `a` asks of a unit that the plan's
/// exit fact `e` speaks of.
proof fn lemma_restored_state(a: MemAssert, e: MemAssert, f: UnitFact, k: CopyAt)
    requires
        device_state_form(e, f.a, f.c, k) && unit_form(f) && asks_state(a, f),
    ensures
        states_cells(a, e, f.c),
{
    let (c, els, place) = (f.c, unit_elements(), seq![place_in_unit(f)]);
    reveal(asks_state);
    assert(same_value(a, e, els)) by {
        lemma_device_state_value(e, f, k);
        reveal(same_value);
    }
    assert(whole_cells(a, e, c, els, place)) by {
        assert(a is Stores && e is Stores) by {
            reveal(same_value);
        }
        assert forall|x1: CellPoint, z: CellPoint, v: int| #[trigger]
            finds(a, c, x1, v) && #[trigger] finds(e, c, z, v) implies {
            let (x0, v0) = (CellPoint { pt: mixed(x1.pt, z.pt, els), ..z }, e->Stores_view);
            &&& x1.pt.len() == z.pt.len() && in_box(x0.args, x0.pt, v0.rank, v0.bounds)
                && guards_hold(x0.m, x0.args, x0.pt, v0.guards)
            &&& key_at(e, x0) == key_at(e, z)
            &&& forall|j: int|
                0 <= j < place.len() ==> (eval_linear(
                    x0.args,
                    x0.pt,
                    #[trigger] place[j],
                ) matches Some(at) && eval_affine(x0.m, x0.args, x0.pt, v0.cells[j].offset) == Some(
                    cell_start(c, v) + at,
                ))
        } by {
            lemma_restored_beside(e, f, k, x1.pt, z, v);
        }
        reveal(whole_cells);
    }
    lemma_states_cells(a, e, c, els, place);
}

/// **So it is for the entry fact of a plan that serves**: each element that it asks of a unit that
/// `e` speaks of.
pub(crate) proof fn lemma_state_whole(f: UnitFact, e: MemAssert, k: CopyAt)
    requires
        device_state_form(e, f.a, f.c, k) && unit_form(f),
    ensures
        states_cells(f.a, e, f.c),
{
    lemma_state_asks(f);
    lemma_restored_state(f.a, e, f, k);
}

/// **Plan `p` says at its end that the state that `a` reads stands in one unit of `c`**, the unit
/// of the numbers `k` of its record, whole.
#[verifier::opaque]
pub open spec fn says_unit(
    d: DeploymentData,
    p: int,
    a: AssertData,
    c: PagedCacheLayout,
    k: CopyAt,
) -> bool {
    &&& exists|y: int| #[trigger] about(d, p, y, a, c)
    &&& forall|y: int| #[trigger]
        about(d, p, y, a, c) ==> device_state_form(d.plans@[p].exit@[y].den(), a.den(), c, k)
}

/// The buffer of the state's units.
// verus-lint: allow(no-new-open-spec): one field
pub open spec fn units_in(a: AssertData) -> u64 {
    a->Stores_view.cells@[0].buffer.0
}

/// What plan `p` says by its record's numbers of the state that `a` reads: the unit of `n`, or none
/// in the whole buffer.
#[verifier::opaque]
pub open spec fn unit_said(d: DeploymentData, p: int, a: AssertData, n: Option<CopyAt>) -> bool {
    match n {
        Some(k) => by_number(d, p, units_in(a) as nat) && exists|c: PagedCacheLayout|
            c.layout.pool.0 == units_in(a) && #[trigger] says_unit(d, p, a, c, k),
        None => !by_number(d, p, units_in(a) as nat),
    }
}

/// **Plan `p` restores the state that entry fact `a` of plan `q` reads**: it has the buffer, says
/// so at its end, and stores into the unit of its record alone.
#[verifier::opaque]
pub open spec fn unit_restored(
    d: DeploymentData,
    q: int,
    a: AssertData,
    c: PagedCacheLayout,
    p: int,
    k: CopyAt,
) -> bool {
    same_buffers(d, q, p, a) && says_unit(d, p, a, c, k) && stores_listed(
        d.den(),
        p as nat,
        c,
        device_unit_cells(c, k.device_unit),
    )
}

/// **So it restores the value as the general sentence asks** (`restored_unit::restores_unit`), for
/// a plan that serves.
pub(crate) proof fn lemma_unit_restored(
    d: DeploymentData,
    q: int,
    a: AssertData,
    f: UnitFact,
    p: int,
    k: CopyAt,
)
    requires
        unit_restored(d, q, a, f.c, p, k) && unit_form(f) && f.a == a.den(),
    ensures
        restores_unit(d, q, a, f.c, p, k),
{
    let c = f.c;
    reveal(unit_restored);
    reveal(says_unit);
    lemma_state_asks(f);
    assert forall|y: int| #[trigger] about(d, p, y, a, c) implies speaks_of(
        d.plans@[p].exit@[y].den(),
        c,
        device_unit_place(c, k),
        device_unit_list(c, k),
    ) && states_cells(a.den(), d.plans@[p].exit@[y].den(), c) by {
        let e = d.plans@[p].exit@[y].den();
        lemma_device_state_speaks(e, f, k);
        lemma_restored_state(a.den(), e, f, k);
    }
    reveal(restores_unit);
}

// ---------------------------------------------------------------- Every plan
/// The two facts lie in one buffer, which the plans have alike; and who writes nothing there leaves
/// both alone.
proof fn lemma_device_state_buffer(
    d: DeploymentData,
    ps: (int, int, int),
    a: AssertData,
    a0: AssertData,
    f: UnitFact,
    k: CopyAt,
)
    requires
        device_state_form(a.den(), f.a, f.c, k) && unit_form(f) && f.a == a0.den(),
        same_buffers(d, ps.1, ps.0, a) && same_buffers(d, ps.1, ps.2, a0),
    ensures
        same_buffers(d, ps.0, ps.2, a),
        leaves(d, ps.2, a0) ==> leaves(d, ps.2, a),
{
    let (va, vb) = (a->Stores_view, a0->Stores_view);
    lemma_unit_cell_is(f);
    assert(a is Stores && a0 is Stores && va.cells@.len() == 1 && vb.cells@.len() == 1
        && va.cells@[0].buffer == vb.cells@[0].buffer) by {
        reveal(device_state_form);
        reveal(AssertData::den);
        lemma_view_parts(va);
        lemma_view_parts(vb);
        assert(cells_den(va.cells@)[0] == va.cells@[0].den() && cells_den(vb.cells@)[0]
            == vb.cells@[0].den());
    }
    reveal(same_buffers);
    assert(same_buffer(d, ps.1, ps.0, va.cells@[0].buffer.0) && same_buffer(
        d,
        ps.1,
        ps.2,
        vb.cells@[0].buffer.0,
    ));
    reveal(leaves);
}

/// Every exit fact of a plan that serves about the state states what the copy asks.
proof fn lemma_device_state_exit(
    d: DeploymentData,
    a: AssertData,
    at: (int, AssertData),
    f: UnitFacts,
    k: CopyAt,
    p: int,
    y: int,
)
    requires
        device_state_form(a.den(), f.entry.a, f.entry.c, k) && unit_form(f.entry) && f.entry.a
            == at.1.den(),
        unit_exits_are(d, p, at.1, f.entry.c, (f.exits)(p), d.plans@[p].exit@.len() as int),
        about(d, p, y, at.1, f.entry.c),
    ensures
        states_cells(a.den(), d.plans@[p].exit@[y].den(), f.entry.c),
{
    let (c, es) = (f.entry.c, (f.exits)(p));
    assert(exit_listed(d, p, es, y)) by {
        reveal(unit_exits_are);
    }
    reveal(exit_listed);
    let j = choose|j: int| 0 <= j < es.len() && (#[trigger] es[j]).a == d.plans@[p].exit@[y].den();
    assert(exit_among(d, p, at.1, c, es[j], d.plans@[p].exit@.len() as int)) by {
        reveal(unit_exits_are);
    }
    reveal(exit_among);
    lemma_device_state_states(a.den(), f.entry, k, es[j]);
}

/// Each pair that the plan leaves is told by one of those facts, which are about the copy's value
/// too.
proof fn lemma_device_state_has_fact(
    d: DeploymentData,
    a: AssertData,
    a0: AssertData,
    k1: KeptKind,
    k2: KeptKind,
    p: int,
)
    requires
        each_cell_has_fact(d, p, a0, k2) && k1.cells == k2.cells && (k1.ends)(p) == (k2.ends)(p)
            && (k1.leaves)(p) == (k2.leaves)(p),
        forall|y: int| #[trigger] about(d, p, y, a, k1.cells) == about(d, p, y, a0, k1.cells),
    ensures
        each_cell_has_fact(d, p, a, k1),
{
    reveal(each_cell_has_fact);
    reveal(tells);
    assert forall|m: Mem, args: Args, v: (int, ItemKey)|
        (k1.ends)(p)(m, args) && #[trigger] (k1.leaves)(p)(m, args).contains(v) implies exists|
        y: (int, CellPoint),
    |
        y.1.m == m && y.1.args == args && #[trigger] tells(d, p, a, k1.cells, y, v) by {
        assert((k2.leaves)(p)(m, args).contains(v));
        let y = choose|y: (int, CellPoint)|
            y.1.m == m && y.1.args == args && #[trigger] tells(d, p, a0, k2.cells, y, v);
        assert(about(d, p, y.0, a, k1.cells));
        assert(tells(d, p, a, k1.cells, y, v));
    }
}

/// Plan `p`.
proof fn lemma_device_state_by(
    d: DeploymentData,
    q: int,
    a: AssertData,
    at: (int, AssertData),
    f: UnitFacts,
    k: CopyAt,
    p: int,
)
    requires
        device_state_form(a.den(), f.entry.a, f.entry.c, k) && same_buffers(d, at.0, q, a),
        unit_form(f.entry) && f.entry.a == at.1.den(),
        kept_by(d, at.0, at.1, unit_kind(f), p) && unit_part(d, at.0, at.1, f, p) && 0 <= p
            < d.plans@.len(),
    ensures
        kept_by(d, q, a, device_state_kind(f, k), p),
{
    let (c, k1, k2) = (f.entry.c, device_state_kind(f, k), unit_kind(f));
    assert(k1.cells == c && k2.cells == c && (k1.ends)(p) == (k2.ends)(p) && (k1.leaves)(p) == (
    k2.leaves)(p) && (k1.stores)(p) == (k2.stores)(p));
    assert(same_buffers(d, at.0, p, at.1)) by {
        reveal(kept_by);
    }
    lemma_device_state_buffer(d, (q, at.0, p), a, at.1, f.entry, k);
    assert forall|y: int| #[trigger] about(d, p, y, a, c) == about(d, p, y, at.1, c) by {
        assert(a.den()->Stores_target.node == at.1.den()->Stores_target.node) by {
            reveal(device_state_form);
        }
    }
    assert(stores_listed(d.den(), p as nat, c, (k1.stores)(p)) && each_cell_has_fact(
        d,
        p,
        at.1,
        k2,
    )) by {
        reveal(kept_by);
    }
    lemma_device_state_has_fact(d, a, at.1, k1, k2, p);
    assert(leaves(d, p, a) && says_none((k1.leaves)(p)) || exists|y: int| #[trigger]
        about(d, p, y, a, c)) by {
        reveal(kept_by);
        if exists|y: int| #[trigger] about(d, p, y, at.1, k2.cells) {
            let y = choose|y: int| #[trigger] about(d, p, y, at.1, k2.cells);
            assert(about(d, p, y, a, c));
        }
    }
    assert forall|y: int| #[trigger] about(d, p, y, a, k1.cells) implies speaks_within(
        d.plans@[p].exit@[y].den(),
        k1.cells,
        (k1.ends)(p),
        (k1.leaves)(p),
    ) && states_cells(a.den(), d.plans@[p].exit@[y].den(), k1.cells) by {
        assert(about(d, p, y, at.1, c));
        assert(speaks_within(d.plans@[p].exit@[y].den(), c, (k2.ends)(p), (k2.leaves)(p))) by {
            reveal(kept_by);
            assert(about(d, p, y, at.1, k2.cells));
        }
        reveal(unit_part);
        match (f.restores)(p) {
            Some(b) => {
                reveal(unit_restored);
                reveal(says_unit);
                lemma_device_state_asks(a.den(), f.entry, k);
                lemma_restored_state(a.den(), d.plans@[p].exit@[y].den(), f.entry, b);
            },
            None => {
                reveal(plan_keeps_unit);
                lemma_device_state_exit(d, a, at, f, k, p, y);
            },
        }
    }
    reveal(kept_by);
}

/// **The entry fact of a copy is kept by every plan**, if it is one unit of the state that entry
/// fact `at.1` of plan `at.0` reads.
pub proof fn lemma_device_state_kept(
    d: DeploymentData,
    q: int,
    a: AssertData,
    at: (int, AssertData),
    f: UnitFacts,
    k: CopyAt,
)
    requires
        unit_kept(d, at.0, at.1, f),
        device_state_form(a.den(), f.entry.a, f.entry.c, k) && same_buffers(d, at.0, q, a),
    ensures
        kept_in_cells(d, q, a, device_state_kind(f, k)),
{
    lemma_unit_kept(d, at.0, at.1, f);
    reveal(unit_kept);
    lemma_device_state_speaks(a.den(), f.entry, k);
    assert forall|p: int| 0 <= p < d.plans@.len() implies #[trigger] kept_by(
        d,
        q,
        a,
        device_state_kind(f, k),
        p,
    ) by {
        assert(kept_by(d, at.0, at.1, unit_kind(f), p)) by {
            reveal(kept_in_cells);
        }
        assert(unit_part(d, at.0, at.1, f, p));
        lemma_device_state_by(d, q, a, at, f, k, p);
    }
    reveal(kept_in_cells);
}

// ---------------------------------------------------------------- The check
/// Entry fact `at.1` of plan `at.0` is one whole unit of the state that entry fact `of.1` of plan
/// `of.0` reads; `f` are the numbers of the state's facts, `k` those of the record.
#[verifier::opaque]
pub open spec fn copies_state_of(
    d: DeploymentData,
    at: (int, int),
    of: (int, int),
    f: UnitFacts,
    k: CopyAt,
) -> bool {
    &&& 0 <= of.0 < d.plans@.len() && 0 <= of.1 < d.plans@[of.0].entry@.len()
    &&& {
        let (a, a0) = (d.plans@[at.0].entry@[at.1], d.plans@[of.0].entry@[of.1]);
        state_kept(d, of.0, a0, f, plan_words(d), plan_copies(d)) && device_state_form(
            a.den(),
            a0.den(),
            f.entry.c,
            k,
        ) && same_buffers(d, of.0, at.0, a)
    }
}

/// **An entry fact is about one unit alone**: however it is read, the record's number of the unit
/// is the same parameter.
pub proof fn lemma_device_state_one_place(
    d: DeploymentData,
    at: (int, int),
    a: ((int, int), UnitFacts, CopyAt),
    b: ((int, int), UnitFacts, CopyAt),
)
    requires
        copies_state_of(d, at, a.0, a.1, a.2) && copies_state_of(d, at, b.0, b.1, b.2),
    ensures
        a.2.device_unit == b.2.device_unit,
{
    reveal(copies_state_of);
    reveal(device_state_form);
    let l = d.plans@[at.0].entry@[at.1].den()->Stores_view.cells[0].offset.linear;
    assert(l.terms.last().1 == param(a.2.device_unit));
    assert(l.terms.last().1 == param(b.2.device_unit));
}

/// Entry fact `x` of plan `q` is one whole unit of a state that some plan's entry fact reads.
#[verifier::opaque]
pub open spec fn copies_a_state(d: DeploymentData, q: int, x: int) -> bool {
    exists|of: (int, int), f: UnitFacts, k: CopyAt| #[trigger] copies_state_of(d, (q, x), of, f, k)
}

/// **Every entry fact about a state that a copy reads is one whole unit of a kept state.**
#[verifier::opaque]
pub open spec fn state_copies_followed(d: DeploymentData) -> bool {
    forall|q: int, x: int|
        0 <= q < d.plans@.len() && 0 <= x < d.plans@[q].entry@.len() && state_by_params(
            #[trigger] d.plans@[q].entry@[x],
        ) ==> copies_a_state(d, q, x)
}

/// **So it is kept by every plan.**
pub proof fn lemma_device_state_of_kept(
    d: DeploymentData,
    at: (int, int),
    of: (int, int),
    f: UnitFacts,
    k: CopyAt,
)
    requires
        copies_state_of(d, at, of, f, k),
    ensures
        kept_in_cells(d, at.0, d.plans@[at.0].entry@[at.1], device_state_kind(f, k)),
{
    reveal(copies_state_of);
    let a0 = d.plans@[of.0].entry@[of.1];
    assert(unit_kept(d, of.0, a0, f) && f.entry.a == a0.den()) by {
        reveal(state_kept);
        reveal(unit_kept);
    }
    lemma_device_state_kept(d, at.0, d.plans@[at.0].entry@[at.1], (of.0, a0), f, k);
}

/// **The numbers of the state's facts may be any that hold of it**: what a copy's fact says of its
/// unit is read off the state's own fact.
pub proof fn lemma_device_state_numbers(
    d: DeploymentData,
    at: (int, int),
    of: (int, int),
    f: UnitFacts,
    g: UnitFacts,
    k: CopyAt,
)
    requires
        copies_state_of(d, at, of, f, k),
        state_kept(d, of.0, d.plans@[of.0].entry@[of.1], g, plan_words(d), plan_copies(d)),
    ensures
        copies_state_of(d, at, of, g, k),
{
    let (a, a0) = (d.plans@[at.0].entry@[at.1], d.plans@[of.0].entry@[of.1]);
    reveal(copies_state_of);
    assert(f.entry.a == a0.den() && g.entry.a == a0.den() && unit_cell(f.entry) && unit_cell(
        g.entry,
    )) by {
        reveal(state_kept);
        reveal(unit_kept);
    }
    reveal(unit_cell);
    let (c, e, o) = (f.entry.c, g.entry.c, a0.den()->Stores_view.cells[0].offset);
    assert(o.words[0] == (c.layout.page_bytes, f.entry.unit) && o.words[0] == (
        e.layout.page_bytes,
        g.entry.unit,
    ));
    reveal(device_state_form);
}

/// A unit of the state has one row.
pub proof fn lemma_device_state_one_row(
    d: DeploymentData,
    at: (int, int),
    of: (int, int),
    f: UnitFacts,
    k: CopyAt,
)
    requires
        copies_state_of(d, at, of, f, k),
    ensures
        f.entry.c.rows_per_page == 1,
{
    reveal(copies_state_of);
    reveal(state_kept);
    reveal(unit_kept);
    lemma_state_cell(f.entry);
}

/// `state_by_params`, decided.
pub fn state_by_params_x(a: &AssertData) -> (r: bool)
    ensures
        r == state_by_params(*a),
{
    proof {
        reveal(state_by_params);
    }
    match a {
        AssertData::Stores { view, .. } => by_param_x(a) && placed_by_param_x(a)
            && view.bounds.len() > 0 && view.bounds[0].constant == 1,
        _ => false,
    }
}

/// `v` has the place `w` in a unit and, after it, the unit that parameter `device_unit` says.
pub(crate) fn find_device_unit_param(
    v: &LinearData,
    w: &LinearData,
    c: &PagedCacheLayoutData,
) -> (r: Option<u64>)
    requires
        c.wf(),
    ensures
        r matches Some(device_unit) ==> forall|k: CopyAt|
            k.device_unit == device_unit ==> v.den() == #[trigger] with_unit(w.den(), c.den(), k),
{
    let n = w.terms.len();
    if v.constant != w.constant || v.stride_terms.len() != 0 || w.stride_terms.len() != 0
        || v.terms.len() == 0 || v.terms.len() - 1 != n || v.terms[n].0 != c.layout.page_bytes {
        return None;
    }
    let device_unit = param_of(&v.terms[n].1)?;
    let front = LinearData {
        constant: w.constant,
        terms: front_of(&v.terms, n),
        stride_terms: Vec::new(),
    };
    if !linear_eq(&front, w) {
        return None;
    }
    proof {
        assert forall|k: CopyAt| k.device_unit == device_unit implies v.den()
            == #[trigger] with_unit(w.den(), c.den(), k) by {
            let u = with_unit(w.den(), c.den(), k);
            assert(v.den().terms.len() == u.terms.len());
            assert forall|i: int| 0 <= i < u.terms.len() implies v.den().terms[i] == u.terms[i] by {
                if i < n {
                    assert(front.den().terms[i] == w.den().terms[i]);
                    assert(front.terms@[i] == v.terms@[i]);
                }
            }
            assert(v.den().terms =~= u.terms && v.den().stride_terms =~= u.stride_terms);
        }
    }
    Some(device_unit)
}

/// The first `n` terms.
pub(crate) fn front_of(ts: &Vec<(i64, VarData)>, n: usize) -> (r: Vec<(i64, VarData)>)
    requires
        n <= ts@.len(),
    ensures
        r@.len() == n && forall|i: int| 0 <= i < n ==> #[trigger] r@[i] == ts@[i],
{
    let mut r: Vec<(i64, VarData)> = Vec::new();
    while r.len() < n
        invariant
            r@.len() <= n <= ts@.len() && forall|i: int|
                0 <= i < r@.len() ==> #[trigger] r@[i] == ts@[i],
        decreases n - r@.len(),
    {
        let i = r.len();
        let v = match &ts[i].1 {
            VarData::Dim(d) => VarData::Dim(*d),
            VarData::Param(p) => VarData::Param(ParamIx(p.0)),
            VarData::ItemDiv(m) => VarData::ItemDiv(*m),
            VarData::ItemMod(m) => VarData::ItemMod(*m),
        };
        r.push((ts[i].0, v));
    }
    r
}

/// The box of the copy's view is one row beside the coordinates of the state's.
pub(crate) open spec fn same_box(v: ViewData, w: ViewData) -> bool {
    &&& 0 < v.rank && v.rank == w.rank && v.bounds@.len() == v.rank && w.bounds@.len() == v.rank
        && v.bounds@[0].den() == number(1)
    &&& forall|j: int|
        1 <= j < v.bounds@.len() ==> #[trigger] v.bounds@[j].den() == w.bounds@[j].den()
}

/// `same_box`, decided.
pub(crate) fn check_same_box(v: &ViewData, w: &ViewData) -> (r: bool)
    ensures
        r ==> same_box(*v, *w),
{
    if v.rank == 0 || v.rank != w.rank || v.bounds.len() as u64 != v.rank || w.bounds.len()
        != v.bounds.len() || !linear_eq(&v.bounds[0], &constant_data(1)) {
        return false;
    }
    let mut i: usize = 1;
    while i < v.bounds.len()
        invariant
            v.bounds@.len() == w.bounds@.len() && 1 <= i,
            forall|j: int|
                1 <= j < i && j < v.bounds@.len() ==> #[trigger] v.bounds@[j].den()
                    == w.bounds@[j].den(),
        decreases v.bounds@.len() - i,
    {
        if !linear_eq(&v.bounds[i], &w.bounds[i]) {
            return false;
        }
        i += 1;
    }
    true
}

/// The name says the request's number in the batch by parameter `k.row` and the step by parameter
/// `k.first`.
// verus-lint: allow(no-new-open-spec): the name's two terms, which the facts about offloaded values' check reads too
pub(crate) open spec fn named_by(t: TargetData, k: CopyAt) -> bool {
    &&& t.group.den().linear == sum_of(0, seq![(1int, param(k.row))]) && t.group.den().words.len()
        == 0
    &&& t.index.den().linear == sum_of(0, seq![(1int, param(k.first)), (1int, Var::Dim(DimId(0)))])
        && t.index.den().words.len() == 0
}

/// The two parameters of the name: the one that says the request's number in the batch, and the
/// step's.
pub(crate) fn find_name_params(t: &TargetData) -> (r: Option<(u64, u64)>)
    ensures
        r matches Some(p) ==> forall|k: CopyAt|
            k.row == p.0 && k.first == p.1 ==> #[trigger] named_by(*t, k),
{
    if !check_is_param(&t.group) || t.index.words.len() != 0 || t.index.linear.terms.len() != 2 {
        return None;
    }
    assert(t.group.linear.terms@.len() == 1) by {
        reveal(is_param);
        assert(t.group.den().linear.terms.len() == t.group.linear.terms@.len());
    }
    let (row, first) = (
        param_of(&t.group.linear.terms[0].1)?,
        param_of(&t.index.linear.terms[0].1)?,
    );
    let index = linear_data(0, vec![(1, VarData::Param(ParamIx(first))), (1, VarData::Dim(0))]);
    if !linear_eq(&t.index.linear, &index) {
        return None;
    }
    proof {
        assert(index.den().terms =~= seq![(1int, param(first)), (1int, Var::Dim(DimId(0)))]);
        assert(index.den().stride_terms =~= seq![]);
        reveal(is_param);
        let g = t.group.den().linear;
        assert(g.terms[0] == (1int, param(row)));
        assert(g.terms =~= seq![(1int, param(row))] && g.stride_terms =~= seq![]);
    }
    Some((row, first))
}

/// What the comparisons say, in the form's words.
proof fn lemma_device_state_read(a: AssertData, e: AssertData, c: PagedCacheLayout, k: CopyAt)
    requires
        a is Stores && e is Stores && same_box(a->Stores_view, e->Stores_view) && named_by(
            a->Stores_target,
            k,
        ),
        ({
            let (v, t, w, s) = (a->Stores_view, a->Stores_target, e->Stores_view, e->Stores_target);
            &&& v.guards@.len() == 0 && v.cells@.len() == 1 && w.cells@.len() == 1
                && v.cells@[0].den().buffer == c.layout.pool && v.cells@[0].den().dtype
                == c.layout.cell_type
            &&& v.cells@[0].offset.words@.len() == 0 && v.cells@[0].offset.linear.den()
                == with_unit(w.cells@[0].offset.linear.den(), c, k)
            &&& t.node.den() == s.node.den() && t.element.den() == s.element.den() && v.codec
                == w.codec && v.lane.den() == w.lane.den()
        }),
    ensures
        device_state_form(a.den(), e.den(), c, k),
{
    let (v, w) = (a->Stores_view, e->Stores_view);
    reveal(AssertData::den);
    reveal(ViewData::den);
    lemma_view_parts(v);
    lemma_view_parts(w);
    assert(cells_den(v.cells@)[0] == v.cells@[0].den() && cells_den(w.cells@)[0]
        == w.cells@[0].den());
    assert forall|i: int| 1 <= i < v.den().rank implies #[trigger] v.den().bounds[i]
        == w.den().bounds[i] by {
        assert(v.bounds@[i].den() == w.bounds@[i].den());
    }
    reveal(device_state_form);
}

/// `device_state_form`, decided, with the parameters that it names.
pub(crate) fn find_device_state_params(
    a: &AssertData,
    e: &AssertData,
    c: &PagedCacheLayoutData,
) -> (r: Option<CopyAt>)
    requires
        c.wf(),
    ensures
        r matches Some(k) ==> device_state_form(a.den(), e.den(), c.den(), k),
{
    let (v, t, w, s) = match (a, e) {
        (AssertData::Stores { view: v, target: t }, AssertData::Stores { view: w, target: s }) => (
            v,
            t,
            w,
            s,
        ),
        _ => return None,
    };
    if v.guards.len() != 0 || v.cells.len() != 1 || w.cells.len() != 1
        || v.cells[0].offset.words.len() != 0 || !check_same_box(v, w) {
        return None;
    }
    if v.cells[0].buffer.0 != c.layout.pool.0 || v.cells[0].width != c.layout.cell_width_bytes {
        return None;
    }
    if !node_eq(&t.node, &s.node) || !affine_eq(&t.element, &s.element) || v.codec != w.codec
        || !linear_eq(&v.lane, &w.lane) {
        return None;
    }
    let device_unit = find_device_unit_param(
        &v.cells[0].offset.linear,
        &w.cells[0].offset.linear,
        c,
    )?;
    let (row, first) = find_name_params(t)?;
    let k = CopyAt { device_unit, row, first };
    proof {
        assert(named_by(*t, k));
        assert(v.cells@[0].offset.linear.den() == with_unit(
            w.cells@[0].offset.linear.den(),
            c.den(),
            k,
        ));
        lemma_device_state_read(*a, *e, c.den(), k);
    }
    Some(k)
}

/// Where the kept state that `r` reads is the one that entry fact `at.1` of plan `at.0` copies, by
/// the numbers `k`: the facts of its units.
pub(crate) proof fn lemma_unit_of(d: DeploymentData, at: (int, int), r: StateRead, k: CopyAt) -> (f:
    UnitFacts)
    requires
        read_kept(d, r) && 0 <= r.plan < d.plans@.len() && 0 <= r.fact
            < d.plans@[r.plan as int].entry@.len(),
        device_state_form(d.plans@[at.0].entry@[at.1].den(), r.of(d).den(), r.units.den(), k)
            && same_buffers(d, r.plan as int, at.0, d.plans@[at.0].entry@[at.1]),
    ensures
        copies_state_of(d, at, (r.plan as int, r.fact as int), f, k),
{
    reveal(read_kept);
    let f = choose|f: UnitFacts| #[trigger]
        state_kept(d, r.plan as int, r.of(d), f, plan_words(d), plan_copies(d)) && f.entry.c
            == r.units.den();
    reveal(copies_state_of);
    f
}

/// `copies_a_state`, by the first kept state that it is a unit of.
fn check_copies_states(
    d: &DeploymentData,
    at: (usize, usize),
    l: &Vec<StateRead>,
    steps: &mut u64,
) -> (r: bool)
    requires
        at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].entry@.len(),
        forall|i: int| 0 <= i < l@.len() ==> read_kept(*d, #[trigger] l@[i]),
    ensures
        r ==> copies_a_state(*d, at.0 as int, at.1 as int),
{
    let a = &d.plans[at.0].entry[at.1];
    let mut i: usize = 0;
    while i < l.len()
        invariant
            at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].entry@.len() && *a
                == d.plans@[at.0 as int].entry@[at.1 as int],
            forall|i: int| 0 <= i < l@.len() ==> read_kept(*d, #[trigger] l@[i]),
        decreases l@.len() - i,
    {
        count(steps, 1);
        let r = &l[i];
        assert(read_kept(*d, *r));
        assert(r.plan < d.plans@.len() && r.fact < d.plans@[r.plan as int].entry@.len()
            && r.units.wf()) by {
            reveal(read_kept);
        }
        if let Some(k) = find_device_state_params(a, &d.plans[r.plan].entry[r.fact], &r.units) {
            if check_same_buffers(d, r.plan, at.0, a, steps) {
                proof {
                    let (x, y) = ((at.0 as int, at.1 as int), (r.plan as int, r.fact as int));
                    let f = lemma_unit_of(*d, x, *r, k);
                    assert(copies_state_of(*d, x, y, f, k));
                    reveal(copies_a_state);
                }
                return true;
            }
        }
        i += 1;
    }
    false
}

/// **Every entry fact of one row that finds its place by its record's numbers is one whole unit of
/// a kept state**, one of `l`; or the refusal of the first that is not.
pub(crate) fn check_state_copies(d: &DeploymentData, l: &Vec<StateRead>, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    requires
        forall|i: int| 0 <= i < l@.len() ==> read_kept(*d, #[trigger] l@[i]),
    ensures
        r is Ok ==> state_copies_followed(*d),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|i: int| 0 <= i < l@.len() ==> read_kept(*d, #[trigger] l@[i]),
            forall|p: int, y: int|
                0 <= p < q && 0 <= y < d.plans@[p].entry@.len() && state_by_params(
                    #[trigger] d.plans@[p].entry@[y],
                ) ==> copies_a_state(*d, p, y),
        decreases d.plans@.len() - q,
    {
        let mut x: usize = 0;
        while x < d.plans[q].entry.len()
            invariant
                q < d.plans@.len() && x <= d.plans@[q as int].entry@.len(),
                forall|i: int| 0 <= i < l@.len() ==> read_kept(*d, #[trigger] l@[i]),
                forall|p: int, y: int|
                    0 <= p < q && 0 <= y < d.plans@[p].entry@.len() && state_by_params(
                        #[trigger] d.plans@[p].entry@[y],
                    ) ==> copies_a_state(*d, p, y),
                forall|y: int|
                    0 <= y < x && state_by_params(#[trigger] d.plans@[q as int].entry@[y])
                        ==> copies_a_state(*d, q as int, y),
            decreases d.plans@[q as int].entry@.len() - x,
        {
            count(steps, 1);
            if state_by_params_x(&d.plans[q].entry[x]) && !check_copies_states(
                d,
                (q, x),
                l,
                steps,
            ) {
                let site = Site {
                    plan: Some(q as u64),
                    unit: None,
                    contract: None,
                    buffer: None,
                    port: None,
                    node: None,
                };
                return Err(
                    Refusal::Failed {
                        rule: Rule::ReachingDefs,
                        cause: CAUSE_COPY_STATE,
                        site,
                        values: vec![x as i64],
                    },
                );
            }
            x += 1;
        }
        q += 1;
    }
    proof {
        reveal(state_copies_followed);
    }
    Ok(())
}

} // verus!
