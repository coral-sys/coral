//! **A write into the unit that a number of the record says** (`check_event_in_unit`), by a copy of
//! the driver, one block, or by a kernel that computes what it stores: any view whose place has the
//! unit for its last term, and whose other terms stay inside one unit, whatever the element and the
//! record's numbers are.
//!
//! What it does not say: that the unit is written whole. The plan's exit fact says so, and the plan
//! verifier holds that fact against the writes.
//!
//! A kernel writes other buffers in the same event, such as its scratch. So each view stands by
//! itself: it has the form, or its cells lie in other tiles than the store's.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds Vecs, and their views are what the statements read"
)]
#[cfg(verus_keep_ghost)]
use crate::restored_unit::{
    lemma_cell_of_unit, lemma_cached_position_byte, device_unit_cell, device_unit_cells,
};
#[cfg(verus_keep_ghost)]
use crate::kept_cells_alike::cells_apart;
#[cfg(verus_keep_ghost)]
use crate::page_copies::{int_at, lemma_sum_step, param};
use crate::recurrent_state_copies::front_of;
#[cfg(verus_keep_ghost)]
use crate::recurrent_state_copies::lemma_sum_front;
use crate::kept_state_writes::check_view_misses_state;
#[cfg(verus_keep_ghost)]
use crate::cache_writers::at_plan;
#[cfg(verus_keep_ghost)]
use crate::kept_unit_kind::{stores_in, view_misses};
#[cfg(verus_keep_ghost)]
use crate::kv_terms::lemma_aff_w0;
use crate::kept_cache_writes::PagedCacheLayoutData;
#[cfg(verus_keep_ghost)]
use crate::kept_cache_writes::{cached_position_bytes, PagedCacheLayout};
#[cfg(verus_keep_ghost)]
use crate::values_kv::lemma_view_parts;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::place::buffer_wf;
use coral_plan_analysis::box_ranges::find_box_ranges;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::box_ranges::box_in;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
use coral_plan_analysis::lists::Tiles;
use coral_plan_analysis::ranges::{linear_range, Ivl};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{params_in, val_in};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::lists::tiles_ok;
use coral_plan_analysis::touch::*;
use coral_spec::execution::memory::Linear;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- One cell
/// Every byte of the cell at a point lies in the unit that parameter `device_unit` says.
#[verifier::opaque]
spec fn cell_within(
    at: (Mem, Args),
    pt: Point,
    w: Cell,
    c: PagedCacheLayout,
    device_unit: u64,
) -> bool {
    w.buffer == c.layout.pool && forall|y: Addr| #[trigger]
        cell_bytes(at.0, at.1, pt, w).contains(y) ==> 0 <= y.offset
            - at.1.base[c.layout.pool].offset - c.layout.page_bytes * int_at(at.1, device_unit)
            < c.layout.page_bytes
}

/// The cell's place is `front`, and after it the unit that parameter `device_unit` says.
spec fn place_is(w: CellData, front: LinearData, c: PagedCacheLayout, device_unit: u64) -> bool {
    let l = w.offset.linear;
    &&& w.den().buffer == c.layout.pool && w.offset.words@.len() == 0 && l.stride_terms@.len() == 0
        && front.stride_terms@.len() == 0
    &&& front.constant == l.constant && l.den().terms == front.den().terms.push(
        (c.layout.page_bytes, param(device_unit)),
    )
}

/// A place whose other terms lie from 0 to the last element's.
proof fn lemma_cell_within(
    at: (Mem, Args),
    pt: Point,
    w: CellData,
    front: LinearData,
    c: PagedCacheLayout,
    device_unit: u64,
    s: Ivl,
)
    requires
        place_is(w, front, c, device_unit),
        val_in(eval_linear(at.1, pt, front.den()), s) && 0 <= s.0 && s.1 + w.width
            <= c.layout.page_bytes,
    ensures
        cell_within(at, pt, w.den(), c, device_unit),
{
    let (args, o, fs) = (at.1, w.den().offset, front.den().terms);
    let (ts, n) = (o.linear.terms, fs.len());
    lemma_sum_front(args, pt, fs, (c.layout.page_bytes, param(device_unit)), n);
    assert(ts.len() == n + 1 && ts[n as int] == (c.layout.page_bytes, param(device_unit)));
    assert(sum_strides(args, pt, front.den().stride_terms, 0) == Some(0int));
    assert(sum_strides(args, pt, o.linear.stride_terms, 0) == Some(0int));
    assert(sum_terms(args, pt, fs, n) is Some);
    if args.ints.contains_key(ParamId(device_unit as nat)) {
        lemma_sum_step(
            args,
            pt,
            ts,
            n + 1,
            sum_terms(args, pt, fs, n)->Some_0,
            int_at(args, device_unit),
        );
    }
    assert(o.words =~= seq![]);
    lemma_aff_w0(at.0, args, pt, o.linear);
    reveal(cell_within);
}

/// The cell lies in the unit at every point of the box `bs`, whatever numbers in their ranges the
/// record has.
fn check_cell_within_unit(
    f: &FrameData,
    w: &CellData,
    ds: &Vec<Ivl>,
    c: &PagedCacheLayoutData,
    device_unit: u64,
    Ghost(bs): Ghost<Seq<Linear>>,
) -> (r: bool)
    requires
        box_in(*f, bs, ds@),
    ensures
        r ==> forall|at: (Mem, Args), pt: Point|
            params_in(at.1, f.params@) && at_box(at.1, pt, bs) ==> #[trigger] cell_within(
                at,
                pt,
                w.den(),
                c.den(),
                device_unit,
            ),
{
    let l = &w.offset.linear;
    let n = l.terms.len();
    if w.buffer.0 != c.layout.pool.0 || !w.offset.words.is_empty() || !l.stride_terms.is_empty()
        || n == 0 || l.terms[n - 1].0 != c.layout.page_bytes {
        return false;
    }
    match l.terms[n - 1].1 {
        VarData::Param(p) if p.0 == device_unit => {},
        _ => return false,
    }
    let front = LinearData {
        constant: l.constant,
        terms: front_of(&l.terms, n - 1),
        stride_terms: Vec::new(),
    };
    let s = match linear_range(&front, &f.params, ds) {
        Some(s) => s,
        None => return false,
    };
    if s.0 < 0 || s.1 as i128 + w.width as i128 > c.layout.page_bytes as i128 {
        return false;
    }
    proof {
        assert(l.den().terms =~= front.den().terms.push(
            (c.den().layout.page_bytes, param(device_unit)),
        ));
        assert forall|at: (Mem, Args), pt: Point|
            params_in(at.1, f.params@) && at_box(at.1, pt, bs) implies #[trigger] cell_within(
            at,
            pt,
            w.den(),
            c.den(),
            device_unit,
        ) by {
            reveal(box_in);
            lemma_cell_within(at, pt, *w, front, c.den(), device_unit, s);
        }
    }
    true
}

// ---------------------------------------------------------------- One view
/// Write view `j` of the event stores into the unit that parameter `device_unit` says, or into
/// none.
#[verifier::opaque]
pub(crate) open spec fn view_in_unit(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    j: int,
    c: PagedCacheLayout,
    device_unit: u64,
) -> bool {
    forall|at: (Mem, Args), v: int, y: Addr| #[trigger]
        stores_in(d, q, e, c, at, v, y) && view_write_bytes(at.0, at.1, e.writes[j]).contains(y)
            ==> device_unit_cells(c, device_unit)(at.0, at.1).contains(v)
}

/// A view that stores into no unit.
proof fn lemma_missing_view(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    j: int,
    c: PagedCacheLayout,
    device_unit: u64,
)
    requires
        view_misses(d, q, e, j, c),
    ensures
        view_in_unit(d, q, e, j, c, device_unit),
{
    reveal(view_misses);
    reveal(view_in_unit);
}

/// Each cell of the view lies in the unit, at every point of its box.
#[verifier::opaque]
spec fn view_within(f: FrameData, v: ViewData, c: PagedCacheLayout, device_unit: u64) -> bool {
    forall|at: (Mem, Args), pt: Point, k: int|
        0 <= k < v.write_units@.len() && params_in(at.1, f.params@) && at_box(
            at.1,
            pt,
            linears_den(v.bounds@),
        ) ==> #[trigger] cell_within(at, pt, v.write_units@[k].den(), c, device_unit)
}

/// So it stores into it, or into none.
proof fn lemma_view_within(
    d: DeploymentData,
    p: int,
    e: EventData,
    j: int,
    c: PagedCacheLayout,
    device_unit: u64,
)
    requires
        at_plan(d, p) && cells_apart(c) && 0 <= j < e.writes@.len(),
        view_within(d.plans@[p].frame, e.writes@[j], c, device_unit),
    ensures
        view_in_unit(d.den(), p as nat, e.den(), j, c, device_unit),
{
    let (dn, v, f) = (d.den(), e.writes@[j], d.plans@[p].frame);
    lemma_event_den(e);
    lemma_view_parts(v);
    assert forall|at: (Mem, Args), u: int, y: Addr| #[trigger]
        stores_in(dn, p as nat, e.den(), c, at, u, y) && view_write_bytes(
            at.0,
            at.1,
            e.den().writes[j],
        ).contains(y) implies device_unit_cells(c, device_unit)(at.0, at.1).contains(u) by {
        assert(args_ok(dn, p as nat, at.1) && 0 <= u && cached_position_bytes(at.1, c, u).contains(
            y,
        )) by {
            reveal(stores_in);
        }
        assert(params_in(at.1, f.params@)) by {
            reveal(at_plan);
            lemma_frame_params(dn, p as nat, at.1, f);
        }
        let pt = choose|pt: Point| #[trigger]
            point_ok(at.0, at.1, v.den(), pt) && cells_bytes(
                at.0,
                at.1,
                pt,
                v.den().write_units,
            ).contains(y);
        let k = choose|k: int|
            0 <= k < v.den().write_units.len() && #[trigger] cell_bytes(
                at.0,
                at.1,
                pt,
                v.den().write_units[k],
            ).contains(y);
        assert(v.den().bounds.len() == v.den().rank && at_box(at.1, pt, linears_den(v.bounds@)));
        assert(cell_within(at, pt, v.write_units@[k].den(), c, device_unit)) by {
            reveal(view_within);
        }
        reveal(cell_within);
        lemma_cached_position_byte(at.1, c, u, y);
        lemma_cell_of_unit(
            c,
            int_at(at.1, device_unit),
            u,
            y.offset - at.1.base[c.layout.pool].offset,
        );
        assert(u == device_unit_cell(at.1, c, device_unit, u % c.rows_per_page));
    }
    reveal(view_in_unit);
}

/// `view_within`, soundly, by the ranges of the terms.
fn check_view_within(f: &FrameData, v: &ViewData, c: &PagedCacheLayoutData, device_unit: u64) -> (r:
    bool)
    ensures
        r ==> view_within(*f, *v, c.den(), device_unit),
{
    let ds = match find_box_ranges(f, &v.bounds) {
        Some(ds) => ds,
        None => return false,
    };
    let ghost bs = linears_den(v.bounds@);
    let mut k: usize = 0;
    while k < v.write_units.len()
        invariant
            k <= v.write_units@.len() && bs == linears_den(v.bounds@) && box_in(*f, bs, ds@),
            forall|i: int, at: (Mem, Args), pt: Point|
                0 <= i < k && params_in(at.1, f.params@) && at_box(at.1, pt, bs)
                    ==> #[trigger] cell_within(
                    at,
                    pt,
                    v.write_units@[i].den(),
                    c.den(),
                    device_unit,
                ),
        decreases v.write_units@.len() - k,
    {
        if !check_cell_within_unit(f, &v.write_units[k], &ds, c, device_unit, Ghost(bs)) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(view_within);
    }
    true
}

// ---------------------------------------------------------------- One event
/// The event stores into the unit that parameter `device_unit` says, or into none.
#[verifier::opaque]
pub(crate) open spec fn event_in_unit(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    c: PagedCacheLayout,
    device_unit: u64,
) -> bool {
    forall|at: (Mem, Args), v: int, y: Addr| #[trigger]
        stores_in(d, q, e, c, at, v, y) ==> device_unit_cells(c, device_unit)(at.0, at.1).contains(
            v,
        )
}

/// **Each write of event `e` of plan `p` stores into the unit that parameter `cn.1` says, or into
/// none.**
#[allow(clippy::if_same_then_else, reason = "each branch has a proof of its own")]
pub(crate) fn check_event_in_unit(
    d: &DeploymentData,
    p: usize,
    e: &EventData,
    cn: (&PagedCacheLayoutData, u64),
    t: &Tiles,
    steps: &mut u64,
) -> (r: bool)
    requires
        at_plan(*d, p as int) && tiles_ok(d.plans@[p as int].frame, *t) && cells_apart(cn.0.den()),
        event_fits(d.plans@[p as int].frame, *e) && buffer_wf(
            d.plans@[p as int].frame,
            cn.0.layout.pool.0 as int,
        ),
    ensures
        r ==> event_in_unit(d.den(), p as nat, e.den(), cn.0.den(), cn.1),
{
    let (c, device_unit) = cn;
    proof {
        lemma_event_den(*e);
        reveal(at_plan);
    }
    let mut j: usize = 0;
    while j < e.writes.len()
        invariant
            j <= e.writes@.len() && e.den().writes.len() == e.writes@.len(),
            p < d.plans@.len() && at_plan(*d, p as int) && tiles_ok(d.plans@[p as int].frame, *t)
                && cells_apart(c.den()),
            event_fits(d.plans@[p as int].frame, *e) && buffer_wf(
                d.plans@[p as int].frame,
                c.layout.pool.0 as int,
            ),
            forall|i: int|
                0 <= i < j ==> #[trigger] view_in_unit(
                    d.den(),
                    p as nat,
                    e.den(),
                    i,
                    c.den(),
                    device_unit,
                ),
        decreases e.writes@.len() - j,
    {
        if check_view_within(&d.plans[p].frame, &e.writes[j], c, device_unit) {
            proof {
                lemma_view_within(*d, p as int, *e, j as int, c.den(), device_unit);
            }
        } else if check_view_misses_state(d, p, (e, j), c, t, steps) {
            proof {
                lemma_missing_view(d.den(), p as nat, e.den(), j as int, c.den(), device_unit);
            }
        } else {
            return false;
        }
        j += 1;
    }
    proof {
        lemma_views_in_unit(d.den(), p as nat, e.den(), c.den(), device_unit);
    }
    true
}

/// The event, from its writes.
proof fn lemma_views_in_unit(
    d: Deployment,
    p: nat,
    e: AtomicEvent,
    c: PagedCacheLayout,
    device_unit: u64,
)
    requires
        forall|j: int|
            0 <= j < e.writes.len() ==> #[trigger] view_in_unit(d, p, e, j, c, device_unit),
    ensures
        event_in_unit(d, p, e, c, device_unit),
{
    assert forall|at: (Mem, Args), v: int, y: Addr| #[trigger]
        stores_in(d, p, e, c, at, v, y) implies device_unit_cells(c, device_unit)(
        at.0,
        at.1,
    ).contains(v) by {
        assert(views_write_bytes(at.0, at.1, e.writes).contains(y)) by {
            reveal(stores_in);
        }
        let j = choose|j: int|
            0 <= j < e.writes.len() && #[trigger] view_write_bytes(
                at.0,
                at.1,
                e.writes[j],
            ).contains(y);
        assert(view_in_unit(d, p, e, j, c, device_unit));
        reveal(view_in_unit);
    }
    reveal(event_in_unit);
}

} // verus!
