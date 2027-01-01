//! **A record that restores one page** (`page_came`): it took one batched request of the pages,
//! whose new steps are those of the page, and its own numbers say which page it is.
//!
//! In the list of what records took, it is a batched request like any other: the request's steps up
//! to the end of the page, of which those before the page are older. So the history of the pool's
//! cells has what the record left without a rule of its own (`paged_store::page_record`), and one
//! question covers all records: whose steps are in a cell (`origins`). This file adds that the plan
//! of such a record states exactly those cells, by the record's numbers (`lemma_page_restored`),
//! and stores into no other (`lemma_page_left`).
//!
//! Nothing is required of the request's other pages. That they are unchanged follows, since they
//! have none of the record's new steps.
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
#[cfg(verus_keep_ghost)]
use {
    super::paged_store::{full_cell, lemma_record_lists, lemma_says_places, only, page_record},
    super::pool_rows::{lemma_row_in_pool, pool_pages},
    super::values_in_memory::record_misses,
    super::sources::{cells_left, has_new, PagedRun},
    coral_runtime_table_checks::cell_join::*,
    coral_math::index::lemma_split_digits,
    coral_runtime_table_checks::unit_restore::*,
    coral_runtime_session_tables::cells::*,
    coral_runtime_session_tables::cells::pages::*,
    coral_runtime_session_tables::origins::{StoreCell, InvocationCellUse},
    coral_plan_ir::data::{AssertData, DeploymentData},
    coral_plan_dataflow::restored_unit::{by_number, device_unit_cells},
    coral_plan_dataflow::kept_cells::{is_number, listed_units, KeptKind, PlanStore},
    coral_plan_dataflow::page_copies::*,
    coral_plan_dataflow::kept_named::reads_pages,
    coral_plan_dataflow::kept_cache_writes::{
        all_plans_write_at_slots, plan_by_cells, cached_position_bytes, PagedCacheLayout,
    },
    coral_theorems::execution::run::unfinished_run::lemma_finished_invocations,
    coral_theorems::execution::run::invocation_physical,
    coral_spec::execution::plan_verifier::buffer_bytes,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::unfinished_run::unfinished_physical,
    coral_spec::execution::run::{protected, Run},
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **The record restored page `p` of one request into the unit that its numbers `k` name.** It took
/// one batched request, the request's steps up to the end of the page, of which those before the
/// page are older. The request has the page in that unit, and the record names each step of the
/// page where its numbers say.
#[verifier::opaque]
pub open spec fn page_came(
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
    t: InvocationCellUse,
    p: int,
) -> bool {
    &&& unit_named(st, u, k) && t.leaves && t.requests.len() == 1 && (t.cells)(u.store) == u.cells
        && 0 <= p
    &&& t.requests[0].old == p * u.cells && t.requests[0].chain.len() == p * u.cells + u.cells
    &&& (t.unit)(u.store, 0, p) == number_at(st, k.device_unit)
    &&& forall|i: int|
        0 <= i < u.cells ==> st.names[#[trigger] unit_key(st, k, i)] == t.requests[0].chain[p
            * u.cells + i]
}

/// The store of the run's pages, with as many cells in a unit as cache `c` has rows in a page.
// verus-lint: allow(no-new-open-spec): three fields
pub open spec fn pages_unit(w: PagedRun, c: PagedCacheLayout) -> UnitStore {
    UnitStore { store: w.store, units: w.units, cells: c.rows_per_page }
}

/// **NAMED: each record before record `k` whose plan states, by its numbers, a page of the value
/// that `a` reads from cache `c` restored that page. And if a record has new steps in this store
/// but its plan reads no pages, its plan states by number what it leaves in this cache's pool.**
/// Whoever submits such records shows it. If no plan of the session's records states a page by
/// number, and none without a paged value took new steps, there is nothing to show.
///
/// The second clause refuses a plan that restores a page in some layers of a store and leaves one
/// out, since the list of what records took would have the page's steps in every layer of that
/// store. It requires nothing about a page of another store.
#[verifier::opaque]
pub open spec fn pages_came(
    dx: DeploymentData,
    r: Run,
    w: PagedRun,
    k: int,
    a: AssertData,
    c: PagedCacheLayout,
) -> bool {
    &&& forall|n: int, b: CopyAt|
        0 <= n < k && #[trigger] says_page(dx, r.invocations[n].plan as int, a, c, b) ==> exists|
            p: int,
        | #[trigger]
            page_came(record_header(r.invocations[n]), pages_unit(w, c), b, w.records[n].taken, p)
    &&& forall|n: int|
        0 <= n < k && has_new((#[trigger] w.records[n]).taken, w.store) && !reads_pages(
            dx,
            r.invocations[n].plan as int,
        ) ==> by_number(dx, r.invocations[n].plan as int, c.layout.pool.0)
}

/// **What the record left in the store is that page, with the steps that it names there.**
pub proof fn lemma_page_restored(
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
    t: InvocationCellUse,
    p: int,
)
    requires
        page_came(st, u, k, t, p),
    ensures
        restores_whole_unit(st, u, k, page_record(t, u.store, 1)),
{
    let rec = page_record(t, u.store, 1);
    reveal(page_came);
    assert(0 < u.cells && 0 <= number_at(st, k.device_unit)) by {
        reveal(unit_named);
    }
    // Position `i` of the page is position `p * cells + i` of the request, in page `p` at cell `i`.
    vstd::arithmetic::mul::lemma_mul_nonnegative(p, u.cells);
    lemma_record_lists(t, u.store);
    assert forall|q: CellStep| q.0.store == u.store implies (#[trigger] rec.leaves(q) <==> exists|
        i: int,
    | #[trigger]
        unit_pair(st, u, k, i, q)) by {
        assert(rec.leaves(q) == new_pair(t, q)) by {
            reveal(lists_pages);
            assert(only(u.store)(q.0.store));
        }
        reveal(new_pair);
        if new_pair(t, q) {
            let (s, x) = choose|s: int, x: int|
                t.is_new_step(s, x) && #[trigger] at_pair(t, s, x, q);
            let i = x - p * u.cells;
            lemma_split_digits(p as nat, i as nat, u.cells as nat);
            assert(t.lies(0, x, q.0));
            assert(unit_pair(st, u, k, i, q));
        }
        if exists|i: int| #[trigger] unit_pair(st, u, k, i, q) {
            let i = choose|i: int| #[trigger] unit_pair(st, u, k, i, q);
            lemma_split_digits(p as nat, i as nat, u.cells as nat);
            let x = p * u.cells + i;
            assert(t.is_new_step(0, x) && t.lies(0, x, q.0) && at_pair(t, 0, x, q));
        }
    }
    reveal(restores_whole_unit);
}

/// The store of the pages as the plan of such a record sees it: the record's numbers say what it
/// leaves, and it stores in the unit that they name.
// verus-lint: allow(no-new-open-spec): the kind by one plan's part
spec fn seen_by_number(w: PagedRun, c: PagedCacheLayout, k: CopyAt) -> PlanStore {
    let kind = KeptKind {
        cells: c,
        starts: device_unit_place(c, k),
        reads: device_unit_list(c, k),
        ends: |p: int| device_unit_place(c, k),
        leaves: |p: int| device_unit_list(c, k),
        stores: |p: int| device_unit_cells(c, k.device_unit),
        named: |p: int|
            listed_units(
                c.rows_per_page,
                device_unit_list(c, k),
                device_unit_cells(c, k.device_unit),
            ),
    };
    PlanStore { store: w.store, units: w.units, kind }
}

/// **Such a record stores nothing into a cell that has none of its new steps**
/// (`sources::cells_left`): another request's page, the request's other pages and every free page
/// are unchanged.
///
/// `kn`: the last finished record, and which record this is. `by`: the entry fact of some plan
/// about the value, the record's numbers, and the page.
pub proof fn lemma_page_left(
    dx: DeploymentData,
    r: Run,
    kn: (nat, int),
    w: PagedRun,
    c: PagedCacheLayout,
    by: (AssertData, CopyAt, int),
    t: InvocationCellUse,
)
    requires
        unfinished_physical(dx.den(), r, kn.0) && 0 <= kn.1 <= kn.0 && kn.1 < r.invocations.len(),
        r.invocations[kn.1].plan < dx.plans@.len() && says_page(
            dx,
            r.invocations[kn.1].plan as int,
            by.0,
            c,
            by.1,
        ) && all_plans_write_at_slots(dx, c),
        pool_pages(
            r.invocations[kn.1].args,
            dx.den().plans[r.invocations[kn.1].plan as int].frame,
            c,
            w.units,
        ),
        page_came(record_header(r.invocations[kn.1]), pages_unit(w, c), by.1, t, by.2),
    ensures
        cells_left(r, kn.1, c, t, w),
{
    let ((k, n), (a, b, p), d) = (kn, by, dx.den());
    let (st, v, rec) = (r.invocations[n], seen_by_number(w, c, b), page_record(t, w.store, 1));
    let (q, spoils) = (st.plan as int, |x: StoreCell, y: StoreCell| x == y);
    lemma_finished_invocations(d, r, k);
    lemma_says_places(dx, q, a, c, b);
    assert(invocation_physical(d, r.invocations[n]));
    assert(unit_store(v) == pages_unit(w, c));
    lemma_page_restored(record_header(st), unit_store(v), b, t, p);
    assert(plan_by_cells(dx, q, c)) by {
        reveal(all_plans_write_at_slots);
    }
    lemma_page_stores(dx, a, c, q, b);
    assert(store_placed(v, st, st.args)) by {
        reveal(pool_pages);
        reveal(store_placed);
    }
    assert(store_inside(d, v, st)) by {
        assert forall|x: int| is_number(v, x) implies #[trigger] cached_position_bytes(
            st.args,
            c,
            x,
        ).subset_of(buffer_bytes(st.args, d.plans[q].frame, c.layout.pool)) by {
            vstd::arithmetic::mul::lemma_mul_is_commutative(c.rows_per_page, w.units);
            lemma_row_in_pool(st.args, d.plans[q].frame, c, w.units, x);
        }
        reveal(store_inside);
    }
    assert(q as nat == st.plan);
    lemma_unit_left(dx, r, (n, rec), (v, b), spoils, st.args);
    lemma_record_lists(t, w.store);
    let places = places_of(v, st.args);
    assert forall|at: StoreCell|
        at.store == w.store && 0 <= at.unit < w.units && 0 <= at.cell < c.rows_per_page
            && !#[trigger] t.writes(full_cell(c.places, at)) implies record_misses(
        r,
        n,
        cached_position_bytes(r.invocations[n].args, c, c.rows_per_page * at.unit + at.cell),
    ) by {
        assert(full_cell(1, at) == at);
        if cell_overwritten(rec, spoils, at) {
            lemma_overwritten_is_new(rec, t, only(w.store), spoils, at);
        }
        assert((places.has)(at) && (places.bytes)(at) == cached_position_bytes(
            st.args,
            c,
            c.rows_per_page * at.unit + at.cell,
        ));
        assert(protected(r, n - 1, n + 1, (places.bytes)(at))) by {
            reveal(record_spares_other_cells);
        }
        reveal(record_misses);
    }
    reveal(cells_left);
}

// ---------------------------------------------------------------- Records that lie
/// Planted: **the unit that the numbers name is not the one where the request has the page.**
proof fn lemma_other_page_refused(
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
    t: InvocationCellUse,
    p: int,
)
    requires
        (t.unit)(u.store, 0, p) != number_at(st, k.device_unit),
    ensures
        !page_came(st, u, k, t, p),
{
    reveal(page_came);
}

/// Planted: **the record names the steps one position further on**, and the request's two steps
/// there differ.
proof fn lemma_shifted_page_refused(
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
    t: InvocationCellUse,
    p: int,
    i: int,
)
    requires
        0 <= i < u.cells && st.names[unit_key(st, k, i)] == t.requests[0].chain[p * u.cells + i + 1]
            && t.requests[0].chain[p * u.cells + i + 1] != t.requests[0].chain[p * u.cells + i],
    ensures
        !page_came(st, u, k, t, p),
{
    reveal(page_came);
}

/// Planted: **a record that also runs a step** took a second batched request, or a step after the
/// page.
proof fn lemma_row_too_refused(
    st: InvocationHeader,
    u: UnitStore,
    k: CopyAt,
    t: InvocationCellUse,
    p: int,
)
    requires
        t.requests.len() > 1 || t.requests[0].chain.len() > p * u.cells + u.cells,
    ensures
        !page_came(st, u, k, t, p),
{
    reveal(page_came);
}

} // verus!
