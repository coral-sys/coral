//! **A plan whose steps may run while a copy moves pages of the pools**
//! (`allows_concurrent_page_copies`): what verified startup checks of each plan that runs steps
//! before it puts the copies on a queue of their own. All of it is plan data. A plan that fails the
//! check is not refused: its copies stay on the steps' queue.
//!
//! The check asks three things of each kept cache.
//!
//! Every read of its pool uses the record's own tables, in the GPU's copy, and ends at the
//! request's length (`reads_listed`).
//!
//! Everything else that an event reads is in other tiles than the pool's (`coral-plan-analysis`,
//! `rest_apart`). What it writes is excepted, since the plan verifier checks that position by
//! position (`kept_cache_writes`).
//!
//! A page consists of cached positions and nothing else (`coral-plan-dataflow`,
//! `page_is_cached_positions`), so a copy, which moves whole pages, moves whole cached positions.
//!
//! The statement names no list of the caches for a caller to match: any two lists of them have the
//! same members (`kept_cache_writes::lemma_lists_alike`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use super::reads_listed::check_reads;
#[cfg(verus_keep_ghost)]
use super::reads_listed::{
    event_reads_by_tables, lemma_reads_by_tables_of_any_list, plan_reads_by_tables, read_by_tables,
    unit_reads_by_tables,
};
#[cfg(verus_keep_ghost)]
use crate::session::opened_plans::pages::stores_no_rows;
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{apart_at, cells_everywhere, places_opened};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::{pool_reads::cells_elsewhere, kept_cache_writes::names_slots};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::{cells_den, ViewData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_analysis::lists::Tiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::lists::tiles_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::rest_apart::{buffer_marked, event_rest_apart};
use coral_plan_analysis::rest_apart::{check_event_rest_apart, mark_buffers};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::tiles::run_listed;
use coral_plan_analysis::tiles::tile_bases;
use coral_plan_dataflow::page_is_cached_positions::page_is_cached_positions_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::page_is_cached_positions::{caches_den, page_is_cached_positions};
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::{caches_listed, lemma_lists_alike};
use vstd::prelude::*;

verus! {

/// Everything that event `at.1` of unit `at.0` of plan `q` reads, except its cells in buffer `b`
/// and what it writes, is in other tiles than the buffer's.
#[verifier::opaque]
pub open spec fn other_reads_apart(d: DeploymentData, q: int, at: (int, int), b: BufferIx) -> bool {
    let (p, e) = (
        d.plans@[q],
        d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@[at.1],
    );
    &&& b.0 < p.frame.buffers@.len()
    &&& exists|run: Seq<usize>| #[trigger]
        run_listed(p.frame, run, b.0 as int) && event_rest_apart(p.frame, e, run, b)
}

/// `other_reads_apart` for every event of plan `q` and buffer `b`.
#[verifier::opaque]
pub open spec fn pool_alone(d: DeploymentData, q: int, b: BufferIx) -> bool {
    forall|u: int, j: int|
        0 <= u < d.plans@[q].units@.len() && 0 <= j
            < d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len()
            ==> #[trigger] other_reads_apart(d, q, (u, j), b)
}

/// **The steps of plan `q` may run concurrently with a copy of pages**, by one list `cs` of the
/// kept caches.
#[verifier::opaque]
pub open spec fn allows_concurrent_page_copies_by(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    cs: Seq<PagedCacheLayoutData>,
) -> bool {
    &&& caches_listed(d, cs) && plan_reads_by_tables(d, q, po, cs)
    &&& forall|i: int|
        0 <= i < cs.len() ==> pool_alone(d, q, (#[trigger] cs[i]).layout.pool)
            && page_is_cached_positions(
            cs[i].layout.pool,
            cs[i].layout.page_bytes as int,
            caches_den(cs),
        )
}

/// **The steps of plan `q`, whose records' tables lie at `po`, may run concurrently with a copy of
/// pages.**
#[verifier::opaque]
pub open spec fn allows_concurrent_page_copies(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
) -> bool {
    exists|cs: Seq<PagedCacheLayoutData>| #[trigger] allows_concurrent_page_copies_by(d, q, po, cs)
}

/// What `allows_concurrent_page_copies` says for any list `ds` of the caches, such as the path's:
/// about the reads, and about the rest of each event.
pub proof fn lemma_concurrent_page_copies(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    ds: Seq<PagedCacheLayoutData>,
)
    requires
        allows_concurrent_page_copies(d, q, po) && caches_listed(d, ds),
    ensures
        plan_reads_by_tables(d, q, po, ds),
        forall|i: int| 0 <= i < ds.len() ==> pool_alone(d, q, (#[trigger] ds[i]).layout.pool),
{
    reveal(allows_concurrent_page_copies);
    let cs = choose|cs: Seq<PagedCacheLayoutData>| #[trigger]
        allows_concurrent_page_copies_by(d, q, po, cs);
    reveal(allows_concurrent_page_copies_by);
    lemma_reads_by_tables_of_any_list(d, q, po, cs, ds);
    assert forall|i: int| 0 <= i < ds.len() implies pool_alone(
        d,
        q,
        (#[trigger] ds[i]).layout.pool,
    ) by {
        let k = lemma_lists_alike(d, ds, cs, i);
        assert(cs[k].den().layout.pool == ds[i].den().layout.pool);
        assert(cs[k].layout.pool.0 == ds[i].layout.pool.0);
        assert(cs[k].layout.pool == ds[i].layout.pool);
    }
}

/// **A plan without row tables reads no page and names no slot**: by any list `ds` of the caches,
/// none of its reads has a cell in a kept pool, and none of its events states a cache fact.
pub proof fn lemma_plan_without_tables(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    ds: Seq<PagedCacheLayoutData>,
)
    requires
        allows_concurrent_page_copies(d, q, po) && caches_listed(d, ds) && places_opened(d, q, po)
            && po.cells@.len() == 0,
        0 <= q < d.plans@.len(),
    ensures
        stores_no_rows(d, q),
        forall|u: int, j: int, i: int|
            0 <= u < d.plans@[q].units@.len() && 0 <= j
                < d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len() && 0 <= i
                < ds.len() ==> #[trigger] event_elsewhere(d, q, (u, j), ds[i].layout.pool),
{
    lemma_concurrent_page_copies(d, q, po, ds);
    reveal(plan_reads_by_tables);
    assert forall|u: int, j: int, i: int|
        0 <= u < d.plans@[q].units@.len() && 0 <= j
            < d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len() && 0 <= i
            < ds.len() implies #[trigger] event_elsewhere(d, q, (u, j), ds[i].layout.pool) by {
        assert(unit_reads_by_tables(d, q, po, u, ds));
        reveal(unit_reads_by_tables);
        assert(event_reads_by_tables(d, q, po, (u, j), ds[i]));
        reveal(event_reads_by_tables);
        reveal(read_by_tables);
        reveal(event_elsewhere);
    }
    reveal(places_opened);
    reveal(cells_everywhere);
    reveal(apart_at);
    reveal(stores_no_rows);
    let us = d.plans@[q].units@;
    assert forall|u: int, j: int, i: int|
        0 <= u < us.len() && 0 <= j < d.contracts@[us[u].contract.0 as int].events@.len() && 0 <= i
            < d.contracts@[us[u].contract.0 as int].events@[j].int_pre@.len() implies !names_slots(
        (#[trigger] d.contracts@[us[u].contract.0 as int].events@[j].int_pre@[i]).den(),
    ) by {
        assert(apart_at(d, q, po.cells@, po.requests_param, u, j, i));
    }
}

/// No read of event `at.1` of unit `at.0` has a cell in buffer `b`.
#[verifier::opaque]
pub open spec fn event_elsewhere(d: DeploymentData, q: int, at: (int, int), b: BufferIx) -> bool {
    let reads = d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@[at.1].reads@;
    forall|k: int| 0 <= k < reads.len() ==> cells_elsewhere((#[trigger] reads[k]).den(), b)
}

/// **Plan `q` reads no byte of buffer `b`**: none of its events reads a cell of it, or anything
/// else in its tiles. That it stores none there is checked at every start (`keeps_apart`,
/// `stores_no_rows`).
#[verifier::opaque]
pub open spec fn reads_nothing_in(d: DeploymentData, q: int, b: BufferIx) -> bool {
    &&& pool_alone(d, q, b)
    &&& forall|u: int, j: int|
        0 <= u < d.plans@[q].units@.len() && 0 <= j
            < d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len()
            ==> #[trigger] event_elsewhere(d, q, (u, j), b)
}

/// **Plan `q` names no page of the kept caches**, by one list `cs` of them. This is asked of a plan
/// that only proposes: its records name no page, so a copy that runs beside one has no page to
/// avoid. The rows that such a plan keeps for itself are of no kept cache, since no fact is about
/// them.
#[verifier::opaque]
pub open spec fn names_no_page(d: DeploymentData, q: int) -> bool {
    exists|cs: Seq<PagedCacheLayoutData>| #[trigger]
        caches_listed(d, cs) && forall|i: int|
            0 <= i < cs.len() ==> reads_nothing_in(d, q, (#[trigger] cs[i]).layout.pool)
}

/// `names_no_page` holds for any list `ds` of the caches.
pub proof fn lemma_names_no_page(d: DeploymentData, q: int, ds: Seq<PagedCacheLayoutData>)
    requires
        names_no_page(d, q) && caches_listed(d, ds),
    ensures
        forall|i: int| 0 <= i < ds.len() ==> reads_nothing_in(d, q, (#[trigger] ds[i]).layout.pool),
{
    reveal(names_no_page);
    let cs = choose|cs: Seq<PagedCacheLayoutData>| #[trigger]
        caches_listed(d, cs) && forall|i: int|
            0 <= i < cs.len() ==> reads_nothing_in(d, q, (#[trigger] cs[i]).layout.pool);
    assert forall|i: int| 0 <= i < ds.len() implies reads_nothing_in(
        d,
        q,
        (#[trigger] ds[i]).layout.pool,
    ) by {
        let k = lemma_lists_alike(d, ds, cs, i);
        assert(cs[k].den().layout.pool == ds[i].den().layout.pool);
        assert(cs[k].layout.pool.0 == ds[i].layout.pool.0);
        assert(cs[k].layout.pool == ds[i].layout.pool);
    }
}

/// `event_elsewhere`, decided.
fn check_event_elsewhere(d: &DeploymentData, q: usize, at: (usize, usize), b: BufferIx) -> (ok:
    bool)
    requires
        q < d.plans@.len() && at.0 < d.plans@[q as int].units@.len()
            && d.plans@[q as int].units@[at.0 as int].contract.0 < d.contracts@.len(),
        at.1 < d.contracts@[d.plans@[q as int].units@[at.0 as int].contract.0 as int].events@.len(),
    ensures
        ok ==> event_elsewhere(*d, q as int, (at.0 as int, at.1 as int), b),
{
    let n = d.contracts.len();
    let c = d.plans[q].units[at.0].contract.0;
    assert(c < n);
    let e = &d.contracts[c as usize].events[at.1];
    let mut k: usize = 0;
    while k < e.reads.len()
        invariant
            *e
                == d.contracts@[d.plans@[q as int].units@[at.0 as int].contract.0 as int].events@[at.1 as int],
            k <= e.reads@.len() && forall|j: int|
                0 <= j < k ==> cells_elsewhere((#[trigger] e.reads@[j]).den(), b),
        decreases e.reads@.len() - k,
    {
        let v = &e.reads[k];
        let mut i: usize = 0;
        while i < v.cells.len()
            invariant
                i <= v.cells@.len() && forall|j: int|
                    0 <= j < i ==> (#[trigger] v.cells@[j]).buffer.0 != b.0,
            decreases v.cells@.len() - i,
        {
            if v.cells[i].buffer.0 == b.0 {
                return false;
            }
            i += 1;
        }
        assert(cells_elsewhere(v.den(), b)) by {
            reveal(cells_elsewhere);
            reveal(ViewData::den);
            reveal(cells_den);
        }
        k += 1;
    }
    proof {
        reveal(event_elsewhere);
    }
    true
}

/// **`names_no_page`, decided** for plan `q`, by the list `cs` of the deployment's caches
/// (`caches_of`).
pub fn check_names_no_page(d: &DeploymentData, q: usize, cs: &Vec<PagedCacheLayoutData>) -> (ok:
    bool)
    requires
        input_bounds_ok(*d) && q < d.plans@.len() && caches_listed(*d, cs@),
    ensures
        ok ==> names_no_page(*d, q as int),
{
    let t = match tile_bases(&d.plans[q].frame) {
        Some((bases, nt)) => Tiles { bases, nt },
        None => return false,
    };
    proof {
        reveal(tiles_ok);
    }
    let pools = pools_of(cs);
    if !check_pools_alone(d, q, &t, &pools) {
        return false;
    }
    assert forall|k: int| 0 <= k < cs@.len() implies pool_alone(
        *d,
        q as int,
        (#[trigger] cs@[k]).layout.pool,
    ) by {
        assert(pool_alone(*d, q as int, pools@[k]));
    }
    let us = &d.plans[q].units;
    let n = d.contracts.len();
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            forall|k: int|
                0 <= k < cs@.len() ==> pool_alone(*d, q as int, (#[trigger] cs@[k]).layout.pool),
            input_bounds_ok(*d) && q < d.plans@.len() && *us == d.plans@[q as int].units && n
                == d.contracts@.len() && i <= cs@.len(),
            forall|k: int|
                0 <= k < i ==> reads_nothing_in(*d, q as int, (#[trigger] cs@[k]).layout.pool),
        decreases cs@.len() - i,
    {
        let b = cs[i].layout.pool;
        let mut u: usize = 0;
        while u < us.len()
            invariant
                input_bounds_ok(*d) && q < d.plans@.len() && *us == d.plans@[q as int].units && n
                    == d.contracts@.len() && u <= us@.len(),
                forall|v: int, j: int|
                    0 <= v < u && 0 <= j < d.contracts@[us@[v].contract.0 as int].events@.len()
                        ==> #[trigger] event_elsewhere(*d, q as int, (v, j), b),
            decreases us@.len() - u,
        {
            proof {
                lemma_bounds_unit(*d, q as int, u as int);
            }
            assert(us@[u as int].contract.0 < n);
            let m = d.contracts[us[u].contract.0 as usize].events.len();
            let mut j: usize = 0;
            while j < m
                invariant
                    q < d.plans@.len() && *us == d.plans@[q as int].units && u < us@.len()
                        && us@[u as int].contract.0 < d.contracts@.len(),
                    m == d.contracts@[us@[u as int].contract.0 as int].events@.len() && j <= m,
                    forall|x: int|
                        0 <= x < j ==> #[trigger] event_elsewhere(*d, q as int, (u as int, x), b),
                decreases m - j,
            {
                if !check_event_elsewhere(d, q, (u, j), b) {
                    return false;
                }
                j += 1;
            }
            u += 1;
        }
        assert(reads_nothing_in(*d, q as int, b)) by {
            reveal(reads_nothing_in);
        }
        i += 1;
    }
    proof {
        assert(caches_listed(*d, cs@) && forall|k: int|
            0 <= k < cs@.len() ==> reads_nothing_in(*d, q as int, (#[trigger] cs@[k]).layout.pool));
        reveal(names_no_page);
    }
    true
}

/// **`pool_alone` for every buffer of `bs`, by one walk over the plan's events.**
pub(super) fn check_pools_alone(d: &DeploymentData, q: usize, t: &Tiles, bs: &Vec<BufferIx>) -> (ok:
    bool)
    requires
        input_bounds_ok(*d) && q < d.plans@.len() && tiles_ok(d.plans@[q as int].frame, *t),
    ensures
        ok ==> forall|i: int| 0 <= i < bs@.len() ==> pool_alone(*d, q as int, #[trigger] bs@[i]),
{
    let p = &d.plans[q];
    let f = &p.frame;
    let ms = match mark_buffers(f, t, bs, &mut 0) {
        Some(ms) => ms,
        None => return false,
    };
    let n = d.contracts.len();
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d) && q < d.plans@.len() && *p == d.plans@[q as int] && *f == p.frame
                && tiles_ok(*f, *t) && n == d.contracts@.len() && u <= p.units@.len(),
            forall|i: int| 0 <= i < bs@.len() ==> buffer_marked(*f, ms@, #[trigger] bs@[i]),
            forall|i: int, v: int, j: int|
                0 <= i < bs@.len() && 0 <= v < u && 0 <= j
                    < d.contracts@[p.units@[v].contract.0 as int].events@.len()
                    ==> #[trigger] other_reads_apart(*d, q as int, (v, j), #[trigger] bs@[i]),
        decreases p.units@.len() - u,
    {
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        assert(p.units@[u as int].contract.0 < n);
        let events = &d.contracts[p.units[u].contract.0 as usize].events;
        let mut j: usize = 0;
        while j < events.len()
            invariant
                q < d.plans@.len() && *p == d.plans@[q as int] && *f == p.frame && tiles_ok(*f, *t)
                    && u < p.units@.len(),
                *events == d.contracts@[p.units@[u as int].contract.0 as int].events,
                j <= events@.len() && forall|i: int|
                    0 <= i < bs@.len() ==> buffer_marked(*f, ms@, #[trigger] bs@[i]),
                forall|i: int, x: int|
                    0 <= i < bs@.len() && 0 <= x < j ==> #[trigger] other_reads_apart(
                        *d,
                        q as int,
                        (u as int, x),
                        #[trigger] bs@[i],
                    ),
            decreases events@.len() - j,
        {
            if !check_event_rest_apart(f, t, &events[j], &ms, &mut 0) {
                return false;
            }
            assert forall|i: int| 0 <= i < bs@.len() implies other_reads_apart(
                *d,
                q as int,
                (u as int, j as int),
                #[trigger] bs@[i],
            ) by {
                reveal(other_reads_apart);
                reveal(buffer_marked);
                assert(buffer_marked(*f, ms@, bs@[i]));
            }
            j += 1;
        }
        u += 1;
    }
    proof {
        reveal(pool_alone);
    }
    true
}

/// The pool of each kept cache, in their order.
fn pools_of(cs: &Vec<PagedCacheLayoutData>) -> (r: Vec<BufferIx>)
    ensures
        r@.len() == cs@.len() && forall|i: int|
            0 <= i < cs@.len() ==> r@[i] == (#[trigger] cs@[i]).layout.pool,
{
    let mut r: Vec<BufferIx> = Vec::with_capacity(cs.len());
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len() && r@.len() == i,
            forall|k: int| 0 <= k < i ==> r@[k] == (#[trigger] cs@[k]).layout.pool,
        decreases cs@.len() - i,
    {
        r.push(cs[i].layout.pool);
        i += 1;
    }
    r
}

/// **`allows_concurrent_page_copies`, decided** for plan `q`, whose tables lie at `po`, by the list
/// `cs` of the deployment's caches (`caches_of`).
pub fn check_concurrent_page_copies(
    d: &DeploymentData,
    q: usize,
    po: &InvocationPlaces,
    cs: &Vec<PagedCacheLayoutData>,
) -> (ok: bool)
    requires
        input_bounds_ok(*d) && q < d.plans@.len() && caches_listed(*d, cs@),
    ensures
        ok ==> allows_concurrent_page_copies(*d, q as int, *po),
{
    if check_reads(d, q, po, cs).is_err() {
        return false;
    }
    let t = match tile_bases(&d.plans[q].frame) {
        Some((bases, nt)) => Tiles { bases, nt },
        None => return false,
    };
    proof {
        reveal(tiles_ok);
    }
    let pools = pools_of(cs);
    if !check_pools_alone(d, q, &t, &pools) {
        return false;
    }
    assert forall|k: int| 0 <= k < cs@.len() implies pool_alone(
        *d,
        q as int,
        (#[trigger] cs@[k]).layout.pool,
    ) by {
        assert(pool_alone(*d, q as int, pools@[k]));
    }
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            forall|k: int|
                0 <= k < cs@.len() ==> pool_alone(*d, q as int, (#[trigger] cs@[k]).layout.pool),
            input_bounds_ok(*d) && q < d.plans@.len() && i <= cs@.len(),
            forall|k: int|
                0 <= k < i ==> pool_alone(*d, q as int, (#[trigger] cs@[k]).layout.pool)
                    && page_is_cached_positions(
                    cs@[k].layout.pool,
                    cs@[k].layout.page_bytes as int,
                    caches_den(cs@),
                ),
        decreases cs@.len() - i,
    {
        let c = &cs[i];
        if !page_is_cached_positions_x(c.layout.pool, c.layout.page_bytes, cs) {
            return false;
        }
        i += 1;
    }
    proof {
        assert(allows_concurrent_page_copies_by(*d, q as int, *po, cs@)) by {
            reveal(allows_concurrent_page_copies_by);
        }
        reveal(allows_concurrent_page_copies);
    }
    true
}

} // verus!
