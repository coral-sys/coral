//! **Every event of a plan reads a page pool by the record's own tables, or not at all**
//! (`plan_reads_by_tables`), decided when the session opens, from the views alone.
//!
//! A contract may declare more reads than its ports take (`coral-plan-dataflow`, `pool_reads`), so
//! what the names say of the ports (`words`) is not enough. For each event and each cache whose
//! pool it reads, three things are checked. The page table is one by which an entry fact of the
//! plan finds the store's pages. The words that end the read are the lengths of that store, in the
//! GPU's copy of the block, uploaded before the unit. The read ends below them.
//!
//! Then every row of a cache that an event names is in its record's own pages, wherever those
//! tables have the record's words (`step_pages::lemma_reads_placed`).
//!
//! **The check also refuses some correct plans**: those with a store that frees old pages, whose
//! reads end by another word, and those with a read of closed blocks, which ends by a count. For
//! such a plan it is not shown that copies on a queue of their own are free of races, so its copies
//! may not have one.
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use super::words::{copied_before, tables_before};
use super::words::tables_in;
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
#[cfg(verus_keep_ghost)]
use crate::session::step_pages::read_by;
use coral_runtime_table_checks::staged_facts::record_cells::CellTables;
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::UploadChain;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::views_den;
use coral_plan_ir::data::{DeploymentData, PlanData, ViewData};
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_covers::paged;
use coral_plan_dataflow::kept_covers::paged_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::found_by_page;
use coral_plan_dataflow::kept_named::{page_place_x, PageKey};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::pool_reads::{cells_elsewhere, event_reads_listed, cached_positions_within};
use coral_plan_dataflow::pool_reads::{event_reads_listed_x, cached_positions_within_x, PoolRead};
use coral_plan_dataflow::cache_writers::cache_at;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::{
    caches_listed, lemma_lists_alike, stores_cached_positions,
};
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// The row tables `there` are the block's tables `t`, in a GPU's copy that an upload before unit
/// `u` fills. A read of the block itself does not qualify: what is known of an unfinished step is
/// known of the GPU's copy.
#[verifier::opaque]
pub open spec fn in_copy(
    d: DeploymentData,
    q: int,
    t: CellTables,
    there: CellTables,
    u: int,
) -> bool {
    exists|c: UploadChain| #[trigger] copied_before(d, q, t, there, u, c)
}

/// Tables in another buffer than the block's are in such a copy.
proof fn lemma_in_copy(d: DeploymentData, q: int, t: CellTables, there: CellTables, u: int)
    requires
        tables_before(d, q, t, there, u) && there.lens.buf != t.lens.buf,
    ensures
        in_copy(d, q, t, there, u),
{
    reveal(tables_before);
    reveal(in_copy);
}

/// The tables by which an event reads a pool.
pub ghost struct PoolReadTables {
    /// The store, by the index of its tables in the block.
    pub store_index: int,
    /// The entry fact of the plan that names the page table.
    pub entry_fact: int,
    /// The page table.
    pub key: PageKey,
    /// The store's row tables, where the event reads them.
    pub row_tables: CellTables,
    /// The form that the event's reads of the pool must have.
    pub pool_read: PoolRead,
}

/// Event `at.1` of unit `at.0` of plan `q` reads the pool of cache `c` by the tables in `o`.
#[verifier::opaque]
pub open spec fn read_by_tables(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    c: PagedCacheLayoutData,
    o: PoolReadTables,
) -> bool {
    let p = d.plans@[q];
    let reads = d.contracts@[p.units@[at.0].contract.0 as int].events@[at.1].reads@;
    &&& 0 <= o.store_index < po.cells@.len() && in_copy(
        d,
        q,
        po.cells@[o.store_index].at,
        o.row_tables,
        at.0,
    ) && po.cells@[o.store_index].blocks@.contains(BufferIx(o.key.table))
    &&& 0 <= o.entry_fact < p.entry@.len() && paged(p.entry@[o.entry_fact]) && found_by_page(
        p.entry@[o.entry_fact].den(),
        o.key,
    ) && stores_cached_positions(p.entry@[o.entry_fact].den(), c.den())
    &&& o.key.kind is I32 && read_by(o.pool_read, o.key, o.row_tables) && cached_positions_within(
        o.pool_read,
        c.den(),
    ) && o.pool_read.hi - o.pool_read.lo <= o.pool_read.page
    &&& event_reads_listed(p.frame, views_den(reads), o.pool_read)
}

/// No read of the event has a cell in the pool of cache `c`, or the event reads the pool by the
/// record's tables.
#[verifier::opaque]
pub open spec fn event_reads_by_tables(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    c: PagedCacheLayoutData,
) -> bool {
    let reads = d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@[at.1].reads@;
    ||| forall|k: int|
        0 <= k < reads.len() ==> cells_elsewhere((#[trigger] reads[k]).den(), c.layout.pool)
    ||| exists|o: PoolReadTables| #[trigger] read_by_tables(d, q, po, at, c, o)
}

/// `event_reads_by_tables` for every event of unit `u` and each cache.
#[verifier::opaque]
pub open spec fn unit_reads_by_tables(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    u: int,
    cs: Seq<PagedCacheLayoutData>,
) -> bool {
    forall|j: int, i: int|
        0 <= j < d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len() && 0 <= i
            < cs.len() ==> #[trigger] event_reads_by_tables(d, q, po, (u, j), cs[i])
}

/// **`unit_reads_by_tables` for every unit of plan `q`.**
#[verifier::opaque]
pub open spec fn plan_reads_by_tables(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    cs: Seq<PagedCacheLayoutData>,
) -> bool {
    forall|u: int|
        0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_reads_by_tables(d, q, po, u, cs)
}

/// `event_reads_by_tables` gives the same answer for two caches with the same numbers.
proof fn lemma_event_alike(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    at: (int, int),
    a: PagedCacheLayoutData,
    b: PagedCacheLayoutData,
)
    requires
        event_reads_by_tables(d, q, po, at, a) && a.den() == b.den(),
    ensures
        event_reads_by_tables(d, q, po, at, b),
{
    assert(a.layout.pool == b.layout.pool) by {
        assert(a.den().layout.pool == b.den().layout.pool);
        assert(a.layout.pool.0 == b.layout.pool.0);
    }
    reveal(event_reads_by_tables);
    if exists|o: PoolReadTables| #[trigger] read_by_tables(d, q, po, at, a, o) {
        let o = choose|o: PoolReadTables| #[trigger] read_by_tables(d, q, po, at, a, o);
        assert(read_by_tables(d, q, po, at, b, o)) by {
            reveal(read_by_tables);
        }
    }
}

/// **What verified startup found with its own list of the caches holds for every such list**: each
/// has the caches of the plans' entry facts and no other.
pub proof fn lemma_reads_by_tables_of_any_list(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    cs: Seq<PagedCacheLayoutData>,
    ds: Seq<PagedCacheLayoutData>,
)
    requires
        plan_reads_by_tables(d, q, po, cs) && caches_listed(d, cs) && caches_listed(d, ds),
    ensures
        plan_reads_by_tables(d, q, po, ds),
{
    reveal(plan_reads_by_tables);
    assert forall|u: int| 0 <= u < d.plans@[q].units@.len() implies #[trigger] unit_reads_by_tables(
        d,
        q,
        po,
        u,
        ds,
    ) by {
        assert(unit_reads_by_tables(d, q, po, u, cs));
        reveal(unit_reads_by_tables);
        assert forall|j: int, i: int|
            0 <= j < d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len() && 0 <= i
                < ds.len() implies #[trigger] event_reads_by_tables(d, q, po, (u, j), ds[i]) by {
            let k = lemma_lists_alike(d, ds, cs, i);
            assert(event_reads_by_tables(d, q, po, (u, j), cs[k]));
            lemma_event_alike(d, q, po, (u, j), cs[k], ds[i]);
        }
    }
}

// ---------------------------------------------------------------- Deciding it
/// Where a read is refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PoolReadRefused {
    /// The unit.
    pub unit: usize,
    /// The event in the unit.
    pub event: usize,
    /// The index of the cache in the list.
    pub cache: usize,
}

/// The first read that has a cell of buffer `b`. `None`: no read has one.
fn first_in(reads: &Vec<ViewData>, b: BufferIx) -> (r: Option<usize>)
    ensures
        r matches Some(k) ==> k < reads@.len(),
        r is None ==> forall|k: int|
            0 <= k < reads@.len() ==> cells_elsewhere((#[trigger] reads@[k]).den(), b),
{
    let mut i: usize = 0;
    while i < reads.len()
        invariant
            i <= reads@.len(),
            forall|k: int| 0 <= k < i ==> cells_elsewhere((#[trigger] reads@[k]).den(), b),
        decreases reads@.len() - i,
    {
        let cells = &reads[i].cells;
        let mut k: usize = 0;
        while k < cells.len()
            invariant
                k <= cells@.len() && i < reads@.len() && *cells == reads@[i as int].cells,
                forall|j: int| 0 <= j < k ==> (#[trigger] cells@[j]).buffer.0 != b.0,
            decreases cells@.len() - k,
        {
            if cells[k].buffer.0 == b.0 {
                return Some(i);
            }
            k += 1;
        }
        proof {
            let v = reads@[i as int].den();
            reveal(cells_elsewhere);
            reveal(ViewData::den);
            assert forall|j: int| 0 <= j < v.cells.len() implies (#[trigger] v.cells[j]).buffer
                != coral_spec::execution::memory::BufferId(b.0 as nat) by {
                assert(v.cells[j] == cells@[j].den() && cells@[j].buffer.0 != b.0);
            }
        }
        i += 1;
    }
    None
}

/// The first entry fact of the plan about cache `i` of the list, and the page table that it names.
fn key_of(p: &PlanData, cs: &Vec<PagedCacheLayoutData>, i: usize) -> (r: Option<(usize, PageKey)>)
    requires
        i < cs@.len(),
    ensures
        r matches Some(o) ==> {
            let a = p.entry@[o.0 as int];
            o.0 < p.entry@.len() && paged(a) && found_by_page(a.den(), o.1)
                && stores_cached_positions(a.den(), cs@[i as int].den())
        },
{
    let mut x: usize = 0;
    while x < p.entry.len()
        invariant
            i < cs@.len(),
        decreases p.entry@.len() - x,
    {
        let a = &p.entry[x];
        if paged_x(a) {
            if let Some(y) = cache_at(a, cs.as_slice()) {
                if y == i {
                    if let Some((key, _first)) = page_place_x(a) {
                        proof {
                            reveal(found_by_page);
                        }
                        return Some((x, key));
                    }
                }
            }
        }
        x += 1;
    }
    None
}

/// The bytes of a page that the caches of pool `b` use: a proposal, which the check then compares
/// with each row and each read.
fn extent(cs: &Vec<PagedCacheLayoutData>, b: BufferIx) -> Option<(i64, i64)> {
    let mut r: Option<(i64, i64)> = None;
    let mut i: usize = 0;
    while i < cs.len()
        decreases cs@.len() - i,
    {
        let c = &cs[i];
        if c.layout.pool.0 == b.0 && c.rows_per_page > 0 && c.layout.cell_width_bytes
            <= i64::MAX as u64 {
            let row = c.layout.elements_per_row.checked_mul(c.layout.cell_width_bytes as i64)?;
            let end = c.layout.row_bytes.checked_mul(c.rows_per_page - 1)?.checked_add(
                row,
            )?.checked_add(c.layout.first_row_offset)?;
            r =
            match r {
                Some((lo, hi)) => Some(
                    (
                        if c.layout.first_row_offset < lo {
                            c.layout.first_row_offset
                        } else {
                            lo
                        },
                        if end > hi {
                            end
                        } else {
                            hi
                        },
                    ),
                ),
                None => Some((c.layout.first_row_offset, end)),
            };
        }
        i += 1;
    }
    r
}

/// The buffer of the first word in the view's guards that is not in the page table: a proposal for
/// where the read's lengths are.
fn lengths_in(v: &ViewData, table: u64) -> Option<BufferIx> {
    let mut i: usize = 0;
    while i < v.guards.len()
        decreases v.guards@.len() - i,
    {
        let ws = &v.guards[i].words;
        if ws.len() > 0 && ws[0].1.buffer.0 != table {
            return Some(ws[0].1.buffer);
        }
        i += 1;
    }
    None
}

/// If it returns `true`, the list has the buffer.
fn is_block(bs: &Vec<BufferIx>, b: u64) -> (r: bool)
    ensures
        r ==> bs@.contains(BufferIx(b)),
{
    let mut i: usize = 0;
    while i < bs.len()
        decreases bs@.len() - i,
    {
        if bs[i].0 == b {
            assert(bs@[i as int] == BufferIx(b));
            return true;
        }
        i += 1;
    }
    false
}

/// If it returns `true`, `event_reads_by_tables` holds of event `at.2` of unit `at.1` of plan
/// `at.0`, for cache `i` of the list.
fn check_event(
    d: &DeploymentData,
    at: (usize, usize, usize),
    po: &InvocationPlaces,
    cs: &Vec<PagedCacheLayoutData>,
    i: usize,
    copies: &mut CopyChains,
) -> (ok: bool)
    requires
        input_bounds_ok(*d),
        at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].units@.len() && i < cs@.len(),
        d.plans@[at.0 as int].units@[at.1 as int].contract.0 < d.contracts@.len(),
        at.2
            < d.contracts@[d.plans@[at.0 as int].units@[at.1 as int].contract.0 as int].events@.len(),
        old(copies).of(*d, at.0 as int),
    ensures
        final(copies).of(*d, at.0 as int),
        ok ==> event_reads_by_tables(
            *d,
            at.0 as int,
            *po,
            (at.1 as int, at.2 as int),
            cs@[i as int],
        ),
{
    let p = &d.plans[at.0];
    // The number of contracts is a machine word and bounds the contract's index, so the cast does
    // not change it.
    let n = d.contracts.len();
    assert(p.units@[at.1 as int].contract.0 < n);
    let reads = &d.contracts[p.units[at.1].contract.0 as usize].events[at.2].reads;
    let c = &cs[i];
    let Some(k) = first_in(reads, c.layout.pool) else {
        proof {
            reveal(event_reads_by_tables);
        }
        return true;
    };
    let (Some((x, key)), Some((lo, hi))) = (key_of(p, cs, i), extent(cs, c.layout.pool)) else {
        return false;
    };
    let Some(b) = lengths_in(&reads[k], key.table) else {
        return false;
    };
    let mut e: usize = 0;
    while e < po.cells.len()
        invariant
            input_bounds_ok(*d) && at.0 < d.plans@.len() && at.1
                < d.plans@[at.0 as int].units@.len() && i < cs@.len(),
            *p == d.plans@[at.0 as int] && *c == cs@[i as int],
            *reads
                == d.contracts@[p.units@[at.1 as int].contract.0 as int].events@[at.2 as int].reads,
            x < p.entry@.len() && paged(p.entry@[x as int]) && found_by_page(
                p.entry@[x as int].den(),
                key,
            ) && stores_cached_positions(p.entry@[x as int].den(), c.den()),
            copies.of(*d, at.0 as int),
        decreases po.cells@.len() - e,
    {
        if is_block(&po.cells[e].blocks, key.table) {
            if let Ok(there) = tables_in(d, (at.0, at.1), &po.cells[e].at, b, copies) {
                let w = PoolRead {
                    pool: c.layout.pool,
                    page: c.layout.page_bytes,
                    lo,
                    hi,
                    table: BufferIx(key.table),
                    width: key.width,
                    kind: key.kind,
                    lens: there.lens,
                    lens_kind: there.kind,
                    rows: there.requests as i64,
                    places: there.cells as i64,
                };
                let fits = hi as i128 - lo as i128 <= c.layout.page_bytes as i128;
                if there.lens.buf != po.cells[e].at.lens.buf && there.window.is_none() && fits
                    && matches!(key.kind, WordKindData::I32) && cached_positions_within_x(&w, c)
                    && event_reads_listed_x(&p.frame, reads, &w).is_ok() {
                    proof {
                        lemma_in_copy(*d, at.0 as int, po.cells@[e as int].at, there, at.1 as int);
                        let o = PoolReadTables {
                            store_index: e as int,
                            entry_fact: x as int,
                            key,
                            row_tables: there,
                            pool_read: w,
                        };
                        assert(read_by_tables(
                            *d,
                            at.0 as int,
                            *po,
                            (at.1 as int, at.2 as int),
                            *c,
                            o,
                        )) by {
                            reveal(read_by_tables);
                        }
                        reveal(event_reads_by_tables);
                    }
                    return true;
                }
            }
        }
        e += 1;
    }
    false
}

/// `unit_reads_by_tables` of unit `at.1` of plan `at.0`. `Err`: the unit, the event and the cache
/// that are refused.
fn check_unit(
    d: &DeploymentData,
    at: (usize, usize),
    po: &InvocationPlaces,
    cs: &Vec<PagedCacheLayoutData>,
    copies: &mut CopyChains,
) -> (r: Result<(), PoolReadRefused>)
    requires
        input_bounds_ok(*d),
        at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].units@.len(),
        old(copies).of(*d, at.0 as int),
    ensures
        final(copies).of(*d, at.0 as int),
        r is Ok ==> unit_reads_by_tables(*d, at.0 as int, *po, at.1 as int, cs@),
{
    proof {
        lemma_bounds_unit(*d, at.0 as int, at.1 as int);
    }
    let n = d.contracts.len();
    assert(d.plans@[at.0 as int].units@[at.1 as int].contract.0 < n);
    let events = &d.contracts[d.plans[at.0].units[at.1].contract.0 as usize].events;
    let mut j: usize = 0;
    while j < events.len()
        invariant
            input_bounds_ok(*d) && at.0 < d.plans@.len() && at.1
                < d.plans@[at.0 as int].units@.len(),
            d.plans@[at.0 as int].units@[at.1 as int].contract.0 < d.contracts@.len(),
            *events
                == d.contracts@[d.plans@[at.0 as int].units@[at.1 as int].contract.0 as int].events,
            j <= events@.len() && copies.of(*d, at.0 as int),
            forall|x: int, i: int|
                0 <= x < j && 0 <= i < cs@.len() ==> #[trigger] event_reads_by_tables(
                    *d,
                    at.0 as int,
                    *po,
                    (at.1 as int, x),
                    cs@[i],
                ),
        decreases events@.len() - j,
    {
        let mut i: usize = 0;
        while i < cs.len()
            invariant
                input_bounds_ok(*d) && at.0 < d.plans@.len() && at.1
                    < d.plans@[at.0 as int].units@.len(),
                d.plans@[at.0 as int].units@[at.1 as int].contract.0 < d.contracts@.len(),
                *events
                    == d.contracts@[d.plans@[at.0 as int].units@[at.1 as int].contract.0 as int].events,
                j < events@.len() && i <= cs@.len() && copies.of(*d, at.0 as int),
                forall|y: int|
                    0 <= y < i ==> #[trigger] event_reads_by_tables(
                        *d,
                        at.0 as int,
                        *po,
                        (at.1 as int, j as int),
                        cs@[y],
                    ),
            decreases cs@.len() - i,
        {
            if !check_event(d, (at.0, at.1, j), po, cs, i, copies) {
                return Err(PoolReadRefused { unit: at.1, event: j, cache: i });
            }
            i += 1;
        }
        j += 1;
    }
    proof {
        reveal(unit_reads_by_tables);
    }
    Ok(())
}

/// **`plan_reads_by_tables`, decided** for plan `q`, whose tables are at `po` and whose deployment
/// keeps pages in the caches `cs`. `Err`: the first event that reads a kept pool in any other way.
pub fn check_reads(
    d: &DeploymentData,
    q: usize,
    po: &InvocationPlaces,
    cs: &Vec<PagedCacheLayoutData>,
) -> (r: Result<(), PoolReadRefused>)
    requires
        input_bounds_ok(*d) && q < d.plans@.len(),
    ensures
        r is Ok ==> plan_reads_by_tables(*d, q as int, *po, cs@),
{
    let mut copies = CopyChains::of_plan(d, q);
    let mut u: usize = 0;
    while u < d.plans[q].units.len()
        invariant
            input_bounds_ok(*d) && q < d.plans@.len() && u <= d.plans@[q as int].units@.len()
                && copies.of(*d, q as int),
            forall|x: int|
                0 <= x < u ==> #[trigger] unit_reads_by_tables(*d, q as int, *po, x, cs@),
        decreases d.plans@[q as int].units@.len() - u,
    {
        check_unit(d, (q, u), po, cs, &mut copies)?;
        u += 1;
    }
    proof {
        reveal(plan_reads_by_tables);
    }
    Ok(())
}

} // verus!
