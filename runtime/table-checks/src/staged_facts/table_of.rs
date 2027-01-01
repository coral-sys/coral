//! **Each cache finds its pages in the block table of its own store** ([`check_stores_on`],
//! [`check_caches_on`]). A deployment has a block table for each store of pages, and a page number
//! means a page of one store only: looked up in another store's table, it is another request's
//! page. Two stores may have equally many pages, so no size tells their tables apart. What tells
//! them apart is the caller's list of tables, one for each store, in the order in which every
//! plan's cache facts first name the stores. Each plan is compared with it when the session opens.
//!
//! A cache fact has two halves: the slots, starts and lengths that say which cached positions a
//! kernel stores, and the block table by which it finds the pages of older ones. The record check
//! compares the first half with one store's lists. Here the second half is compared with the same
//! store's table (`stores_on` with `cells_everywhere`).
//!
//! The caller says which store a cache belongs to (`of`). Then a paged fact of the cache finds its
//! pages in that store's table, and a write that may store into the cache goes by that table
//! (`caches_on`): each of the write's own facts, whose slots its guards name, is over it. One event
//! may store into several stores, each by its own table, and a fact over another store's table that
//! is no write's own says nothing of the cache. That each write HAS an own fact is the plan
//! verifier's check (`event_writes_at_slots`); `lemma_stored_by_table` puts the two together. "May"
//! is by tiles (`check_write_off`): two caches of two stores inside one allocation are refused,
//! though their cached positions may lie apart.
use super::apart_kv::{read_kv_ids, may_name_slots};
#[cfg(verus_keep_ghost)]
use super::apart_kv::{kv_fact, lemma_kv_same, KvIds};
use super::record_check::StoreCells;
#[cfg(verus_keep_ghost)]
use super::table_words::{cells_on_table, is_table, lemma_first_word, lemma_no_cache, SpecTableShape};
use super::table_words::{check_cells_on_table, check_is_table, TableShape};
use coral_plan_ir::data::{AssertData, DeploymentData, EventData, ViewData};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lemma_event_den;
use coral_plan_ir::ids::BufferIx;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::reach_sound::{den_ok, lemma_den_terms};
use coral_plan_analysis::event_tiles::EventTiles;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::event_tiles::plans_listed;
use coral_plan_dataflow::cache_writers::{cache_at, cache_writers};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::cache_writers::{
    all_there, event_off_cache, event_there, lemma_off_cache, lemma_writer_at, may_write,
    CacheWriter,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_covers::paged;
use coral_plan_dataflow::kept_covers::paged_x;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_named::{found_by_page, PageKey};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cache_writes::{
    cached_position_bytes, event_writes_at_slots, own_fact, stores_at_own_slot,
    stores_cached_positions, write_off_cache, PagedCacheLayout,
};
use coral_plan_dataflow::kept_cache_writes::{check_write_off, may_be_own, PagedCacheLayoutData};
#[cfg(verus_keep_ghost)]
use coral_math::blocks::closing_place;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::event_fits;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ints_hold, views_write_bytes, AtomicEvent};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{view_write_bytes, Addr, Args, Mem, MemAssert};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, buffer_bytes, contract_of, Deployment};
use vstd::prelude::*;

pub use fault::{CacheFault, StoreFault};

/// The refusals, in a module of their own: Verus generates accessors for their data variants, which
/// carry no documentation.
mod fault {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use vstd::prelude::*;

    verus! {

/// Why the tables do not match a plan's stores.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StoreFault {
    /// The plan's cache facts name another number of stores than there are tables.
    Count {
        /// The stores that they name.
        stores: usize,
        /// The tables.
        tables: usize,
    },
    /// The cache facts of store `store` find their pages in buffer `block`, which is no copy of
    /// that store's table.
    Table {
        /// The store, by its place in the list.
        store: usize,
        /// The buffer.
        block: u64,
    },
}

/// Why the caches do not each find their pages in their own store's table.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CacheFault {
    /// The caller's list names a table for another number of caches, or a table that is not there.
    Stores,
    /// Entry or exit fact `fact` of the plan finds its place by a page table and belongs to
    /// none of the caches.
    Unknown {
        /// The plan.
        plan: usize,
        /// The fact, counted through the entry facts and then the exit facts.
        fact: usize,
    },
    /// That fact belongs to cache `cache` and finds its pages in a buffer that is no copy of
    /// its store's table.
    Reads {
        /// The plan.
        plan: usize,
        /// The fact, counted in the same way.
        fact: usize,
        /// The cache.
        cache: usize,
    },
    /// Event `event` of unit `unit` may store into cache `cache` by a write with a fact of its own
    /// over another table.
    Writes {
        /// The plan.
        plan: usize,
        /// The unit.
        unit: usize,
        /// The event.
        event: usize,
        /// The cache.
        cache: usize,
    },
    /// The tiles of a cache's buffer in this plan, or those that its events write, cannot be listed
    /// (`cache_writers`).
    Writers {
        /// The plan.
        plan: usize,
    },
}

} // verus!
}

verus! {

// ---------------------------------------------------------------- Statements
/// Every buffer of `bs` is a copy of the table `t` on some GPU.
#[verifier::opaque]
pub open spec fn blocks_on(bs: Seq<BufferIx>, t: SpecTableShape) -> bool {
    forall|i: int| 0 <= i < bs.len() ==> is_table(t, #[trigger] bs[i])
}

/// **Store `e` of a plan's records finds its pages in table `e`**; a plan without a cache fact
/// names no store.
#[verifier::opaque]
pub open spec fn stores_on(cells: Seq<StoreCells>, ts: Seq<SpecTableShape>) -> bool {
    cells.len() == 0 || (cells.len() == ts.len() && forall|e: int|
        0 <= e < cells.len() ==> blocks_on((#[trigger] cells[e]).blocks@, ts[e]))
}

/// **Each pass of a plan that only proposes finds the pages of its own cache in the table `t`**.
/// Such a plan has cells for each of its passes and not for each store.
#[verifier::opaque]
pub open spec fn passes_on(cells: Seq<StoreCells>, t: SpecTableShape) -> bool {
    forall|e: int| 0 <= e < cells.len() ==> blocks_on((#[trigger] cells[e]).blocks@, t)
}

/// The table in which a plan that only proposes finds the pages of its own cache: table `at`, over
/// which the cells of all its passes lie (`passes_on`). If there is no table with that number, it
/// is a table without a buffer, over which no cache write lies.
// verus-lint: allow(no-new-open-spec): a choice of one table, which the check of such a plan's facts names
pub open spec fn pass_table(ts: Seq<SpecTableShape>, at: int) -> SpecTableShape {
    if 0 <= at < ts.len() {
        ts[at]
    } else {
        SpecTableShape { buffers: Seq::empty(), rows: 0, width: 0 }
    }
}

/// **No buffer is a copy of two tables.**
#[verifier::opaque]
pub open spec fn rows_apart(ts: Seq<SpecTableShape>) -> bool {
    forall|e: int, f: int, b: BufferIx|
        0 <= e < ts.len() && 0 <= f < ts.len() && #[trigger] is_table(ts[e], b)
            && #[trigger] is_table(ts[f], b) ==> e == f
}

/// Fact `a`, if a page table finds its cells, belongs to one of the caches `cs`, and each page word
/// of it loads the table of that cache's store. A fact whose cells another word finds, such as a
/// state's unit, is not asked: its own kind of kept state says which words those are.
#[verifier::opaque]
pub open spec fn fact_on(
    a: AssertData,
    cs: Seq<PagedCacheLayoutData>,
    of: Seq<usize>,
    ts: Seq<SpecTableShape>,
) -> bool {
    paged(a) ==> {
        &&& exists|i: int|
            0 <= i < cs.len() && stores_cached_positions(a.den(), (#[trigger] cs[i]).den())
        &&& forall|i: int|
            0 <= i < cs.len() && stores_cached_positions(a.den(), (#[trigger] cs[i]).den())
                ==> cells_on_table(a->Stores_view.cells@, ts[of[i] as int])
    }
}

/// `fact_on` holds of every fact of `s`.
#[verifier::opaque]
pub open spec fn facts_paged_on(
    s: Seq<AssertData>,
    cs: Seq<PagedCacheLayoutData>,
    of: Seq<usize>,
    ts: Seq<SpecTableShape>,
) -> bool {
    forall|x: int| 0 <= x < s.len() ==> fact_on(#[trigger] s[x], cs, of, ts)
}

/// Fact `a`, if it is a cache fact, is over table `t`.
// verus-lint: allow(no-new-open-spec): what the engine compares with the store of a slot table
#[verifier::opaque]
pub open spec fn fact_over(a: MemAssert, t: SpecTableShape) -> bool {
    forall|ids: KvIds| a == #[trigger] kv_fact(ids) ==> is_table(t, ids.block)
}

/// Write `k` of event `e` of plan `q` stores nothing into the buffer of cache `c`, or each fact of
/// its own is over table `t`.
// verus-lint: allow(no-new-open-spec): one write of the rule for an event
#[verifier::opaque]
pub open spec fn write_on(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    k: int,
    c: PagedCacheLayout,
    t: SpecTableShape,
) -> bool {
    write_off_cache(d, q, e, k, c) || forall|i: int|
        0 <= i < e.int_pre.len() && own_fact(e.writes[k], #[trigger] e.int_pre[i]) ==> fact_over(
            e.int_pre[i],
            t,
        )
}

/// **Every write of event `e` that may store into cache `c` goes by the table `t`** (`write_on`).
// verus-lint: allow(no-new-open-spec): the premise that the run's proofs pass on
#[verifier::opaque]
pub open spec fn writes_on(
    d: Deployment,
    q: nat,
    e: AtomicEvent,
    c: PagedCacheLayout,
    t: SpecTableShape,
) -> bool {
    forall|k: int| 0 <= k < e.writes.len() ==> #[trigger] write_on(d, q, e, k, c, t)
}

/// `writes_on` for event `at` = plan, unit, event.
#[verifier::opaque]
pub open spec fn event_on(
    d: DeploymentData,
    at: (int, int, int),
    c: PagedCacheLayout,
    t: SpecTableShape,
) -> bool {
    writes_on(d.den(), at.0 as nat, contract_of(d.den(), at.0 as nat, at.1).events[at.2], c, t)
}

/// **A write that stores into cache `c` finds its cached positions and its pages by one store's
/// lists**, in every event of every plan: its own facts are over the table `t`.
#[verifier::opaque]
pub open spec fn writers_on(d: DeploymentData, c: PagedCacheLayout, t: SpecTableShape) -> bool {
    forall|q: int, u: int, j: int|
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() && 0 <= j
            < d.contracts@[d.plans@[q].units@[u].contract.0 as int].events@.len()
            ==> #[trigger] event_on(d, (q, u, j), c, t)
}

/// **Each cache of `cs` is read and written by the table of its own store**, `ts[of[i]]` for cache
/// `i`. Every entry and exit fact whose cells a page table finds belongs to one of the caches and
/// loads its page words from that table, and every write that stores into the cache goes by that
/// table.
#[verifier::opaque]
pub open spec fn caches_on(
    d: DeploymentData,
    cs: Seq<PagedCacheLayoutData>,
    of: Seq<usize>,
    ts: Seq<SpecTableShape>,
) -> bool {
    &&& of.len() == cs.len() && forall|i: int| 0 <= i < of.len() ==> #[trigger] of[i] < ts.len()
    &&& forall|q: int|
        0 <= q < d.plans@.len() ==> facts_paged_on((#[trigger] d.plans@[q]).entry@, cs, of, ts)
            && facts_paged_on(d.plans@[q].exit@, cs, of, ts)
    &&& forall|i: int|
        0 <= i < cs.len() ==> writers_on(d, (#[trigger] cs[i]).den(), ts[of[i] as int])
}

// ---------------------------------------------------------------- What it gives
/// **Every event that stores into a cache goes by the table of the cache's store.**
pub proof fn lemma_cache_written(
    d: DeploymentData,
    cs: Seq<PagedCacheLayoutData>,
    of: Seq<usize>,
    ts: Seq<SpecTableShape>,
    i: int,
)
    requires
        caches_on(d, cs, of, ts),
        0 <= i < cs.len(),
    ensures
        of.len() == cs.len() && of[i] < ts.len(),
        writers_on(d, cs[i].den(), ts[of[i] as int]),
{
    reveal(caches_on);
}

/// **What an event stores into a row of a cache it stores by the table of the cache's store**: of
/// byte `on.1` of row `on.0` there is one write of the event and one fact of the event, the write's
/// own, which names the row and is over `t`. The plan verifier gives that the write has an own fact
/// (`event_writes_at_slots`), the start that this fact is over the table (`writes_on`).
pub proof fn lemma_stored_by_table(
    dq: (Deployment, nat),
    e: AtomicEvent,
    c: PagedCacheLayout,
    t: SpecTableShape,
    mem: (Mem, Args),
    on: (int, Addr),
) -> (at: (int, int, int))
    requires
        event_writes_at_slots(dq.0, dq.1, e, c) && writes_on(dq.0, dq.1, e, c, t),
        args_ok(dq.0, dq.1, mem.1) && ints_hold(e.int_pre, mem.0, mem.1),
        0 <= on.0 && cached_position_bytes(mem.1, c, on.0).subset_of(
            buffer_bytes(mem.1, dq.0.plans[dq.1 as int].frame, c.layout.pool),
        ),
        cached_position_bytes(mem.1, c, on.0).contains(on.1) && views_write_bytes(
            mem.0,
            mem.1,
            e.writes,
        ).contains(on.1),
    ensures
        stores_at_own_slot(e, mem, at, closing_place(c.places, on.0), on.1),
        0 <= at.0 < e.int_pre.len() && fact_over(e.int_pre[at.0], t),
{
    let ((m, args), (v, y)) = (mem, on);
    let w = closing_place(c.places, v);
    let at = choose|at: (int, int, int)| #[trigger] stores_at_own_slot(e, (m, args), at, w, y);
    assert(stores_at_own_slot(e, (m, args), at, w, y)) by {
        reveal(event_writes_at_slots);
    }
    assert(write_on(dq.0, dq.1, e, at.2, c, t)) by {
        reveal(writes_on);
    }
    assert(!write_off_cache(dq.0, dq.1, e, at.2, c)) by {
        reveal(write_off_cache);
        assert(buffer_bytes(args, dq.0.plans[dq.1 as int].frame, c.layout.pool).contains(y));
    }
    reveal(write_on);
    at
}

/// **A paged entry or exit fact of cache `i` finds its pages in the table of the cache's store**,
/// whatever key it finds its cached positions by.
pub proof fn lemma_cache_table(
    d: DeploymentData,
    q: int,
    on: (Seq<PagedCacheLayoutData>, Seq<usize>, Seq<SpecTableShape>),
    a: AssertData,
    k: PageKey,
    i: int,
)
    requires
        caches_on(d, on.0, on.1, on.2),
        0 <= q < d.plans@.len(),
        d.plans@[q].entry@.contains(a) || d.plans@[q].exit@.contains(a),
        paged(a),
        found_by_page(a.den(), k),
        0 <= i < on.0.len() && stores_cached_positions(a.den(), on.0[i].den()),
    ensures
        on.1.len() == on.0.len() && on.1[i] < on.2.len(),
        is_table(on.2[on.1[i] as int], BufferIx(k.table)),
{
    reveal(caches_on);
    let s = if d.plans@[q].entry@.contains(a) {
        d.plans@[q].entry@
    } else {
        d.plans@[q].exit@
    };
    let x = choose|x: int| 0 <= x < s.len() && s[x] == a;
    assert(d.plans@[q].entry@ == s || d.plans@[q].exit@ == s);
    assert(facts_paged_on(s, on.0, on.1, on.2));
    reveal(facts_paged_on);
    assert(fact_on(s[x], on.0, on.1, on.2));
    let c = lemma_first_word(a, k);
    reveal(fact_on);
    reveal(cells_on_table);
    assert(on.0[i].den() == on.0[i].den());
    assert(is_table(on.2[on.1[i] as int], a->Stores_view.cells@[c].offset.words@[0].1.buffer));
}

// ---------------------------------------------------------------- The check
/// The tables as a specification reads them.
// verus-lint: allow(no-new-open-spec): the shapes, one by one
pub open spec fn dens(ts: Seq<TableShape>) -> Seq<SpecTableShape> {
    ts.map_values(|t: TableShape| t.den())
}

/// `blocks_on`, decided: the first buffer that is no copy of the table.
fn check_blocks_on(bs: &[BufferIx], t: &TableShape) -> (r: Result<(), u64>)
    ensures
        r is Ok ==> blocks_on(bs@, t.den()),
{
    let mut i: usize = 0;
    while i < bs.len()
        invariant
            i <= bs@.len(),
            forall|x: int| 0 <= x < i ==> is_table(t.den(), #[trigger] bs@[x]),
        decreases bs@.len() - i,
    {
        if !check_is_table(t, bs[i]) {
            return Err(bs[i].0);
        }
        i += 1;
    }
    proof {
        reveal(blocks_on);
    }
    Ok(())
}

/// **Compares the stores that a plan's cache facts name with the engine's tables**, in order
/// (`stores_on`): `cells` from `open_places`, `ts` one table for each store.
pub fn check_stores_on(cells: &[StoreCells], ts: &[TableShape]) -> (r: Result<(), StoreFault>)
    ensures
        r is Ok ==> stores_on(cells@, dens(ts@)),
{
    proof {
        reveal(stores_on);
    }
    if cells.is_empty() {
        return Ok(());
    }
    if cells.len() != ts.len() {
        return Err(StoreFault::Count { stores: cells.len(), tables: ts.len() });
    }
    let mut e: usize = 0;
    while e < cells.len()
        invariant
            e <= cells@.len() && cells@.len() == ts@.len(),
            forall|x: int| 0 <= x < e ==> blocks_on((#[trigger] cells@[x]).blocks@, dens(ts@)[x]),
        decreases cells@.len() - e,
    {
        let t = &ts[e];
        if let Err(block) = check_blocks_on(cells[e].blocks.as_slice(), t) {
            return Err(StoreFault::Table { store: e, block });
        }
        e += 1;
    }
    Ok(())
}

/// **Compares the cells of each pass of a plan that only proposes with the one table in which they
/// find their pages** (`passes_on`). A refusal gives the pass as the store.
pub fn check_passes_on(cells: &[StoreCells], t: &TableShape) -> (r: Result<(), StoreFault>)
    ensures
        r is Ok ==> passes_on(cells@, t.den()),
{
    let mut e: usize = 0;
    while e < cells.len()
        invariant
            e <= cells@.len(),
            forall|x: int| 0 <= x < e ==> blocks_on((#[trigger] cells@[x]).blocks@, t.den()),
        decreases cells@.len() - e,
    {
        if let Err(block) = check_blocks_on(cells[e].blocks.as_slice(), t) {
            return Err(StoreFault::Table { store: e, block });
        }
        e += 1;
    }
    proof {
        reveal(passes_on);
    }
    Ok(())
}

/// `fact_on`, decided. A refusal gives the cache that the fact belongs to, if any.
fn check_fact_on(
    a: &AssertData,
    cs: &[PagedCacheLayoutData],
    of: &[usize],
    ts: &[TableShape],
) -> (r: Result<(), Option<usize>>)
    requires
        of@.len() == cs@.len() && forall|i: int|
            0 <= i < of@.len() ==> #[trigger] of@[i] < ts@.len(),
    ensures
        r is Ok ==> fact_on(*a, cs@, of@, dens(ts@)),
{
    proof {
        reveal(fact_on);
    }
    if !paged_x(a) {
        return Ok(());
    }
    let view = match a {
        AssertData::Stores { view, .. } => view,
        _ => return Err(None),
    };
    let Some(i) = cache_at(a, cs) else {
        return Err(None);
    };
    if !check_cells_on_table(view.cells.as_slice(), &ts[of[i]]) {
        return Err(Some(i));
    }
    assert(stores_cached_positions(a.den(), cs@[i as int].den()));
    assert(dens(ts@)[of@[i as int] as int] == ts@[of@[i as int] as int].den());
    Ok(())
}

/// `facts_paged_on`, decided: the first fact that is not, with its cache.
fn check_facts_paged_on(
    s: &[AssertData],
    cs: &[PagedCacheLayoutData],
    of: &[usize],
    ts: &[TableShape],
) -> (r: Result<(), (usize, Option<usize>)>)
    requires
        of@.len() == cs@.len() && forall|i: int|
            0 <= i < of@.len() ==> #[trigger] of@[i] < ts@.len(),
    ensures
        r is Ok ==> facts_paged_on(s@, cs@, of@, dens(ts@)),
{
    let mut x: usize = 0;
    while x < s.len()
        invariant
            x <= s@.len(),
            of@.len() == cs@.len() && forall|i: int|
                0 <= i < of@.len() ==> #[trigger] of@[i] < ts@.len(),
            forall|y: int| 0 <= y < x ==> fact_on(#[trigger] s@[y], cs@, of@, dens(ts@)),
        decreases s@.len() - x,
    {
        if let Err(cache) = check_fact_on(&s[x], cs, of, ts) {
            return Err((x, cache));
        }
        x += 1;
    }
    proof {
        reveal(facts_paged_on);
    }
    Ok(())
}

/// Each fact that is write view `w`'s own is over table `t` (`fact_over`). An own fact that names
/// the cached positions in another form than a cache fact's is refused, since nothing says by which
/// table it finds them.
fn check_own_facts_on(w: &ViewData, s: &[AssertData], t: &TableShape) -> (r: bool)
    ensures
        r ==> forall|i: int|
            0 <= i < s@.len() && own_fact(w.den(), (#[trigger] s@[i]).den()) ==> fact_over(
                s@[i].den(),
                t.den(),
            ),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            forall|x: int|
                0 <= x < i && own_fact(w.den(), (#[trigger] s@[x]).den()) ==> fact_over(
                    s@[x].den(),
                    t.den(),
                ),
        decreases s@.len() - i,
    {
        if may_be_own(w, &s[i]) {
            match read_kv_ids(&s[i]) {
                Some(x) => {
                    if !check_is_table(t, x.block) {
                        return false;
                    }
                    proof {
                        reveal(fact_over);
                        assert forall|ids: KvIds|
                            s@[i as int].den() == #[trigger] kv_fact(ids) implies is_table(
                            t.den(),
                            ids.block,
                        ) by {
                            lemma_kv_same(x, ids);
                        }
                    }
                },
                None => {
                    if may_name_slots(&s[i]) {
                        return false;
                    }
                    proof {
                        reveal(fact_over);
                        lemma_no_cache(s@[i as int]);
                    }
                },
            }
        }
        i += 1;
    }
    true
}

/// **Every write of the event that may store into the cache goes by the store's own slots**
/// (`writes_on`), decided.
fn check_stores_by_own_slots(
    d: &DeploymentData,
    q: usize,
    e: &EventData,
    c: &PagedCacheLayoutData,
    t: &TableShape,
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && d.den().plans[q as int].frame == d.plans@[q as int].frame.den(),
        event_fits(d.plans@[q as int].frame, *e),
    ensures
        r ==> writes_on(d.den(), q as nat, e.den(), c.den(), t.den()),
{
    let mut k: usize = 0;
    while k < e.writes.len()
        invariant
            q < d.plans@.len() && d.den().plans[q as int].frame == d.plans@[q as int].frame.den(),
            event_fits(d.plans@[q as int].frame, *e),
            k <= e.writes@.len(),
            forall|x: int|
                0 <= x < k ==> #[trigger] write_on(d.den(), q as nat, e.den(), x, c.den(), t.den()),
        decreases e.writes@.len() - k,
    {
        if !check_write_off(d, q, e, k, c, steps) && !check_own_facts_on(
            &e.writes[k],
            e.int_pre.as_slice(),
            t,
        ) {
            return false;
        }
        proof {
            lemma_event_den(*e);
            let ed = e.den();
            assert(ed.writes[k as int] == e.writes@[k as int].den());
            assert forall|i: int|
                0 <= i < ed.int_pre.len() && !write_off_cache(
                    d.den(),
                    q as nat,
                    ed,
                    k as int,
                    c.den(),
                ) && own_fact(ed.writes[k as int], #[trigger] ed.int_pre[i]) implies fact_over(
                ed.int_pre[i],
                t.den(),
            ) by {
                assert(ed.int_pre[i] == e.int_pre@[i].den());
            }
            reveal(write_on);
        }
        k += 1;
    }
    proof {
        lemma_event_den(*e);
        reveal(writes_on);
    }
    true
}

/// Compares every event of plan `q` with the caches that it may store into: `event_on` holds for
/// each. **A write with no slot fact of its own passes here**, and the plan verifier alone refuses
/// it (`check_cache_writes`): neither check is enough without the other.
fn plan_writers_on(
    d: &DeploymentData,
    q: usize,
    cs: &Vec<PagedCacheLayoutData>,
    of: &[usize],
    ts: &[TableShape],
    lists: &EventTiles,
    steps: &mut u64,
) -> (r: Result<(), CacheFault>)
    requires
        input_bounds_ok(*d) && q < d.plans@.len(),
        lists.are_of(d.plans@[q as int], d.contracts@),
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
        of@.len() == cs@.len() && forall|i: int|
            0 <= i < of@.len() ==> #[trigger] of@[i] < ts@.len(),
    ensures
        r is Ok ==> forall|u: int, j: int, i: int|
            #![trigger event_on(*d, (q as int, u, j), cs@[i].den(), dens(ts@)[of@[i] as int])]
            0 <= u < d.plans@[q as int].units@.len() && 0 <= j
                < d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].events@.len() && 0
                <= i < cs@.len() ==> event_on(
                *d,
                (q as int, u, j),
                cs@[i].den(),
                dens(ts@)[of@[i] as int],
            ),
{
    assert(den_ok(*d, q as int)) by {
        assert forall|u: int| 0 <= u < d.plans@[q as int].units@.len() implies (
        #[trigger] d.plans@[q as int].units@[u]).contract.0 < d.contracts@.len() by {
            lemma_bounds_unit(*d, q as int, u);
        }
        reveal(den_ok);
    }
    let ws = match cache_writers(d, q, cs, lists, steps) {
        Ok(ws) => ws,
        Err(_) => return Err(CacheFault::Writers { plan: q }),
    };
    let us = &d.plans[q].units;
    let mut n: usize = 0;
    while n < ws.len()
        invariant
            input_bounds_ok(*d) && q < d.plans@.len() && *us == d.plans@[q as int].units,
            of@.len() == cs@.len() && forall|i: int|
                0 <= i < of@.len() ==> #[trigger] of@[i] < ts@.len(),
            n <= ws@.len() && den_ok(*d, q as int),
            all_there(*d, q as int, cs@.len() as int, ws@),
            forall|m: int|
                0 <= m < n ==> writer_on(*d, q as int, #[trigger] ws@[m], cs@, of@, dens(ts@)),
        decreases ws@.len() - n,
    {
        let w = ws[n];
        let (unit, event, cache) = (w.unit, w.event, w.cache);
        let no = CacheFault::Writes { plan: q, unit, event, cache };
        if unit >= us.len() || cache >= cs.len() {
            return Err(no);
        }
        proof {
            lemma_bounds_unit(*d, q as int, unit as int);
        }
        // The length, a machine word, bounds the contract's number, so the cast keeps it.
        let (c, nk) = (us[unit].contract.0, d.contracts.len());
        assert(c < nk as u64);
        let es = &d.contracts[c as usize].events;
        if event >= es.len() {
            return Err(no);
        }
        proof {
            reveal(all_there);
            reveal(event_there);
            assert(event_there(*d, q as int, (ws@[n as int].unit as int, event as int)));
            lemma_den_terms(*d, q as int, unit as int, event as int);
        }
        if !check_stores_by_own_slots(d, q, &es[event], &cs[cache], &ts[of[cache]], steps) {
            return Err(no);
        }
        proof {
            reveal(event_on);
        }
        n += 1;
    }
    proof {
        assert forall|u: int, j: int, i: int|
            #![trigger event_on(*d, (q as int, u, j), cs@[i].den(), dens(ts@)[of@[i] as int])]
            0 <= u < d.plans@[q as int].units@.len() && 0 <= j
                < d.contracts@[d.plans@[q as int].units@[u].contract.0 as int].events@.len() && 0
                <= i < cs@.len() implies event_on(
            *d,
            (q as int, u, j),
            cs@[i].den(),
            dens(ts@)[of@[i] as int],
        ) by {
            if may_write(ws@, u, j, i) {
                let m = lemma_writer_at(ws@, u, j, i);
                assert(writer_on(*d, q as int, ws@[m], cs@, of@, dens(ts@)));
            } else {
                assert(j < contract_of(d.den(), q as nat, u).events.len()) by {
                    lemma_bounds_unit(*d, q as int, u);
                    assert(den_ok(*d, q as int)) by {
                        assert forall|v: int| 0 <= v < d.plans@[q as int].units@.len() implies (
                        #[trigger] d.plans@[q as int].units@[v]).contract.0
                            < d.contracts@.len() by {
                            lemma_bounds_unit(*d, q as int, v);
                        }
                        reveal(den_ok);
                    }
                    lemma_den_terms(*d, q as int, u, j);
                }
                lemma_off_cache(*d, q as int, cs@, ws@, u, j, i);
                lemma_off_is_on(*d, (q as int, u, j), cs@[i].den(), dens(ts@)[of@[i] as int]);
            }
        }
    }
    Ok(())
}

/// An event that stores nothing into the cache's buffer goes by any table.
proof fn lemma_off_is_on(
    d: DeploymentData,
    at: (int, int, int),
    c: PagedCacheLayout,
    t: SpecTableShape,
)
    requires
        event_off_cache(
            d.den(),
            at.0 as nat,
            contract_of(d.den(), at.0 as nat, at.1).events[at.2],
            c,
        ),
    ensures
        event_on(d, at, c, t),
{
    let (dn, q) = (d.den(), at.0 as nat);
    let e = contract_of(dn, q, at.1).events[at.2];
    assert forall|k: int| 0 <= k < e.writes.len() implies #[trigger] write_on(
        dn,
        q,
        e,
        k,
        c,
        t,
    ) by {
        assert(write_off_cache(dn, q, e, k, c)) by {
            reveal(write_off_cache);
            reveal(event_off_cache);
            assert forall|args: Args, m: Mem, y: Addr|
                args_ok(dn, q, args) && ints_hold(e.int_pre, m, args) && #[trigger] buffer_bytes(
                    args,
                    dn.plans[q as int].frame,
                    c.layout.pool,
                ).contains(y) implies !(#[trigger] view_write_bytes(m, args, e.writes[k]).contains(
                y,
            )) by {
                assert(!views_write_bytes(m, args, e.writes).contains(y));
            }
        }
        reveal(write_on);
    }
    reveal(writes_on);
    reveal(event_on);
}

/// The event that `w` lists goes by the table of its cache's store.
spec fn writer_on(
    d: DeploymentData,
    q: int,
    w: CacheWriter,
    cs: Seq<PagedCacheLayoutData>,
    of: Seq<usize>,
    ts: Seq<SpecTableShape>,
) -> bool {
    w.cache < of.len() && event_on(
        d,
        (q, w.unit as int, w.event as int),
        cs[w.cache as int].den(),
        ts[of[w.cache as int] as int],
    )
}

/// The refusal of a fact that belongs to no cache, or to a cache whose table it does not load.
fn reads_fault(plan: usize, fact: usize, cache: Option<usize>) -> CacheFault {
    match cache {
        Some(cache) => CacheFault::Reads { plan, fact, cache },
        None => CacheFault::Unknown { plan, fact },
    }
}

/// **Compares what every plan reads and writes of each cache with the block table of the cache's
/// store** (`caches_on`), when the session opens. `cs`: the caches of the plans (`caches_of`);
/// `of`: for each, its store's place in `ts`; `ts`: a table for each store of pages.
pub fn check_caches_on(
    d: &DeploymentData,
    cs: &Vec<PagedCacheLayoutData>,
    of: &[usize],
    ts: &[TableShape],
    events: &[EventTiles],
    steps: &mut u64,
) -> (r: Result<(), CacheFault>)
    requires
        input_bounds_ok(*d) && plans_listed(*d, events@),
        forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
    ensures
        r is Ok ==> caches_on(*d, cs@, of@, dens(ts@)),
{
    if of.len() != cs.len() {
        return Err(CacheFault::Stores);
    }
    let mut i: usize = 0;
    while i < of.len()
        invariant
            i <= of@.len(),
            forall|x: int| 0 <= x < i ==> #[trigger] of@[x] < ts@.len(),
        decreases of@.len() - i,
    {
        if of[i] >= ts.len() {
            return Err(CacheFault::Stores);
        }
        i += 1;
    }
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            input_bounds_ok(*d) && plans_listed(*d, events@),
            forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).wf(),
            of@.len() == cs@.len() && forall|x: int|
                0 <= x < of@.len() ==> #[trigger] of@[x] < ts@.len(),
            q <= d.plans@.len(),
            forall|p: int|
                0 <= p < q ==> facts_paged_on((#[trigger] d.plans@[p]).entry@, cs@, of@, dens(ts@))
                    && facts_paged_on(d.plans@[p].exit@, cs@, of@, dens(ts@)),
            forall|p: int, u: int, j: int, i: int|
                #![trigger event_on(*d, (p, u, j), cs@[i].den(), dens(ts@)[of@[i] as int])]
                0 <= p < q && 0 <= u < d.plans@[p].units@.len() && 0 <= j
                    < d.contracts@[d.plans@[p].units@[u].contract.0 as int].events@.len() && 0 <= i
                    < cs@.len() ==> event_on(*d, (p, u, j), cs@[i].den(), dens(ts@)[of@[i] as int]),
        decreases d.plans@.len() - q,
    {
        let p = &d.plans[q];
        if let Err((fact, cache)) = check_facts_paged_on(
            p.entry.as_slice(),
            cs.as_slice(),
            of,
            ts,
        ) {
            return Err(reads_fault(q, fact, cache));
        }
        if let Err((fact, cache)) = check_facts_paged_on(p.exit.as_slice(), cs.as_slice(), of, ts) {
            return Err(reads_fault(q, p.entry.len().saturating_add(fact), cache));
        }
        proof {
            reveal(plans_listed);
        }
        plan_writers_on(d, q, cs, of, ts, &events[q], steps)?;
        q += 1;
    }
    proof {
        reveal(caches_on);
        assert forall|i: int| 0 <= i < cs@.len() implies writers_on(
            *d,
            (#[trigger] cs@[i]).den(),
            dens(ts@)[of@[i] as int],
        ) by {
            reveal(writers_on);
        }
    }
    Ok(())
}

} // verus!
